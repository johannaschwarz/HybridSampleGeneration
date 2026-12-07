"""Parameters the LLM may change, their allowed ranges, and applying a proposed diff.

The ranges below are search ranges for the loop. They are checked against the
validity ranges and choices that the generator package declares itself (configuration_schema());
the package description of a parameter is shown to the LLM together with a loop note.

The VAE training is set up through TRAINING_PARAMETERS (paths "vae.<name>"), the
way a person configuring the training would: each model parameter gets a fixed value
or an Optuna search range; the learning rate gets a fixed value (Optuna samples only
model parameters). The rest of the model and training setup keeps the category
default, including its own search over the network depth and dropout.

Everything else is locked. In particular the anomaly size (extraction.*), all
size-changing mask transforms (zoom, stretch, local_dilate, local_stretch), the
number of trials and epochs, study.*, evaluation.* and
generation.variants_per_real_anomaly (the slot plan fixes the number of variations).
"""
from __future__ import annotations

import copy
import dataclasses
import math
from dataclasses import dataclass

from hybrid_sample_generator.configuration.root import Configuration
from hybrid_sample_generator.configuration.schema import configuration_schema

MASK = "augmentation.mask_transforms"
FUSION = "fusion.parameters"


@dataclass(frozen=True)
class Parameter:
    path: str
    kind: str  # "float", "int", "bool" or "choice"
    meaning: str
    low: float | None = None
    high: float | None = None
    choices: tuple | None = None
    nullable: bool = False

    def describe(self) -> str:
        if self.kind in ("float", "int"):
            allowed = f"{self.kind} in [{self.low:g}, {self.high:g}]"
        elif self.kind == "bool":
            allowed = "true or false"
        else:
            allowed = "one of " + ", ".join(repr(choice) for choice in self.choices)
        if self.nullable:
            allowed += " or null"
        return allowed

    def check(self, value):
        """Return the value in canonical type or raise ValueError."""
        if value is None:
            if self.nullable:
                return None
            raise ValueError("null is not allowed")
        if self.kind == "bool":
            if type(value) is not bool:
                raise ValueError("expected true or false")
            return value
        if self.kind == "choice":
            if value not in self.choices:
                raise ValueError(f"expected one of {list(self.choices)}")
            return value
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError("expected a finite number")
        if self.kind == "int":
            if float(value) != int(value):
                raise ValueError("expected an integer")
            value = int(value)
        else:
            value = float(value)
        if not self.low <= value <= self.high:
            raise ValueError(f"outside the allowed range [{self.low:g}, {self.high:g}]")
        return value


PARAMETERS = [
    # Generation with the frozen VAE.
    Parameter("generation.sampling_mode", "choice",
              "'posterior' encodes the real anomaly and varies it; 'prior' samples a new latent (less faithful, more diverse).",
              choices=("posterior", "prior")),
    Parameter("generation.variation_strength", "float",
              "Scale of the random latent variation; 0 reproduces the real anomaly, higher values vary texture more.",
              0.0, 3.0),
    # Shape-only target-mask transforms (no size change).
    Parameter(f"{MASK}.mask_transform_probs.rotate", "float", "Probability of rotating the target mask.", 0.0, 1.0),
    Parameter(f"{MASK}.mask_transform_params.rotate.max_rotation", "float",
              "Maximum rotation of the target mask in degrees.", 0.0, 180.0),
    # Placement.
    Parameter("matching.intensity_weight", "float", "Weight of intensity similarity when choosing a position.", 0.0, 5.0),
    Parameter("matching.gradient_weight", "float", "Weight of gradient similarity when choosing a position.", 0.0, 5.0),
    # Classical fusion (alpha blending into the healthy image).
    Parameter(f"{FUSION}.max_alpha", "float", "Maximum opacity of the inserted anomaly.", 0.2, 1.0),
    Parameter(f"{FUSION}.sq", "float", "Exponent of the opacity profile from border to centre (higher = softer border).", 0.05, 5.0),
    Parameter(f"{FUSION}.steepness_factor", "float",
              "Opacity reaches max_alpha at 1/steepness of the largest border distance (low values fade thin parts).", 0.5, 20.0),
    Parameter(f"{FUSION}.fusion_normalization_border_width", "int",
              "Context ring (px) used to normalise anomaly intensity to its surroundings; -1 = whole image, null = no normalisation.",
              -1, 32, nullable=True),
    Parameter(f"{FUSION}.fusion_restore_anomaly_bg_relation", "bool",
              "Restore the real anomaly's intensity relation to its background after insertion."),
]

# Loop-specific hints added to the package's own parameter descriptions.
LOOP_NOTES = {
    "generation.sampling_mode": "'posterior' varies the encoded real anomaly; 'prior' samples a new latent (less faithful, more diverse).",
    "generation.variation_strength": "0 reproduces the real anomaly; higher values vary its texture more.",
    f"{FUSION}.steepness_factor": "Opacity reaches max_alpha at 1/steepness of the largest border distance; low values fade thin parts.",
    f"{FUSION}.sq": "Higher values give a softer border.",
}


def schema_descriptor(schema: dict, path: str) -> dict | None:
    """The package's descriptor of a dotted parameter path (None for free-form maps such as mask transforms)."""
    section, *rest = path.split(".")
    node = schema["sections"].get(section)
    if node is None:
        return None
    if node.get("type") == "variant":
        if section != "fusion" or rest[:1] != ["parameters"]:
            return None
        node, rest = node["variants"]["classical"]["parameters"], rest[1:]
    for key in rest:
        if node.get("type") != "group" or key not in node.get("fields", {}):
            return None
        node = node["fields"][key]
    return node


def _check_against_schema(parameters, schema) -> list[Parameter]:
    """Fail loudly if a loop range leaves the range the package declares valid; attach its doc."""
    checked = []
    for parameter in parameters:
        descriptor = schema_descriptor(schema, parameter.path)
        if descriptor is None:
            checked.append(parameter)
            continue
        if parameter.kind in ("float", "int"):
            low, high = descriptor.get("min"), descriptor.get("max")
            if (low is not None and parameter.low < low) or (high is not None and parameter.high > high):
                raise ValueError(f"Loop range of {parameter.path} [{parameter.low}, {parameter.high}] "
                                 f"leaves the package range [{low}, {high}].")
        if parameter.kind == "choice" and descriptor.get("choices") is not None:
            if not set(parameter.choices) <= set(descriptor["choices"]):
                raise ValueError(f"Loop choices of {parameter.path} are not package choices {descriptor['choices']}.")
        meaning = descriptor.get("doc") or parameter.meaning
        if parameter.path in LOOP_NOTES:
            meaning = f"{meaning} {LOOP_NOTES[parameter.path]}"
        checked.append(dataclasses.replace(parameter, meaning=meaning))
    return checked


PARAMETERS = _check_against_schema(PARAMETERS, configuration_schema())
BY_PATH = {parameter.path: parameter for parameter in PARAMETERS}


@dataclass(frozen=True)
class TrainingParameter:
    """One VAE training parameter: a fixed value, or (searchable ones) an Optuna search range."""

    name: str
    kind: str  # "float" or "int"
    low: float
    high: float
    meaning: str
    searchable: bool = True
    section: str = "model"  # "model": model.parameters / model.search; "training": training.<name>

    @property
    def path(self) -> str:
        return f"vae.{self.name}"

    def describe(self) -> str:
        fixed = f"a fixed {self.kind} in [{self.low:g}, {self.high:g}]"
        if not self.searchable:
            return fixed
        text = (f'{fixed}, or a search range {{"low": a, "high": b}} with {self.low:g} <= a < b <= {self.high:g} '
                '(optional "log": true)')
        if self.kind == "int":
            text += ', or {"values": [...]} with 2 to 8 integers in that range'
        return text

    def number(self, value):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError("expected a finite number")
        if self.kind == "int":
            if float(value) != int(value):
                raise ValueError("expected an integer")
            value = int(value)
        else:
            value = float(value)
        if not self.low <= value <= self.high:
            raise ValueError(f"outside the allowed range [{self.low:g}, {self.high:g}]")
        return value

    def check(self, value):
        """A number (fixed value) or the package's search descriptor; raise ValueError if invalid."""
        if not isinstance(value, dict):
            return self.number(value)
        if not self.searchable:
            raise ValueError("only a fixed value is allowed")
        if "values" in value:
            values = value["values"]
            if self.kind != "int" or set(value) - {"values", "type"} or not isinstance(values, list):
                raise ValueError('expected {"values": [integers]}')
            values = sorted({self.number(v) for v in values})
            if not 2 <= len(values) <= 8:
                raise ValueError("expected 2 to 8 different values")
            return {"type": "choice", "values": values}
        if not {"low", "high"} <= set(value) <= {"low", "high", "log", "step", "type"}:
            raise ValueError('expected {"low": a, "high": b} and optionally "log"')
        low, high, log = self.number(value["low"]), self.number(value["high"]), value.get("log", False)
        if not low < high:
            raise ValueError("low must be below high")
        if type(log) is not bool or (log and low <= 0):
            raise ValueError('"log" must be true or false, and a log range needs low > 0')
        return {"type": self.kind, "low": low, "high": high, "step": 1 if self.kind == "int" else None, "log": log}

    def current(self, config_dict: dict):
        """The current setup in the form the LLM writes it."""
        if self.section == "training":
            return config_dict["training"][self.name]
        search = config_dict["model"].get("search") or {}
        if self.name not in search:
            return config_dict["model"]["parameters"][self.name]
        descriptor = search[self.name]
        if descriptor.get("type") == "choice":
            return {"values": list(descriptor["values"])}
        shown = {"low": descriptor["low"], "high": descriptor["high"]}
        return {**shown, "log": True} if descriptor.get("log") else shown

    def apply(self, config_dict: dict, value) -> None:
        if self.section == "training":
            config_dict["training"][self.name] = value
            return
        model = config_dict["model"]
        search = model.setdefault("search", {})
        if isinstance(value, dict):
            search[self.name] = value
        else:
            search.pop(self.name, None)
            model["parameters"][self.name] = value


# Loop bounds lie inside the package limits (probabilities in [0, 1], weights >= 0,
# z_channels >= 1, learning rate > 0); the meanings are the package's own descriptions.
TRAINING_PARAMETERS = [
    TrainingParameter("beta_kl_max", "float", 0.0, 1.0, "Maximum weight of the KL loss (reached after the KL warm-up)."),
    TrainingParameter("recon_weight", "float", 0.1, 1000.0, "Weight of the reconstruction loss."),
    TrainingParameter("skip_alpha", "float", 0.0, 1.0, "Shared skip connection scale."),
    TrainingParameter("skip_dropout_p", "float", 0.0, 1.0, "Shared dropout probability for skip connections."),
    TrainingParameter("z_channels", "int", 8, 256, "Channel count in the spatial bottleneck."),
    TrainingParameter("learning_rate", "float", 1e-6, 1e-2, "Initial learning rate.", searchable=False,
                      section="training"),
]
TRAINING_BY_PATH = {parameter.path: parameter for parameter in TRAINING_PARAMETERS}


def get_path(values: dict, path: str):
    node = values
    for key in path.split("."):
        if not isinstance(node, dict) or key not in node:
            return None
        node = node[key]
    return node


def _set_path(values: dict, path: str, value) -> None:
    keys = path.split(".")
    node = values
    for key in keys[:-1]:
        node = node.setdefault(key, {})
    node[keys[-1]] = value


def editable_view(config_dict: dict) -> list[dict]:
    """Current value, allowed values and meaning of every editable parameter."""
    return [
        {"path": p.path, "value": get_path(config_dict, p.path), "allowed": p.describe(), "meaning": p.meaning}
        for p in PARAMETERS
    ] + [
        {"path": p.path, "value": p.current(config_dict), "allowed": p.describe(), "meaning": p.meaning}
        for p in TRAINING_PARAMETERS
    ]


def apply_changes(config_dict: dict, changes: dict) -> tuple[dict, dict, dict]:
    """Merge accepted changes into a copy of config_dict.

    Returns (new_config_dict, accepted, rejected) where rejected maps a path to the
    reason. Each change is checked on its own and the result must pass the package
    validation (Configuration.from_dict); a change that breaks it is rejected.
    """
    accepted, rejected = {}, {}
    if not isinstance(changes, dict):
        return copy.deepcopy(config_dict), {}, {"changes": "expected an object of path -> value"}
    current = copy.deepcopy(config_dict)
    for path, value in changes.items():
        parameter = BY_PATH.get(path) or TRAINING_BY_PATH.get(path)
        if parameter is None:
            rejected[path] = "locked or unknown parameter"
            continue
        try:
            value = parameter.check(value)
        except ValueError as error:
            rejected[path] = str(error)
            continue
        candidate = copy.deepcopy(current)
        if isinstance(parameter, TrainingParameter):
            try:
                before = parameter.check(parameter.current(current))
            except ValueError:  # a default outside the loop bounds
                before = None
            if before == value:
                rejected[path] = "unchanged value"
                continue
            parameter.apply(candidate, value)
        else:
            if get_path(current, path) == value:
                rejected[path] = "unchanged value"
                continue
            _set_path(candidate, path, value)
        try:
            Configuration.from_dict(copy.deepcopy(candidate))
        except (ValueError, TypeError) as error:
            rejected[path] = f"configuration validation failed: {error}"
            continue
        current = candidate
        accepted[path] = value
    return current, accepted, rejected
