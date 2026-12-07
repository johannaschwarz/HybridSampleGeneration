"""Parameters the LLM may change, their allowed ranges, and applying a proposed diff.

The ranges below are search ranges for the loop. They are checked against the
validity ranges and choices that the generator package declares itself (configuration_schema());
the package description of a parameter is shown to the LLM together with a loop note.

Everything that is not listed here is locked. In particular the anomaly size
(extraction.*), all size-changing mask transforms (zoom, stretch, local_dilate,
local_stretch), training.* and model.* (the VAE is trained once and frozen),
study.*, evaluation.* and generation.variants_per_real_anomaly (the slot plan
fixes the number of variations).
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
    Parameter("generation.posterior_skip_source", "choice",
              "Encoder skip source in posterior mode: 'transformed' follows the transformed target mask, 'original' the real image.",
              choices=("transformed", "original")),
    Parameter("generation.variation_strength", "float",
              "Scale of the random latent variation; 0 reproduces the real anomaly, higher values vary texture more.",
              0.0, 3.0),
    Parameter("generation.clamp_output", "bool", "Clamp generated values to [0, 1]."),
    Parameter("generation.feedback.enabled", "bool",
              "Regenerate until the SSIM between variant and real anomaly reaches similarity_threshold."),
    Parameter("generation.feedback.similarity_threshold", "float",
              "Minimum SSIM to accept a variant when feedback is enabled.", 0.0, 1.0),
    Parameter("generation.feedback.threshold_relaxation_factor", "float",
              "Threshold multiplier after every relaxation_interval rejected attempts.", 0.5, 1.0),
    Parameter("generation.feedback.relaxation_interval", "int",
              "Rejected attempts before the threshold is relaxed once.", 1, 500),
    Parameter("generation.feedback.max_attempts", "int",
              "Maximum generation attempts per variant when feedback is enabled (runtime grows with it).", 1, 1000),
    # Shape-only target-mask transforms (no size change).
    Parameter(f"{MASK}.use_mask_transform", "bool",
              "Master switch for target-mask transforms (zoom/stretch stay at their fixed default values)."),
    Parameter(f"{MASK}.mask_transform_probs.rotate", "float", "Probability of rotating the target mask.", 0.0, 1.0),
    Parameter(f"{MASK}.mask_transform_params.rotate.max_rotation", "float",
              "Maximum rotation of the target mask in degrees.", 0.0, 180.0),
    Parameter(f"{MASK}.mask_transform_probs.elastic", "float",
              "Probability of an elastic deformation of the target mask.", 0.0, 1.0),
    Parameter(f"{MASK}.mask_transform_params.elastic.sigma", "float",
              "Smoothness of the elastic deformation (larger = smoother).", 5.0, 60.0),
    Parameter(f"{MASK}.mask_transform_params.elastic.magnitude", "float",
              "Strength of the elastic deformation in pixels of the 128 px anomaly canvas.", 0.0, 20.0),
    Parameter(f"{MASK}.mask_transform_probs.local_rotate", "float",
              "Probability of rotating individual mask classes.", 0.0, 1.0),
    Parameter(f"{MASK}.mask_transform_probs.local_elastic", "float",
              "Probability of an elastic deformation of individual mask classes.", 0.0, 1.0),
    # Placement.
    Parameter("matching.routine", "choice",
              "How a placement position is searched in the healthy image.", choices=("batchwise", "global", "local")),
    Parameter("matching.intensity_weight", "float", "Weight of intensity similarity when choosing a position.", 0.0, 5.0),
    Parameter("matching.gradient_weight", "float", "Weight of gradient similarity when choosing a position.", 0.0, 5.0),
    Parameter("matching.distance_weight", "float",
              "Weight of closeness to the real anomaly's original position (0 = ignore).", 0.0, 5.0),
    # Classical fusion (alpha blending into the healthy image).
    Parameter(f"{FUSION}.max_alpha", "float", "Maximum opacity of the inserted anomaly.", 0.2, 1.0),
    Parameter(f"{FUSION}.segmentation_min_alpha", "float",
              "Minimum opacity for a pixel to stay in the output mask (must not exceed max_alpha).", 0.0, 0.5),
    Parameter(f"{FUSION}.sq", "float", "Exponent of the opacity profile from border to centre (higher = softer border).", 0.05, 5.0),
    Parameter(f"{FUSION}.steepness_factor", "float",
              "Opacity reaches max_alpha at 1/steepness of the largest border distance (low values fade thin parts).", 0.5, 20.0),
    Parameter(f"{FUSION}.upsampling_factor", "int", "Upsampling for a finer opacity mask.", 1, 4),
    Parameter(f"{FUSION}.fusion_use_sobel_for_alpha_mask", "bool",
              "Restrict the opacity mask to Sobel-detected anomaly structure instead of the whole target mask."),
    Parameter(f"{FUSION}.sobel_threshold", "float", "Edge threshold when the Sobel opacity mask is used.", 0.0, 0.5),
    Parameter(f"{FUSION}.dilation_size", "int", "Brush radius of the Sobel opacity mask.", 0, 5),
    Parameter(f"{FUSION}.shave_pixels", "int", "Border pixels removed from the Sobel opacity mask.", 0, 3),
    Parameter(f"{FUSION}.fusion_variation", "bool", "Randomly vary max_alpha, sq and steepness per placement."),
    Parameter(f"{FUSION}.alpha_variation", "float", "Spread of the max_alpha variation.", 0.0, 0.3),
    Parameter(f"{FUSION}.sq_variation", "float", "Spread of the sq variation.", 0.0, 1.0),
    Parameter(f"{FUSION}.steepness_variation", "float", "Spread of the steepness variation.", 0.0, 3.0),
    Parameter(f"{FUSION}.selected_confidence", "choice",
              "Confidence level that converts the variation spreads into standard deviations.",
              choices=("68%", "80%", "90%", "95%", "99%")),
    Parameter(f"{FUSION}.fusion_normalization_border_width", "int",
              "Context ring (px) used to normalise anomaly intensity to its surroundings; -1 = whole image, null = no normalisation.",
              -1, 32, nullable=True),
    Parameter(f"{FUSION}.fusion_restore_anomaly_bg_relation", "bool",
              "Restore the real anomaly's intensity relation to its background after insertion."),
    Parameter(f"{FUSION}.fusion_relation_mode", "choice", "Intensity relation as difference or ratio.",
              choices=("delta", "ratio")),
    Parameter(f"{FUSION}.fusion_relation_min_context_size", "int",
              "Minimum context pixels for the intensity relation.", 1, 64),
    Parameter(f"{FUSION}.fusion_keep_bg", "bool",
              "Keep detected background pixels of the healthy image unchanged (drops anomaly pixels placed there)."),
    Parameter(f"{FUSION}.fusion_relative_bg_threshold", "float",
              "Relative threshold for detecting background pixels.", 0.0, 0.2, nullable=True),
    Parameter(f"{FUSION}.fusion_bg_exterior_only", "bool", "Treat only background connected to the image border as background."),
]

# Loop-specific hints added to the package's own parameter descriptions.
LOOP_NOTES = {
    "generation.sampling_mode": "'posterior' varies the encoded real anomaly; 'prior' samples a new latent (less faithful, more diverse).",
    "generation.variation_strength": "0 reproduces the real anomaly; higher values vary its texture more.",
    "generation.feedback.max_attempts": "Runtime grows with it.",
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
        parameter = BY_PATH.get(path)
        if parameter is None:
            rejected[path] = "locked or unknown parameter"
            continue
        try:
            value = parameter.check(value)
        except ValueError as error:
            rejected[path] = str(error)
            continue
        if get_path(current, path) == value:
            rejected[path] = "unchanged value"
            continue
        candidate = copy.deepcopy(current)
        _set_path(candidate, path, value)
        try:
            Configuration.from_dict(copy.deepcopy(candidate))
        except (ValueError, TypeError) as error:
            rejected[path] = f"configuration validation failed: {error}"
            continue
        current = candidate
        accepted[path] = value
    return current, accepted, rejected
