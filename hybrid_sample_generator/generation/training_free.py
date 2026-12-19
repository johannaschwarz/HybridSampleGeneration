"""Inputs and outputs of generators that need no training.

Training-free, pretrained image models expect real pixel values
instead of normalized ones, so for each real anomaly the generation service

1. restores the cutout's original intensities (``denormalize_anomaly``),
2. builds a background of the cutout's size to paint the new anomaly on,
3. passes both with the target mask to the model (``TrainingFreeInputs``), and
4. stores the result in the same form as a real cutout.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from hybrid_sample_generator.configuration.extraction import ExtractionConfiguration
from hybrid_sample_generator.extraction.normalization import (
    add_background_noise_floor,
    apply_normalization,
)
from hybrid_sample_generator.fusion.preprocessing import denormalize_anomaly


@dataclass(frozen=True)
class TrainingFreeInputs:
    """What a training-free generator receives for one variant.

    All arrays are channel-first, have the size of the real anomaly's cutout and
    hold real pixel values. ``image`` is the cutout of the real anomaly, ``mask``
    its mask, ``background`` the image to paint on and ``target_mask`` marks
    where the new anomaly should appear. ``background_type`` names the entry of
    ``BACKGROUNDS`` that made the background (``generation.background``), for
    models that treat backgrounds differently, for example in a text prompt.
    """

    image: np.ndarray
    mask: np.ndarray
    background: np.ndarray
    target_mask: np.ndarray
    background_type: str | None = None


class TrainingFreeCutout:
    """Cutout of one real anomaly and the conversions around a model call."""

    def __init__(
        self,
        sample,
        extraction: ExtractionConfiguration,
        *,
        background: str = "mean_colour",
    ) -> None:
        self.metadata = dict(sample["anomaly_meta"])
        cutout = np.asarray(sample["img"])
        self.dtype = cutout.dtype
        self.image = denormalize_anomaly(cutout.astype(np.float32), self.metadata)
        self.mask = _label_mask(sample["ori_mask"])
        # Outside the anomaly, extraction fills cutouts with the image minimum.
        self.fill = float(np.min(self.image))
        self.add_background_noise = extraction.add_background_noise
        self.background_type = background
        self.background = background_function(background)(
            self.image,
            np.asarray(sample["anomaly_roi"]),
            _label_mask(sample["anomaly_roi_mask"]),
        )

    def inputs(self, target_mask) -> TrainingFreeInputs:
        """Return the model inputs for one target mask."""
        return TrainingFreeInputs(
            image=self.image.copy(),
            mask=self.mask.copy(),
            background=self.background.copy(),
            target_mask=_label_mask(target_mask),
            background_type=self.background_type,
        )

    def to_stored_cutout(self, image, mask):
        """Convert a model result into the form of the real anomaly's cutout."""
        image = np.asarray(image, dtype=np.float32)
        mask = _label_mask(mask)
        if image.shape != self.image.shape or mask.shape[1:] != self.image.shape[1:]:
            raise ValueError(
                f"Training-free model returned image {image.shape} and mask "
                f"{mask.shape}; expected the cutout shape {self.image.shape}."
            )
        outside = mask[0] == 0
        image = np.where(outside, self.fill, image).astype(np.float32)
        if self.add_background_noise:
            # The noise goes to the pixels at the minimum; the anomaly may be darker
            # than the fill value, so it is raised to the fill for this step only.
            noisy = add_background_noise_floor(np.maximum(image, self.fill))
            image = np.where(outside, noisy, image)
        return apply_normalization(image, self.metadata).astype(self.dtype), mask


def mean_colour_background(cutout, roi_image, roi_mask) -> np.ndarray:
    """Fill the cutout with the mean colour around the real anomaly.

    The mean is taken over the region that extraction stored around the anomaly
    (``anomaly_roi``), leaving out the anomaly's own pixels.
    """
    roi_image = np.asarray(roi_image, dtype=np.float32)
    surroundings = roi_mask[0] == 0
    pixels = roi_image[:, surroundings] if surroundings.any() else roi_image.reshape(
        roi_image.shape[0], -1
    )
    colour = pixels.mean(axis=1).reshape(-1, *((1,) * (cutout.ndim - 1)))
    return np.broadcast_to(colour, cutout.shape).astype(np.float32)


# Backgrounds that training-free models paint on, selected by
# generation.background. Each function receives the cutout of the real anomaly
# in real pixel values (C,H,W), the region stored around it (C,h,w) and that
# region's mask (1,h,w), and returns an image of the cutout's shape.
BACKGROUNDS: dict[str, Callable[..., np.ndarray]] = {
    "mean_colour": mean_colour_background,
}


def background_function(name: str) -> Callable[..., np.ndarray]:
    """Return the registered background function of the given name."""
    try:
        return BACKGROUNDS[name]
    except KeyError:
        raise ValueError(
            f"Unknown background {name!r}. Available backgrounds: {sorted(BACKGROUNDS)}"
        ) from None


def _label_mask(mask) -> np.ndarray:
    """Return a single-channel label mask (1, *spatial)."""
    mask = np.asarray(mask)
    if mask.ndim == 2:
        return mask[None, ...]
    if mask.ndim == 3:
        return mask if mask.shape[0] == 1 else mask.max(axis=0, keepdims=True)
    raise ValueError(f"Expected a 2D mask with optional channels, got {mask.shape}.")


__all__ = [
    "BACKGROUNDS",
    "TrainingFreeCutout",
    "TrainingFreeInputs",
    "background_function",
    "mean_colour_background",
]
