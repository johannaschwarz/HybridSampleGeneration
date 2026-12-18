"""Full-size inputs and outputs for generators that paint into original images.

Some generators, such as training-free diffusion models, work on images of the
original size instead of the normalized cutouts that extraction produces. For
models registered with ``full_resolution=True`` the generation service

1. loads the original image of each real anomaly and the mask of that anomaly,
2. scales the target mask, drawn in cutout space as for every other model, back to
   the original size and places it at the real anomaly's position on a
   background of the original size, and
3. converts the full-size result into the cutout of the real anomaly: same region,
   scale and normalization, so matching and fusion treat it like any other
   synthetic anomaly.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import find_objects, label, zoom

from hybrid_sample_generator.configuration.extraction import ExtractionConfiguration
from hybrid_sample_generator.extraction.normalization import (
    add_background_noise_floor,
    apply_normalization,
)
from hybrid_sample_generator.fusion.preprocessing import denormalize_anomaly
from hybrid_sample_generator.imaging.masks.interpolation import (
    interpolate_masked_regions,
)
from hybrid_sample_generator.imaging.resampling import spatial_target_size


@dataclass(frozen=True)
class FullResolutionInputs:
    """What a full-resolution generator receives for one variant.

    All arrays are channel-first and have the spatial size of the original image.
    ``image`` is the original image as stored in the study, ``mask`` holds only
    the real anomaly the variant is based on, ``background`` is the background to
    paint on, and ``target_mask`` marks where the new anomaly should appear.
    """

    image: np.ndarray
    mask: np.ndarray
    background: np.ndarray
    target_mask: np.ndarray


@dataclass(frozen=True)
class CutoutFrame:
    """Region of the original image that a real anomaly's cutout covers."""

    origin: tuple[int, ...]
    size: tuple[int, ...]

    @classmethod
    def from_bounding_box(
        cls, box, anomaly_size, *, preserve_aspect_ratio: bool
    ) -> "CutoutFrame":
        """Rebuild the region exactly as extraction scales and pads a bounding box."""
        source = tuple(item.stop - item.start for item in box)
        target = spatial_target_size(anomaly_size, len(source))
        scales = tuple(min(extent / size, 1.0) for size, extent in zip(source, target))
        if preserve_aspect_ratio:
            scales = (min(scales),) * len(source)
        origin, size = [], []
        for item, length, extent, scale in zip(box, source, target, scales):
            scaled = length if scale >= 1.0 else max(1, int(round(length * scale)))
            # scipy's zoom maps output index i to input index i * step.
            step = (length - 1) / (scaled - 1) if scaled > 1 else 1.0 / scale
            before = max(extent - scaled, 0) // 2
            origin.append(int(round(item.start - before * step)))
            size.append(max(1, int(round((extent - 1) * step + 1))))
        return cls(tuple(origin), tuple(size))

    @classmethod
    def from_metadata(cls, metadata, anomaly_size) -> "CutoutFrame":
        """Approximate the region from the extraction metadata of a real anomaly.

        Extraction scales the anomaly by ``scale_factor`` and centers it in the
        cutout, so the cutout covers about ``size / scale_factor`` original pixels
        around ``centroid_voxel``.
        """
        centroid = tuple(int(value) for value in metadata["centroid_voxel"])
        target = spatial_target_size(anomaly_size, len(centroid))
        scale = metadata["scale_factor"]
        if np.isscalar(scale):
            scale = (float(scale),) * len(centroid)
        scale = tuple(float(value) for value in scale)
        size = tuple(
            max(1, int(round(extent / factor))) for extent, factor in zip(target, scale)
        )
        origin = tuple(
            int(round(center - (extent - 1) / 2 / factor))
            for center, extent, factor in zip(centroid, target, scale)
        )
        return cls(origin, size)

    def cut(self, array, fill) -> np.ndarray:
        """Return the frame region of a channel-first array, filling what lies outside."""
        array = np.asarray(array)
        region = np.full((array.shape[0], *self.size), fill, dtype=array.dtype)
        overlap = self._overlap(array.shape[1:])
        if overlap is not None:
            inside, frame = overlap
            region[(slice(None), *frame)] = array[(slice(None), *inside)]
        return region

    def paste(self, region, spatial_shape, fill) -> np.ndarray:
        """Place a frame-sized region into a new array; parts outside it are dropped."""
        region = np.asarray(region)
        array = np.full((region.shape[0], *spatial_shape), fill, dtype=region.dtype)
        overlap = self._overlap(spatial_shape)
        if overlap is not None:
            inside, frame = overlap
            array[(slice(None), *inside)] = region[(slice(None), *frame)]
        return array

    def _overlap(self, spatial_shape):
        inside, frame = [], []
        for start, size, limit in zip(self.origin, self.size, spatial_shape):
            low, high = max(start, 0), min(start + size, limit)
            if low >= high:
                return None
            inside.append(slice(low, high))
            frame.append(slice(low - start, high - start))
        return tuple(inside), tuple(frame)


class FullResolutionSource:
    """Original image of one real anomaly and the conversions around a model call."""

    def __init__(
        self,
        image,
        segmentation,
        real_cutout,
        real_mask,
        metadata,
        extraction: ExtractionConfiguration,
        *,
        background: str = "mean_colour",
    ) -> None:
        self.background = background_function(background)
        self.image = np.asarray(image)
        if self.image.ndim != 3:
            raise ValueError(
                "Full-resolution generation supports 2D images (C,H,W) only, "
                f"got {self.image.shape}."
            )
        self.metadata = dict(metadata)
        self.extraction = extraction
        self.target_size = spatial_target_size(extraction.anomaly_size, 2)
        # Outside the anomaly, cutouts hold the smallest value of the real cutout.
        self.fill = float(
            np.min(denormalize_anomaly(np.asarray(real_cutout), self.metadata))
        )
        # The metadata locate the anomaly well enough to find its component; its
        # bounding box then gives the exact region extraction cut out.
        self.frame = CutoutFrame.from_metadata(self.metadata, extraction.anomaly_size)
        self.mask = _component_mask(
            segmentation,
            self.to_full_size(real_mask),
            separate_components=extraction.separate_components,
        )
        box = find_objects((self.mask[0] > 0).astype(np.uint8))
        if box and box[0] is not None:
            self.frame = CutoutFrame.from_bounding_box(
                box[0],
                extraction.anomaly_size,
                preserve_aspect_ratio=extraction.preserve_aspect_ratio,
            )

    @classmethod
    def load(
        cls,
        real,
        real_cutout,
        real_mask,
        repository,
        artifact_store,
        extraction,
        *,
        background: str = "mean_colour",
    ):
        """Read the original image and segmentation of a real anomaly record."""
        original = repository.get_original_sample(real.original_sample_id)
        if original.segmentation_path is None:
            raise ValueError(
                f"Original {original.id} of real anomaly {real.id} has no segmentation."
            )
        return cls(
            artifact_store.load_array(original.image_path),
            artifact_store.load_array(original.segmentation_path),
            real_cutout,
            real_mask,
            real.metadata,
            extraction,
            background=background,
        )

    def inputs(self, target_mask) -> FullResolutionInputs:
        """Return the model inputs for a target mask drawn in cutout space."""
        return FullResolutionInputs(
            image=self.image,
            mask=self.mask,
            background=self.background(self.image, self.mask, self.frame),
            target_mask=self.to_full_size(target_mask),
        )

    def to_full_size(self, cutout_mask) -> np.ndarray:
        """Scale a cutout mask to the original size and place it in the frame."""
        mask = _label_mask(cutout_mask)
        region = _resize(mask, self.frame.size, order=0)
        return self.frame.paste(region, self.image.shape[1:], 0)

    def to_cutout(self, image, mask):
        """Convert a full-size model result into the real anomaly's cutout format."""
        image = np.asarray(image)
        mask = _label_mask(mask)
        if image.shape != self.image.shape or mask.shape[1:] != self.image.shape[1:]:
            raise ValueError(
                f"Full-resolution model returned image {image.shape} and mask "
                f"{mask.shape}; expected the original shape {self.image.shape}."
            )
        region = self.frame.cut(image.astype(self.image.dtype, copy=False), self.fill)
        region_mask = self.frame.cut(mask, 0)
        foreground = region_mask[0] > 0
        region = np.where(foreground[None, ...], region, self.fill).astype(
            self.image.dtype, copy=False
        )
        if self.extraction.add_background_noise:
            region = add_background_noise_floor(region)
        cutout = _resize(region, self.target_size, order=1, foreground=foreground)
        cutout_mask = _resize(region_mask, self.target_size, order=0)
        return apply_normalization(cutout, self.metadata), cutout_mask


def mean_colour_background(image, mask, frame) -> np.ndarray:
    """Fill the whole image with its mean colour."""
    image = np.asarray(image)
    channel_means = image.mean(axis=(1, 2), keepdims=True)
    return np.broadcast_to(channel_means, image.shape).astype(image.dtype)


# Backgrounds that full-resolution models paint on, selected by
# generation.background. Each function receives the original image (C,H,W), the
# mask of the real anomaly (1,H,W) and its CutoutFrame, and returns a new image of
# the original shape.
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


def _component_mask(segmentation, guide, *, separate_components: bool) -> np.ndarray:
    """Return the part of the segmentation that belongs to one real anomaly.

    With separated components, the component that overlaps the guide (the real
    anomaly's cutout mask placed back into the image) is kept.
    """
    segmentation = _label_mask(segmentation)
    if not separate_components:
        return segmentation.copy()
    components, count = label(segmentation[0] > 0)
    overlap = np.bincount(components[guide[0] > 0], minlength=count + 1)[1:]
    if count == 0 or not overlap.any():
        return guide
    keep = components == int(np.argmax(overlap)) + 1
    return np.where(keep[None, ...], segmentation, 0).astype(segmentation.dtype)


def _resize(array, shape, *, order: int, foreground=None) -> np.ndarray:
    """Resize the spatial axes of a channel-first array to an exact shape."""
    array = np.asarray(array)
    shape = tuple(int(value) for value in shape)
    if array.shape[1:] == shape:
        return array.copy()
    if foreground is not None and order != 0:
        return interpolate_masked_regions(
            array,
            foreground,
            warp=lambda spatial: _zoom_to(spatial, shape, order),
            nearest_warp=lambda spatial: _zoom_to(spatial, shape, 0),
        )
    return np.stack([_zoom_to(channel, shape, order) for channel in array]).astype(
        array.dtype, copy=False
    )


def _zoom_to(spatial, shape, order: int) -> np.ndarray:
    factors = tuple(target / source for target, source in zip(shape, spatial.shape))
    resized = zoom(spatial, factors, order=order)
    if resized.shape == shape:
        return resized
    # Rounding in zoom can be one pixel off: crop or repeat the edge.
    resized = resized[tuple(slice(0, size) for size in shape)]
    padding = [(0, size - current) for size, current in zip(shape, resized.shape)]
    return np.pad(resized, padding, mode="edge")


__all__ = [
    "BACKGROUNDS",
    "CutoutFrame",
    "FullResolutionInputs",
    "FullResolutionSource",
    "background_function",
    "mean_colour_background",
]
