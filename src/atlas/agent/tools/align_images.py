"""Opt-in tool: line up two plain images so their pixels match before comparison.

This is the first step toward pixel-exact co-registration of a before/after pair
(for example two GIBS snapshots or two mosaics) before ``rgb_change`` or
``rsicc_tool`` compares them. Without it, a pair that is off by a few pixels shows
"change" along every edge even when nothing on the ground moved.

How it works, in plain terms:

1. Read both images as RGB. If their sizes differ and ``resize`` is on, stretch the
   moving image to the reference size (this assumes both cover the same area).
2. Turn each image into greyscale and estimate how far the moving image is shifted
   from the reference with phase correlation (an FFT trick that finds the offset
   where the two images agree best).
3. Move the moving image by the whole-pixel part of that offset and crop both images
   to the area they share. Whole pixels only: nothing is resampled, so every output
   pixel is an original pixel value.
4. Save the two cropped images and return the shift, a match-strength score, and
   warnings as JSON.

Limits of this first version: translation only (no rotation, scale, or warping),
no geographic coordinates (GeoTIFF stacks are already put on one grid by the
``geo`` package), and the match-strength threshold is a starting guess, not a
calibrated value.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, ClassVar, Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, Field

from atlas.agent.artifacts import LocalArtifactStore
from atlas.agent.contracts import Tool, ToolResult

# Image types Pillow can read that make sense for a before/after pair.
_SUPPORTED_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff"})

# Folder (under the artifact root) where aligned pairs are written by default.
_DEFAULT_OUTPUT_DIR = "aligned"

# Below this peak strength the correlation peak barely stands out from noise, so
# the shift is probably wrong (clouds, very different seasons, featureless water).
# Starting guess: on synthetic tests real matches score ~100+ and unrelated images
# ~5-7. Tune it once we have real scene pairs with known offsets.
_MIN_PEAK_STRENGTH = 10.0

# After cropping, the shared area must keep at least this share of the reference.
_MIN_OVERLAP_FRACTION = 0.5

FloatArray = NDArray[np.float64]


class AlignImagesInput(BaseModel):
    """Arguments the agent passes to ``align_images``."""

    reference: str = Field(description="Image the other is aligned to (usually the before image).")
    moving: str = Field(description="Image that is shifted to match the reference.")
    max_shift_fraction: float = Field(
        default=0.25,
        gt=0,
        le=0.5,
        description="Largest allowed shift as a share of width/height.",
    )
    resize: bool = Field(
        default=True,
        description="Stretch moving to the reference size when sizes differ (same area assumed).",
    )
    output_dir: str = Field(
        default=_DEFAULT_OUTPUT_DIR, description="Folder for the aligned pair, under artifacts."
    )
    name: str = Field(default="", description="Output file prefix; default is the input names.")


class AlignmentResult(BaseModel):
    """What ``align_images`` reports back to the agent (sent as JSON)."""

    # Shift applied to the moving image, in whole pixels. Positive x = moved right,
    # positive y = moved down, relative to the reference.
    shift_x: int
    shift_y: int
    # The finer estimate before rounding. Kept so a later version can resample.
    subpixel_shift_x: float
    subpixel_shift_y: float
    # How far the correlation peak stands above the rest (in standard deviations).
    peak_strength: float
    # Size of the shared area both outputs were cropped to.
    width: int
    height: int
    overlap_fraction: float
    resized: bool
    reference_out: str
    moving_out: str
    warnings: list[str]


def _to_grey(rgb: NDArray[np.uint8]) -> FloatArray:
    """Convert an ``HxWx3`` RGB array to float greyscale using standard luma weights."""
    weights = np.array([0.299, 0.587, 0.114])
    grey: FloatArray = np.asarray(rgb.astype(np.float64) @ weights, dtype=np.float64)
    return grey


def _hann_window(height: int, width: int) -> FloatArray:
    """2-D Hann window.

    Fading the image to zero at its borders stops the FFT from treating the hard
    image edge as a feature, which otherwise pulls the peak toward zero shift.
    """
    return np.outer(np.hanning(height), np.hanning(width))


def _parabolic_offset(left: float, centre: float, right: float) -> float:
    """Sub-pixel position of a peak from its value and its two neighbours.

    Fits a parabola through the three points and returns the vertex offset from
    the centre sample, which is always between -0.5 and 0.5.
    """
    denominator = left - 2.0 * centre + right
    if denominator == 0:
        return 0.0
    return float(np.clip(0.5 * (left - right) / denominator, -0.5, 0.5))


def estimate_shift(reference: FloatArray, moving: FloatArray) -> tuple[float, float, float]:
    """Estimate how far ``moving`` is shifted from ``reference`` with phase correlation.

    Args:
        reference: ``HxW`` greyscale reference image.
        moving: ``HxW`` greyscale image of the same shape.

    Returns:
        ``(shift_y, shift_x, peak_strength)``. Shifting ``moving`` by
        ``(-shift_y, -shift_x)`` lines it up with ``reference``. ``peak_strength``
        is how many standard deviations the correlation peak sits above the mean.

    Raises:
        ValueError: If the two arrays differ in shape or are smaller than 8x8.
    """
    if reference.shape != moving.shape:
        raise ValueError(f"Shapes differ: {reference.shape} vs {moving.shape}")
    height, width = reference.shape
    if height < 8 or width < 8:
        raise ValueError("Images must be at least 8x8 pixels to align")

    # Remove the average brightness so a lighter or darker scene does not dominate,
    # then fade the borders.
    window = _hann_window(height, width)
    ref = (reference - reference.mean()) * window
    mov = (moving - moving.mean()) * window

    # Phase correlation: keep only the phase of the cross-power spectrum. Its
    # inverse FFT is a sharp spike at the offset between the two images.
    cross_power = np.fft.fft2(mov) * np.conj(np.fft.fft2(ref))
    magnitude = np.abs(cross_power)
    magnitude[magnitude == 0] = 1.0  # avoid dividing by zero on flat images
    correlation = np.fft.ifft2(cross_power / magnitude).real

    peak_y, peak_x = np.unravel_index(int(np.argmax(correlation)), correlation.shape)
    peak = float(correlation[peak_y, peak_x])
    spread = float(correlation.std())
    peak_strength = (peak - float(correlation.mean())) / spread if spread > 0 else 0.0

    # Refine to sub-pixel with the neighbours (the FFT result wraps around the edges).
    sub_y = _parabolic_offset(
        float(correlation[(peak_y - 1) % height, peak_x]),
        peak,
        float(correlation[(peak_y + 1) % height, peak_x]),
    )
    sub_x = _parabolic_offset(
        float(correlation[peak_y, (peak_x - 1) % width]),
        peak,
        float(correlation[peak_y, (peak_x + 1) % width]),
    )

    # The FFT treats the image as repeating, so a peak past the halfway point is
    # really a negative shift (e.g. width - 3 means 3 pixels to the left).
    shift_y = float(peak_y) + sub_y
    shift_x = float(peak_x) + sub_x
    if shift_y > height / 2:
        shift_y -= height
    if shift_x > width / 2:
        shift_x -= width
    return shift_y, shift_x, peak_strength


def crop_to_overlap(
    reference: NDArray[Any], moving: NDArray[Any], shift_y: int, shift_x: int
) -> tuple[NDArray[Any], NDArray[Any]]:
    """Crop both images to the area they share once ``moving`` is undone by the shift.

    No pixel is resampled: the reference keeps its own pixels and the moving image
    is only sliced, so each output pixel in ``moving`` sits on the same ground spot
    as the matching pixel in ``reference``.

    Args:
        reference: ``HxW`` or ``HxWxC`` reference array.
        moving: Array with the same shape as ``reference``.
        shift_y: Whole-pixel shift of ``moving`` down from ``reference``.
        shift_x: Whole-pixel shift of ``moving`` right from ``reference``.

    Returns:
        The cropped ``(reference, moving)`` pair, both the same shape.

    Raises:
        ValueError: If the shift leaves no shared area.
    """
    height, width = reference.shape[:2]
    if abs(shift_y) >= height or abs(shift_x) >= width:
        raise ValueError("The shift leaves no overlap between the two images")

    # Reference pixel (r, c) matches moving pixel (r + shift_y, c + shift_x).
    # Keep only the reference rows/cols whose partner falls inside the moving image.
    ref_top, ref_left = max(0, -shift_y), max(0, -shift_x)
    ref_bottom, ref_right = min(height, height - shift_y), min(width, width - shift_x)
    ref_crop = reference[ref_top:ref_bottom, ref_left:ref_right]
    mov_crop = moving[
        ref_top + shift_y : ref_bottom + shift_y, ref_left + shift_x : ref_right + shift_x
    ]
    return ref_crop, mov_crop


class AlignImagesTool(Tool):
    """Shift and crop a before/after image pair so their pixels line up exactly."""

    name = "align_images"
    domain: ClassVar[str] = "satellite"
    description = (
        "Align two plain images (PNG/JPEG/WebP/TIFF, no georeferencing used) by estimating "
        "a whole-pixel shift with phase correlation, then crop both to the shared area so "
        "pixels match exactly. Run before rgb_change or rsicc_tool. Translation only."
    )
    # Opt-in while this is a first version: it is not offered to every session
    # until the shift check has been tried on real scene pairs.
    trust: ClassVar[Literal["default", "opt_in"]] = "opt_in"

    @property
    def input_model(self) -> type[BaseModel]:
        return AlignImagesInput

    def run(self, arguments: dict[str, Any], store: LocalArtifactStore) -> ToolResult:
        # Imported here so loading the tool list stays cheap.
        from PIL import Image

        from atlas.models.base import load_rgb_array

        request = AlignImagesInput.model_validate(arguments)

        # --- 1. Find and read both images -------------------------------------
        paths: list[Path] = []
        for relative in (request.reference, request.moving):
            path = store.resolve_read(relative)
            if not path.is_file():
                raise FileNotFoundError(f"Image does not exist: {relative}")
            if path.suffix.lower() not in _SUPPORTED_SUFFIXES:
                supported = ", ".join(sorted(_SUPPORTED_SUFFIXES))
                raise ValueError(f"Unsupported image type {path.suffix}. Supported: {supported}")
            paths.append(path)

        # load_rgb_array also refuses images over the shared pixel limit.
        reference = load_rgb_array(paths[0])
        moving = load_rgb_array(paths[1])
        warnings: list[str] = []

        # --- 2. Make the sizes match ------------------------------------------
        resized = False
        if reference.shape != moving.shape:
            if not request.resize:
                raise ValueError(
                    f"Images differ in size ({reference.shape[1]}x{reference.shape[0]} vs "
                    f"{moving.shape[1]}x{moving.shape[0]}); pass resize=true to stretch "
                    "the moving image to the reference size"
                )
            height, width = reference.shape[:2]
            stretched = Image.fromarray(moving).resize((width, height), Image.Resampling.BILINEAR)
            moving = np.asarray(stretched, dtype=np.uint8)
            resized = True
            warnings.append(
                "moving image was resized to the reference size; this assumes both images "
                "cover the same area"
            )

        # --- 3. Estimate the shift --------------------------------------------
        sub_y, sub_x, peak_strength = estimate_shift(_to_grey(reference), _to_grey(moving))
        shift_y, shift_x = round(sub_y), round(sub_x)

        height, width = reference.shape[:2]
        limit_y = request.max_shift_fraction * height
        limit_x = request.max_shift_fraction * width
        if abs(shift_y) > limit_y or abs(shift_x) > limit_x:
            raise ValueError(
                f"Estimated shift ({shift_x}, {shift_y}) px is larger than max_shift_fraction="
                f"{request.max_shift_fraction}; the images may not show the same place"
            )
        if peak_strength < _MIN_PEAK_STRENGTH:
            warnings.append(
                f"weak match (peak_strength {peak_strength:.1f} < {_MIN_PEAK_STRENGTH:g}); "
                "the shift may be wrong (clouds, season change, or little texture)"
            )
        if max(abs(sub_y - shift_y), abs(sub_x - shift_x)) > 0.25:
            warnings.append(
                "the true shift is between whole pixels; outputs are off by up to half a pixel"
            )

        # --- 4. Crop both to the shared area ----------------------------------
        ref_crop, mov_crop = crop_to_overlap(reference, moving, shift_y, shift_x)
        overlap_fraction = (ref_crop.shape[0] * ref_crop.shape[1]) / (height * width)
        if overlap_fraction < _MIN_OVERLAP_FRACTION:
            raise ValueError(
                f"Only {overlap_fraction:.0%} of the reference overlaps after alignment; "
                f"at least {_MIN_OVERLAP_FRACTION:.0%} is required"
            )

        # --- 5. Save the aligned pair (always PNG so no pixel is re-compressed) -
        prefix = request.name or f"{paths[0].stem}__{paths[1].stem}"
        out_dir = store.resolve_artifact(request.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        reference_out = out_dir / f"{prefix}_reference.png"
        moving_out = out_dir / f"{prefix}_moving.png"
        Image.fromarray(ref_crop).save(reference_out)
        Image.fromarray(mov_crop).save(moving_out)

        result = AlignmentResult(
            shift_x=shift_x,
            shift_y=shift_y,
            subpixel_shift_x=round(sub_x, 3),
            subpixel_shift_y=round(sub_y, 3),
            peak_strength=round(peak_strength, 2),
            width=int(ref_crop.shape[1]),
            height=int(ref_crop.shape[0]),
            overlap_fraction=round(overlap_fraction, 4),
            resized=resized,
            reference_out=store.relative(reference_out),
            moving_out=store.relative(moving_out),
            warnings=warnings,
        )
        return ToolResult(
            text=result.model_dump_json(),
            artifacts=[result.reference_out, result.moving_out],
            summary=f"shift=({shift_x}, {shift_y}) px, {result.width}x{result.height}",
        )
