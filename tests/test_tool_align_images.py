from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from scipy import ndimage

from atlas.agent.artifacts import LocalArtifactStore
from atlas.agent.contracts import build_registry, default_registry
from atlas.agent.tools.align_images import AlignImagesTool, crop_to_overlap, estimate_shift


def _texture(height: int = 160, width: int = 200, seed: int = 0) -> np.ndarray:
    """Smoothed random RGB texture: enough detail for phase correlation to lock on."""
    rng = np.random.default_rng(seed)
    noise = rng.random((height, width, 3))
    smooth = ndimage.gaussian_filter(noise, sigma=(2, 2, 0))
    scaled = (smooth - smooth.min()) / (smooth.max() - smooth.min())
    return (scaled * 255).astype(np.uint8)


def _pair(dy: int, dx: int, size: int = 128) -> tuple[np.ndarray, np.ndarray]:
    """Cut two windows from one texture, the second moved ``dy`` down and ``dx`` right."""
    scene = _texture()
    top, left = 16, 24
    reference = scene[top : top + size, left : left + size]
    # Moving content sits (dy, dx) further along, so reference pixel (r, c) is moving (r+dy, c+dx).
    moving = scene[top - dy : top - dy + size, left - dx : left - dx + size]
    return reference, moving


def _save(store: LocalArtifactStore, name: str, array: np.ndarray) -> str:
    Image.fromarray(array).save(store.root / name)
    return name


@pytest.mark.parametrize(("dy", "dx"), [(0, 0), (3, -5), (-7, 4), (10, 12)])
def test_estimate_shift_finds_known_offset(dy: int, dx: int) -> None:
    reference, moving = _pair(dy, dx)
    grey = [a.astype(np.float64).mean(axis=2) for a in (reference, moving)]
    shift_y, shift_x, strength = estimate_shift(grey[0], grey[1])
    assert (round(shift_y), round(shift_x)) == (dy, dx)
    assert strength > 8


def test_estimate_shift_rejects_mismatched_shapes() -> None:
    with pytest.raises(ValueError, match="Shapes differ"):
        estimate_shift(np.zeros((16, 16)), np.zeros((16, 17)))


def test_crop_to_overlap_makes_pixels_match_exactly() -> None:
    reference, moving = _pair(4, -6)
    ref_crop, mov_crop = crop_to_overlap(reference, moving, 4, -6)
    assert ref_crop.shape == mov_crop.shape == (124, 122, 3)
    assert np.array_equal(ref_crop, mov_crop)


def test_tool_writes_an_aligned_pair(tmp_path: Path) -> None:
    store = LocalArtifactStore(tmp_path)
    reference, moving = _pair(5, 8)
    result = AlignImagesTool().run(
        {
            "reference": _save(store, "before.png", reference),
            "moving": _save(store, "after.png", moving),
        },
        store,
    )
    report = json.loads(result.text)
    assert (report["shift_y"], report["shift_x"]) == (5, 8)
    assert report["warnings"] == []
    assert report["reference_out"] == "aligned/before__after_reference.png"
    assert result.artifacts == [report["reference_out"], report["moving_out"]]

    out_ref = np.asarray(Image.open(tmp_path / report["reference_out"]))
    out_mov = np.asarray(Image.open(tmp_path / report["moving_out"]))
    assert out_ref.shape == (report["height"], report["width"], 3)
    assert np.array_equal(out_ref, out_mov)


def test_tool_resizes_a_different_size_pair_with_a_warning(tmp_path: Path) -> None:
    store = LocalArtifactStore(tmp_path)
    reference, _ = _pair(0, 0)
    bigger = np.asarray(Image.fromarray(reference).resize((256, 256), Image.Resampling.BILINEAR))
    result = AlignImagesTool().run(
        {
            "reference": _save(store, "a.png", reference),
            "moving": _save(store, "b.png", bigger),
            "name": "pair",
        },
        store,
    )
    report = json.loads(result.text)
    assert report["resized"] is True
    assert (report["shift_y"], report["shift_x"]) == (0, 0)
    assert any("resized" in warning for warning in report["warnings"])


def test_tool_refuses_a_size_mismatch_when_resize_is_off(tmp_path: Path) -> None:
    store = LocalArtifactStore(tmp_path)
    a = _save(store, "a.png", _texture(64, 64))
    b = _save(store, "b.png", _texture(64, 80))
    with pytest.raises(ValueError, match="differ in size"):
        AlignImagesTool().run({"reference": a, "moving": b, "resize": False}, store)


def test_tool_refuses_a_shift_past_the_limit(tmp_path: Path) -> None:
    store = LocalArtifactStore(tmp_path)
    reference, moving = _pair(12, 0)
    with pytest.raises(ValueError, match="max_shift_fraction"):
        AlignImagesTool().run(
            {
                "reference": _save(store, "a.png", reference),
                "moving": _save(store, "b.png", moving),
                "max_shift_fraction": 0.05,
            },
            store,
        )


def test_tool_warns_when_images_do_not_match(tmp_path: Path) -> None:
    store = LocalArtifactStore(tmp_path)
    # Two unrelated textures: any "shift" found is noise, so the tool must say so.
    result = AlignImagesTool().run(
        {
            "reference": _save(store, "a.png", _texture(128, 128, seed=1)),
            "moving": _save(store, "b.png", _texture(128, 128, seed=2)),
            "max_shift_fraction": 0.5,
        },
        store,
    )
    assert any("weak match" in warning for warning in json.loads(result.text)["warnings"])


def test_tool_rejects_missing_and_unsupported_files(tmp_path: Path) -> None:
    store = LocalArtifactStore(tmp_path)
    (tmp_path / "notes.txt").write_text("not an image")
    with pytest.raises(FileNotFoundError):
        AlignImagesTool().run({"reference": "missing.png", "moving": "missing.png"}, store)
    with pytest.raises(ValueError, match="Unsupported image type"):
        AlignImagesTool().run({"reference": "notes.txt", "moving": "notes.txt"}, store)


def test_tool_is_opt_in() -> None:
    assert "align_images" not in default_registry().names
    assert "align_images" in build_registry(include_opt_in=True).names
