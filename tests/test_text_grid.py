from __future__ import annotations

import numpy as np

from atlas.geo.results import text_grid


def test_text_grid_narrow_raster_has_no_empty_blocks() -> None:
    arr = np.random.default_rng(0).random((15, 17)).astype(np.float32)
    lines = text_grid(arr).splitlines()[:-1]
    assert len(lines) == 12 and all(len(line) == 17 for line in lines)
    assert all("." not in line for line in lines), lines
