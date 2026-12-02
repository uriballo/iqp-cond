"""Golden regression fixtures for fp64 and reduced-precision presets."""

from __future__ import annotations

from pathlib import Path

import fp64_golden
import numpy as np
import preset_golden
import pytest

DATA = Path(__file__).parent / "data"
FP64_GOLDEN = np.load(DATA / "fp64_golden.npz")
PRESET_GOLDEN = np.load(DATA / "preset_golden.npz")


@pytest.fixture(scope="module")
def current_fp64() -> dict[str, np.ndarray]:
    return fp64_golden.outputs()


@pytest.fixture(scope="module")
def current_presets() -> dict[str, np.ndarray]:
    return preset_golden.outputs()


@pytest.mark.parametrize("name", FP64_GOLDEN.files)
def test_fp64_outputs_match_golden(current_fp64, name):
    np.testing.assert_array_equal(current_fp64[name], FP64_GOLDEN[name])


@pytest.mark.parametrize("name", PRESET_GOLDEN.files)
def test_preset_outputs_match_golden(current_presets, name):
    if name.startswith("fp64_chunked_"):
        np.testing.assert_allclose(
            current_presets[name], PRESET_GOLDEN[name], rtol=1e-14, atol=1e-15
        )
    else:
        np.testing.assert_array_equal(current_presets[name], PRESET_GOLDEN[name])
