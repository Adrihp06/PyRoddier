import numpy as np
import pytest

from docs.audit_fourier import bands
from src.core.fourier import _contour, solve_pupil
from src.core.extraction import chord_geometry, extraction_level
from src.common.utils import load_fits_image
from docs.compare_opd import ROOT


@pytest.mark.parametrize("filename,expected", [
    ("Intrafocal-0027R.fit", (1395.1, 253.5, 102, 890.3)),
    ("Extrafocal-0012R.fit", (1396.4, 257.0, 99, 891.9)),
    ("Intrafocal-0033R.fit", (548.6, 657.0, 100, 1686.5)),
    ("Extrafocal-0017R.fit", (554.9, 655.7, 95, 1591.6)),
])
def test_original_display_geometry(filename, expected):
    frame = load_fits_image(ROOT/'images'/filename, native=True)
    threshold = extraction_level(frame)
    (x, y), radius = chord_geometry(frame, threshold)
    assert (round(x+1, 1), round(y+1, 1), round(radius)) == expected[:3]
    scale = float(np.ptp(frame))/100
    display = frame.min()+round((threshold-frame.min())/scale)*scale
    assert display == pytest.approx(expected[3], abs=.051)


def test_partial_blocks_and_chord_holes():
    frame = np.ones((35, 33))
    frame[-1] = 1000
    frame[:2, :2] = 11
    assert extraction_level(frame) == 6
    frame[:] = 0
    frame[5:10, [2, 8]] = 10
    center, radius = chord_geometry(frame, 10)
    assert center == (5, 7)
    assert radius == pytest.approx(np.sqrt(35/np.pi))


def test_disjoint_pupil_pistons():
    mask = np.zeros((12, 12), bool)
    mask[1:4, 1:4] = True
    mask[7, 8] = True
    source = mask.astype(float)
    source[7, 8] = 100
    np.testing.assert_array_equal(solve_pupil(source, mask), 0)


def test_spectrum_parseval_with_mask_and_offset():
    y, x = np.indices((65, 65)) - 32
    mask = (np.hypot(x, y) < 30) & (np.hypot(x, y) > 10)
    a, b = np.cos(x/3)+37, np.sin(y/7)-11
    rows = list(bands(a, b, mask, 30))
    for j, field in enumerate([a, b, b-a], 1):
        assert np.linalg.norm([row[j] for row in rows]) == pytest.approx(field[mask].std())


def test_known_discrete_laplacian_on_annulus():
    y, x = np.indices((51, 51)) - 25
    mask = (np.hypot(x, y) <= 23) & (np.hypot(x, y) >= 8)
    wave = (x*x-y*y)/500 + np.sin(y/4)
    source = np.zeros_like(wave)
    for axis in (0, 1):
        for direction in (-1, 1):
            neighbor = np.roll(wave, direction, axis)
            source += (wave-neighbor)*(mask & np.roll(mask, direction, axis))
    recovered = solve_pupil(source, mask, iterations=50)
    np.testing.assert_allclose(recovered[mask], wave[mask]-wave[mask].mean(), atol=1e-10)


def test_threshold_hole_and_speck():
    y, x = np.indices((101, 101))
    r = np.hypot(x-47, y-52)
    image = np.where((r <= 35) & (r > 12), 300, 30)
    image[2, 2] = 900
    _, outer, inner = _contour(image, 150)
    assert outer == pytest.approx(35, abs=.2)
    assert inner == pytest.approx(12, abs=.2)
    for threshold in (0, 1000, np.nan):
        with pytest.raises(ValueError):
            _contour(image, threshold)
