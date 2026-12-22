"""Independent checks for the focal and interference views."""
import numpy as np
import pytest
from scipy.special import j1

from src.core.interferometry import calculate_interferogram
from src.core.psf import calculate_psf


@pytest.mark.parametrize('obstruction', [0., .45])
def test_radial_diffraction_and_energy(obstruction):
    y, x = np.indices((160, 160))-80
    r = np.hypot(x, y)/64
    mask = (r <= 1) & (r >= obstruction)
    psf, _ = calculate_psf(x*0., mask, oversample=4, ideal_peak=True)
    mid = len(psf)//2
    z = np.pi*np.arange(1, 21)*128/len(psf)
    amplitude = 2*(j1(z)-obstruction*j1(obstruction*z))/(z*(1-obstruction**2))
    np.testing.assert_allclose(psf[mid, mid+1:mid+21], amplitude**2, atol=.001)
    assert psf[mid, mid] == pytest.approx(1)
    aberrated, _ = calculate_psf(.7*r**2, mask, oversample=4, ideal_peak=True)
    assert aberrated.max() < .5
    assert aberrated.sum() == pytest.approx(psf.sum())


def test_tilt_displaces_focus_piston_preserves_it():
    y, x = np.indices((80, 80))-40
    mask = np.hypot(x, y) < 30
    intensity, _ = calculate_psf(2*x/80 + .32, mask, oversample=4, ideal_peak=True)
    assert np.unravel_index(intensity.argmax(), intensity.shape) == (160, 168)
    assert intensity.max() == pytest.approx(1)


def test_reference_cycles_use_pupil_diameter_not_frame():
    y, x = np.indices((141, 161))-np.array([60, 85])[:, None, None]
    mask = np.hypot(x, y) <= 50
    for horizontal in (True, False):
        image = calculate_interferogram(x*0., 4, .25, mask, horizontal=horizontal)
        profile = image[10:111, 85] if horizontal else image[60, 35:136]
        np.testing.assert_allclose(profile, (1.25 + np.cos(2*np.pi*np.arange(101)/25))/2.25)
        assert not image[~mask].any()
    assert np.all(calculate_interferogram(x*0., 0, 1, mask)[mask] == 1)
    assert np.all(calculate_interferogram(x*0.+.5, 0, 1, mask)[mask] == 0)
