"""Independent geometric and Fresnel projections through a thin lens."""

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter, shift

from src.core.optical_preprocessing import align_images, preprocess_roddier
from src.core.roddier import reconstruct_modes
from src.core.zernike import zernike_polynomials


def ray_images(radius, obstruction, coefficients):
    # Coordinates in mm. Positive OPD slope adds a positive ray angle.
    focal, aperture, dz, wavelength = 12000, 1500, 20, 555e-6
    pitch = aperture * dz / (2 * focal * radius)
    t = np.linspace(-1, 1, 801)
    x, y = np.meshgrid(t, t)
    valid = (x*x + y*y <= 1) & (x*x + y*y >= obstruction**2)
    x, y = x[valid], y[valid]
    focus, diagonal, axial = coefficients
    a, b, c = 4*np.sqrt(3)*focus, 2*np.sqrt(6)*diagonal, 2*np.sqrt(6)*axial
    sx = ((a+c)*x + b*y) * wavelength / (aperture/2)
    sy = ((a-c)*y + b*x) * wavelength / (aperture/2)
    size = int(3*radius) + 1
    edges = np.arange(size+1) - size/2
    images = []
    for distance in [focal-dz, focal+dz]:
        u = (x*aperture/2 * (1-distance/focal) + distance*sx) / pitch
        v = (y*aperture/2 * (1-distance/focal) + distance*sy) / pitch
        image = np.histogram2d(v, u, bins=edges)[0]
        images.append(gaussian_filter(image, 0.9))
    return images[0], images[1][::-1, ::-1], pitch*1000


@pytest.mark.parametrize('radius,obstruction', [(50, 0), (50, .5), (100, .5)])
@pytest.mark.parametrize('truth', [(0, 0, .25), (.09, -.18, .07)])
def test_known_opd(radius, obstruction, truth):
    intra, extra, pitch = ray_images(radius, obstruction, truth)
    data = preprocess_roddier(30+intra, 60+extra*1.8, 1500, 12000, pitch,
                              return_intensity=True)
    signal, mask, center, r, dz, intensity = data
    assert abs(dz-20) < .6
    assert abs(signal.sum()) < 1e-12
    options = dict(pixel_size_um=pitch, center=center, radius=r, intensity=intensity)
    coeffs, _ = reconstruct_modes(signal, mask, 555, dz, **options)
    np.testing.assert_allclose(coeffs[3:6], truth, atol=.012)
    assert np.linalg.norm(coeffs[6:]) < .02
    filtered, _ = reconstruct_modes(signal, mask, 650, dz, True, **options)
    np.testing.assert_array_equal(filtered[:4], 0)
    np.testing.assert_allclose(filtered[4:]*650, coeffs[4:]*555, atol=1e-10)
    padded, _ = reconstruct_modes(np.pad(signal, 20), np.pad(mask, 20), 555, dz,
                                  pixel_size_um=pitch, center=np.add(center, 20),
                                  radius=r, intensity=np.pad(intensity, 20))
    np.testing.assert_allclose(padded, coeffs, atol=1e-10)


def test_fresnel_annular_astigmatism():
    # Independent diffraction calculation: thin lens plus Fresnel propagation
    # evaluated directly at detector samples (all lengths in mm).
    n, aperture, focal, dz = 1024, 1500, 12000, 20
    wavelength, pitch = 555e-6, .0135
    pupil = (np.arange(n) - n//2) * aperture/n
    detector = np.arange(-125, 126) * pitch
    x, y = np.meshgrid(pupil, pupil)
    r2 = x*x + y*y
    mask = (r2 <= (aperture/2)**2) & (r2 >= (aperture/4)**2)
    truth = .25 * np.sqrt(6) * (x*x - y*y) / (aperture/2)**2
    frames = []
    for z in [focal-dz, focal+dz]:
        phase = 2*np.pi * (truth + r2*(1/z - 1/focal)/(2*wavelength))
        field = np.exp(1j*phase) * mask
        kernel = np.exp(-2j*np.pi * np.outer(detector, pupil)/(wavelength*z))
        frames.append(gaussian_filter(np.abs(kernel @ field @ kernel.T)**2, 1.5))
    data = preprocess_roddier(frames[0], frames[1][::-1, ::-1], aperture, focal,
                              pitch*1000, return_intensity=True)
    signal, mask, center, radius, estimate, intensity = data
    coeffs, _ = reconstruct_modes(signal, mask, 555, estimate, pixel_size_um=pitch*1000,
                                  center=center, radius=radius, intensity=intensity)
    assert coeffs[5] == pytest.approx(.25, abs=.012)
    assert np.linalg.norm(np.delete(coeffs, 5)) < .01


def test_registration_direction_and_fractional_shift():
    y, x = np.indices((128, 128))
    ring = np.exp(-((np.hypot(x-64, y-64)-30)/4)**2)
    delta = (3.25, -4.5)
    aligned, correction = align_images(ring, shift(ring, delta))
    np.testing.assert_allclose(correction, np.negative(delta), atol=.02)
    np.testing.assert_allclose(aligned, ring, atol=.005)


def test_noll_off_center():
    y, x = np.indices((60, 90))
    mask = (x-42)**2 + (y-27)**2 <= 20**2
    z = zernike_polynomials(mask.shape, mask, 20, (42, 27))
    np.testing.assert_allclose(z[1:6, 27, 52], [1, 0, -np.sqrt(3)/2, 0, np.sqrt(6)/4])
    assert z[10, 27, 42] == pytest.approx(np.sqrt(5))
