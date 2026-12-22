"""Experimental curvature reconstruction, not the proprietary WinRoddier solver."""

import numpy as np
from scipy.fft import irfft2, rfft2, fftfreq, rfftfreq
from scipy.ndimage import binary_fill_holes, distance_transform_edt, gaussian_filter, label, shift

from src.core.extraction import chord_geometry
from src.core.annular import annular_basis, EXCLUDED, NAMES
from src.core.optical_preprocessing import estimate_defocus_mm, estimate_radii


def solve_pupil(source, mask, iterations=5):
    """Solve -ΔW = source on a pixel pupil with zero exterior flux.

    Use a periodic FFT inverse as a preconditioner only. The actual operator
    uses differences across illuminated edges, including around the obstruction.
    Piston is the null space. The input must include the measured edge flux.
    """
    fy = fftfreq(mask.shape[0])[:, None]
    fx = rfftfreq(mask.shape[1])[None, :]
    eigen = 4*(np.sin(np.pi*fx)**2 + np.sin(np.pi*fy)**2)
    eigen[0, 0] = np.inf
    vertical = mask[1:] & mask[:-1]
    horizontal = mask[:, 1:] & mask[:, :-1]
    # Each disconnected island has its own arbitrary piston. Project out all
    # null modes, including roundoff that would grow after convergence.
    regions, count = label(mask)
    if not count:
        raise ValueError("Pupila vacía")
    ids = regions[mask]
    sizes = np.bincount(ids)[1:]

    def project(values):
        pixels = values[mask]
        means = np.bincount(ids, weights=pixels)[1:] / sizes
        values[mask] = pixels - means[ids-1]

    residual = np.where(mask, source, 0.).astype(float)
    project(residual)
    tolerance = np.sum(residual**2)*1e-26
    wave = np.zeros_like(residual)
    previous = 0.
    for _ in range(iterations):
        if np.sum(residual**2) <= tolerance:
            break
        step = irfft2(rfft2(residual)/eigen, s=mask.shape)
        energy = np.sum(residual*step)
        if energy <= 0:
            break
        direction = step if previous == 0 else step + (energy/previous)*direction
        dy = np.diff(direction, axis=0)*vertical
        dx = np.diff(direction, axis=1)*horizontal
        scale = np.sum(dx*dx) + np.sum(dy*dy)
        if scale <= 0:
            break
        alpha = energy/scale
        wave += alpha*direction
        residual[1:] -= alpha*dy
        residual[:-1] += alpha*dy
        residual[:, 1:] -= alpha*dx
        residual[:, :-1] += alpha*dx
        project(residual)
        previous = energy
    project(wave)
    return np.where(mask, wave, 0)


def _pupil(image, threshold):
    # Estimate the support separately in each frame, not from their average.
    a = np.asarray(image, dtype=float)
    sky = np.median(np.r_[a[0], a[-1], a[:, 0], a[:, -1]])
    a = np.maximum(0, a - sky)
    # Smooth on the scale of the pupil rather than individual speckles.
    smooth = gaussian_filter(a, max(1., min(a.shape)/32))
    support = smooth > threshold*smooth.max()
    if not support.any():
        raise ValueError('Imagen sin pupila')
    y, x = np.nonzero(support)
    cx, cy = x.mean(), y.mean()
    outer, inner = estimate_radii(smooth, cx, cy, threshold)
    if not 0 <= inner < outer < min(cx, cy, a.shape[0]-cy, a.shape[1]-cx):
        raise ValueError('Anillo incompleto o recortado')
    center = np.array(a.shape)//2
    aligned = shift(a, center - (cy, cx), order=1, mode='constant')
    return aligned, outer, inner


def _contour(image, level, chords=False):
    """Estimate radii by area, using a detector threshold in ADU, not a fraction."""
    if not np.isfinite(level):
        raise ValueError("Umbral ADU no válido")
    regions, count = label(image >= level)
    if not count:
        raise ValueError("Umbral ADU superior a la señal")
    region = regions == (1 + np.argmax(np.bincount(regions.ravel())[1:]))
    disk = binary_fill_holes(region)
    if disk[[0, -1]].any() or disk[:, [0, -1]].any():
        raise ValueError("El contorno toca el borde del recorte")
    y, x = np.nonzero(disk)
    outer = np.sqrt(disk.sum()/np.pi)
    inner = np.sqrt((disk.sum()-region.sum())/np.pi)
    sky = np.median(np.r_[image[0], image[-1], image[:, 0], image[:, -1]])
    profile = np.maximum(0., np.asarray(image, dtype=float)-sky)
    # The central obstruction estimate remains local to PyRoddier.
    center = (x.mean(), y.mean())
    if chords:
        center, outer = chord_geometry(image, level)
    offset = np.array(image.shape)//2 - center[::-1]
    return shift(profile, offset, order=1, mode='constant'), outer, inner


def reconstruct_fourier(intra, extra, aperture, focal, pitch, threshold=.5, wavelength=555,
                        *, levels_adu=None, chords=False):
    """Return 22 annular modes and the unfitted remainder, in the OPD convention.

    The extrafocal image must already be rotated 180°. Detector pitch is µm;
    aperture, focal length and estimated distance to focus are mm. λ is nm.
    """
    if (intra.ndim != 2 or intra.shape != extra.shape or not 0 < threshold < 1
            or not np.isfinite(intra).all() or not np.isfinite(extra).all()
            or min(aperture, focal, pitch, wavelength) <= 0
            or not np.isfinite([aperture, focal, pitch, wavelength]).all()):
        raise ValueError('Geometría o parámetros de Fourier no válidos')
    if chords and levels_adu is None:
        raise ValueError('El modo 16×16 necesita umbrales de las tomas completas')
    if levels_adu is None:
        a, ra, ia = _pupil(intra, threshold)
        b, rb, ib = _pupil(extra, threshold)
    else:
        level_a, level_b = levels_adu
        a, ra, ia = _contour(intra, level_a, chords)
        b, rb, ib = _contour(extra, level_b, chords)
    radius = (ra + rb)/2
    inner = (ia + ib)/2
    y, x = np.indices(a.shape)
    cy, cx = np.array(a.shape)//2
    x, y = x-cx, cy-y
    rho = np.hypot(x, y)
    mask = (rho >= inner) & (rho <= radius)
    result = _solve_aligned(a, b, aperture, focal, pitch, wavelength,
                            (cx, cy), radius, inner, mask)
    result['extraction'] = {
        'method': 'chords_16x16' if chords else 'manual_adu' if levels_adu is not None else 'radial',
        'levels_adu': levels_adu, 'relative_threshold': threshold if levels_adu is None else None,
        'outer_px': [float(ra), float(rb)], 'inner_px': [float(ia), float(ib)],
        'defocus_mm': float(result['dz_mm']), 'max_iterations': 5,
    }
    if levels_adu is not None:
        method = '16×16' if chords else 'ADU'
        result['engine'] = f'Fourier experimental · {method} {level_a:g} / {level_b:g}'
    return result


def _solve_aligned(a, b, aperture, focal, pitch, wavelength, center, radius, inner, mask):
    """Separate the measured support from inversion for controlled diagnostics."""
    dz = estimate_defocus_mm(radius, pitch, focal, aperture)
    cx, cy = center
    y, x = np.indices(a.shape)
    x, y = x-cx, cy-y
    rho = np.hypot(x, y)
    if mask.sum() < 22:
        raise ValueError('Pupila insuficiente')
    # Retain signal from both displaced contours. Project it onto the nearest
    # pupil edge before solving rather than truncating it at the mean radius.
    margin = max(3, .1*radius)
    support = (rho >= inner-margin) & (rho <= radius+margin)
    if min(a[support].sum(), b[support].sum()) <= 0:
        raise ValueError('Flujo insuficiente dentro del anillo')
    a = a / a[support].sum()
    b = b / b[support].sum()
    avg = (a+b)/2
    # The mean over the fitted annulus includes both partially illuminated
    # edges. It underestimates the reference illumination on blurred images.
    # Measure each peak separately after suppressing speckle, before averaging
    # the two references: their illuminated regions need not coincide.
    sigma = max(1., min(a.shape)/32)
    reference = (gaussian_filter(a, sigma).max() + gaussian_filter(b, sigma).max())/2
    signal = (b-a) / (2*np.maximum(avg, reference))
    signal[~support] = 0
    outside = support & ~mask
    nearest = distance_transform_edt(~mask, return_distances=False, return_indices=True)
    np.add.at(signal, tuple(nearest[:, outside]), signal[outside])
    source = signal * (pitch/1000)**2 / (dz*wavelength*1e-6)
    wave = solve_pupil(source, mask)
    basis = annular_basis(x[mask]/radius, y[mask]/radius, inner/radius)
    coeffs, _, rank, _ = np.linalg.lstsq(basis.T, wave[mask], rcond=None)
    if rank != 22:
        raise ValueError('Geometría insuficiente para separar 22 modos')
    maps = np.zeros((23, *a.shape))
    maps[:22, mask] = basis
    maps[22, mask] = wave[mask] - coeffs @ basis
    return dict(zernike_coeffs=np.r_[coeffs, 1.], zernike_base=maps, annular_mask=mask,
                wavelength_nm=wavelength, wavefront=wave, mode_names=NAMES[:22]+('Residuo',),
                aggregate=True, excluded=EXCLUDED, center=(cx, cy), R_out=radius,
                dz_mm=dz, obstruction=inner/radius, img_avg=avg, engine='Fourier experimental · Mahajan')
