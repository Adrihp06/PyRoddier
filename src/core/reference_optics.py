"""WinRoddier 3 focal and interference products, separate from the selected OPD.

Default x4 sampling, point source at infinity. See docs/optica.md. Complex
amplitudes use a forward transform and the row convention of the detector.
"""
import numpy as np

from src.core.legacy_fft import _rows


def supports_reference_psf(radius, center, components, aggregate):
    """Both viewers require the WR basis and a grid no larger than 2048."""
    return bool(aggregate and components == 23 and center is not None
                and radius is not None and 1 <= radius and round(float(radius)) <= 246)


def reference_rgb(intensity):
    """WR3 display only: linear min–max stretch and three staggered ramps."""
    span = np.ptp(intensity)
    if span == 0:
        return np.zeros((*intensity.shape, 3), dtype=np.uint8)
    level = (intensity-intensity.min())/span
    rgb = 510*level[..., None]-[0., 127.5, 255.]
    return np.clip(np.rint(rgb), 0, 255).astype(np.uint8)


def reference_psf(waves, mask, center, radius, defocus):
    """Return the raw WR intensity crop, flat-pupil peak and FFT dimension.

    Pass the *fitted contribution* a4 Z4 in waves, even when Z4 is already
    active. Pass zero for the theoretical PSF with a flat input. The addition
    is an observed software convention, not a physical correction to the OPD.
    """
    if waves.ndim != 2 or mask.shape != waves.shape or not mask.any():
        raise ValueError('Pupila de difracción no válida')
    if not np.isfinite([*center, radius]).all() or radius < 1:
        raise ValueError('Geometría de difracción no válida')
    half = round(float(radius))
    # The original front has a ten-pixel margin at either edge. Place its
    # center on the final sample of the first half, not the next sample.
    side = max(128, 1 << (2*(half+10)-1).bit_length())
    n = 4*side
    if n > 2048:
        raise ValueError('La malla de referencia supera 2048; utiliza la PSF del frente activo')
    y, x = np.nonzero(mask)
    center_x, center_y = center
    row = y-round(float(center_y))+side//2-1
    col = x-round(float(center_x))+side//2-1
    if min(row.min(), col.min()) < 0 or max(row.max(), col.max()) >= side:
        raise ValueError('La pupila excede la malla de difracción')
    field = (waves+defocus)[y, x]
    if not np.isfinite(field).all():
        raise ValueError('Fase no finita')
    pupil = np.zeros((side, n), dtype=np.complex128)
    pupil[row, col] = np.exp(2j*np.pi*field)
    # Zero rows and discarded horizontal frequencies need no second pass.
    indices = np.arange(2*half)-half+1
    horizontal = _rows(pupil)[:, indices]
    vertical = np.zeros((2*half, n), dtype=np.complex128)
    vertical[:, :side] = horizontal.T
    spectrum = _rows(vertical)[:, indices].T
    intensity = (spectrum.real**2+spectrum.imag**2)/n**4
    return intensity, (len(y)/n**2)**2, n
