"""Independent three-pass curvature reconstruction. See docs/motor.md.

Unlike the earlier Fourier experiment, this takes full, unrotated detector
frames. No access to Wine, filenames, coefficients or reference OPDs.
"""
import numpy as np
from scipy.fft import fftfreq, irfft2, rfft2, rfftfreq
from scipy.ndimage import map_coordinates

from src.core.annular import annular_basis, EXCLUDED, NAMES
from src.core import accelerator
from src.core.legacy_fft import spectral_inverse
from src.core.extraction import chord_geometry, extraction_level


def _register(frame, center, size):
    y, x = np.indices((size, size), dtype=float) - (size//2-1)
    # The detector plane is resampled once, before the first compensation.
    return np.rint(map_coordinates(frame, [y+center[1], x+center[0]], order=1,
                                   output=np.float64, mode='constant'))


def _gradient(field, valid, axis):
    """Central where possible, one-sided at either edge; no wrap across gaps."""
    left = np.roll(valid, 1, axis) & valid
    right = np.roll(valid, -1, axis) & valid
    minus = (field-np.roll(field, 1, axis))*left
    plus = (np.roll(field, -1, axis)-field)*right
    return (minus+plus) / np.where(left & right, 2., 1.)


def _compensate(frames, levels, wave, valid, radius, factors):
    # Coordinates are normalized by pupil radius, including the second
    # derivatives. The sign of detector y cancels in the sampling coordinates.
    gx, gy = (_gradient(wave, valid, axis)*radius for axis in (1, 0))
    xx = _gradient(gx, valid, 1)*radius
    yy = _gradient(gy, valid, 0)*radius
    xy = _gradient(gy, valid, 1)*radius
    trace, det = xx+yy, xx*yy-xy**2
    y, x = np.indices(valid.shape)
    corrected = []
    for frame, level, factor in zip(frames, levels, factors):
        _, scale = chord_geometry(frame, level)
        coordinates = [y+factor*scale*gy, x+factor*scale*gx]
        geometric = map_coordinates(frame, coordinates, order=1, mode='constant')
        corrected.append(geometric*(1+factor*trace+factor**2*det))
    return corrected


def _inverse(signal, valid, inverse_k2, cancelled, radius, legacy):
    """Spectral inverse followed by curvature replacement on measured pixels."""
    n = len(inverse_k2)
    pad = (n-len(signal))//2
    region = (slice(pad, pad+len(signal)),)*2
    rhs = np.zeros((n, n))
    rhs[region] = signal
    history = []
    kernel = inverse_k2/radius**2 if legacy else inverse_k2
    for step in range(1, 21):
        if cancelled():
            raise InterruptedError('Reconstrucción cancelada')
        if legacy:
            wave = spectral_inverse(rhs, kernel)
        else:
            spectrum = rfft2(rhs)
            spectrum *= kernel
            wave = irfft2(spectrum, overwrite_x=True)
            del spectrum
        # Two centered differences in succession have a two-pixel stencil.
        rhs.fill(0)
        for axis in (0, 1):
            src, dest = (wave, rhs) if axis == 0 else (wave.T, rhs.T)
            dest[2:-2] += (src[4:]-2*src[2:-2]+src[:-4])*.25
            dest[1] += (src[3]-src[1])*.25
            dest[-2] += (src[-4]-src[-2])*.25
        if legacy:
            rhs *= radius**2
        loss = np.linalg.norm((rhs[region]-signal)[valid])
        history.append(loss)
        if len(history) >= 3 and history[-3] > history[-2] < history[-1]:
            break
        if not legacy and step >= 3 and loss == history[-2]:
            break
        rhs[region][valid] = signal[valid]
    return wave[region]*(radius**2 if legacy else 1.), step


def reconstruct_iterative(intra, extra, aperture, focal, pitch, wavelength=555,
                          *, legacy=True, accelerate=True, cancelled=lambda: False, progress=lambda value: None):
    """Return 22 annular terms plus residual. Input D,F in mm, pitch µm, λ nm."""
    if (not np.isfinite([aperture, focal, pitch, wavelength]).all()
            or min(aperture, focal, pitch, wavelength) <= 0):
        raise ValueError('Escala óptica no válida')
    frames = (intra, extra)
    if any(im.ndim != 2 or not np.isfinite(im).all() for im in frames):
        raise ValueError('Se requieren dos tomas FITS 2D finitas')
    n = max(128, 1 << (max(*intra.shape, *extra.shape)-1).bit_length())
    if n > 4096:
        raise ValueError('La malla de Fourier supera 4096 × 4096')
    levels = [extraction_level(im) for im in frames]
    oriented = (intra, extra[::-1, ::-1])
    geometry = [chord_geometry(im, level) for im, level in zip(oriented, levels)]
    radii = [float(item[1]) for item in geometry]
    # The instrument dialog uses integer radii, then d rounded to 0.001 mm.
    dz_mm = round(sum(map(round, radii))*pitch*.001*focal/aperture, 3)
    if not 0 < dz_mm < focal:
        raise ValueError('Distancia de desenfoque no válida')
    f, dz, primary = focal*1e6, dz_mm*1e6, aperture*5e5
    factors = (-f*(f-dz)/(dz*primary**2), f*(f+dz)/(dz*primary**2))
    # Keep detector processing local but preserve the FFT sampling of the full
    # frame: changing n changes the low spatial frequencies of the inverse.
    size = min(n, 2*int(np.ceil(1.3*max(radii)+10)))
    if size > 1024:
        raise ValueError('La pupila supera el límite local de 1024 píxeles')
    frames = [_register(im, item[0], size) for im, item in zip(oriented, geometry)]
    y, x = np.indices((size, size))
    horizontal = fftfreq(n) if legacy else rfftfreq(n)
    inverse_k2 = (n*fftfreq(n))[:, None]**2 + (n*horizontal)**2
    inverse_k2[0, 0] = np.inf
    np.reciprocal(inverse_k2, out=inverse_k2)
    total = np.zeros_like(frames[0])
    native = accelerate and legacy and accelerator.available(size, n)
    history = []
    for cycle in range(3):
        progress(10+cycle*28)
        a, b = frames
        valid = (a >= levels[0]) | (b >= levels[1])
        (cx, cy), radius = chord_geometry(valid, .5)
        r2 = ((x-cx)**2+(y-cy)**2)/radius**2
        obstruction = np.sqrt(np.count_nonzero(~valid & (r2 < .9))/np.pi)/radius
        if not 0 <= obstruction < 1:
            raise ValueError('Obstrucción no válida')
        signal = np.divide(a-b, a+b, where=valid & (a+b != 0), out=np.zeros_like(a))
        if native:
            if cancelled():
                raise InterruptedError('Reconstrucción cancelada')
            wave, steps = accelerator.invert(signal, valid, inverse_k2, radius)
        else:
            wave, steps = _inverse(signal, valid, inverse_k2, cancelled, radius, legacy)
        wave *= (n/(2*np.pi*radius))**2 / factors[0]
        total += wave
        history.append(dict(radius_px=float(radius), obstruction=float(obstruction),
                            samples=int(valid.sum()), steps=steps))
        if cycle < 2:
            frames = _compensate(frames, levels, wave, valid, radius, factors)
    mask = valid & (r2 >= obstruction**2) & (r2 <= 1)
    if mask.sum() < 22 or not np.isfinite(total[mask]).all():
        raise ValueError('Reconstrucción no válida o pupila insuficiente')
    basis = annular_basis((x[mask]-cx)/radius, (cy-y[mask])/radius, obstruction)
    coeff, _, rank, _ = np.linalg.lstsq(basis.T, total[mask], rcond=None)
    if rank != 22:
        raise ValueError('La pupila no permite separar los 22 modos')
    maps = np.zeros((23, size, size))
    maps[:22, mask] = basis
    maps[22, mask] = (total[mask]-coeff@basis)/wavelength
    return dict(zernike_coeffs=np.r_[coeff/wavelength, 1.], zernike_base=maps,
                wavefront=np.where(mask, total/wavelength, 0.), wavelength_nm=wavelength,
                annular_mask=mask, excluded=EXCLUDED, aggregate=True, center=(cx, cy),
                R_out=radius, obstruction=obstruction, dz_mm=dz_mm,
                engine='Fourier iterativo · Python', mode_names=NAMES[:22]+('Residuo',),
                extraction=dict(method='iterative', levels_adu=levels, outer_px=radii,
                                defocus_mm=dz_mm, fft_size=n, legacy=legacy, native=native, cycles=history))
