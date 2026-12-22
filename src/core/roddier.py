# Copyright (c) 2025 Adrián Hernández Padrón
# Licensed under the MIT License. See LICENSE file in the project root for full license information.

import numpy as np

from src.core.zernike import zernike_polynomials


def reconstruct_modes(delta_I_norm, annular_mask, wavelength_nm=555, dz_mm=None,
                      subtract_tilt_and_defocus=False, *, pixel_size_um=15,
                      center=None, radius=None, intensity=None, max_order=23):
    """Inversión modal lineal de curvatura. Devuelve coeficientes y base de Noll.

    Entrada: extra girada menos intra; cada imagen suma uno. Coordenadas en
    píxeles del detector, centro (x,y). Para planos a ±d del foco, un rayo con
    pendiente grad(W) se desplaza entre ambos mapas en -2d grad_detector(W)
    en mm. W es el camino óptico, positivo para fase +2πW/λ. Por conservación
    del flujo, para cada modo de prueba Z (incluido el flujo de los bordes):

        ∫ Z ΔI = -(2d / p²) ∫ I grad_px(Z) · grad_px(W)

    p es el paso efectivo del detector en mm. No se impone periodicidad ni
    ortogonalidad sobre el anillo. Sin dz se devuelve la solución adimensional
    de la forma débil, no ondas. El pistón indeterminado se fija en cero.
    """
    signal = np.asarray(delta_I_norm, dtype=float)
    mask = np.asarray(annular_mask, dtype=bool)
    if signal.ndim != 2 or mask.shape != signal.shape or not np.isfinite(signal).all():
        raise ValueError('Señal o máscara no válida')
    scales = [wavelength_nm, pixel_size_um, 1 if dz_mm is None else dz_mm]
    if not np.isfinite(scales).all() or min(scales) <= 0:
        raise ValueError('Longitud de onda, píxel y desenfoque deben ser positivos')
    y, x = np.nonzero(mask)
    if not x.size or x.size < max_order:
        raise ValueError('Pupila insuficiente para el número de modos')
    if center is None:
        center = (x.mean(), y.mean())
    if radius is None:
        radius = np.hypot(x - center[0], y - center[1]).max()
    weights = mask.astype(float) if intensity is None else np.asarray(intensity, dtype=float)
    if (weights.shape != mask.shape or not np.isfinite(weights).all()
            or weights.min() < 0 or weights.sum() <= 0 or not np.isfinite(radius) or radius <= 0):
        raise ValueError('Radio o iluminación no válidos')
    weights = weights / weights.sum()

    # Extender los polinomios antes de derivar: no derivar la máscara.
    base = zernike_polynomials(mask.shape, np.ones_like(mask), radius, center, max_order)
    coeffs = np.zeros(max_order)
    if max_order > 1:
        modes = base[1:]
        gram = np.zeros((max_order-1, max_order-1))
        for axis in (1, 2):
            grad = np.gradient(modes, axis=axis) * np.sqrt(weights)
            rows = grad.reshape(max_order-1, -1)
            gram += rows @ rows.T
        rhs = -np.einsum('ijk,jk->i', modes, signal)
        coeffs[1:] = np.linalg.solve(gram, rhs)
        if dz_mm is not None:
            coeffs *= (pixel_size_um / 1000)**2 / (2 * dz_mm * wavelength_nm * 1e-6)
    if subtract_tilt_and_defocus:
        coeffs[1:4] = 0
    base *= mask
    return coeffs, base


def calculate_wavefront(delta_I_norm, annular_mask, wavelength_nm=555, dz_mm=None,
                        subtract_tilt_and_defocus=False, **options):
    """Mapa en ondas si dz_mm está especificado; véase reconstruct_modes."""
    if not np.any(annular_mask):
        return np.zeros_like(delta_I_norm, dtype=float)
    coeffs, base = reconstruct_modes(delta_I_norm, annular_mask, wavelength_nm,
                                     dz_mm, subtract_tilt_and_defocus, **options)
    return np.einsum('i,ijk->jk', coeffs, base)
