# Copyright (c) 2025 Adrián Hernández Padrón
# Licensed under the MIT License. See LICENSE file in the project root for full license information.
import numpy as np


def calculate_interferogram(wavefront, reference_frequency, reference_intensity, annular_mask,
                            *, diameter=None, center=None, horizontal=False):
    """Two coherent beams, unit test intensity, OPD in waves, carrier in cycles/D.

    Normalize by the theoretical constructive maximum, never by the observed
    contrast. Rows increase downward; the optical y axis increases upward.
    """
    if wavefront.ndim != 2 or wavefront.shape != annular_mask.shape:
        raise ValueError("Dimensiones de frente de onda y pupila incompatibles")
    mask = annular_mask.astype(bool)
    if not mask.any():
        return np.full(wavefront.shape, np.nan)
    y, x = np.nonzero(mask)
    if diameter is None:
        diameter = max(np.ptp(x), np.ptp(y), 1)
    if center is None:
        center = ((x.min()+x.max())/2, (y.min()+y.max())/2)
    if (not np.isfinite([reference_frequency, reference_intensity, diameter]).all()
            or reference_intensity < 0 or diameter <= 0):
        raise ValueError("Parámetros de interferencia no válidos")
    coord = center[1]-y if horizontal else x-center[0]
    # WR uses the phase difference between the reference plane and test arm.
    # cos is even, but changing only the carrier sign changes an aberrated image.
    phase = 2*np.pi*(wavefront[mask] - reference_frequency*coord/diameter)
    amp = np.sqrt(reference_intensity)
    output = np.zeros(wavefront.shape)
    output[mask] = (1 + reference_intensity + 2*amp*np.cos(phase))/(1+amp)**2
    return output
