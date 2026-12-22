# Copyright (c) 2025 Adrián Hernández Padrón
# Licensed under the MIT License. See LICENSE file in the project root for full license information.
import numpy as np
from scipy.fft import fft2, fftshift, next_fast_len


def calculate_psf(wavefront, pupila_mask, wavelength=556, *, oversample=1, ideal_peak=False):
    """
    Calcula la función de dispersión de punto (PSF) a partir del frente de onda.

    Método:
    Aplica la transformada de Fourier a la función de pupila compleja para obtener
    la distribución de intensidad en el plano focal (PSF). La fase se calcula
    convirtiendo el frente de onda de unidades de longitud de onda a radianes.

    Parámetros:
    - wavefront: array 2D - Frente de onda aberrado en unidades de longitud de onda (λ)
    - pupila_mask: array 2D - Máscara binaria de la pupila (0 o 1)
    - oversample: factor entero de relleno con ceros (1 conserva el tamaño)
    - ideal_peak: dividir por el pico de la misma pupila plana, no por el propio
    - wavelength: float - Longitud de onda en nanómetros (default: 556 nm, verde)

    Retorna:
    - PSF: array 2D - Función de dispersión de punto normalizada (por defecto máximo = 1.0)
    - PSF_log: array 2D - PSF en escala logarítmica (log10), útil para visualización

    Raises:
    - ValueError: Si wavelength <= 0, si wavefront o pupila_mask no son finitos,
                  o si las dimensiones no coinciden

    Nota física:
    - El frente de onda se asume en unidades de λ (longitudes de onda)
    - La conversión a fase: φ = 2π × wavefront (ya expresado en ondas)
    - El factor 1e-8 en PSF_log evita log(0)
    """
    # Validaciones
    if not np.isfinite(wavelength) or wavelength <= 0:
        raise ValueError(f"wavelength debe ser positivo, recibido: {wavelength}")

    if not np.all(np.isfinite(wavefront)):
        raise ValueError("wavefront contiene valores no finitos (NaN o Inf)")

    if not np.all(np.isfinite(pupila_mask)):
        raise ValueError("pupila_mask contiene valores no finitos (NaN o Inf)")

    if wavefront.shape != pupila_mask.shape:
        raise ValueError(
            f"Las dimensiones no coinciden: wavefront {wavefront.shape} vs pupila_mask {pupila_mask.shape}"
        )

    if wavefront.ndim != 2 or not isinstance(oversample, int) or oversample < 1:
        raise ValueError("Se requiere una matriz 2D y sobremuestreo entero positivo")
    shape = (wavefront.shape if oversample == 1 else
             (next_fast_len(max(wavefront.shape)*oversample),)*2)
    # Desplazar la pupila solo cambia la fase del campo focal, no su intensidad.
    pupil = pupila_mask * np.exp(2j*np.pi*wavefront)
    PSF = fftshift(np.abs(fft2(pupil, s=shape))**2)
    peak = float(np.sum(pupila_mask))**2 if ideal_peak else PSF.max()
    if peak == 0:
        raise ValueError("PSF calculado es cero, verificar entradas")
    PSF /= peak

    # Escala logarítmica para visualización
    PSF_log = np.log10(PSF + 1e-8)

    return PSF, PSF_log