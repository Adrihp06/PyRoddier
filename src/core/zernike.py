# Copyright (c) 2025 Adrián Hernández Padrón
# Licensed under the MIT License. See LICENSE file in the project root for full license information.

import numpy as np
from scipy.special import factorial as fact


# Noll: m positivo = coseno, negativo = seno; y crece con la fila FITS.
NOLL = (
    (0, 0), (1, 1), (1, -1), (2, 0), (2, -2), (2, 2),
    (3, -1), (3, 1), (3, -3), (3, 3), (4, 0), (4, 2), (4, -2),
    (4, 4), (4, -4), (5, 1), (5, -1), (5, 3), (5, -3), (5, 5),
    (5, -5), (6, 0), (6, -2), (6, 2), (6, -4), (6, 4), (6, -6), (6, 6),
)
ZERN_NAMES = (
    "Piston", "Tilt X", "Tilt Y", "Defocus", "Astigmatism 45°", "Astigmatism 0°",
    "Coma Y", "Coma X", "Trefoil Y", "Trefoil X", "Spherical", "2nd Astig 0°",
    "2nd Astig 45°", "Tetrafoil 0°", "Tetrafoil 22.5°", "2nd Coma X", "2nd Coma Y",
    "2nd Trefoil X", "2nd Trefoil Y", "Pentafoil X", "Pentafoil Y", "2nd Spherical",
    "3rd Astig 45°", "3rd Astig 0°", "2nd Tetrafoil 22.5°", "2nd Tetrafoil 0°",
    "Hexafoil Y", "Hexafoil X",
)


def zernike_radial(n, m, r):
    """Parte radial de Z(n,m) sin normalizar, para radios adimensionales."""
    r = np.asarray(r, dtype=float)
    radial = np.zeros_like(r)
    m = abs(m)
    for k in range((n - m) // 2 + 1):
        den = fact(k) * fact((n + m) // 2 - k) * fact((n - m) // 2 - k)
        radial += (-1)**k * fact(n-k) / den * r**(n-2*k)
    return radial


def zernike_polynomials(shape, mask, R_out, center, max_terms=23):
    """
    Genera la base de polinomios de Zernike ortonormalizados según el índice de Noll.

    Parámetros:
    - shape: tuple (alto, ancho) - Dimensiones de la imagen en píxeles
    - mask: array 2D - Máscara binaria de la pupila (anular), valores 0 o 1
    - R_out: float - Radio exterior de la pupila en píxeles
    - center: tuple (cx, cy) - Centro de la pupila en píxeles
    - max_terms: int - Número máximo de términos de Zernike a generar (por defecto 23)

    Retorna:
    - base: array 3D - Array de forma (max_terms, height, width) con los polinomios
            ortonormalizados según la convención de Noll. Normalización: sqrt(2(n+1))
            para m≠0, sqrt(n+1) para m=0.
    """
    y, x = np.indices(shape)
    cx, cy = center
    x = x - cx
    y = y - cy
    r = np.sqrt(x**2 + y**2)
    theta = np.arctan2(y, x)

    r /= R_out
    r[mask == 0] = 0
    theta[mask == 0] = 0

    def Z(n, m, r, theta):
        radial = zernike_radial(n, m, r)
        if m == 0:
            return radial
        return radial * (np.cos(m * theta) if m > 0 else np.sin(-m * theta))

    if not 1 <= max_terms <= len(NOLL):
        raise ValueError(f"Se admiten de 1 a {len(NOLL)} términos de Noll")

    base = []
    for n, m in NOLL[:max_terms]:
        Znm = Z(n, m, r, theta)

        # Normalización de Noll en disco completo, no en anillo.
        norm_factor = np.sqrt(2 * (n + 1)) if m != 0 else np.sqrt(n + 1)
        Znm *= norm_factor

        # Aplicar máscara para limitar el dominio
        Znm *= mask
        base.append(Znm)

    return np.array(base)


def fit_zernike(wavefront, mask, R_out, center, max_order=23):
    """Ajusta los coeficientes de Zernike al frente de onda.

    Args:
        wavefront: array 2D con el frente de onda en longitudes de onda (λ)
        mask: array 2D con la máscara binaria de la pupila (valores 0 o 1)
        R_out: radio exterior de la pupila en píxeles
        center: centro de la pupila (x, y) en píxeles
        max_order: orden máximo de los polinomios de Zernike (por defecto 23)

    Returns:
        tuple: (coeficientes, base)
            - coeficientes: array 1D con los coeficientes de Zernike en longitudes de onda (λ)
            - base: array 3D con la base de polinomios de Zernike ortonormalizados

    Nota:
        Los coeficientes están en las mismas unidades que el wavefront de entrada.
        Si el wavefront está en λ, los coeficientes estarán en λ.
    """
    # Validar entradas
    if wavefront is None or mask is None:
        raise ValueError("wavefront y mask no pueden ser None")

    if not np.any(mask):
        raise ValueError("La máscara debe tener al menos un píxel válido")

    if R_out <= 0:
        raise ValueError("R_out debe ser positivo")

    if max_order <= 0:
        raise ValueError("max_order debe ser positivo")

    # Validar que las dimensiones coinciden
    if wavefront.shape != mask.shape:
        raise ValueError(
            f"Las dimensiones del frente de onda {wavefront.shape} no coinciden con la máscara {mask.shape}"
        )

    # Validar que el frente de onda es finito
    if not np.all(np.isfinite(wavefront)):
        raise ValueError("El frente de onda contiene valores no finitos (NaN o Inf)")

    try:
        # Calcular la base de Zernike
        base = zernike_polynomials(wavefront.shape, mask, R_out, center, max_order)

        if base is None or len(base) == 0:
            raise ValueError("No se pudo generar la base de polinomios de Zernike")

        masked_wavefront = wavefront[mask]
        masked_base = base[:, mask]

        # Verificar que tenemos suficientes datos
        if len(masked_wavefront) == 0:
            raise ValueError("No hay datos válidos después de aplicar la máscara")

        if masked_base.shape[1] == 0:
            raise ValueError("La base enmascarada está vacía")

        # Verificar que tenemos más puntos que coeficientes para un ajuste válido
        if masked_base.shape[1] < masked_base.shape[0]:
            raise ValueError(
                f"Insuficientes puntos de datos ({masked_base.shape[1]}) para {masked_base.shape[0]} coeficientes"
            )

        # Mínimos cuadrados para obtener coeficientes
        coeffs, residuals, rank, s = np.linalg.lstsq(
            masked_base.T, masked_wavefront, rcond=None
        )

        # Verificar que el ajuste fue exitoso
        if len(coeffs) != max_order:
            raise ValueError(
                f"Se esperaban {max_order} coeficientes, pero se obtuvieron {len(coeffs)}"
            )

        # Verificar que los coeficientes son finitos
        if not np.all(np.isfinite(coeffs)):
            raise ValueError("Los coeficientes ajustados contienen valores no finitos")

        return coeffs, base

    except np.linalg.LinAlgError as e:
        raise ValueError(f"Error en el ajuste de mínimos cuadrados: {e}")
    except Exception as e:
        raise ValueError(f"Error inesperado en fit_zernike: {e}")


def calculate_rms(coefficients, exclude_piston=True):
    """RMS modal en disco completo con base ortonormal de Noll, en ondas.

    Para pupilas obstruidas usar la desviación espacial del mapa en la máscara.
    """
    return np.linalg.norm(np.asarray(coefficients)[int(exclude_piston):])


def calculate_ptv(wavefront, mask):
    """
    Calcula el Peak-to-Valley (PTV) del frente de onda dentro de la pupila.

    El PTV es la diferencia entre el valor máximo y mínimo del frente de onda
    en la región válida de la pupila.

    Args:
        wavefront: array 2D con el frente de onda en longitudes de onda (λ)
        mask: array 2D con la máscara binaria de la pupila (valores 0 o 1)

    Returns:
        float: valor PTV (Peak-to-Valley) en longitudes de onda (λ)

    Raises:
        ValueError: si wavefront o mask son None, o si no hay píxeles válidos en la máscara

    Nota:
        El PTV se calcula como: PTV = max(wavefront) - min(wavefront)
        Solo se consideran los píxeles dentro de la pupila (mask == 1).
        Las unidades del resultado son las mismas que las del wavefront de entrada.
    """
    if wavefront is None or mask is None:
        raise ValueError("wavefront y mask no pueden ser None")

    if not np.any(mask):
        raise ValueError("La máscara debe tener al menos un píxel válido")

    if wavefront.shape != mask.shape:
        raise ValueError(
            f"Las dimensiones del frente de onda {wavefront.shape} no coinciden con la máscara {mask.shape}"
        )

    # Extraer solo los valores dentro de la pupila
    wavefront_masked = wavefront[mask > 0]

    if len(wavefront_masked) == 0:
        raise ValueError("No hay datos válidos después de aplicar la máscara")

    # Calcular PTV
    ptv = np.max(wavefront_masked) - np.min(wavefront_masked)

    return ptv

