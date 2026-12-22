"""Polinomios anulares RMS y orden cos/sen de WinRoddier 3."""

import numpy as np

from src.core.zernike import NOLL, ZERN_NAMES

# Orden por grado radial y |m|, coseno antes que seno. El signo de y es
# cartesiano en OPD (la primera fila del detector es la superior).
ORDER = tuple(sorted(NOLL, key=lambda mode: (mode[0], abs(mode[1]), -mode[1])))
NAMES = tuple(ZERN_NAMES[NOLL.index(mode)] for mode in ORDER)
# En el ejecutable 3.0 se desmarcan también las dos comas secundarias.
EXCLUDED = (1, 2, 3, 4, 7, 8, 16, 17)  # índices a partir de uno


def annular_basis(x, y, obstruction, terms=22):
    """Base de Mahajan en coordenadas normalizadas al radio exterior.

    Para cada frecuencia azimutal m, ortonormalizar r^(m+2j) usando la
    integral analítica sobre el anillo, no los píxeles de la máscara. El
    coeficiente principal positivo fija el signo. Válida también en disco.
    """
    if not 0 <= obstruction < 1 or not 1 <= terms <= len(ORDER):
        raise ValueError('Obstrucción o número de modos no válido')
    z = np.asarray(x, dtype=float) + 1j*np.asarray(y, dtype=float)
    rho2 = z.real**2 + z.imag**2
    result = np.empty((terms, *rho2.shape))
    for m in sorted({abs(freq) for _, freq in ORDER[:terms]}):
        indices = [(i, n, freq) for i, (n, freq) in enumerate(ORDER[:terms]) if abs(freq) == m]
        j = np.arange(1 + (indices[-1][1] - m)//2)
        exponent = m + j[:, None] + j + 1
        gram = (1 - obstruction**(2*exponent)) / (exponent*(1 - obstruction**2))
        lower = np.linalg.cholesky(gram)
        polynomials = np.linalg.solve(lower, np.eye(len(j)))
        angular = z**m * (np.sqrt(2) if m else 1)
        for i, n, freq in indices:
            radial = np.polynomial.polynomial.polyval(rho2, polynomials[(n-m)//2])
            result[i] = radial * (angular.imag if freq < 0 else angular.real)
    return result
