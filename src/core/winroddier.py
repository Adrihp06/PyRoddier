"""Lectura de datos exportados por WinRoddier 3.0, sin interpolar el OPD."""

from pathlib import Path

import numpy as np

from src.core.annular import annular_basis, EXCLUDED, NAMES


def read_coefficients(path):
    """Exportación francesa de 22 términos: índice;etiqueta;nm RMS."""
    lines = Path(path).read_text(encoding='latin1').splitlines()
    rows = [line.split(';') for line in lines if line.strip()]
    if len(rows) != 22 or any(len(row) != 3 or int(row[0]) != i
                             for i, row in enumerate(rows, 1)):
        raise ValueError('Se esperaban los 22 coeficientes de WinRoddier')
    values = np.array([float(row[2].replace(',', '.')) for row in rows])
    if not np.isfinite(values).all():
        raise ValueError('Coeficientes no finitos')
    return values


def read_opd(path):
    """Cabecera λ nm, diámetro mm; filas x mm, y mm, fase en ondas."""
    path = Path(path)
    if path.stat().st_size > 64*1024**2:
        raise ValueError('OPD demasiado grande')
    with path.open(encoding='ascii') as stream:
        wavelength, diameter = map(float, stream.readline().split(','))
        if not np.isfinite([wavelength, diameter]).all() or min(wavelength, diameter) <= 0:
            raise ValueError('Longitud de onda o diámetro OPD no válido')
        data = np.loadtxt(stream, delimiter=',', ndmin=2)
    if data.shape[1] != 3 or len(data) < 23 or not np.isfinite(data).all():
        raise ValueError('Cabecera o muestras OPD no válidas')
    x, y, w = data.T
    x, y = x/(diameter/2), y/(diameter/2)
    if np.hypot(x, y).max() > 1.001:
        raise ValueError('Coordenadas fuera de la pupila')
    return wavelength, diameter, x, y, w


def _grid(x, y):
    # Puede faltar una columna completa. No comprimir los huecos al rasterizar.
    def index(values):
        steps = np.diff(np.unique(values))
        if not len(steps):
            raise ValueError('OPD sin coordenadas suficientes')
        step = np.median(steps)
        q = (values - values.min())/step
        if q.max() >= 1024 or not np.allclose(q, q.round(), atol=1e-5, rtol=0):
            raise ValueError('Malla OPD irregular o demasiado grande')
        return q.round().astype(int), step
    col, dx = index(x)
    row, dy = index(-y)
    if not np.isclose(dx, dy):
        raise ValueError('Los píxeles OPD deben ser cuadrados')
    size = 1 + max(col.max(), row.max())
    mask = np.zeros((size, size), dtype=bool)
    mask[row, col] = True
    if mask.sum() != len(x):
        raise ValueError('Coordenadas OPD duplicadas')
    return mask, row, col


def load_reference(path, *, full=None, coefficients=None):
    """Abrir un OPD suelto o el conjunto predeterminado/completo/TXT.

    Un OPD suelto ya está filtrado: no inventar modos que no contiene.
    En el conjunto completo, el pistón figura en el TXT pero no en full.
    El residuo conserva las frecuencias no descritas por los 22 modos.
    """
    wl, diameter, x, y, w = read_opd(path)
    mask, row, col = _grid(x, y)
    wavefront = np.zeros(mask.shape)
    wavefront[row, col] = w
    # OPD coordinates are in pupil radii. The sampled edges can be incomplete.
    radius = 1/np.median(np.diff(np.unique(x)))
    result = dict(R_out=radius, center=(-x.min()*radius, y.max()*radius),
                  annular_mask=mask, wavefront=wavefront, wavelength_nm=wl,
                  diameter_mm=diameter, engine='WinRoddier 3.0 · OPD')
    if (full is None) != (coefficients is None):
        raise ValueError('Se necesitan el OPD completo y los coeficientes juntos')
    if full is None and coefficients is None:
        return dict(result, zernike_base=wavefront[None], zernike_coeffs=np.ones(1),
                    mode_names=('OPD medido',), excluded=(), aggregate=True)

    wl2, diameter2, u, v, raw = read_opd(full)
    if ((wl2, diameter2) != (wl, diameter) or not np.array_equal(u, x)
            or not np.array_equal(v, y)):
        raise ValueError('Los dos OPD no corresponden a la misma malla')
    coeff = read_coefficients(coefficients) / wl
    r2 = x*x + y*y
    # La diferencia sólo contiene Z2–4, Z7–8 y Z16–17. Su parte radial
    # es Z4 = sqrt(3)*(2r²-1-ε²)/(1-ε²): recuperar ε sin redondear bordes.
    design = np.column_stack((np.ones_like(x), x, y, r2, x*r2, y*r2, x*r2**2, y*r2**2))
    radial = np.linalg.lstsq(design, raw-w, rcond=None)[0][3]
    eps2 = 1-2*np.sqrt(3)*coeff[3]/radial if abs(radial) > 1e-10 else r2.min()
    if not -1e-6 <= eps2 < 1:
        raise ValueError('Desenfoque inconsistente en los OPD')
    basis = annular_basis(x, y, np.sqrt(max(eps2, 0)))
    removed = np.array(EXCLUDED[1:])-1
    if not np.allclose(raw - coeff[removed] @ basis[removed], w, atol=1e-6, rtol=0):
        raise ValueError('Los modos exportados no coinciden con el filtro de WinRoddier')
    residual = raw - coeff[1:] @ basis[1:]
    maps = np.zeros((23, *mask.shape))
    maps[:22, row, col] = basis
    maps[22, row, col] = residual
    return dict(result, zernike_base=maps, zernike_coeffs=np.r_[coeff, 1.],
                mode_names=NAMES[:22]+('Órdenes superiores',), excluded=EXCLUDED,
                aggregate=True, obstruction=float(np.sqrt(max(eps2, 0))))
