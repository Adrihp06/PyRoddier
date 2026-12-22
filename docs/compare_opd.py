"""Comparación numérica, independiente de paletas y de la numeración del TFM."""

import argparse
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from scipy.ndimage import map_coordinates

from src.common.utils import calculate_center_of_mass, load_fits_image
from src.core.annular import EXCLUDED, NAMES
from src.core.fourier import reconstruct_fourier
from src.core.winroddier import load_reference, read_opd


ROOT = Path(__file__).resolve().parents[1]
PAIRS = (('0027', '0012'), ('0033', '0017'))


def crop(path, rotate=False):
    frame = load_fits_image(path, native=True)
    if rotate:
        frame = frame[::-1, ::-1]
    y, x = calculate_center_of_mass(frame)
    return frame[y-125:y+125, x-125:x+125].copy()


def filtered(result):
    coeff = result['zernike_coeffs'].copy()
    coeff[np.array(EXCLUDED)-1] = 0
    return np.einsum('i,ijk->jk', coeff, result['zernike_base']) * result['wavelength_nm']


def compare(directory, i, e):
    front = directory/'front.opd'
    result = load_reference(front, full=directory/'full.opd', coefficients=directory/'coefficients.txt')
    wavelength, diameter, x, y, waves = read_opd(front)
    if diameter != 1500 or wavelength != 555:
        raise ValueError('Esta comparación requiere los parámetros T150 a 555 nm')
    mask = result['annular_mask']
    measured = result['wavefront'] * wavelength
    check = filtered(result)
    np.testing.assert_allclose(check[mask], measured[mask], rtol=0, atol=1e-5)
    print(f'{i}/{e} · {mask.sum()} muestras · RMS {measured[mask].std():.4f} nm · '
          f'PV {np.ptp(measured[mask]):.4f} nm · error máx. al reaplicar el filtro '
          f'{np.abs(check-measured).max():.3g} nm')
    native = reconstruct_fourier(crop(ROOT/f'images/Intrafocal-{i}R.fit'),
                                 crop(ROOT/f'images/Extrafocal-{e}R.fit', True),
                                 1500, 12000, 13.5, .5, wavelength)
    estimate = filtered(native)
    cx, cy = native['center']
    radius = native['R_out']
    coords = [cy-y*radius, cx+x*radius]
    valid = map_coordinates(native['annular_mask'].astype(float), coords, order=1) > .999
    sampled = map_coordinates(estimate, coords, order=1)
    residual = sampled - waves*wavelength
    rmse = np.sqrt(np.mean(residual[valid]**2))
    corr = np.corrcoef(sampled[valid], waves[valid])[0, 1]
    print(f'  Fourier · RMS {estimate[native["annular_mask"]].std():.4f} nm · '
          f'cobertura {valid.mean():.2%} · r {corr:.4f} · RMSE {rmse:.2f} nm')
    print(f'  RMS en puntos comunes · WinRoddier {(waves[valid]*wavelength).std():.2f} nm · '
          f'Fourier {sampled[valid].std():.2f} nm')
    # Project both maps onto exactly the same sampled columns, independently
    # of each solver's native mask and polynomial normalization.
    from src.core.annular import annular_basis
    basis = annular_basis(x[valid], y[valid], result['obstruction'])
    columns = basis[[0, 4, 5, 8, 9]].T
    delta = residual[valid]
    fit = columns @ np.linalg.lstsq(columns, delta, rcond=None)[0]
    print(f'  Fracción de la varianza del error común explicada por '
          f'astigmatismo y trébol: {1-(delta-fit).var()/delta.var():.2%}')
    # The independent solver uses a different piston gauge. Preserve the
    # raw values, but do not treat Z1 as a measurable aberration.
    with (directory/'comparacion_modos.csv').open('w', encoding='utf-8') as output:
        print('j;nombre;activo;WinRoddier_nm;Fourier_nm;diferencia_nm', file=output)
        for j, name in enumerate(NAMES[:22], 1):
            ref = result['zernike_coeffs'][j-1]*wavelength
            estimate_nm = native['zernike_coeffs'][j-1]*wavelength
            print(j, name, int(j not in EXCLUDED), ref, estimate_nm,
                  estimate_nm-ref if j != 1 else '', sep=';', file=output)
    # OPD rows are not necessarily in raster order. Use the same grid as the reader.
    from src.core.winroddier import _grid
    _, rows, cols = _grid(x, y)
    mapped = np.full(mask.shape, np.nan)
    mapped[rows[valid], cols[valid]] = sampled[valid]
    return np.where(mask, measured, np.nan), mapped, rmse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('references', type=Path, help='Carpeta con 0027-0012 y 0033-0017')
    root = parser.parse_args().references
    fig = Figure(figsize=(11, 7), facecolor='#0b1321')
    axes = fig.subplots(2, 3)
    fig.suptitle('T150   /   Frente de onda en nanómetros', color='white', fontsize=17)
    for row, (i, e) in zip(axes, PAIRS):
        data, model, err = compare(root/f'{i}-{e}', i, e)
        for ax, values, label in zip(row, (data, model, model-data),
                                     (f'WinRoddier 3.0  ·  {i}/{e}', 'Fourier experimental',
                                      f'Diferencia  ·  RMSE {err:.1f} nm')):
            ax.set_title(label, color='white', fontsize=11)
            im = ax.imshow(values, vmin=-2000, vmax=2000, cmap='RdBu_r', interpolation='nearest')
            ax.axis('off')
    fig.subplots_adjust(left=.03, bottom=.08, top=.88, right=.9, hspace=.23, wspace=.06)
    bar = fig.colorbar(im, cax=fig.add_axes((.91, .13, .015, .70)))
    bar.ax.tick_params(colors='white')
    fig.text(.5, .028, 'Misma escala y orientación. Sin ajustar amplitud. Comparación en la pupila común.',
             color='#b6cadd', ha='center')
    fig.savefig(root/'comparacion.png', dpi=140)


if __name__ == '__main__':
    main()
