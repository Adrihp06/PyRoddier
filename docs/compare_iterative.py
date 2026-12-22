"""Compare independent reconstruction to the original exports, without interpolation."""
import argparse
import csv
from pathlib import Path

import numpy as np

from docs.audit_fourier import bands
from docs.validate_pairs import CASES, FILES, example_frame, filtered, inputs, load_reference, verify
from src.common.utils import load_fits_image
from src.core.annular import EXCLUDED, NAMES
from src.core.iterative import reconstruct_iterative
from src.core.winroddier import read_coefficients


def compare(folder, examples, tables):
    name = folder.name
    _, _, params, paths = inputs(name, examples)
    frames = [example_frame(path, i) if name == 'ejemplo' else load_fits_image(path, native=True)
              for i, path in enumerate(paths)]
    py = reconstruct_iterative(*frames, *params)
    verify(folder)
    root = folder/'A'
    wr = load_reference(root/FILES[0], full=root/FILES[1], coefficients=root/FILES[2])
    original = read_coefficients(root/FILES[2])
    predicted = py['zernike_coeffs'][:22]*py['wavelength_nm']
    errors = abs(predicted-original)
    active = np.array([i not in EXCLUDED for i in range(1, 23)])
    for i, (ref, val) in enumerate(zip(original, predicted)):
        tables['Zernike'].append([name, f'Z{i+1}', NAMES[i], 'Sí' if active[i] else 'No',
                                  ref, val, val-ref, errors[i], 100*errors[i]/abs(ref) if ref else None])
    mask = wr['annular_mask']
    for result in (wr, py):
        y, x = np.nonzero(result['annular_mask'])
        coords = (np.column_stack([x, y])-result['center'])/result['R_out']
        if result is wr:
            grid = coords
        elif grid.shape != coords.shape or not np.allclose(grid, coords, rtol=0, atol=1e-10):
            raise ValueError(f'{name}: no coinciden las coordenadas de la pupila')
    ref = wr['wavefront']*wr['wavelength_nm']
    wave = np.zeros_like(ref)
    wave[mask] = filtered(py)[py['annular_mask']]
    delta = (wave-ref)[mask]
    worst = np.argmax(errors[1:])+1
    tables['Resumen'].append([name, len(delta), ref[mask].std(), wave[mask].std(),
                              np.sqrt(np.mean(delta**2)), abs(delta).max(), errors[0],
                              f'Z{worst+1}', errors[worst], errors[active].max(),
                              np.sqrt(np.mean(errors[active]**2))])
    for band in bands(ref, wave, mask, wr['R_out']):
        tables['Frecuencias'].append([name, *band])
    print(tables['Resumen'][-1], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ('delivery', 'examples', 'output'):
        parser.add_argument(argument, type=Path)
    args = parser.parse_args()
    tables = {
        'Resumen': [['Caso', 'Puntos', 'RMS WR (nm)', 'RMS Py (nm)', 'RMSE OPD (nm)',
                     'Máx. |ΔOPD| (nm)', '|ΔZ1| (nm)', 'Peor Z2–22', 'Máx. Z2–22 (nm)',
                     'Máx. activos (nm)', 'RMSE activos (nm)']],
        'Zernike': [['Caso', 'Modo', 'Aberración', 'Activo', 'WinRoddier (nm)', 'PyRoddier (nm)',
                     'Py − WR (nm)', '|Δ| (nm)', 'Error absoluto (%)']],
        'Frecuencias': [['Caso', 'Ciclos/diámetro', 'WR (nm)', 'Py (nm)', 'Error de banda (nm)']],
    }
    for name in CASES:
        compare(args.delivery/'datos'/name, args.examples, tables)
    args.output.mkdir(parents=True, exist_ok=True)
    for title, rows in tables.items():
        with (args.output/f'{title}.csv').open('w', newline='', encoding='utf-8-sig') as file:
            csv.writer(file, lineterminator='\n').writerows(rows)


if __name__ == '__main__':
    main()
