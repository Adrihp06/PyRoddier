"""Validate focal products against local arrays captured from the WR3 application.

Each reference directory has original.opd, front.npz, inter.npz, psf1.npz,
psf2.npz. The arrays 'data' in the latter two are raw real/ideal intensities;
front has a 'mask' (1 = active); all arrays have detector row order.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from docs.validate_pairs import CASES, FILES, inputs, example_frame, filtered
from src.common.utils import load_fits_image
from src.core.iterative import reconstruct_iterative
from src.core.reference_optics import reference_psf
from src.core.interferometry import calculate_interferogram
from src.core.winroddier import load_reference


def compare(folder, original, examples):
    root = folder/'A'
    if (original/'original.opd').read_bytes() != (root/FILES[0]).read_bytes():
        raise ValueError(f'OPD de referencia distinto en {folder.name}')
    wr = load_reference(root/FILES[0], full=root/FILES[1], coefficients=root/FILES[2])
    _, _, params, paths = inputs(folder.name, examples)
    frames = [example_frame(path, i) if folder.name == 'ejemplo' else load_fits_image(path, native=True)
              for i, path in enumerate(paths)]
    py = reconstruct_iterative(*frames, *params)
    m = np.load(original/'front.npz')['mask'] == 1
    fringes = np.load(original/'inter.npz')['data'][m]
    real, flat = [np.load(original/f'psf{i}.npz')['data'] for i in (1, 2)]
    for route, q in [('OPD original', wr), ('FITS', py)]:
        valid = q['annular_mask']
        center, radius = q['center'], q['R_out']
        y, x = np.nonzero(valid)
        yy, xx = np.nonzero(m)
        np.testing.assert_array_equal(x-x.min(), xx-xx.min())
        np.testing.assert_array_equal(y-y.min(), yy-yy.min())
        field = filtered(q)/q['wavelength_nm']
        z4 = q['zernike_coeffs'][3]*q['zernike_base'][3]
        sim, peak, n = reference_psf(field, valid, center, radius, z4)
        ideal = reference_psf(field*0, valid, center, radius, 0)[0]
        inter = calculate_interferogram(field, 8, 1, valid, center=center, diameter=2*radius)
        yield [folder.name, route, n, len(sim), len(fringes), real.max()/flat.max(), sim.max()/peak,
               abs(sim-real).max()/real.max(), abs(ideal-flat).max()/flat.max(),
               abs(inter[valid]-fringes).max(), np.sqrt(np.mean((inter[valid]-fringes)**2))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('delivery', 'originals', 'examples', 'csv'):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    rows = [['caso','entrada','FFT','lado_PSF','muestras_interferograma','pico_WR','pico_Py',
             'max_delta_PSF_sobre_pico_WR','max_delta_ideal_sobre_pico_WR',
             'max_delta_interferograma','RMSE_interferograma']]
    for case in CASES:
        rows.extend(compare(args.delivery/'datos'/case, args.originals/case, args.examples))
    with args.csv.open('w', encoding='utf-8-sig', newline='') as file:
        csv.writer(file, lineterminator='\n').writerows(rows)


if __name__ == '__main__':
    main()
