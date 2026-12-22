"""Run the packaged engine on FITS; compare to WinRoddier 3.0, not to Qt.

Usage and data layout: docs/paridad-2.md. No WinRoddier output is passed to the
engine. Synthetic pairs are image-domain stress tests, not optical simulations.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from astropy.io import fits
from PIL import Image

from docs.validate_pairs import CASES, example_frame, inputs
from src.core.winroddier import load_reference, read_coefficients


# height, width, radius, obstruction, x and y before the imposed detector shifts
SCENES = [(256, 256, 44, .22, 123.4, 127.7), (256, 256, 71, .36, 123.4, 127.7),
          (256, 256, 91, .48, 123.4, 127.7), (257, 321, 62, .30, 146.3, 121.8),
          (512, 512, 111, .40, 219.23, 269.7), (384, 384, 85, 0., 180.7, 197.7),
          (128, 128, 29, .18, 63.3, 61.8), (384, 384, 118, .27, 189.23, 184.7),
          (512, 512, 145, .39, 241.7, 250.7)]


def synthetic(n, folder):
    rng = np.random.default_rng(2026+n)
    h, w, radius, obstruction, cx, cy = SCENES[n]
    for j, side in enumerate(('intra', 'extra')):
        y, x = np.indices((h, w))
        x = (x-cx-3*j)/(radius-j)
        y = (y-cy+4*j)/(radius-j)
        r = np.hypot(x, y)
        mask = (r >= obstruction) & (r <= 1)
        if n < 3:
            data = 450+mask*6500*(1+(-1)**j*(.12*x*y+.08*(x*x-y*y)+.04*x))
            data += rng.normal(0, 7, x.shape)
        else:
            data = 350+mask*3600*(1+.11*j+(-1)**j*(.1*x*y-.14*(x*x-y*y)+.08*x+.05*y))
            data += rng.normal(0, 30, x.shape)
        pixels = np.rint(data if not j else data[::-1, ::-1]).astype('uint16')
        path = folder/(side+'.fit')
        if path.exists():
            np.testing.assert_array_equal(fits.getdata(path), pixels)
        else:
            fits.writeto(path, pixels)
    return (200, 2000, 9) if n < 3 else (900, 7200, 15)


def run(engine, paths, params, work):
    aperture, focal, pitch = params
    requests = [dict(op=op, path=str(p.resolve())) for op, p in zip(('intra', 'extra'), paths)]
    requests.extend([dict(op='analyze', params=dict(aperture=aperture, focal=focal, pitch=pitch,
                                                  wavelength=555, binning=1)),
                     dict(op='export', path=str(work))])
    response = subprocess.run([engine.resolve()], input=''.join(json.dumps(q)+'\n' for q in requests),
                              cwd=work, env=dict(os.environ, PYTHONUTF8='1', OPENBLAS_NUM_THREADS='1'),
                              stdout=subprocess.PIPE, encoding='utf-8', check=True, timeout=180)
    for line in response.stdout.splitlines():
        result = json.loads(line)
        if 'error' in result:
            raise ValueError(result['error'])
    return Path(result['folder'])


def compare(name, output, root, focal, modes):
    py = json.loads((output/'resultados.json').read_text(encoding='utf-8'))
    wr = load_reference(root/'front.opd', full=root/'full.opd', coefficients=root/'coefficients.txt')
    if wr['wavelength_nm'] != py['wavelength_nm'] or wr['diameter_mm'] != py['settings']['aperture']:
        raise ValueError('Escala de referencia diferente')
    ref = wr['wavefront'][wr['annular_mask']]*wr['wavelength_nm']
    z = read_coefficients(root/'coefficients.txt')
    delta_z = np.asarray(py['coeff_nm'])-z
    for i, diff in enumerate(delta_z):
        modes.append([name, i+1, py['active'][i], z[i], py['coeff_nm'][i], diff,
                      abs(100*diff/z[i]) if z[i] else None])
    with np.load(output/'wavefront.npz') as data:
        mask = data['mask']
        def grid(m, center, radius):
            return (np.argwhere(m)[:, ::-1]-center)/radius
        np.testing.assert_allclose(grid(mask, py['center'], py['diameter_px']/2),
                                   grid(wr['annular_mask'], wr['center'], wr['R_out']), rtol=0, atol=1e-10)
        delta = data['waves'][mask]*py['wavelength_nm']-ref
        row = [name, py['version'], len(ref), ref.std(), py['rms'], np.ptp(ref), py['pv'],
               np.sqrt(np.mean(delta**2)), abs(delta).max(), abs(delta_z[0]), abs(delta_z[1:]).max()]
        if not (focal/'original.opd').exists():
            return row+['']*6
        if (focal/'original.opd').read_bytes() != (root/'front.opd').read_bytes():
            raise ValueError('La captura no corresponde al OPD')
        m = np.load(focal/'front.npz')['mask'] == 1
        for original, predicted in zip(np.nonzero(m), np.nonzero(mask)):
            np.testing.assert_array_equal(original-original.min(), predicted-predicted.min())
        fringe_error = abs(np.load(focal/'inter.npz')['data'][m]-data['interferogram'][mask]).max()
        errors = []
        for i, key in enumerate(('psf_wr', 'psf_ideal_wr'), 1):
            original = np.load(focal/f'psf{i}.npz')['data']
            np.testing.assert_equal(original.shape, data[key].shape)
            errors.append(abs(original-data[key]).max()/original.max())
        rgb = np.asarray(Image.open(output/'psf.png').convert('RGB'), dtype=int)
        screen = np.asarray(Image.open(focal/'psf_screen.png').convert('RGB'), dtype=int)
        np.testing.assert_equal(rgb.shape, screen.shape)
        diff = abs(rgb-screen).max(axis=2)
        return row+[*errors, fringe_error, diff.size, np.count_nonzero(diff), diff.max()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('engine', 'workspace', 'output'):
        parser.add_argument(key, type=Path)
    parser.add_argument('--examples', type=Path)
    parser.add_argument('--wine-exe', type=Path)
    args = parser.parse_args()
    rows = [['caso','version','puntos','rms_wr_nm','rms_py_nm','pv_wr_nm','pv_py_nm','rmse_nm',
             'max_opd_nm','delta_abs_z1_nm','max_z2_22_nm','max_psf_rel','max_ideal_rel',
             'max_inter','pixeles_psf','pixeles_distintos','max_delta_rgb']]
    modes = [['caso','Z','activo','WR_nm','Py_nm','delta_nm','error_abs_pct']]
    cases = list(range(len(SCENES))) + (list(CASES) if args.examples else [])
    for case in cases:
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            if isinstance(case, int):
                root = args.workspace/'Paridad20'/str(case)
                root.mkdir(parents=True, exist_ok=True)
                params = synthetic(case, root)
                paths = [root/'intra.fit', root/'extra.fit']
                focal = root/'focal'
                if args.wine_exe:
                    from src.core.wine_reference import run_original
                    run_original(args.wine_exe, *paths, *params, root)
            else:
                root = args.workspace/'Entrega-Roddier'/'datos'/case/'A'
                focal = args.workspace/'Optica'/case
                _, _, params, paths = inputs(case, args.examples)
                if case == 'ejemplo':
                    for i, path in enumerate(paths):
                        fits.writeto(work/path.name, example_frame(path, i))
                    paths = [work/path.name for path in paths]
            output = run(args.engine, paths, params, work)
            rows.append(compare(case, output, root, focal, modes))
    args.output.mkdir(parents=True, exist_ok=True)
    for name, table in [('Compatibilidad', rows), ('Modos', modes)]:
        with (args.output/f'{name}.csv').open('w', encoding='utf-8-sig', newline='') as stream:
            csv.writer(stream, lineterminator='\n').writerows(table)


if __name__ == '__main__':
    main()
