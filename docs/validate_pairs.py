"""Compare two executions per case and independently reconstruct all five inputs."""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

from docs.compare_opd import ROOT, crop, filtered
from docs.verify_exports import FILES, verify
from src.common.utils import calculate_center_of_mass
from src.core.fourier import reconstruct_fourier
from src.core.winroddier import load_reference, read_opd


CASES = ('0027-0012', '0033-0017', '0027-0017', '0033-0012', 'ejemplo')


def example_frame(path, extra):
    # The original AstroSurf samples have control bytes within FITS cards.
    # Read only these specific 16-bit, unscaled arrays, never arbitrary FITS.
    width, height, digest = (
        (163, 168, 'e11268435e2b89c50447e299b6449920fc8849b76aa262c4225b68ae8529b4c6')
        if extra else (165, 164, '637fd62ee862c1ce0e6e73a971994ce4733f60a91bb849b312ccbe7332c21dbb'))
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f'No es el ejemplo original: {path}')
    return np.frombuffer(raw, dtype='>i2', count=width*height, offset=5760).reshape(height, width)


def example(path, extra):
    frame = example_frame(path, extra)
    if extra:
        frame = frame[::-1, ::-1]
    y, x = calculate_center_of_mass(frame)
    return np.pad(frame, 125, constant_values=np.median(frame[0]))[y:y+250, x:x+250]


def compare_case(folder, examples):
    row = verify(folder)
    ref = folder/'A'
    data = load_reference(ref/FILES[0], full=ref/FILES[1], coefficients=ref/FILES[2])
    wavelength, diameter, x, y, w = read_opd(ref/FILES[0])
    a, b, params, paths = inputs(folder.name, examples)
    if diameter != params[0] or wavelength != 555:
        raise ValueError('Cabecera OPD incompatible')
    return metrics(row, data, a, b, params, paths, wavelength, diameter, x, y, w)


def inputs(name, examples):
    if name == 'ejemplo':
        paths = (examples/'intra.fit', examples/'extra.fit')
        a, b = example(paths[0], False), example(paths[1], True)
        params = (200, 2000, 13.6)
    else:
        i, e = name.split('-')
        paths = (ROOT/f'images/Intrafocal-{i}R.fit', ROOT/f'images/Extrafocal-{e}R.fit')
        a, b = crop(paths[0]), crop(paths[1], True)
        params = (1500, 12000, 13.5)
    return a, b, params, paths


def metrics(row, data, a, b, params, paths, wavelength, diameter, x, y, w):
    native = reconstruct_fourier(a, b, *params, threshold=.5, wavelength=wavelength)
    estimate = filtered(native)
    cx, cy = native['center']
    coords = [cy-y*native['R_out'], cx+x*native['R_out']]
    valid = map_coordinates(native['annular_mask'].astype(float), coords, order=1) > .999
    z = map_coordinates(estimate, coords, order=1)[valid]
    target = w[valid]*wavelength
    row.update(error_filtro_max_nm=np.max(np.abs(filtered(data)-data['wavefront']*wavelength)),
               rms_fourier_nm=estimate[native['annular_mask']].std(), cobertura=valid.mean(),
               rms_comun_wr_nm=target.std(), rms_comun_fourier_nm=z.std(),
               rmse_comun_nm=np.sqrt(np.mean((target-z)**2)), r=np.corrcoef(z, target)[0, 1],
               diametro_mm=diameter, focal_mm=params[1], pixel_um=params[2], lambda_nm=wavelength,
               sha256_intra=hashlib.sha256(paths[0].read_bytes()).hexdigest(),
               sha256_extra=hashlib.sha256(paths[1].read_bytes()).hexdigest())
    return row


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path, help='Directorio de entrega con datos/<caso>/{A,B}')
    parser.add_argument('examples', type=Path, help='Carpeta con intra.fit y extra.fit de AstroSurf')
    args = parser.parse_args()
    rows = [compare_case(args.folder/'datos'/name, args.examples) for name in CASES]
    with (args.folder/'comparacion.csv').open('w', newline='', encoding='utf-8') as output:
        writer = csv.DictWriter(output, fieldnames=rows[0], delimiter=';')
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print(f"{r['caso']}: WR {r['rms_nm']:.4f}, Fourier {r['rms_fourier_nm']:.4f}, "
              f"RMSE {r['rmse_comun_nm']:.2f} nm, r={r['r']:.4f}, cobertura {r['cobertura']:.2%}")
