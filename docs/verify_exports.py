"""Verify paired WinRoddier exports with Python 3 alone. No Wine or GUI required."""
import argparse
import csv
import hashlib
import math
from pathlib import Path
import statistics


FILES = ('front.opd', 'full.opd', 'coefficients.txt')


def verify(folder):
    hashes = []
    for name in FILES:
        a, b = [(folder/run/name).read_bytes() for run in ('A', 'B')]
        if a != b:
            raise ValueError(f'{folder.name}: diferencia en {name}')
        hashes.append(hashlib.sha256(a).hexdigest())
    with (folder/'A'/FILES[2]).open(encoding='latin1') as stream:
        rows = list(csv.reader(stream, delimiter=';'))
    if len(rows) != 22 or any(len(row) != 3 or int(row[0]) != j or
                              not math.isfinite(float(row[2].replace(',', '.')))
                              for j, row in enumerate(rows, 1)):
        raise ValueError(f'{folder.name}: tabla de coeficientes incorrecta')
    grid = None
    result = dict(caso=folder.name)
    for name in FILES[:2]:
        with (folder/'A'/name).open(encoding='ascii') as stream:
            data = csv.reader(stream)
            wavelength, diameter = map(float, next(data))
            points = [tuple(map(float, row)) for row in data]
        xy = [(x, y) for x, y, _ in points]
        if (not points or len(set(xy)) != len(points) or
                not all(math.isfinite(v) for row in points for v in row) or
                not (0 < wavelength < math.inf and 0 < diameter < math.inf)):
            raise ValueError(f'{folder.name}: OPD no válido')
        current = wavelength, diameter, xy
        if grid is not None and current != grid:
            raise ValueError(f'{folder.name}: mallas incompatibles')
        grid = current
        nm = [w*wavelength for _, _, w in points]
        if name == 'front.opd':
            result.update(muestras=len(points), rms_nm=statistics.pstdev(nm),
                          pv_nm=max(nm)-min(nm))
        else:
            result['rms_sin_piston_nm'] = statistics.pstdev(nm)
    result.update(zip(FILES, hashes))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path, nargs='?', default=Path(__file__).parent/'datos')
    args = parser.parse_args()
    cases = sorted(p for p in args.folder.iterdir() if p.is_dir())
    if not cases:
        parser.error('No hay casos de prueba')
    for case in cases:
        r = verify(case)
        print(f"{case.name}: 3/3 idénticos · {r['muestras']} muestras · "
              f"RMS {r['rms_nm']:.4f} nm · PV {r['pv_nm']:.4f} nm")


if __name__ == '__main__':
    main()
