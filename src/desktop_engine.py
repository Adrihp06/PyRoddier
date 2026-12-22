"""Local, stateful scientific engine for PyRoddier Desktop. One JSON request per line."""
import base64
import csv
from datetime import datetime
import io
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image

from src import __author__, __version__
from src.common.utils import load_fits_image, find_center
from src.core.extraction import extraction_level, chord_geometry
from src.core.interferometry import calculate_interferogram
from src.core.iterative import reconstruct_iterative
from src.core.psf import calculate_psf
from src.core.reference_optics import reference_psf, reference_rgb, supports_reference_psf
from src.core.winroddier import load_reference, read_coefficients


FRONT = ['211847', '4348ae', '0a9eb2', '68dba6', 'f1de78', 'f88443', 'cf3156']
FOCUS = ['050915', '2b174a', '772979', 'db435d', 'fe912b', 'fff8bd']


def pixels(field, colors, mask=None):
    rgb = np.array([list(bytes.fromhex(c)) for c in colors])
    levels = np.linspace(0, 1, len(rgb))
    palette = np.stack([np.interp(np.linspace(0, 1, 256), levels, col) for col in rgb.T], 1)
    arr = palette[(np.clip(field, 0, 1)*255).astype(np.uint8)].astype(np.uint8)
    if mask is not None:
        arr[~mask] = (7, 13, 22)
    return Image.fromarray(arr)


def url(image):
    buf = io.BytesIO()
    image.save(buf, format='PNG', compress_level=1)
    return 'data:image/png;base64,'+base64.b64encode(buf.getvalue()).decode('ascii')


def preview(frame, extra):
    oriented = frame[::-1, ::-1] if extra else frame
    try:
        level = extraction_level(frame)
        (cx, cy), radius = chord_geometry(oriented, level)
        half = max(16, int(radius*1.35))
    except ValueError:
        cx, cy = find_center(oriented)
        radius = level = None
        half = 125
    x, y = round(cx), round(cy)
    tile = oriented[max(0, y-half):y+half, max(0, x-half):x+half].astype(float)
    low, high = np.percentile(tile, [.5, 99.9])
    img = pixels((tile-low)/max(1., high-low), ['070d16', 'f2f7ff'])
    img.thumbnail((640, 640))
    return dict(preview=url(img), width=frame.shape[1], height=frame.shape[0], radius=radius,
                level=level, center=[float(cx), float(cy)])


class Session:
    def __init__(self):
        self.frames = {}
        self.files = {}
        self.result = None
        self.settings = {}
        self.reference = None
        self.last = None

    def process(self, op, params=None, path=None):
        params = params or {}
        if op == 'info':
            return dict(author=__author__, version=__version__)
        if op == 'reset':
            self.__init__()
            return {}
        if op in ('intra', 'extra'):
            frame = load_fits_image(path, native=True)
            view = preview(frame, op == 'extra')
            self.frames[op] = frame
            self.files[op] = Path(path).name
            self.result = self.last = None
            return dict(name=self.files[op], **view)
        if op in ('opd', 'analyze'):
            start = time.perf_counter()
            if op == 'opd':
                file = Path(path)
                full, coeff = file.parent/'full.opd', file.parent/'coefficients.txt'
                paired = file.name == 'front.opd' and full.is_file() and coeff.is_file()
                q = load_reference(file, full=full if paired else None,
                                   coefficients=coeff if paired else None)
                self.settings = dict(opd=file.name, aperture=q['diameter_mm'])
            else:
                if len(self.frames) != 2:
                    raise ValueError('Selecciona las dos tomas FITS.')
                aperture, focal, pitch, wavelength, binning = (
                    float(params[k]) for k in ('aperture', 'focal', 'pitch', 'wavelength', 'binning'))
                if not binning.is_integer() or binning < 1:
                    raise ValueError('El binning debe ser entero positivo.')
                q = reconstruct_iterative(self.frames['intra'], self.frames['extra'], aperture,
                                          focal, pitch*binning, wavelength)
                self.settings = dict(params, files=self.files.copy())
            self.reference = None
            self.result = q
            self.last = None
            self.ideal = {}
            self.duration = time.perf_counter()-start
            return self.render({})
        if self.result is None:
            raise ValueError('Primero reconstruye una pareja o abre un OPD.')
        if op == 'render':
            return self.render(params)
        if op == 'compare':
            if len(self.result['zernike_coeffs']) != 23:
                raise ValueError('No hay 22 modos anulares disponibles.')
            self.reference = read_coefficients(path)
            return dict(name=Path(path).name, values=self.reference.tolist())
        if op == 'export' and self.last is not None:
            return self.export(Path(path))
        raise ValueError('Operación no disponible.')

    def render(self, params):
        q = self.result
        c, mask, wl = q['zernike_coeffs'], q['annular_mask'], q['wavelength_nm']
        active = params.get('active', [i+1 not in q['excluded'] for i in range(len(c))])
        if len(active) != len(c) or any(type(v) is not bool for v in active):
            raise ValueError('Selección de modos no válida')
        wave = np.einsum('i,ijk->jk', c*active, q['zernike_base'])
        samples = wave[mask]*wl
        lo, hi = float(samples.min()), float(samples.max())
        diameter = float(q['R_out']*2)
        fringes, intensity = float(params.get('fringes', 8)), float(params.get('intensity', 1))
        horizontal = bool(params.get('horizontal', False))
        inter = calculate_interferogram(wave, fringes, intensity, mask, diameter=diameter,
                                        center=q['center'], horizontal=horizontal)
        can_compare = supports_reference_psf(q['R_out'], q['center'], len(c), q['aggregate'])
        compatible = bool(params.get('wr_psf', True)) and can_compare
        if compatible:
            z4 = c[3]*q['zernike_base'][3]
            raw, ideal_peak, n = reference_psf(wave, mask, q['center'], q['R_out'], z4)
            if True not in self.ideal:
                self.ideal[True] = reference_psf(wave*0, mask, q['center'], q['R_out'], 0)[0]
            ideal_raw = self.ideal[True]
            psf, flat = raw/ideal_peak, ideal_raw/ideal_peak
            extra = dict(psf_wr=raw, psf_ideal_wr=ideal_raw)
        else:
            scale = min(4, max(1, 2048//max(wave.shape)))
            psf, _ = calculate_psf(wave, mask, wl, oversample=scale, ideal_peak=True)
            n = len(psf)
            if False not in self.ideal:
                self.ideal[False] = calculate_psf(wave*0, mask, wl, oversample=scale, ideal_peak=True)[0]
            flat = self.ideal[False]
            extra = {}
        def focus(field):
            db = 10*np.log10(np.maximum(field, 1e-10))
            if compatible:
                return db, Image.fromarray(reference_rgb(field))
            else:
                h, w = field.shape
                ry, rx = max(1, round(16*h/diameter)), max(1, round(16*w/diameter))
                crop = db[max(0,h//2-ry):h//2+ry+1, max(0,w//2-rx):w//2+rx+1]
            return db, pixels(1+crop/50, FOCUS)
        db, psf_image = focus(psf)
        # Tighten only the preview, never crop the arrays used for measurement.
        y, x = np.nonzero(mask)
        margin = max(2, round(.035*diameter))
        box = (max(0, x.min()-margin), max(0, y.min()-margin),
               min(mask.shape[1], x.max()+margin+1), min(mask.shape[0], y.max()+margin+1))
        images = dict(front=pixels((wave*wl-lo)/(hi-lo) if hi > lo else wave*0+.5, FRONT, mask).crop(box),
                      interferogram=pixels(inter, ['000000','ffffff'], mask).crop(box),
                      psf=psf_image, ideal=focus(flat)[1])
        metrics = dict(autor_software=__author__, version=__version__, motor=q['engine'],
                       settings=self.settings, wavelength_nm=wl, elapsed=self.duration,
                       extraction=q.get('extraction'), diameter_px=diameter, center=q['center'],
                       samples=len(samples), obstruction=q.get('obstruction'),
                       active=active, names=list(q['mode_names']), coeff_nm=(c[:-1]*wl).tolist(),
                       rms=float(samples.std()), pv=hi-lo, lo=lo, hi=hi, peak=float(psf.max()),
                       wr_psf=compatible, wr_available=can_compare, psf_fft=n, psf_display='linear_minmax' if compatible else 'db_ideal', psf_z4_extra_nm=float(c[3]*wl) if compatible else 0.,
                       fringes=fringes, intensity=intensity, horizontal=horizontal)
        self.last = metrics, images, dict(waves=wave, mask=mask, wavelength_nm=wl,
                                        interferogram=inter, psf_db=db, **extra)
        return dict(metrics, **{key:url(image) for key,image in images.items()})

    def export(self, base):
        metrics, images, arrays = self.last
        root = base/datetime.now().strftime('PyRoddier-%Y%m%d-%H%M%S-%f')
        root.mkdir()
        for name, image in images.items():
            image.save(root/(name+'.png'))
        np.savez_compressed(root/'wavefront.npz', **arrays)
        (root/'resultados.json').write_text(json.dumps(metrics, ensure_ascii=False,
                                            allow_nan=False, indent=2), encoding='utf-8')
        if metrics['coeff_nm']:
            with (root/'zernike.csv').open('w', encoding='utf-8-sig', newline='') as file:
                writer = csv.writer(file)
                header = ['modo', 'nombre', 'activo', 'ondas', 'nm']
                if self.reference is not None:
                    header.extend(['winroddier_nm', 'delta_nm', 'error_absoluto_nm', 'error_absoluto_pct'])
                writer.writerow(header)
                for i, nm in enumerate(metrics['coeff_nm']):
                    row = [i+1, metrics['names'][i], int(metrics['active'][i]),
                           nm/metrics['wavelength_nm'], nm]
                    if self.reference is not None:
                        reference = self.reference[i]
                        delta = nm-reference
                        row.extend([reference, delta, abs(delta), abs(100*delta/reference) if reference else None])
                    writer.writerow(row)
        return dict(folder=str(root))


def main():
    session = Session()
    for line in sys.stdin:
        try:
            result = session.process(**json.loads(line))
            response = json.dumps(result, allow_nan=False)
        except Exception as exc:
            response = json.dumps({'error':str(exc) or 'Error en el cálculo'})
        print(response, flush=True)


if __name__ == '__main__':
    main()
