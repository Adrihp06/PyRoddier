"""Numerical audit of Zernike terms, pupil geometry and focal-independent OPD spectra."""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates, shift

from docs.validate_pairs import CASES, FILES, example_frame, filtered, inputs, load_reference, verify
from src.common.utils import load_fits_image
from src.core.extraction import extraction_level, chord_geometry
from src.core.annular import EXCLUDED, NAMES
from src.core.fourier import _pupil, _solve_aligned, reconstruct_fourier

# Read from the original's Valeurs tab, not fit to OPDs. Fixtures only.
LEVELS = {'0027': 890.3, '0012': 891.9, '0033': 1686.5, '0017': 1591.6}


def bands(ref, estimate, mask, radius):
    """Orthonormal DFT; Parseval band contributions in nm on the same pixels."""
    def spectrum(values):
        centered = np.where(mask, values-values[mask].mean(), 0)
        return np.fft.fft2(centered, norm='ortho')/np.sqrt(mask.sum())
    a, b = spectrum(ref), spectrum(estimate)
    f = np.fft.fftfreq(len(ref))*2*radius
    freq = np.hypot(f[:, None], f[None, :])
    for lo, hi in [(0, 4), (4, 12), (12, 32), (32, np.inf)]:
        k = (freq >= lo) & (freq < hi)
        yield (f'{lo}–{hi}' if np.isfinite(hi) else '≥32',
               *[np.linalg.norm(spec[k]) for spec in (a, b, b-a)])


def compare(folder, examples, tables):
    name = folder.name
    verify(folder)
    root = folder/'A'
    wr = load_reference(root/FILES[0], full=root/FILES[1], coefficients=root/FILES[2])
    a, b, params, paths = inputs(name, examples)
    auto = []
    for index, path in enumerate(paths):
        frame = (example_frame(path, index) if name == 'ejemplo'
                 else load_fits_image(path, native=True))
        level = extraction_level(frame)
        auto.append(level)
        (ux, uy), size = chord_geometry(frame, level)
        tables['Extracción'].append([name, path.name, level, ux+1, uy+1, size])
    levels = (475.7, 472.7) if name == 'ejemplo' else tuple(LEVELS[k] for k in name.split('-'))
    native = reconstruct_fourier(a, b, *params)
    automatic = reconstruct_fourier(a, b, *params, levels_adu=auto, chords=True)
    contour = reconstruct_fourier(a, b, *params, levels_adu=levels)
    mask = wr['annular_mask']
    ref = wr['wavefront']*wr['wavelength_nm']
    radius = wr['R_out']
    cx, cy = wr['center']
    y, x = np.indices(mask.shape)
    x, y = x-cx, y-cy
    # Diagnostic only. Do not feed any OPD amplitudes into the inversion.
    start = (len(a)-len(mask))//2
    sl = slice(start, start+len(mask))
    registered = np.zeros_like(a, dtype=bool)
    registered[sl, sl] = mask
    def align(frame):
        offset = np.array([cy, cx])+start-len(a)//2
        return shift(_pupil(frame, .5)[0], offset, order=1)
    forced = _solve_aligned(align(a), align(b), *params, 555, (cx+start, cy+start), radius,
                            radius*wr['obstruction'], registered)
    for method, result in [('Radial', native), ('Contorno ADU', contour), ('Auto 16×16', automatic),
                           ('Geometría OPD', forced)]:
        wave = filtered(result)
        support = result['annular_mask']
        r = result['R_out']
        if result is forced:
            mapped, common = wave[sl, sl], mask
        else:
            xx, yy = result['center']
            coords = [yy+y*r/radius, xx+x*r/radius]
            mapped = map_coordinates(wave, coords, order=1)
            common = mask & (map_coordinates(support.astype(float), coords, order=1) > .999)
        u, v = ref[common], mapped[common]
        err = v-u
        rms = ref[mask].std()
        estimate = wave[support].std()
        tables['Resumen'].append([name, method, rms, estimate, estimate-rms, 100*abs(estimate/rms-1),
                                  np.ptp(ref[mask]), np.ptp(wave[support]), np.sqrt(np.mean(err**2)),
                                  np.corrcoef(u, v)[0, 1], 100*common.sum()/mask.sum()])
        tables['Pupila'].append([name, method, radius, r,
                                 radius*wr['obstruction'], r*result['obstruction'], mask.sum(),
                                 support.sum(), u.std(), v.std(), err.mean(), np.max(abs(err))])
        for band, first, second, difference in bands(ref, mapped, common, radius):
            tables['FFT'].append([name, method, band, first, second, second-first, difference])
    for j in range(22):
        values = [d['zernike_coeffs'][j]*555 for d in (wr, native, contour, automatic, forced)]
        original = values[0]
        entry = [name, j+1, NAMES[j], 'No' if j+1 in EXCLUDED else 'Sí', original]
        for value in values[1:]:
            entry.extend([value, value-original if j else None,
                          100*abs(value/original-1) if j and abs(original) >= 1 else None])
        tables['Zernike'].append(entry)


def report(base, examples, output):
    output.mkdir(exist_ok=True, parents=True)
    tables = {
        'Resumen': [['Caso','Método','RMS WR','RMS Py','Δ RMS','Error %','PV WR','PV Py','RMSE común','r','Cobertura %']],
        'Extracción': [['Caso','FITS','Umbral ADU interno','X (base 1)','Y (base 1)','Radio exterior']],
        'Pupila': [['Caso','Método','R ext WR','R ext Py','R int WR','R int Py','N WR','N Py','RMS común WR','RMS común Py','Sesgo','Máx |Δ|']],
        'FFT': [['Caso','Método','Ciclos/D','WR','Py','Δ amplitud','RMS diferencia compleja']],
        'Zernike': [['Caso','Z','Modo','Activo','WR','Radial','Δ radial','Error %','ADU','Δ ADU','Error ADU %','Auto','Δ auto','Error auto %','Con OPD','Δ OPD','Error OPD %']]}
    for name in CASES:
        compare(base/'datos'/name, examples, tables)
    html = '''<!doctype html><meta charset="utf-8"><title>PyRoddier · Auditoría</title>
<style>body{margin:3%;color:#142b40;font:15px system-ui}p{max-width:90ch;line-height:1.55}table{border-collapse:collapse;font-size:13px;font-variant-numeric:tabular-nums}th,td{padding:7px;text-align:right;white-space:nowrap}th{position:sticky;top:0;background:#134958;color:white}td:first-child,td:nth-child(2){text-align:left}tr:nth-child(odd){background:#edf5f5}h2,a{color:#006950}a{margin-right:15px}@media print{th{position:static}table{font-size:8px}td,th{padding:2px}}</style>
<h1>PyRoddier · Auditoría del motor Fourier</h1>
<a href="#Resumen">Resumen</a><a href="#Extracción">Extracción</a><a href="#Pupila">Pupila</a><a href="#FFT">FFT</a><a href="#Zernike">110 coeficientes</a>
<p>WR: WinRoddier 3.0 a 555 nm. Py: inversión propia. Diferencias Py − WR en nm; error porcentual absoluto. Cada RMS y PV usa su propia máscara. RMSE y correlación usan la intersección interpolada en coordenadas normalizadas, sin ajuste de amplitud. Las filas 0027-0017 y 0033-0012 son cruces, no observaciones nuevas.</p>
<p><b>Auto 16×16:</b> reducción del FITS completo y geometría por cuerdas horizontales. <b>Radial:</b> umbral relativo 0,5. <b>Contorno ADU:</b> nivel leído en WinRoddier por toma: 0027 = 890,3; 0012 = 891,9; 0033 = 1686,5; 0017 = 1591,6; ejemplo = 475,7 / 472,7. No es detección autónoma. <b>Geometría OPD:</b> diagnóstico que usa la máscara final exportada, sus radios, centro y remuestreo. No es la máscara de entrada ni una predicción independiente.</p>'''
    notes = {'Resumen':'Cobertura: porcentaje de los puntos WR usados para calcular RMSE. r es la correlación de Pearson.',
             'Extracción':'Medidas antes del giro y del recorte, sobre los FITS completos. Coordenadas de píxel empezando en 1.',
             'Pupila':'Radios en píxeles de detector; N es el número de muestras nativas. Sesgo y máximo sobre la intersección.',
             'FFT':'FFT 2D de los OPD filtrados en la misma malla y máscara, quitando la media y rellenando el exterior con ceros. Normas por banda en nm, límite superior excluido. La suma cuadrática de las bandas reproduce la desviación espacial. No es la FFT interna del ejecutable.',
             'Zernike':'Coeficientes originales de cada motor antes del filtrado, en sus respectivas bases anulares. Z1 es arbitrario. Se omite el porcentaje por debajo de 1 nm. El OPD filtrado conserva además el residuo de órdenes superiores.'}
    for title, rows in tables.items():
        with (output/(title+'.csv')).open('w', encoding='utf-8-sig', newline='') as stream:
            csv.writer(stream, delimiter=';').writerows(rows)
        html += f'<h2 id="{title}">{title}</h2><p>{notes[title]}</p><table>'
        for index, row in enumerate(rows):
            tag = 'td' if index else 'th'
            html += '<tr>'
            for value in row:
                val = '—' if value is None else f'{value:.4f}' if isinstance(value, float) else str(value)
                html += f'<{tag}>{val}</{tag}>'
            html += '</tr>'
        html += '</table>'
    (output/'Informe.html').write_text(html, encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('base', 'examples', 'output'):
        parser.add_argument(name, type=Path)
    report(**vars(parser.parse_args()))
