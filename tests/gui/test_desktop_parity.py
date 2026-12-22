"""Exercise the two clients independently, including FITS orientation and NPZ export.

Set PYRODDIER_ENGINE to an installed executable for the packaging audit and
PYRODDIER_EXTENDED=1 for all four full-sized T150 combinations and extra seeds.
"""
import base64
import io
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
from astropy.io import fits
from PIL import Image
from PyQt5.QtWidgets import QApplication

from src import __version__
from src.gui.main_window import FitsViewer
from src.gui.workers import RoddierWorkerThread
from src.gui.dialogs.roddiertestresults import RoddierTestResultsWindow


ROOT = Path(__file__).resolve().parents[2]
EXTENDED = os.environ.get('PYRODDIER_EXTENDED') == '1'


@pytest.fixture(scope='module')
def desktop():
    binary = os.environ.get('PYRODDIER_ENGINE')
    command = [binary] if binary else [sys.executable, '-u', '-m', 'src.desktop_engine']
    process = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               text=True, encoding='utf-8', env=dict(os.environ, PYTHONUTF8='1',
                                                                    OPENBLAS_NUM_THREADS='1'))

    def send(op, **kwargs):
        process.stdin.write(json.dumps(dict(op=op, **kwargs))+'\n')
        process.stdin.flush()
        result = json.loads(process.stdout.readline())
        assert 'error' not in result, result.get('error')
        return result

    try:
        assert send('info')['version'] == __version__
        yield send
    finally:
        process.stdin.close()
        process.wait(timeout=15)


def synthetic(seed, tmp_path):
    rng = np.random.default_rng(seed)
    radius = [19, 32, 43, 52, 66, 75][seed % 6]
    obstruction = [0, .15, .31, .45, .55][seed % 5]
    dtype = [np.uint16, np.int16, np.float32, np.float64][seed % 4]
    paths = []
    for i, sign in enumerate([1, -1]):
        h = 2*radius+35+i*4
        w = h+17+i
        y, x = np.indices((h, w))
        x = (x-w/2+rng.uniform(-6, 6))/(radius+i)
        y = (y-h/2+rng.uniform(-6, 6))/(radius+i)
        r = np.hypot(x, y)
        mask = (r < 1) & (r >= obstruction)
        signal = 1100*(1+sign*(.09*x*y+.12*(x*x-y*y)+.03*x))
        data = (95+mask*signal+rng.normal(0, seed % 9, r.shape)).astype(dtype)
        path = tmp_path/f'prueba óptica {i}.fit'
        fits.writeto(path, data if not i else data[::-1, ::-1])
        paths.append(path)
    return paths


def compare(window, result, desktop, tmp_path):
    exported = Path(desktop('export', path=str(tmp_path))['folder'])
    mask = window.annular_mask
    wl = window.wavelength_nm
    samples = window._active_map()[mask]*wl
    assert result['samples'] == len(samples)
    assert result['active'] == [cb.isChecked() for cb in window.zernike_checks]
    np.testing.assert_array_equal(result['coeff_nm'], window.zernike_coeffs[:22]*wl)
    np.testing.assert_array_equal([result['rms'], result['pv'], result['peak']],
                                  [samples.std(), np.ptp(samples), window.peak_ratio])
    with np.load(exported/'wavefront.npz') as data:
        np.testing.assert_array_equal(data['mask'], mask)
        np.testing.assert_array_equal(data['waves'], window._active_map())
        np.testing.assert_array_equal(data['interferogram'], window._interferogram_im.get_array())
        np.testing.assert_array_equal(data['psf_db'], window._actual_db)
    if result['wr_psf']:
        for ideal, key in [(False, 'psf'), (True, 'ideal')]:
            window.psf_ideal.setChecked(ideal)
            with Image.open(io.BytesIO(base64.b64decode(result[key].split(',')[1]))) as image:
                np.testing.assert_array_equal(np.asarray(image), window._psf_im.get_array())
        window.psf_ideal.setChecked(False)


CASES = list(range(24 if EXTENDED else 3))
if EXTENDED:
    CASES += [(i, j) for i in ('0027', '0033') for j in ('0012', '0017')]


@pytest.mark.parametrize('case', CASES)
def test_qt_desktop(case, desktop, tmp_path):
    app = QApplication.instance() or QApplication([])
    if isinstance(case, tuple):
        paths = [ROOT/'images'/f'Intrafocal-{case[0]}R.fit', ROOT/'images'/f'Extrafocal-{case[1]}R.fit']
        d, f, pitch, wl, binning = 1500, 12000, 13.5, 555, 1
    else:
        paths = synthetic(case, tmp_path)
        d, f, pitch = 200+case*10, 2000+case*40, 4.65+case/10
        wl, binning = [450, 555, 656.3, 850][case % 4], 1+case % 3
    desktop('reset')
    qt = FitsViewer()
    try:
        for side, path in zip(('intra', 'extra'), paths):
            qt.process_and_display_image(str(path), side == 'intra')
            desktop(side, path=str(path))
        telescope = dict(apertura=d, focal=f, tamano_pixel=pitch, binning=f'{binning}x{binning}')
        worker = RoddierWorkerThread(qt.intra_image_data, qt.extra_image_data[::-1, ::-1], telescope,
                                     dict(engine='iterative', wavelength_nm=wl))
        results, errors = [], []
        worker.finished.connect(results.append)
        worker.error.connect(errors.append)
        worker.run()
        assert not errors, errors
        qt._telescope_params = telescope
        qt._interferogram_params = dict(fringes=8, reference_frequency=1, reference_intensity=1)
        qt._on_roddier_finished(results[0])
        window = qt.findChild(RoddierTestResultsWindow)
        result = desktop('analyze', params=dict(aperture=d, focal=f, pitch=pitch, binning=binning, wavelength=wl))
        compare(window, result, desktop, tmp_path)
        # Include Z4, exclude the residual, change reference beam and orientation.
        active = result['active'].copy()
        active[3], active[-1] = True, False
        window.interferogram_params.update(fringes=5, reference_intensity=.4, horizontal=True)
        for cb, flag in zip(window.zernike_checks, active):
            cb.blockSignals(True)
            cb.setChecked(flag)
            cb.blockSignals(False)
        window._on_checkbox_changed()
        params = dict(active=active, fringes=5, intensity=.4, horizontal=True)
        compare(window, desktop('render', params=params), desktop, tmp_path)
        window.psf_reference.setChecked(False)
        compare(window, desktop('render', params=dict(params, wr_psf=False)), desktop, tmp_path)
    finally:
        qt.close()
        qt.deleteLater()
        app.processEvents()
