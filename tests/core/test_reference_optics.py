from pathlib import Path
import json

import numpy as np
import pytest

from src.core.reference_optics import reference_psf, reference_rgb
from src.core.interferometry import calculate_interferogram
from src.desktop_engine import Session


def test_reference_screen_uses_linear_crop_range():
    raw = np.array([[10., 11., 12., 13., 14.]])
    np.testing.assert_array_equal(reference_rgb(raw), [[[0,0,0], [128,0,0],
                                   [255,128,0], [255,255,128], [255,255,255]]])
    assert not reference_rgb(raw*0).any()


def test_reference_carrier_sign_and_defocus():
    y, x = np.indices((41, 41)) - 20
    m = x*x+y*y <= 400
    plane = 8*x/40
    img = calculate_interferogram(plane, 8, 1, m, center=(20, 20), diameter=40)
    np.testing.assert_array_equal(img, m.astype(float))
    z4 = (x*x+y*y)/400-.5
    w = .1*z4 + x/40
    raw, peak, n = reference_psf(w, m, (20, 20), 20, .1*z4)
    # Independent Fourier implementation; the phase includes a second Z4.
    full = abs(np.fft.fft2(m*np.exp(2j*np.pi*(w+.1*z4)), s=(n,n)))**2/n**4
    ids = np.arange(-19, 21)
    np.testing.assert_allclose(raw/peak, full[np.ix_(ids, ids)]/peak, atol=6e-7)


def test_desktop_t150_reference_products(tmp_path):
    from src.core.accelerator import available
    if not available(280, 2048):
        pytest.skip('T150 integration requires the native accelerator')
    images = Path(__file__).resolve().parents[2]/'images'
    session = Session()
    session.process('intra', path=images/'Intrafocal-0033R.fit')
    session.process('extra', path=images/'Extrafocal-0017R.fit')
    result = session.process('analyze', dict(aperture=1500, focal=12000, pitch=13.5, wavelength=555, binning=1))
    assert result['wr_psf'] and result['fringes'] == 8 and result['intensity'] == 1
    assert result['samples'] == 23301 and result['psf_fft'] == 1024
    folder = Path(session.process('export', path=tmp_path)['folder'])
    assert json.loads((folder/'resultados.json').read_text(encoding='utf-8'))['autor_software'] == 'Adrián Hernández Padrón'
    with np.load(folder/'wavefront.npz') as data:
        psf = data['psf_wr']
        assert psf.shape == (200, 200)
        assert np.unravel_index(psf.argmax(), psf.shape) == (99, 101)
        assert psf.max() == pytest.approx(2.9634785709746744e-5, rel=2e-6)
        assert psf.sum() == pytest.approx(.02163425003022752, rel=2e-6)
        assert data['psf_ideal_wr'][99,99] == pytest.approx(.0004937979620081023, rel=1e-10)
    active = session.process('render', dict(wr_psf=False))
    assert active['rms'] == result['rms'] and active['peak'] != result['peak']
