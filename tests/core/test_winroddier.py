from pathlib import Path

import numpy as np
import pytest

from src.core.annular import annular_basis, EXCLUDED, ORDER
from src.core.fourier import reconstruct_fourier, solve_pupil
from src.core.winroddier import load_reference, read_opd
from tests.core.test_curvature_physics import ray_images


def test_mahajan_normalization_and_order():
    # Gauss-Legendre on r² and uniform azimuth: integrate over area, not radius.
    eps = .43
    q, weights = np.polynomial.legendre.leggauss(12)
    r = np.sqrt(eps**2 + (q+1)/2*(1-eps**2))[:, None]
    theta = np.arange(32)*2*np.pi/32
    x, y = r*np.cos(theta), r*np.sin(theta)
    basis = annular_basis(x, y, eps, 28)
    assert ORDER[4:8] == ((2, 2), (2, -2), (3, 1), (3, -1))
    np.testing.assert_allclose(basis[1], 2*x/np.sqrt(1+eps**2), atol=1e-12)
    np.testing.assert_allclose(basis[3], np.sqrt(3)*(2*r**2-1-eps**2)/(1-eps**2)+0*x, atol=1e-12)
    flat = (basis*np.sqrt(weights[:, None]/64)).reshape(28, -1)
    np.testing.assert_allclose(flat @ flat.T, np.eye(28), atol=1e-10)


def test_opd_filter_keeps_residual_and_orientation(tmp_path):
    y, x = np.indices((41, 41)) - 20
    r = np.hypot(x, y)
    mask = (r < 20) & (r > 9)
    x, y = x[mask]/20, y[mask]/20
    basis = annular_basis(x, y, .45)
    coeff = np.linspace(-75, 110, 22)
    residual = np.sin(33*x)*np.cos(21*y)
    raw = coeff[1:] @ basis[1:] + residual
    dropped = np.array(EXCLUDED[1:])-1
    front = raw - coeff[dropped] @ basis[dropped]
    for name, nm in [('front', front), ('full', raw)]:
        np.savetxt(tmp_path/f'{name}.opd', np.column_stack((x*750, y*750, nm/555)),
                   header='555,1500', delimiter=',', comments='')
    txt = tmp_path/'coefficients.txt'
    txt.write_text(''.join(f'{i+1};Défocalisation;{c}\n' for i, c in enumerate(coeff)), encoding='latin1')
    result = load_reference(tmp_path/'front.opd', full=tmp_path/'full.opd', coefficients=txt)
    assert result['obstruction'] == pytest.approx(.45)
    assert result['annular_mask'].sum() == len(front)
    np.testing.assert_allclose(result['wavefront'][0, 19], front[(y == .95) & (x == 0)][0]/555)
    terms = result['zernike_coeffs'].copy()
    terms[np.array(EXCLUDED)-1] = 0
    np.testing.assert_allclose(np.einsum('i,ijk->jk', terms, result['zernike_base']),
                               result['wavefront'], atol=1e-12)
    single = load_reference(tmp_path/'front.opd')
    np.testing.assert_array_equal(single['wavefront'], result['wavefront'])
    with pytest.raises(ValueError):
        load_reference(tmp_path/'front.opd', full=tmp_path/'front.opd', coefficients=txt)


@pytest.mark.parametrize('bad', ['555,0\n', '555,1500\n1,2,nan\n', 'not an OPD'])
def test_invalid_opd(tmp_path, bad):
    path = tmp_path/'bad.opd'
    path.write_text(bad)
    with pytest.raises(ValueError):
        read_opd(path)


@pytest.mark.parametrize('eps', [0, .5])
def test_fourier_astigmatism(eps):
    intra, rotated, pitch = ray_images(70, eps, (0, 0, .25))
    data = reconstruct_fourier(intra, rotated, 1500, 12000, pitch)
    # OPD uses opposite sign to the geometric model; convert disk RMS to annular RMS.
    expected = -.25*np.sqrt(1+eps**2+eps**4)
    assert data['zernike_coeffs'][4] == pytest.approx(expected, abs=.008)
    assert abs(data['zernike_coeffs'][5]) < .001
    np.testing.assert_allclose(solve_pupil(np.zeros_like(intra), data['annular_mask']), 0)


def test_private_driver_rejects_other_executables(tmp_path, monkeypatch):
    from src.core import wine_reference
    monkeypatch.setattr(wine_reference.sys, 'platform', 'linux')
    monkeypatch.setattr(wine_reference.shutil, 'which', lambda tool: tool)
    exe = tmp_path/'not_winroddier.exe'
    exe.write_bytes(b'not an executable')
    with pytest.raises(ValueError, match='versión oficial'):
        wine_reference.run_original(exe, Path('a'), Path('b'), 1500, 12000, 13.5, tmp_path/'out')
