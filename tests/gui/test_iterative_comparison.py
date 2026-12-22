import numpy as np
import pytest
from PyQt5.QtWidgets import QApplication, QDialog, QFileDialog, QTableWidget

from src.core.iterative import reconstruct_iterative
from src.core.legacy_fft import spectral_inverse
from src.gui.dialogs.roddiertestresults import RoddierTestResultsWindow
from src.gui.main_window import FitsViewer


def test_transform_orientation():
    rng = np.random.default_rng(42)
    source = rng.normal(size=(128, 128))
    k = np.fft.fftfreq(128)**2
    kernel = 1/(1+k[:, None]+k)
    expected = np.fft.ifft2(np.fft.fft2(source)*kernel).real
    np.testing.assert_allclose(spectral_inverse(source, kernel), expected, atol=2e-6)


def test_iterative_comparison(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    y, x = np.indices((128, 128))-63
    pupil = (np.hypot(x, y) < 38) & (np.hypot(x, y) > 13)
    frame = 100+1000*pupil
    extra = frame[::-1, ::-1]
    with pytest.raises(InterruptedError):
        reconstruct_iterative(frame, extra, 200, 2000, 13.6, cancelled=lambda: True)
    result = reconstruct_iterative(frame, extra, 200, 2000, 13.6)
    np.testing.assert_array_equal(result['zernike_coeffs'][:22], 0)
    assert len(result['extraction']['cycles']) == 3
    result['zernike_coeffs'][4] = -3/555
    path = tmp_path/'coefficients.txt'
    path.write_text(''.join(f'{i};Z{i};{-2 if i == 5 else 0}\n' for i in range(1, 23)))
    viewer = FitsViewer()
    viewer._telescope_params = {}
    viewer._interferogram_params = dict(reference_frequency=1, reference_intensity=1)
    viewer._on_roddier_finished(result)
    window = viewer.findChild(RoddierTestResultsWindow)
    assert not window.compare_button.isHidden()
    monkeypatch.setattr(QFileDialog, 'getOpenFileName', lambda *args: (str(path), ''))
    tables = []
    monkeypatch.setattr(QDialog, 'exec_', lambda dialog: tables.append(dialog.findChild(QTableWidget)))
    window.compare_zernike()
    table, = tables
    assert table.rowCount() == 22
    assert table.item(0, 6).text() == '—'
    assert [table.item(4, i).text() for i in (1, 4, 5, 6)] == ['Sí', '-1', '1', '50']
    window.close()
    viewer.close()
    app.processEvents()
