"""GUI checks on generated files; no Wine installation or network needed."""

import numpy as np
import pytest
from PyQt5.QtWidgets import QApplication

from src.gui.dialogs.roddiertest import RoddierTestDialog
from src.gui.dialogs.roddiertestresults import RoddierTestResultsWindow
from src.gui.main_window import FitsViewer


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


def test_open_standalone_opd(app, tmp_path):
    y, x = np.indices((15, 15)) - 7
    inside = x*x+y*y <= 49
    phase = (x[inside] + 2*y[inside])*.01
    path = tmp_path/'standalone.opd'
    np.savetxt(path, np.column_stack((x[inside], y[inside], phase)),
               header='555,14', comments='', delimiter=',')
    window = FitsViewer()
    window.display_opd(path)
    results = window.findChild(RoddierTestResultsWindow)
    assert len(results.zernike_checks) == 1
    assert f'{phase.std()*555:.2f} nm' in results.rms_label.text()
    assert f'{np.ptp(phase)*555:.2f} nm' in results.ptv_label.text()
    results._deselect_all_modes()
    assert not results._selected.any()
    assert results.peak_ratio == pytest.approx(1)
    results.psf_ideal.click()
    results.reset_modes.click()
    assert results._psf_im.get_array().max() == pytest.approx(0, abs=1e-10)
    results.psf_ideal.click()
    np.testing.assert_array_equal(results._selected, results.wavefront)
    results._deselect_all_modes()
    assert '0.00 nm' in results.rms_label.text()
    results._select_all_modes()
    np.testing.assert_array_equal(results._selected, results.wavefront)
    results.close()
    window.close()
    app.processEvents()


def test_engine_controls_keep_values(app, monkeypatch):
    monkeypatch.delenv('WINRODDIER_EXE', raising=False)
    data = np.ones((256, 256))
    dialog = RoddierTestDialog(data, data)
    dialog.max_order_edit.setText('12')
    dialog.threshold_edit.setText('0.4')
    dialog.wavelength_edit.setText('650')
    dialog.engine.setCurrentIndex(dialog.engine.findData('fourier'))
    assert dialog.get_roddier_params()['max_order'] == 22
    assert not dialog.max_order_edit.isEnabled()
    dialog.adu.setText('890,3 ; 891.9')
    assert dialog.get_roddier_params()['levels_adu'] == (890.3, 891.9)
    assert not dialog.threshold_edit.isEnabled()
    if dialog.engine.findData('wine') >= 0:
        dialog.engine.setCurrentIndex(dialog.engine.findData('wine'))
        assert not dialog.threshold_edit.isEnabled()
        assert dialog.get_roddier_params()['wavelength_nm'] == 555
    dialog.engine.setCurrentIndex(dialog.engine.findData('modal'))
    params = dialog.get_roddier_params()
    assert params['max_order'] == 12
    assert params['threshold'] == .4
    assert params['wavelength_nm'] == 650
    dialog.close()


def test_save_and_reuse_profile(app, tmp_path, monkeypatch):
    from PyQt5.QtWidgets import QInputDialog
    from src.gui.dialogs.config_dialog import ConfigDialog
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.setenv('USERPROFILE', str(tmp_path))
    monkeypatch.setattr(QInputDialog, 'getText', lambda *args: ('Cámara B', True))
    config = ConfigDialog()
    config.config_combo.setCurrentIndex(1)
    config.tamano_pixel_edit.setText('7,5')
    config.binning_edit.setText('2x2')
    config.save_config_button.click()
    assert config.config_combo.currentText() == 'Cámara B'
    config.get_config()
    data = np.ones((256, 256))
    test = RoddierTestDialog(data, data)
    assert test.config_combo.currentText() == 'Cámara B'
    params = test.get_telescope_params()
    assert params['tamano_pixel'] == 7.5
    assert params['binning'] == '2x2'
    assert params['apertura'] == 1500
    test.config_combo.setCurrentIndex(0)
    assert not test.focal_edit.text()
    test.close()
    config.close()
