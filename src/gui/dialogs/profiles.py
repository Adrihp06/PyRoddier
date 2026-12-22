"""Instrument profiles shared by Settings and the test, including legacy JSON."""
import json
from math import isfinite
from pathlib import Path
import re

from PyQt5.QtCore import QSaveFile, QIODevice, QSignalBlocker
from PyQt5.QtWidgets import QComboBox, QInputDialog, QLineEdit, QMessageBox, QPushButton


FIELDS = {'espejo_primario': 'Primario (mm)', 'espejo_secundario': 'Secundario (mm)',
          'focal': 'Focal (mm)', 'apertura': 'Apertura (mm)', 'tamano_pixel': 'Píxel (µm)',
          'binning': 'Binning'}
T150 = {'espejo_primario': 1500, 'focal': 12000, 'apertura': 1500,
        'tamano_pixel': 13.5, 'binning': '1x1'}


class InstrumentProfiles:
    def build_profiles(self, layout):
        self.config_combo = QComboBox()
        layout.addRow('Perfil', self.config_combo)
        for name, label in FIELDS.items():
            field = QLineEdit()
            setattr(self, name + '_edit', field)
            layout.addRow(label, field)
        self.espejo_secundario_edit.setPlaceholderText('Opcional · medido en las imágenes')
        self.save_config_button = QPushButton('Guardar perfil como…')
        self.save_config_button.clicked.connect(self.save_configuration)
        layout.addRow('', self.save_config_button)
        self.config_combo.currentIndexChanged.connect(self.load_selected_config)

    def load_configurations(self, selected=None):
        folder = Path(self.config_path)
        if selected is None:
            try:
                cfg = json.loads((folder.parent/'config.json').read_text(encoding='utf-8'))
                selected = cfg.get('instrument_profile')
            except (OSError, ValueError, AttributeError):
                selected = None
        combo = self.config_combo
        with QSignalBlocker(combo):
            combo.clear()
            combo.addItem('Nuevo perfil', '')
            combo.addItem('T150 · FITS del TFM', ':t150')
            for path in sorted(folder.glob('*.json'), key=lambda p: p.name.casefold()):
                combo.addItem(path.stem, path.name)
            combo.setCurrentIndex(max(0, combo.findData(selected)))
        self.load_selected_config(combo.currentIndex())

    def load_selected_config(self, index):
        name = self.config_combo.itemData(index)
        params = {}
        if name == ':t150':
            params = T150
        elif name:
            try:
                params = json.loads((Path(self.config_path)/name).read_text(encoding='utf-8'))
                if not isinstance(params, dict):
                    raise ValueError('Perfil no válido')
            except (ValueError, OSError) as exc:
                self.config_combo.setCurrentIndex(0)
                QMessageBox.warning(self, 'No se pudo cargar el perfil', str(exc))
                return
        for key in FIELDS:
            value = params.get(key, '1x1' if key == 'binning' else '')
            getattr(self, key+'_edit').setText('' if value is None else str(value))

    def get_telescope_params(self):
        values = {}
        for key, label in FIELDS.items():
            raw = getattr(self, key+'_edit').text().strip()
            if key == 'binning':
                match = re.fullmatch(r'([1-9]\d*)(?:[x×]\1)?', raw.lower())
                if not match:
                    QMessageBox.warning(self, 'Binning', 'Usa binning cuadrado, por ejemplo 2x2.')
                    return None
                values[key] = 'x'.join([match[1]]*2)
            elif key == 'espejo_secundario' and not raw:
                values[key] = None
            else:
                try:
                    v = float(raw.replace(',', '.'))
                    if not isfinite(v) or v < 0 or (v == 0 and key != 'espejo_secundario'):
                        raise ValueError
                    values[key] = v
                except ValueError:
                    QMessageBox.warning(self, 'Perfil', f'Revisa el campo «{label}».')
                    return None
        return values

    def save_configuration(self):
        params = self.get_telescope_params()
        if params is None:
            return
        name, ok = QInputDialog.getText(self, 'Guardar perfil', 'Nombre del perfil:')
        if not ok:
            return
        name = name.strip()
        if not name or name in ('.', '..') or any(c in name for c in '/\\:'):
            QMessageBox.warning(self, 'Perfil', 'Escribe un nombre sin rutas.')
            return
        path = Path(self.config_path)/(name+'.json')
        if path.exists() and QMessageBox.question(
                self, 'Perfil existente', f'¿Reemplazar «{name}»?',
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        out = QSaveFile(str(path))
        data = json.dumps(params, indent=4).encode()
        if not out.open(QIODevice.WriteOnly) or out.write(data) != len(data) or not out.commit():
            QMessageBox.warning(self, 'No se pudo guardar', out.errorString())
            return
        self.load_configurations(path.name)
