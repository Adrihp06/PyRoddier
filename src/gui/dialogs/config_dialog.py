from PyQt5.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QPushButton,
                            QLabel, QFormLayout, QGroupBox,
                            QLineEdit, QMessageBox, QFileDialog)
from src.gui.dialogs.profiles import InstrumentProfiles
from src.gui.theme import THEME
import json
from pathlib import Path
from src.common.config import get_config_paths

class ConfigDialog(QDialog, InstrumentProfiles):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Configuración")
        self.setModal(True)
        
        self.resize(550, 630)

        # Get configuration paths
        config_paths = get_config_paths()
        self.config_path = config_paths['telescope_dir']
        self.config_file = Path.home() / '.pyroddier' / 'config.json'

        # Layout principal
        layout = QVBoxLayout()
        self.setLayout(layout)

        # Grupo para rutas
        paths_group = QGroupBox("Rutas")
        paths_layout = QFormLayout()

        # Campo para ruta de imágenes
        self.image_path_edit = QLineEdit()
        self.image_path_edit.setReadOnly(True)
        self.image_path_button = QPushButton("Seleccionar")
        self.image_path_button.clicked.connect(lambda: self.select_directory(self.image_path_edit))
        paths_layout.addRow("Ruta de imágenes:", self.image_path_edit)
        paths_layout.addRow("", self.image_path_button)

        # Campo para ruta de resultados
        self.results_path_edit = QLineEdit()
        self.results_path_edit.setReadOnly(True)
        self.results_path_button = QPushButton("Seleccionar")
        self.results_path_button.clicked.connect(lambda: self.select_directory(self.results_path_edit))
        paths_layout.addRow("Ruta de resultados:", self.results_path_edit)
        paths_layout.addRow("", self.results_path_button)

        paths_group.setLayout(paths_layout)
        layout.addWidget(paths_group)

        # Grupo para parámetros del telescopio
        telescope_group = QGroupBox("Perfil predeterminado para los tests")
        telescope_layout = QFormLayout()

        self.build_profiles(telescope_layout)
        telescope_group.setLayout(telescope_layout)
        layout.addWidget(telescope_group)

        # Botones de aceptar y cancelar
        button_layout = QHBoxLayout()
        self.ok_button = QPushButton("Aceptar")
        self.ok_button.clicked.connect(self.accept)
        self.cancel_button = QPushButton("Cancelar")
        self.cancel_button.clicked.connect(self.reject)
        button_layout.addWidget(self.ok_button)
        button_layout.addWidget(self.cancel_button)
        layout.addLayout(button_layout)

        # Aplicar estilo
        self.ok_button.setObjectName("primary")
        self.setStyleSheet(THEME)
        self.load_configurations()
        # Cargar rutas desde config.json
        self.load_paths()

    def load_paths(self):
        """Carga las rutas desde el archivo config.json."""
        try:
            if self.config_file.exists():
                with open(self.config_file, 'r') as f:
                    config = json.load(f)
                    if 'image_path' in config:
                        self.image_path_edit.setText(config['image_path'])
                    if 'results_path' in config:
                        self.results_path_edit.setText(config['results_path'])
        except Exception as e:
            QMessageBox.warning(self, "Error", f"Error al cargar las rutas: {str(e)}")

    def select_directory(self, line_edit):
        """Abre un diálogo para seleccionar un directorio."""
        directory = QFileDialog.getExistingDirectory(self, "Seleccionar Directorio")
        if directory:
            line_edit.setText(directory)

    def get_config(self):
        """Retorna la configuración actual."""
        # Guardar las rutas en config.json
        try:
            config = {}
            if self.config_file.exists():
                with open(self.config_file, 'r') as f:
                    config = json.load(f)

            config['instrument_profile'] = self.config_combo.currentData()
            config['image_path'] = self.image_path_edit.text()
            config['results_path'] = self.results_path_edit.text()

            # Crear el directorio si no existe
            self.config_file.parent.mkdir(parents=True, exist_ok=True)

            with open(self.config_file, 'w') as f:
                json.dump(config, f, indent=4)
        except Exception as e:
            QMessageBox.warning(self, "Error", f"Error al guardar las rutas: {str(e)}")

        return {
            'image_path': self.image_path_edit.text(),
            'results_path': self.results_path_edit.text(),
            'config_path': self.config_path
        }