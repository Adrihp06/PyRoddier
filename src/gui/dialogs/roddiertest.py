from PyQt5.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QPushButton, QLabel,
                          QFrame, QFormLayout, QGroupBox, QLineEdit, QMessageBox, QComboBox, )
from PyQt5.QtCore import Qt
from src.gui.theme import THEME
import sys
from PyQt5.QtGui import QPixmap, QImage
import numpy as np
import os
from src.common.config import get_config_paths
from src.common.utils import calculate_center_of_mass
from src.gui.dialogs.profiles import InstrumentProfiles

class RoddierTestDialog(QDialog, InstrumentProfiles):
    def __init__(self, intra_image, extra_image, crop_size=250, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Test de Roddier")
        self.setModal(True)
        
        self.resize(880, 660)

        # Get configuration paths
        config_paths = get_config_paths()
        self.config_path = config_paths['telescope_dir']

        # Preprocesar las imágenes
        self.intra_image = intra_image
        self.extra_image = extra_image
        self.crop_size = crop_size
        self.crop_center = None
        self.cropped_intra = None
        self.cropped_extra = None

        # Layout principal
        layout = QVBoxLayout(self)
        layout.setSpacing(15)
        layout.setContentsMargins(20, 20, 20, 20)

        # Layout para las imágenes (lado a lado)
        self.image_container = QFrame()
        self.image_container.setFrameStyle(QFrame.StyledPanel)
        self.image_layout = QHBoxLayout(self.image_container)
        self.image_layout.setSpacing(20)

        # Contenedor para imagen intra-focal
        self.intra_container = QFrame()
        self.intra_container.setFrameStyle(QFrame.StyledPanel)
        self.intra_layout = QVBoxLayout(self.intra_container)
        self.intra_title = QLabel("Imagen Intra-focal")
        self.intra_title.setAlignment(Qt.AlignCenter)
        self.intra_layout.addWidget(self.intra_title)
        self.intra_label = QLabel(self)
        self.intra_label.setAlignment(Qt.AlignCenter)
        self.intra_layout.addWidget(self.intra_label)
        self.image_layout.addWidget(self.intra_container)

        # Contenedor para imagen extra-focal
        self.extra_container = QFrame()
        self.extra_container.setFrameStyle(QFrame.StyledPanel)
        self.extra_layout = QVBoxLayout(self.extra_container)
        self.extra_title = QLabel("Imagen Extra-focal")
        self.extra_title.setAlignment(Qt.AlignCenter)
        self.extra_layout.addWidget(self.extra_title)
        self.extra_label = QLabel(self)
        self.extra_label.setAlignment(Qt.AlignCenter)
        self.extra_layout.addWidget(self.extra_label)
        self.image_layout.addWidget(self.extra_container)

        layout.addWidget(self.image_container)
        settings = QHBoxLayout()
        layout.addLayout(settings)
        analysis = QVBoxLayout()

        # Grupo para los parámetros del telescopio
        telescope_group = QGroupBox("Parámetros del Telescopio")
        telescope_layout = QFormLayout()

        self.build_profiles(telescope_layout)

        telescope_group.setLayout(telescope_layout)
        settings.addWidget(telescope_group, 1)
        settings.addLayout(analysis, 1)

        # Grupo para parámetros del test de Roddier
        roddier_group = QGroupBox("Parámetros del Test de Roddier")
        roddier_layout = QFormLayout()
        self.engine = QComboBox()
        self.engine.addItem("Modal · Noll", "modal")
        self.engine.addItem("Fourier iterativo · Python", "iterative")
        self.engine.addItem("Fourier · experimental", "fourier")
        if sys.platform.startswith("linux") and not getattr(sys, 'frozen', False):
            self.engine.addItem("WinRoddier 3.0 · Wine", "wine")
        roddier_layout.addRow("Motor:", self.engine)

        # Campo para max_order
        self.max_order_edit = QLineEdit()
        self.max_order_edit.setText("23")
        roddier_layout.addRow("Orden máximo de Zernike:", self.max_order_edit)

        # Campo para threshold
        self.threshold_edit = QLineEdit()
        self.threshold_edit.setText("0.5")
        roddier_layout.addRow("Umbral relativo:", self.threshold_edit)
        self.adu = QLineEdit()
        self.adu.setPlaceholderText("auto   o   intra ; extra")
        self.adu.setToolTip("auto: bloques 16×16 de los FITS. Manual: 890,3 ; 891,9. Vacío: método radial.")
        self.adu_label = QLabel("Contornos (ADU):")
        roddier_layout.addRow(self.adu_label, self.adu)
        self.adu.hide()
        self.adu_label.hide()
        self.adu.textChanged.connect(self.update_engine)

        # Campo para wavelength (longitud de onda)
        self.wavelength_edit = QLineEdit()
        self.wavelength_edit.setText("555")
        roddier_layout.addRow("Longitud de onda (nm):", self.wavelength_edit)

        roddier_group.setLayout(roddier_layout)
        analysis.addWidget(roddier_group)
        self.engine.currentIndexChanged.connect(self.update_engine)

        # Grupo para parámetros del interferograma
        interferogram_group = QGroupBox("Parámetros del Interferograma")
        interferogram_layout = QFormLayout()

        # Campo para número de franjas
        self.fringes_edit = QLineEdit()
        self.fringes_edit.setText("8")
        interferogram_layout.addRow("Franjas por diámetro:", self.fringes_edit)

        # Campo para frecuencia de referencia
        self.reference_freq_edit = QLineEdit()
        self.reference_freq_edit.setText("1.0")
        interferogram_layout.addRow("Factor de frecuencia:", self.reference_freq_edit)

        # Campo para intensidad de referencia
        self.reference_intensity_edit = QLineEdit()
        self.reference_intensity_edit.setText("1")
        interferogram_layout.addRow("Intensidad de referencia:", self.reference_intensity_edit)

        self.orientation = QComboBox()
        self.orientation.addItems(["Verticales", "Horizontales"])
        interferogram_layout.addRow("Orientación:", self.orientation)
        interferogram_group.setLayout(interferogram_layout)
        analysis.addWidget(interferogram_group)

        # Botones para confirmar o cancelar
        button_layout = QHBoxLayout()
        button_layout.setSpacing(10)

        self.crop_button = QPushButton("Ejecutar el Test de Roddier")
        self.crop_button.clicked.connect(self.crop_images)
        button_layout.addWidget(self.crop_button)

        self.cancel_button = QPushButton("Cancelar")
        self.cancel_button.clicked.connect(self.reject)
        button_layout.addWidget(self.cancel_button)

        layout.addLayout(button_layout)

        # Cargar configuraciones disponibles
        self.load_configurations()

        # Aplicar el mismo estilo que la ventana principal
        if os.environ.get('WINRODDIER_EXE') and self.engine.findData("wine") >= 0:
            self.engine.setCurrentIndex(self.engine.findData("wine"))
        self.crop_button.setObjectName("primary")
        self.image_container.setObjectName("panel")
        self.setStyleSheet(THEME)
        self.update_images()

    def update_engine(self):
        engine = self.engine.currentData()
        self.max_order_edit.setEnabled(engine == 'modal')
        self.adu.setVisible(engine == 'fourier')
        self.adu_label.setVisible(engine == 'fourier')
        self.threshold_edit.setEnabled(engine not in ('wine', 'iterative') and not (
            engine == 'fourier' and self.adu.text().strip()))
        self.wavelength_edit.setEnabled(engine != 'wine')
        self.max_order_edit.setPlaceholderText("22 + residuo")
        self.threshold_edit.setPlaceholderText("16×16 · automático" if engine == 'iterative' else
                                              "Automático" if engine == "wine" else "Se usan los ADU")
        self.wavelength_edit.setPlaceholderText("555")
        for field in (self.max_order_edit, self.threshold_edit, self.wavelength_edit):
            if not field.isEnabled() and not hasattr(field, '_previous'):
                field._previous = field.text()
                field.clear()
            elif field.isEnabled() and hasattr(field, '_previous'):
                field.setText(field._previous)
                del field._previous
        self.crop_button.setText("Ejecutar WinRoddier 3.0 · ajustes originales" if engine == 'wine'
                                 else "Reconstruir en Python · 3 ciclos" if engine == 'iterative'
                                 else "Ejecutar el test de Roddier")

    def crop_image(self, image):
        """Recorta la imagen al tamaño especificado centrada en el centro de masa."""
        if image is None:
            return None

        # Calcular el centro de masa
        com_y, com_x = calculate_center_of_mass(image)
        # Calcular los límites del recorte
        half_size = self.crop_size // 2
        y_start = max(0, com_y - half_size)
        y_end = min(image.shape[0], com_y + half_size)
        x_start = max(0, com_x - half_size)
        x_end = min(image.shape[1], com_x + half_size)

        # Asegurarse de que el recorte tenga el tamaño correcto
        cropped = image[y_start:y_end, x_start:x_end]

        # Si el recorte es más pequeño que crop_size, rellenar con ceros
        if cropped.shape[0] < self.crop_size or cropped.shape[1] < self.crop_size:
            padded = np.zeros((self.crop_size, self.crop_size))
            y_offset = (self.crop_size - cropped.shape[0]) // 2
            x_offset = (self.crop_size - cropped.shape[1]) // 2
            padded[y_offset:y_offset+cropped.shape[0],
                   x_offset:x_offset+cropped.shape[1]] = cropped
            return padded

        return cropped

    def update_images(self):
        """Actualiza las imágenes recortadas."""
        if self.intra_image is not None:
            self.cropped_intra = self.crop_image(self.intra_image)
            if self.cropped_intra is not None:
                self.intra_label.setPixmap(self.create_pixmap(self.cropped_intra))

        if self.extra_image is not None:
            self.cropped_extra = self.crop_image(self.extra_image)
            if self.cropped_extra is not None:
                self.extra_label.setPixmap(self.create_pixmap(self.cropped_extra))

    def create_pixmap(self, image_data):
        """Converts image data into a QPixmap for display in QLabel."""
        if image_data is not None and np.any(image_data):
            # Normalizar la imagen para visualización
            normalized = image_data - np.min(image_data)
            if np.max(normalized) > 0:
                normalized = (normalized / np.max(normalized) * 255).astype(np.uint8)
            else:
                normalized = np.zeros_like(image_data, dtype=np.uint8)

            # Asegurarse de que los datos estén contiguos en memoria
            normalized = np.ascontiguousarray(normalized)

            # Convert to QImage
            height, width = normalized.shape
            bytes_per_line = width
            q_image = QImage(normalized.data, width, height, bytes_per_line, QImage.Format_Grayscale8)
            q_image = q_image.copy()  # Create a deep copy to ensure data ownership

            # Scale while preserving aspect ratio
            pixmap = QPixmap.fromImage(q_image)
            return pixmap.scaled(154, 154, Qt.KeepAspectRatio, Qt.SmoothTransformation)

        return QPixmap()

    def crop_images(self):
        """Guarda los parámetros del telescopio y recorta las imágenes."""
        # Obtener los parámetros del telescopio usando la validación existente
        telescope_params = self.get_telescope_params()
        if telescope_params is None:
            # No recortar imágenes si los parámetros no son válidos
            self.cropped_intra = None
            self.cropped_extra = None
            return

        try:
            self._levels()
        except ValueError as exc:
            detail = str(exc) if self.adu.text().strip().lower() == 'auto' else "Escribe auto o dos umbrales separados por ;"
            QMessageBox.warning(self, "Contornos", detail)
            return
        if self.get_interferogram_params() is None:
            return

        # Recortar las imágenes
        self.cropped_intra = self.crop_image(self.intra_image)
        self.cropped_extra = self.crop_image(self.extra_image)

        # Aceptar el diálogo
        self.accept()

    def get_cropped_images(self):
        """Devuelve las imágenes recortadas."""
        return self.cropped_intra, self.cropped_extra

    def _levels(self):
        if self.engine.currentData() != 'fourier' or not self.adu.text().strip():
            return None
        if self.adu.text().strip().lower() == 'auto':
            from src.core.extraction import extraction_level
            return extraction_level(self.intra_image), extraction_level(self.extra_image[::-1, ::-1])
        a, b = map(float, self.adu.text().replace(',', '.').split(';'))
        if not np.isfinite([a, b]).all():
            raise ValueError
        return a, b

    def get_roddier_params(self):
        """Retorna los parámetros del test de Roddier."""
        try:
            # Los campos desactivados no controlan el ejecutable original.
            original = self.engine.currentData() == "wine"
            wavelength_nm = 555 if original else float(self.wavelength_edit.text() or 555)

            # Validar que la longitud de onda esté en un rango razonable (UV a IR cercano)
            if wavelength_nm < 300 or wavelength_nm > 1000:
                QMessageBox.warning(
                    self,
                    "Advertencia",
                    f"La longitud de onda ({wavelength_nm} nm) está fuera del rango típico (300-1000 nm).\n"
                    "Valores comunes:\n"
                    "- 400 nm (violeta)\n"
                    "- 555 nm (verde, por defecto)\n"
                    "- 700 nm (rojo)\n"
                    "¿Estás seguro de continuar?"
                )

            return {
                'engine': self.engine.currentData(),
                'levels_adu': self._levels(),
                'chords': self.engine.currentData() == 'fourier' and self.adu.text().strip().lower() == 'auto',
                'max_order': int(self.max_order_edit.text() or 23) if self.engine.currentData() == 'modal' else 22,
                'threshold': 0.5 if original else float(self.threshold_edit.text() or 0.5),
                'crop_size': self.crop_size,
                'wavelength_nm': wavelength_nm
            }
        except ValueError:
            QMessageBox.warning(self, "Error", "Por favor, introduce valores numéricos válidos para los parámetros del test de Roddier.")
            return None

    def get_interferogram_params(self):
        """El número de franjas y la frecuencia fina definen una sola portadora."""
        try:
            count = int(self.fringes_edit.text() or 8)
            factor = float((self.reference_freq_edit.text() or '1').replace(',', '.'))
            intensity = float((self.reference_intensity_edit.text() or '1').replace(',', '.'))
            if min(count, factor, intensity) < 0 or not np.isfinite([factor*count, intensity]).all():
                raise ValueError
            return dict(fringes=count, reference_frequency=factor, reference_intensity=intensity,
                        horizontal=self.orientation.currentIndex() == 1)
        except (ValueError, OverflowError):
            QMessageBox.warning(self, "Interferograma", "Utiliza valores finitos no negativos y franjas enteras.")
            return None
