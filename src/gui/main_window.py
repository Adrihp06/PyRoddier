# Copyright (c) 2025 Adrián Hernández Padrón
# Licensed under the MIT License. See LICENSE file in the project root for full license information.

from PyQt5.QtWidgets import (
    QMainWindow,
    QVBoxLayout,
    QHBoxLayout,
    QPushButton,
    QLabel,
    QFileDialog,
    QWidget,
    QMessageBox,
    QDialog,
    QFrame,
    QScrollArea,
    QToolBar,
    QAction,
    QApplication,
    QStyle,
    QProgressDialog,
)
from PyQt5.QtCore import Qt, QTimer, QRect, QRectF, QSize
from PyQt5.QtGui import QPixmap, QImage, QIcon, QPainter
from src.gui.theme import THEME
import numpy as np
import os
import json
from pathlib import Path
from src.common.utils import load_fits_image, calculate_center_of_mass
from src.gui.dialogs.roddiertest import RoddierTestDialog
from src.gui.dialogs.config_dialog import ConfigDialog
from src.common.config import get_config_paths
import sys


def get_resource_path(relative_path):
    """Get the absolute path to a resource, works for dev and for PyInstaller"""
    package = Path(__file__).resolve().parents[1]
    bundled = package / relative_path
    if bundled.is_file():
        return str(bundled)
    return str(Path(getattr(sys, '_MEIPASS', package.parent)) / relative_path)


def load_icon_safe(icon_path, size=(24, 24)):
    """Load an icon safely with fallback to default icon if file doesn't exist"""
    try:
        full_path = get_resource_path(icon_path)
        if os.path.exists(full_path):
            return QIcon(
                QPixmap(full_path).scaled(
                    size[0], size[1], Qt.KeepAspectRatio, Qt.SmoothTransformation
                )
            )
        else:
            return QApplication.style().standardIcon(QStyle.SP_FileIcon)
    except Exception:
        return QIcon()


class FitsCanvas(QLabel):
    """Render only the visible tile, even at 500% zoom."""

    image = None

    def display(self, image, zoom):
        self.image = image
        self.zoom = zoom
        self.setMinimumSize(self.sizeHint())
        self.resize(self.sizeHint())
        self.update()

    def sizeHint(self):
        if self.image is None:
            return super().sizeHint()
        return QSize(max(1, round(self.image.width()*self.zoom)),
                     max(1, round(self.image.height()*self.zoom)))

    def paintEvent(self, event):
        if self.image is None:
            return super().paintEvent(event)
        size = self.sizeHint()
        target = QRect((self.width()-size.width())//2, (self.height()-size.height())//2,
                       size.width(), size.height())
        visible = target.intersected(event.rect())
        if visible.isEmpty():
            return
        sx, sy = self.image.width()/size.width(), self.image.height()/size.height()
        source = QRectF((visible.left()-target.left())*sx, (visible.top()-target.top())*sy,
                        visible.width()*sx, visible.height()*sy)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.SmoothPixmapTransform)
        painter.drawImage(QRectF(visible), self.image, source)
        painter.end()


class FitsViewer(QMainWindow):
    def __init__(self):
        super().__init__()
        from src import __author__, __version__
        self.setWindowTitle(f"PyRoddier {__version__} · Análisis de frente de onda")
        self.resize(1120, 720)
        self.setWindowIcon(QIcon(get_resource_path("icons/pyroddier_logo.png")))
        self.worker = None

        config_paths = get_config_paths()
        self.config_path = config_paths["telescope_dir"]
        self.config_file = Path.home() / ".pyroddier" / "config.json"

        self.image_path = None
        self.results_path = None

        self.load_default_paths()

        self.menubar = self.menuBar()
        self.apply_theme()

        self.toolbar = QToolBar()
        self.toolbar.setMovable(False)
        self.toolbar.setFloatable(False)
        self.toolbar.setAllowedAreas(Qt.TopToolBarArea)
        self.addToolBar(
            Qt.TopToolBarArea, self.toolbar
        )  # Asegurar que la barra de herramientas está en la parte superior
        self.toolbar.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.toolbar.setIconSize(QSize(20, 20))
        brand = QLabel("◉  PyRoddier")
        brand.setObjectName("brand")
        self.toolbar.addWidget(brand)
        self.roddier_action = QAction(
            load_icon_safe("icons/roddier.png", (28, 28)), "Test de Roddier", self
        )
        self.roddier_action.setStatusTip("Ejecutar Test de Roddier")
        self.roddier_action.triggered.connect(self.run_roddier_test)
        self.toolbar.addAction(self.roddier_action)
        self.toolbar.widgetForAction(self.roddier_action).setObjectName("primary")
        self.roddier_action.setShortcut("Ctrl+Return")
        self.toolbar.addAction(load_icon_safe("icons/opd.png"), "Abrir OPD", self.open_opd)

        self.toolbar.addSeparator()

        self.reset_action = QAction(
            load_icon_safe("icons/trash.png", (24, 24)), "Borrar", self
        )
        self.reset_action.setStatusTip("Limpiar imágenes y resetear estado")
        self.reset_action.triggered.connect(self.reset_state)
        self.toolbar.addAction(self.reset_action)

        self.toolbar.addSeparator()

        self.center_action = QAction(
            load_icon_safe("icons/center.png", (28, 28)), "Centrar", self
        )
        self.center_action.setStatusTip("Centrar ambas imágenes")
        self.center_action.triggered.connect(self.center_both_images)
        self.toolbar.addAction(self.center_action)

        self.toolbar.addSeparator()

        self.config_action = QAction(
            load_icon_safe("icons/settings.png", (50, 50)), "Configuración", self
        )
        self.config_action.setStatusTip("Abrir configuración")
        self.config_action.triggered.connect(self.run_config_dialog)
        self.toolbar.addAction(self.config_action)

        # Widget central
        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)

        # Layout principal
        self.layout = QVBoxLayout()
        self.central_widget.setLayout(self.layout)
        self.layout.setContentsMargins(22, 16, 22, 12)
        self.layout.setSpacing(12)
        credit = QPushButton(f"Autor · {__author__}")
        credit.setFlat(True)
        credit.clicked.connect(lambda: QMessageBox.about(
            self, "Acerca de PyRoddier",
            f"<h2>PyRoddier {__version__}</h2><p>Autor: <b>{__author__}</b></p>"
            "<p>Origen: TFM de Astrofísica · Universidad de Granada, en colaboración con el "
            "Instituto de Astrofísica de Andalucía (IAA-CSIC).</p>"
            "<p>Software libre · MIT · github.com/Adrihp06/PyRoddier</p>"))
        self.statusBar().addPermanentWidget(credit)
        self.statusBar().showMessage("FITS   ·   Ctrl + rueda para ampliar   ·   Ctrl + Intro para analizar")

        # Layout para botones de carga
        self.button_layout = QHBoxLayout()
        self.layout.addLayout(self.button_layout)

        # Botones de carga
        self.load_intra_button = QPushButton("01    Cargar intrafocal…")
        self.load_intra_button.clicked.connect(self.load_intra_image)
        self.button_layout.addWidget(self.load_intra_button)

        self.load_extra_button = QPushButton("02    Cargar extrafocal…")
        self.load_extra_button.clicked.connect(self.load_extra_image)
        self.button_layout.addWidget(self.load_extra_button)

        # Layout para imágenes
        self.images_layout = QHBoxLayout()
        self.layout.addLayout(self.images_layout)

        # Contenedor para imagen intra-focal con zoom
        self.intra_container = QFrame()
        self.intra_container.setFrameStyle(QFrame.StyledPanel)
        self.intra_layout = QVBoxLayout(self.intra_container)
        self.intra_scroll = QScrollArea()
        self.intra_scroll.setWidgetResizable(True)
        self.intra_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.intra_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.intra_label = FitsCanvas()
        self.intra_label.setAlignment(Qt.AlignCenter)
        self.intra_scroll.setWidget(self.intra_label)
        self.intra_layout.addWidget(self.intra_scroll)
        self.images_layout.addWidget(self.intra_container)

        # Contenedor para imagen extra-focal con zoom
        self.extra_container = QFrame()
        self.extra_container.setFrameStyle(QFrame.StyledPanel)
        self.extra_layout = QVBoxLayout(self.extra_container)
        self.extra_scroll = QScrollArea()
        self.extra_scroll.setWidgetResizable(True)
        self.extra_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.extra_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.extra_label = FitsCanvas()
        self.extra_label.setAlignment(Qt.AlignCenter)
        self.extra_scroll.setWidget(self.extra_label)
        self.extra_layout.addWidget(self.extra_scroll)
        self.images_layout.addWidget(self.extra_container)

        # Variables para el zoom
        self.zoom_factor = 1.0
        for container, label in ((self.intra_container, self.intra_label),
                                 (self.extra_container, self.extra_label)):
            container.setObjectName("panel")
            label.setObjectName("muted")
            label.setText("Sin imagen  ·  FITS")
            label.setScaledContents(False)

        # Conectar eventos de rueda del ratón para zoom
        self.intra_scroll.wheelEvent = lambda event: self.handle_wheel_event(
            event, self.intra_label
        )
        self.extra_scroll.wheelEvent = lambda event: self.handle_wheel_event(
            event, self.extra_label
        )

        # Almacenar las rutas y los datos de las imágenes
        self.intra_image_path = None
        self.extra_image_path = None
        self.intra_image_data = None
        self.extra_image_data = None
        self.intra_pixmap = None
        self.extra_pixmap = None

    def handle_wheel_event(self, event, label):
        """Maneja el evento de la rueda del ratón para hacer zoom."""
        if event.modifiers() & Qt.ControlModifier:
            delta = event.angleDelta().y()
            if delta > 0:
                self.zoom_factor *= 1.1
            else:
                self.zoom_factor *= 0.9

            self.zoom_factor = max(0.1, min(self.zoom_factor, 5.0))
            if label == self.intra_label and self.intra_pixmap:
                self.update_zoom(self.intra_label, self.intra_pixmap)
            elif label == self.extra_label and self.extra_pixmap:
                self.update_zoom(self.extra_label, self.extra_pixmap)

            event.accept()
        else:
            event.ignore()

    def update_zoom(self, label, original_pixmap):
        """Actualiza el zoom de una imagen."""
        label.display(original_pixmap, self.zoom_factor)
        if not hasattr(label, "pupil_center"):
            label.pupil_center = (original_pixmap.width()/2, original_pixmap.height()/2)
        scroll = self.intra_scroll if label is self.intra_label else self.extra_scroll
        self.center_scroll_on_point(scroll, *label.pupil_center)

    def process_and_display_image(self, file_path, is_intrafocal=True):
        """Método común para procesar y mostrar imágenes intra y extra-focales.

        Args:
            file_path: Ruta del archivo FITS
            is_intrafocal: True si es imagen intra-focal, False si es extra-focal
        """
        if not file_path:
            return

        try:
            image_data = load_fits_image(file_path, native=True)
        except (ValueError, OSError) as exc:
            QMessageBox.warning(self, "FITS no válido", str(exc))
            return

        if not is_intrafocal:
            image_data = np.rot90(image_data, k=2)
        com_y, com_x = calculate_center_of_mass(image_data)

        if is_intrafocal:
            self.intra_image_path = file_path
            self.intra_image_data = image_data
            label = self.intra_label
        else:
            self.extra_image_path = file_path
            self.extra_image_data = image_data
            label = self.extra_label

        button = self.load_intra_button if is_intrafocal else self.load_extra_button
        role = "Intrafocal" if is_intrafocal else "Extrafocal"
        button.setText(f"{role}   /   {Path(file_path).name}    ·    {image_data.shape[1]} × {image_data.shape[0]}")
        button.setToolTip(str(file_path))
        label.pupil_center = (com_x, com_y)
        self.display_image(image_data, label)

    def load_intra_image(self):
        """Carga una imagen intra-focal."""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Seleccionar imagen intra-focal",
            self.image_path if self.image_path else "",
            "FITS Files (*.fits *.fit)",
        )
        if file_path:
            self.process_and_display_image(file_path, is_intrafocal=True)

    def load_extra_image(self):
        """Carga una imagen extra-focal."""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Seleccionar imagen extra-focal",
            self.image_path if self.image_path else "",
            "FITS Files (*.fits *.fit)",
        )
        if file_path:
            self.process_and_display_image(file_path, is_intrafocal=False)

    def display_image(self, image_data, label):
        if image_data is not None:
            lo, hi = float(image_data.min()), float(image_data.max())
            normalized_image = np.empty(image_data.shape, dtype=np.uint8)
            scale = 255 / (hi - lo) if hi > lo else 0
            for offset in range(0, len(image_data), 128):
                block = image_data[offset:offset+128]
                normalized_image[offset:offset+128] = (block.astype(float) - lo) * scale

            height, width = normalized_image.shape
            q_image = QImage(
                normalized_image.data, width, height, width, QImage.Format_Grayscale8
            )
            pixmap = q_image.copy()

            if label == self.intra_label:
                self.intra_pixmap = pixmap
            else:
                self.extra_pixmap = pixmap

            self.update_zoom(label, pixmap)

    def run_roddier_test(self):
        """Ejecuta el test de Roddier para analizar el frente de onda."""
        if not self.intra_image_path or not self.extra_image_path:
            QMessageBox.warning(
                self,
                "Error",
                "Por favor, carga las imágenes intra y extra-focal primero.",
            )
            return

        if getattr(self, 'worker', None) and self.worker.isRunning():
            return
        from src.gui.workers import RoddierWorkerThread
        try:
            roddier_dialog = RoddierTestDialog(
                self.intra_image_data, self.extra_image_data, crop_size=250
            )
            if roddier_dialog.exec_() == QDialog.Accepted:
                cropped_intra, cropped_extra = roddier_dialog.get_cropped_images()
                telescope_params = roddier_dialog.get_telescope_params()
                roddier_params = roddier_dialog.get_roddier_params()
                interferogram_params = roddier_dialog.get_interferogram_params()

                if telescope_params is None:
                    QMessageBox.warning(
                        self, "Error", "Error obteniendo parámetros del telescopio."
                    )
                    return

                if roddier_params is None:
                    QMessageBox.warning(
                        self,
                        "Error",
                        "Error obteniendo parámetros del test de Roddier.",
                    )
                    return

                # Validar que se obtuvieron las imágenes recortadas
                if cropped_intra is None or cropped_extra is None:
                    QMessageBox.warning(
                        self, "Error", "No se pudieron obtener las imágenes recortadas."
                    )
                    return

                # Validar parámetros numéricos
                apertura = telescope_params.get("apertura", 900.0)
                focal = telescope_params.get("focal", 7200.0)
                pixel_scale = telescope_params.get("tamano_pixel", 15.0)

                if apertura <= 0 or focal <= 0 or pixel_scale <= 0:
                    QMessageBox.warning(
                        self,
                        "Error",
                        "Los parámetros del telescopio deben ser valores positivos.",
                    )
                    return

                if roddier_params.get("engine") == "iterative":
                    # The compatibility solver needs the full detector and rotates internally.
                    cropped_intra = self.intra_image_data
                    cropped_extra = self.extra_image_data[::-1, ::-1]
                if roddier_params.get("engine") == "wine":
                    exe = os.environ.get("WINRODDIER_EXE") or QFileDialog.getOpenFileName(
                        self, "WinRoddier 3.0 original", "", "WinRoddier (WinRoddier3Pro.exe)")[0]
                    if not exe:
                        return
                    roddier_params.update(executable=exe, intra=self.intra_image_path,
                                          extra=self.extra_image_path)
                self._interferogram_params = interferogram_params
                self._telescope_params = telescope_params

                self.worker = RoddierWorkerThread(
                    cropped_intra, cropped_extra, telescope_params, roddier_params
                )

                # Create progress dialog
                self.progress_dialog = QProgressDialog(
                    "Procesando...", "Cancelar", 0, 100, self
                )
                self.progress_dialog.setWindowTitle("Calculando Test de Roddier")
                self.progress_dialog.setWindowModality(Qt.WindowModal)
                self.progress_dialog.setMinimumDuration(0)
                self.progress_dialog.setAutoClose(True)
                self.progress_dialog.setAutoReset(True)

                # Connect signals
                self.worker.progress.connect(self.progress_dialog.setValue)
                self.worker.status.connect(self.progress_dialog.setLabelText)
                self.worker.finished.connect(self._on_roddier_finished)
                self.worker.error.connect(self._on_roddier_error)
                self.progress_dialog.canceled.connect(self.worker.stop)

                # Start worker thread
                self.worker.start()

        except Exception as e:
            # Capturar cualquier excepción y mostrar error amigable
            error_msg = f"Error durante el test de Roddier: {str(e)}"
            QMessageBox.critical(self, "Error", error_msg)
            print(f"Error detallado: {e}")
            import traceback

            traceback.print_exc()

    def closeEvent(self, event):
        if getattr(self, 'worker', None) and self.worker.isRunning():
            self.worker.stop()
            self.worker.wait()
        super().closeEvent(event)

    def open_opd(self):
        filename, _ = QFileDialog.getOpenFileName(self, "Frente de onda", "", "WinRoddier (*.opd *.OPD)")
        if filename:
            self.display_opd(filename)

    def display_opd(self, filename):
        from src.core.winroddier import load_reference
        path = Path(filename)
        full, coeffs = path.with_name("full.opd"), path.with_name("coefficients.txt")
        bundle = path.name == "front.opd" and full.exists() and coeffs.exists()
        try:
            results = load_reference(path, **(dict(full=full, coefficients=coeffs) if bundle else {}))
        except (OSError, ValueError, np.linalg.LinAlgError) as exc:
            QMessageBox.warning(self, "OPD no válido", str(exc))
            return
        if bundle:
            results['reference_files'] = {item.name: item.read_bytes() for item in (path, full, coeffs)}
        self._telescope_params = {"apertura": results["diameter_mm"]}
        self._interferogram_params = {"fringes": 8, "reference_frequency": 1, "reference_intensity": 1}
        self._on_roddier_finished(results)

    def _on_roddier_finished(self, results):
        """Handle completion of Roddier calculations."""
        try:
            if hasattr(self, "progress_dialog"):
                self.progress_dialog.close()

            from src.gui.dialogs.roddiertestresults import RoddierTestResultsWindow
            results_window = RoddierTestResultsWindow(
                "Resultados del Test de Roddier", self
            )
            results_window.setAttribute(Qt.WA_DeleteOnClose)
            results_window.img_avg = results.get("img_avg")
            results_window.extraction = results.get("extraction")
            results_window.reference_files = results.get("reference_files", {})
            results_window.update_plots(
                zernike_coeffs=results["zernike_coeffs"],
                zernike_base=results["zernike_base"],
                annular_mask=results["annular_mask"],
                interferogram_params=self._interferogram_params,
                telescope_params=self._telescope_params,
                wavefront=results.get("wavefront"),
                radius=results.get("R_out"), center=results.get("center"),
                wavelength_nm=results.get("wavelength_nm", 555),
                engine=results.get("engine", "Modal · Noll"), mode_names=results.get("mode_names"),
                excluded=results.get("excluded", (1,)), aggregate=results.get("aggregate", False),
            )
            results_window.show()

        except Exception as e:
            error_msg = f"Error mostrando resultados: {str(e)}"
            QMessageBox.critical(self, "Error", error_msg)
            import traceback

            traceback.print_exc()

    def _on_roddier_error(self, error_msg):
        """Handle errors from Roddier calculations."""
        # Close progress dialog
        if hasattr(self, "progress_dialog"):
            self.progress_dialog.close()

        # Show error message
        QMessageBox.critical(self, "Error", error_msg)

    def reset_state(self):
        """Resetea el estado de la aplicación a su estado inicial."""
        self.intra_image_path = None
        self.extra_image_path = None
        self.intra_image_data = None
        self.extra_image_data = None
        self.intra_pixmap = None
        self.extra_pixmap = None

        for label in (self.intra_label, self.extra_label):
            label.image = None
            label.setMinimumSize(0, 0)
            label.update()
        self.intra_label.setText("Sin imagen  ·  FITS")
        self.extra_label.setText("Sin imagen  ·  FITS")
        self.load_intra_button.setText("01    Cargar intrafocal…")
        self.load_extra_button.setText("02    Cargar extrafocal…")
        self.load_intra_button.setToolTip("")
        self.load_extra_button.setToolTip("")

        self.zoom_factor = 1.0

    def apply_theme(self):
        self.setStyleSheet(THEME)

    def center_scroll_on_point(self, scroll_area, center_x, center_y):
        """Centra el scroll en un punto específico de la imagen."""
        # Obtener el widget contenido en el scroll area
        content_widget = scroll_area.widget()
        if content_widget is None or content_widget.image is None:
            return

        # Obtener las dimensiones del contenido y del viewport
        content_size = content_widget.size()
        viewport_size = scroll_area.viewport().size()

        # Calcular las posiciones del scroll teniendo en cuenta el zoom
        scroll_x = max(
            0,
            min(
                int(center_x * content_widget.zoom - viewport_size.width() / 2),
                content_size.width() - viewport_size.width(),
            ),
        )
        scroll_y = max(
            0,
            min(
                int(center_y * content_widget.zoom - viewport_size.height() / 2),
                content_size.height() - viewport_size.height(),
            ),
        )

        # Aplicar el scroll después de un pequeño retraso para asegurar que la imagen está cargada
        QTimer.singleShot(0, lambda: self._apply_scroll(scroll_area, scroll_x, scroll_y))

    def _apply_scroll(self, scroll_area, x, y):
        """Aplica el scroll a las coordenadas especificadas."""
        scroll_area.horizontalScrollBar().setValue(x)
        scroll_area.verticalScrollBar().setValue(y)

    def center_both_images(self):
        """Centra ambas imágenes usando el centro de masa."""
        if self.intra_image_data is not None:
            com_y, com_x = calculate_center_of_mass(self.intra_image_data)
            self.center_scroll_on_point(self.intra_scroll, com_x, com_y)

        if self.extra_image_data is not None:
            com_y, com_x = calculate_center_of_mass(self.extra_image_data)
            self.center_scroll_on_point(self.extra_scroll, com_x, com_y)

    def load_default_paths(self):
        """Carga las rutas por defecto desde el archivo config.json."""
        try:
            if self.config_file.exists():
                with open(self.config_file, "r") as f:
                    config = json.load(f)
                    if "image_path" in config:
                        self.image_path = config["image_path"]
                    if "results_path" in config:
                        self.results_path = config["results_path"]
        except Exception as e:
            print(f"Error al cargar las rutas por defecto: {str(e)}")

    def run_config_dialog(self):
        """Muestra el diálogo de configuración."""
        dialog = ConfigDialog(self)
        if dialog.exec_() == QDialog.Accepted:
            config = dialog.get_config()
            self.image_path = config["image_path"]
            self.results_path = config["results_path"]
