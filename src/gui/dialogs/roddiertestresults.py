import numpy as np
from PyQt5.QtWidgets import (QDialog, QVBoxLayout, QCheckBox, QScrollArea,
                             QWidget, QHBoxLayout, QPushButton, QFileDialog, QInputDialog, QMessageBox, QLabel)
from PyQt5.QtCore import Qt
from src.gui.theme import THEME, style_plot
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from matplotlib.colors import LinearSegmentedColormap
from src.core.interferometry import calculate_interferogram
from src.core.psf import calculate_psf
from src.core.zernike import ZERN_NAMES, calculate_ptv
import os
import json

class RoddierTestResultsWindow(QDialog):
    def __init__(self, title, parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setModal(False)
        self.setStyleSheet(THEME)
        self.resize(1240, 820)
        self.setMinimumSize(760, 550)

        self.zernike_coeffs = None
        self.zernike_base = None
        self.zernike_checks = []
        self.annular_mask = None
        self.interferogram_params = None
        self.telescope_params = None
        self.img_avg = None
        self.reference_files = {}
        self.extraction = None
        self.wavelength_nm = 555  # Por defecto
        self.wavefront = None  # Para calcular PTV

        # Cache for plot objects (optimization)
        self._wavefront_im = None
        self._wavefront_cbar = None
        self._interferogram_im = None
        self._psf_im = None
        self._psf_cbar = None

        # Layout principal
        layout = QVBoxLayout(self)

        layout.setContentsMargins(18, 12, 18, 14)
        layout.setSpacing(12)
        top = QHBoxLayout()
        self.source_label = QLabel()
        self.source_label.setObjectName('metric')
        top.addWidget(self.source_label)
        top.addStretch()
        layout.addLayout(top)
        # Layout para los gráficos
        plots_layout = QHBoxLayout()
        layout.addLayout(plots_layout, 6)

        # Equal image boxes; reserve identical margins even without a color scale.
        for key, title in (("wavefront", "Frente de onda · λ"),
                           ("interferogram", "Interferograma"),
                           ("psf", "PSF · dB respecto al ideal")):
            fig = Figure(figsize=(4, 4), dpi=100)
            heading = fig.text(.5, .94, title, ha="center", va="center", color="#e6edf7", size=11)
            if key == "psf":
                self.psf_heading = heading
            ax = fig.add_axes((.11, .13, .72, .72))
            canvas = FigureCanvas(fig)
            setattr(self, key+"_fig", fig)
            setattr(self, key+"_ax", ax)
            setattr(self, key+"_canvas", canvas)
            plots_layout.addWidget(canvas, 1)
        self.psf_canvas.mpl_connect('scroll_event', self._on_psf_scroll)
        self.psf_canvas.setToolTip("Rueda para acercar o alejar · coordenadas en λ/D")
        self.psf_reference = QCheckBox("PSF WinRoddier (+Z4)")
        self.psf_reference.setToolTip("Suma una vez más el Z4 ajustado solo para la PSF, incluso si ya está activo.")
        self.psf_reference.toggled.connect(self._change_focal_model)
        self.psf_ideal = QCheckBox("PSF ideal")
        self.psf_ideal.setToolTip("Frente plano con la misma máscara y la misma escala")
        self.psf_ideal.toggled.connect(self._display_psf)
        self.psf_peak = QLabel()
        self.psf_peak.setObjectName("muted")
        self.fringe_label = QLabel()
        self.fringe_label.setObjectName("muted")
        self.reset_modes = QPushButton("Restaurar modos")
        self.reset_modes.clicked.connect(self._restore_modes)
        tools = QHBoxLayout()
        tools.addWidget(self.reset_modes)
        tools.addStretch()
        tools.addWidget(self.fringe_label)
        tools.addStretch()
        tools.addWidget(self.psf_peak)
        tools.addWidget(self.psf_reference)
        tools.addWidget(self.psf_ideal)
        layout.addLayout(tools)

        # Layout para la parte inferior (Zernike modes y histograma)
        bottom_layout = QHBoxLayout()
        layout.addLayout(bottom_layout, 5)

        # Contenedor para los modos de Zernike (izquierda)
        zernike_container = QWidget()
        zernike_layout = QVBoxLayout(zernike_container)
        bottom_layout.addWidget(zernike_container, stretch=4)

        # Botones para marcar/desmarcar todos los modos
        select_buttons_layout = QHBoxLayout()
        select_all_button = QPushButton("Marcar todos")
        select_all_button.clicked.connect(self._select_all_modes)
        deselect_all_button = QPushButton("Desmarcar todos")
        deselect_all_button.clicked.connect(self._deselect_all_modes)
        select_buttons_layout.addWidget(select_all_button)
        select_buttons_layout.addWidget(deselect_all_button)
        zernike_layout.addLayout(select_buttons_layout)

        # Área de scroll para los checkboxes
        self.checkbox_area = QScrollArea()
        self.checkbox_widget = QWidget()
        self.checkbox_layout = QVBoxLayout(self.checkbox_widget)
        self.checkbox_area.setWidgetResizable(True)
        self.checkbox_area.setWidget(self.checkbox_widget)
        zernike_layout.addWidget(self.checkbox_area)
        
        # Etiqueta para mostrar el RMS
        self.rms_label = QLabel()
        self.rms_label.setObjectName('metric')
        top.addWidget(self.rms_label)
        self.ptv_label = QLabel()
        self.ptv_label.setObjectName('metric')
        top.addWidget(self.ptv_label)

        # Contenedor para el histograma (derecha)
        histogram_container = QWidget()
        histogram_layout = QVBoxLayout(histogram_container)
        bottom_layout.addWidget(histogram_container, stretch=6)

        # Figura para el histograma
        self.histogram_fig = Figure(figsize=(5, 5), dpi=100)
        self.histogram_ax = self.histogram_fig.add_subplot(111)
        self.histogram_canvas = FigureCanvas(self.histogram_fig)
        histogram_layout.addWidget(self.histogram_canvas)

        # Botones inferiores
        button_layout = QHBoxLayout()
        export_button = QPushButton("Exportar Resultados")
        export_button.setObjectName('primary')
        export_button.clicked.connect(self.export_results)
        close_button = QPushButton("Cerrar")
        close_button.clicked.connect(self.accept)
        self.compare_button = QPushButton("Comparar Zernike con WinRoddier…")
        self.compare_button.clicked.connect(self.compare_zernike)
        self.compare_button.hide()
        button_layout.addWidget(self.compare_button)
        button_layout.addWidget(export_button)
        button_layout.addWidget(close_button)
        layout.addLayout(button_layout)

    def update_plots(self, zernike_coeffs, zernike_base, annular_mask, interferogram_params,
                     telescope_params, wavefront=None, wavelength_nm=555, *,
                     engine="Modal · Noll", mode_names=None, excluded=(1,), aggregate=False,
                     radius=None, center=None):
        self.pupil_center = center
        y, x = np.nonzero(annular_mask)
        self.diameter = 2*radius if radius is not None else max(np.ptp(x), np.ptp(y), 1)
        self._ideal_db = None
        self.engine = engine
        self.compare_button.setVisible(engine.startswith('Fourier') and aggregate
                                       and len(zernike_coeffs) == 23)
        self.mode_names = mode_names or ZERN_NAMES
        self.aggregate = aggregate
        self.excluded = excluded
        self.source_label.setText(f"{engine}   /   {wavelength_nm:g} nm")
        self.zernike_coeffs = zernike_coeffs
        self.zernike_base = zernike_base
        self.annular_mask = annular_mask
        self.interferogram_params = interferogram_params
        self.telescope_params = telescope_params
        self.wavefront = wavefront
        self.wavelength_nm = wavelength_nm

        from src.core.reference_optics import supports_reference_psf
        can_compare = supports_reference_psf(radius, center, len(zernike_coeffs), aggregate)
        self.psf_reference.blockSignals(True)
        self.psf_reference.setVisible(can_compare)
        self.psf_reference.setChecked(can_compare)
        self.psf_reference.blockSignals(False)
        self._create_checkboxes()
        self._on_checkbox_changed()
        for fig in (self.wavefront_fig, self.interferogram_fig, self.psf_fig, self.histogram_fig):
            for ax in fig.axes:
                style_plot(fig, ax)
            fig.canvas.draw_idle()

    def compare_zernike(self):
        from src.core.winroddier import read_coefficients
        from PyQt5.QtWidgets import QTableWidget, QTableWidgetItem, QAbstractItemView
        path, _ = QFileDialog.getOpenFileName(
            self, 'Coeficientes de WinRoddier de la misma pareja', '', 'Coeficientes (*.txt);;Todos (*)')
        if not path:
            return
        try:
            original = read_coefficients(path)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, 'Referencia no válida', str(exc))
            return
        dialog = QDialog(self)
        dialog.setWindowTitle('Zernike · PyRoddier − WinRoddier')
        layout = QVBoxLayout(dialog)
        layout.addWidget(QLabel('22 modos anulares antes del filtrado. El TXT no identifica la pareja: '
                                'comprueba que sea la misma.'))
        table = QTableWidget(22, 7)
        table.setHorizontalHeaderLabels(['Modo', 'Activo', 'WinRoddier (nm)', 'PyRoddier (nm)',
                                         'Δ (nm)', '|Δ| (nm)', 'Error abs. (%)'])
        table.verticalHeader().hide()
        table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        for i, ref in enumerate(original):
            val = self.zernike_coeffs[i]*self.wavelength_nm
            delta = val-ref
            row = [f'Z{i+1} · {self.mode_names[i]}',
                   'Sí' if self.zernike_checks[i].isChecked() else 'No',
                   f'{ref:.10f}', f'{val:.10f}', f'{delta:+.6g}', f'{abs(delta):.6g}',
                   f'{100*abs(delta/ref):.6g}' if ref else '—']
            for j, text in enumerate(row):
                item = QTableWidgetItem(text)
                if j >= 2:
                    item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                table.setItem(i, j, item)
        table.resizeColumnsToContents()
        layout.addWidget(table)
        layout.addWidget(QLabel('Z1 es pistón. Error = 100 × |Δ| / |WinRoddier|. '
                                'Si la referencia es cero, el porcentaje no está definido.'))
        dialog.resize(1080, 740)
        dialog.exec_()

    def _create_checkboxes(self):
        for cb in self.zernike_checks:
            self.checkbox_layout.removeWidget(cb)
            cb.deleteLater()
        self.zernike_checks = []

        for i, coeff in enumerate(self.zernike_coeffs):
            name = self.mode_names[i]
            if self.aggregate and i == len(self.zernike_coeffs)-1:
                label = name
            else:
                label = f"Z{i+1:02d}   {name}   ·   {coeff*self.wavelength_nm:+.2f} nm   ({coeff:.4f} λ)"
            cb = QCheckBox(label)
            cb.setChecked(i+1 not in self.excluded)
            cb.stateChanged.connect(self._on_checkbox_changed)

            self.checkbox_layout.addWidget(cb)
            self.zernike_checks.append(cb)

    def _active_map(self):
        return self._selected

    def _update_rms_display(self):
        if self.zernike_coeffs is None or not self.zernike_checks:
            return
        rms_value = np.std(self._active_map()[self.annular_mask.astype(bool)])

        # Convertir a otras unidades para mostrar
        wavelength_mm = self.wavelength_nm / 1e6  # nm a mm
        rms_um = rms_value * wavelength_mm * 1000  # λ a µm
        rms_nm = rms_value * wavelength_mm * 1e6   # λ a nm

        self.rms_label.setToolTip(f"Sin pistón · {rms_um:.4f} µm")
        self.rms_label.setText(
            f"RMS   {rms_nm:.2f} nm   ·   {rms_value:.4f} λ"
        )

    def _update_ptv_display(self):
        """Actualiza la etiqueta del PTV basado en el wavefront activo"""
        if self.annular_mask is None:
            self.ptv_label.setText("PTV: No disponible")
            return

        try:
            active_wavefront = self._active_map()
            # Calcular PTV del wavefront activo
            ptv_value = calculate_ptv(active_wavefront, self.annular_mask)

            # Convertir a otras unidades
            wavelength_mm = self.wavelength_nm / 1e6  # nm a mm
            ptv_um = ptv_value * wavelength_mm * 1000  # λ a µm
            ptv_nm = ptv_value * wavelength_mm * 1e6   # λ a nm

            self.ptv_label.setToolTip(f"Pico-valle · {ptv_um:.4f} µm")
            self.ptv_label.setText(
                f"PV   {ptv_nm:.2f} nm   ·   {ptv_value:.4f} λ"
            )
        except Exception as e:
            self.ptv_label.setText(f"PTV: Error al calcular ({str(e)})")

    def _on_checkbox_changed(self):
        """Reconstruir una sola vez para todas las métricas y gráficos."""
        active = np.array([cb.isChecked() for cb in self.zernike_checks])
        self._selected = np.einsum('i,ijk->jk', self.zernike_coeffs * active, self.zernike_base)
        self._update_rms_display()
        self._update_ptv_display()
        self._update_wavefront_plot()
        self._update_histogram()

    def _update_wavefront_plot(self):
        if self.zernike_base is None or self.zernike_coeffs is None:
            return

        active_contrib = self._active_map()

        # Aplicar máscara anular si existe
        if hasattr(self, 'annular_mask') and self.annular_mask is not None:
            # Crear una máscara para los valores fuera de la pupila
            mask = self.annular_mask == 0
            # Crear un array enmascarado
            active_contrib = np.ma.masked_array(active_contrib, mask=mask)

        # Conservar la orientación de la matriz FITS en pantalla
        wavefront_for_calc = np.ma.getdata(active_contrib)  # sin máscara, sin rotación
        wavefront_for_display = np.flipud(active_contrib)   # solo para mostrar

        # Paleta «Fausses couleurs 1» de la documentación de WinRoddier.
        cmap = LinearSegmentedColormap.from_list(
            "frente", ["black", "#ff00ff", "blue", "cyan", "lime", "yellow", "red"]
        )
        cmap.set_bad('#121f31')

        # Optimización: reutilizar objetos existentes en lugar de recrear
        if self._wavefront_im is None:
            # Primera vez: crear todo
            self.wavefront_ax.clear()
            self._wavefront_im = self.wavefront_ax.imshow(
                wavefront_for_display,
                origin='lower',
                cmap=cmap, interpolation='nearest',
                aspect='equal'
            )
            if self._wavefront_cbar is None:
                self._wavefront_cbar = self._colorbar(self.wavefront_fig, self.wavefront_ax,
                                                      self._wavefront_im)
            self.wavefront_ax.set_axis_off()
        else:
            # Actualizar datos existentes (más rápido)
            self._wavefront_im.set_data(wavefront_for_display)
            self._wavefront_im.set_clim(vmin=wavefront_for_display.min(), vmax=wavefront_for_display.max())
            if self._wavefront_cbar is not None:
                self._wavefront_cbar.update_normal(self._wavefront_im)

        # Usar draw_idle() para mejor rendimiento
        self.wavefront_canvas.draw_idle()

        # Actualizar el interferograma y la PSF
        self._update_interferogram_plot(wavefront_for_calc)
        self._update_psf_plot(wavefront_for_calc)

    @staticmethod
    def _colorbar(fig, ax, image):
        scale = ax.inset_axes([1.04, .03, .042, .94])
        bar = fig.colorbar(image, cax=scale)
        scale.tick_params(colors="#b4c6de", labelsize=8, length=2)
        bar.outline.set_visible(False)
        return bar

    def _update_interferogram_plot(self, wavefront):
        opts = self.interferogram_params
        cycles = opts.get('fringes', 1)*opts['reference_frequency']
        horizontal = opts.get('horizontal', False)
        data = calculate_interferogram(
            wavefront, cycles, opts['reference_intensity'], self.annular_mask,
            diameter=self.diameter, center=self.pupil_center, horizontal=horizontal)
        orientation = "horizontales" if horizontal else "verticales"
        self.fringe_label.setText(f"Referencia · {cycles:g} franjas {orientation}")
        if self._interferogram_im is None:
            self._interferogram_im = self.interferogram_ax.imshow(
                data, cmap='gray', vmin=0, vmax=1, interpolation='nearest', origin='upper')
            self.interferogram_ax.set_axis_off()
        else:
            self._interferogram_im.set_data(data)
        self.interferogram_canvas.draw_idle()

    def _change_focal_model(self):
        self._ideal_db = None
        self._update_psf_plot(self._active_map())
        limit = min(16, self.diameter*.45)
        self.psf_ax.set(xlim=(-limit, limit), ylim=(-limit, limit))

    def _focal_plane(self, wavefront, *, ideal=False):
        if self.psf_reference.isChecked():
            from src.core.reference_optics import reference_psf
            z4 = 0 if ideal else self.zernike_coeffs[3]*self.zernike_base[3]
            raw, normalization, n = reference_psf(
                wavefront, self.annular_mask, self.pupil_center, self.diameter/2, z4)
            step = self.diameter/n
            half = len(raw)//2
            lo, hi = (-half+.5)*step, (half+.5)*step
            self._extent = (lo, hi, -hi, -lo)
            intensity = raw/normalization
            # Keep linear samples for the palette: dB export clips faint pixels.
            if ideal:
                self._ideal_linear = intensity
            else:
                self._actual_linear = intensity
            return 10*np.log10(np.maximum(intensity, 1e-10)), intensity.max()
        factor = max(1, min(4, 2048//max(wavefront.shape)))
        intensity, _ = calculate_psf(wavefront, self.annular_mask, self.wavelength_nm,
                                     oversample=factor, ideal_peak=True)
        height, width = intensity.shape
        def edges(n):
            return (-(n//2)-.5)*self.diameter/n, (n-n//2-.5)*self.diameter/n
        bottom, top = edges(height)
        self._extent = (*edges(width), -top, -bottom)
        return 10*np.log10(np.maximum(intensity, 1e-10)), intensity.max()

    def _update_psf_plot(self, wavefront):
        self._actual_db, self.peak_ratio = self._focal_plane(wavefront)
        self._display_psf()

    def _display_psf(self):
        ideal = self.psf_ideal.isChecked()
        if ideal and self._ideal_db is None:
            self._ideal_db, _ = self._focal_plane(np.zeros_like(self._selected), ideal=True)
        data = self._ideal_db if ideal else self._actual_db
        compatible = self.psf_reference.isChecked()
        if compatible:
            from src.core.reference_optics import reference_rgb
            data = reference_rgb(self._ideal_linear if ideal else self._actual_linear)
            label = "PSF ideal · lineal" if ideal else "PSF WinRoddier · +Z4 · lineal"
        else:
            label = "PSF ideal · dB" if ideal else "PSF activa · dB respecto al ideal"
        self.psf_heading.set_text(label)
        self.psf_peak.setText("Pico ideal · 100 %" if ideal else
                              f"Pico / ideal · {self.peak_ratio:.2%}")
        if self._psf_im is None:
            self._psf_im = self.psf_ax.imshow(
                data, cmap='inferno', origin='upper', extent=self._extent,
                interpolation='nearest', vmin=-50, vmax=0)
            self._psf_cbar = self._colorbar(self.psf_fig, self.psf_ax, self._psf_im)
            limit = min(16, self.diameter*.45)
            self.psf_ax.set(xlim=(-limit, limit), ylim=(-limit, limit), xlabel="λ/D")
            self.psf_ax.xaxis.label.set_color("#a6bad1")
        else:
            self._psf_im.set_data(data)
            self._psf_im.set_extent(self._extent)
        self._psf_cbar.ax.set_visible(not compatible)
        self.psf_canvas.draw_idle()

    def _on_psf_scroll(self, event):
        """Manejador del evento de scroll para hacer zoom en la PSF."""
        if event.inaxes != self.psf_ax:
            return

        # Obtener los límites actuales
        xlim = self.psf_ax.get_xlim()
        ylim = self.psf_ax.get_ylim()

        # Calcular el centro del zoom
        x_center = (xlim[0] + xlim[1]) / 2
        y_center = (ylim[0] + ylim[1]) / 2

        # Factor de zoom (aumentar o disminuir)
        zoom_factor = 1/1.1 if event.button == 'up' else 1.1

        # Aplicar el zoom manteniendo el centro
        new_width = (xlim[1] - xlim[0]) * zoom_factor
        new_height = (ylim[1] - ylim[0]) * zoom_factor

        if new_width > self.diameter or new_width < 1:
            return

        self.psf_ax.set_xlim(x_center - new_width/2, x_center + new_width/2)
        self.psf_ax.set_ylim(y_center - new_height/2, y_center + new_height/2)

        # Redibujar el canvas (usar draw_idle para mejor rendimiento)
        self.psf_canvas.draw_idle()

    def export_results(self):
        try:
            self._save_results()
        except (ValueError, OSError) as exc:
            QMessageBox.warning(self, "No se pudo exportar", str(exc))

    def _save_results(self):
        # Pedir nombre para la carpeta
        folder_name, ok = QInputDialog.getText(
            self,
            "Guardar Resultados",
            "Introduce el nombre para la carpeta de resultados:",
            text="resultados_roddier"
        )

        if not ok or not folder_name:
            return

        if os.path.basename(folder_name) != folder_name or folder_name in ('.', '..'):
            QMessageBox.warning(self, "Nombre no válido", "Escriba solo el nombre de la carpeta.")
            return

        # Obtener el path de resultados del archivo de configuración
        config_file = os.path.join(os.path.expanduser('~'), '.pyroddier', 'config.json')
        try:
            with open(config_file, 'r') as f:
                config = json.load(f)
                results_path = config.get('results_path', '')
        except Exception as e:
            QMessageBox.warning(self, "Error", f"Error al leer el archivo de configuración: {str(e)}")
            return

        if not results_path:
            QMessageBox.warning(self, "Error", "No se ha configurado una ruta de resultados. Por favor, configure la ruta en el menú de configuración.")
            return

        # Crear la carpeta dentro del path de resultados
        results_path = os.path.join(results_path, folder_name)
        if os.path.exists(results_path):
            QMessageBox.warning(self, "Carpeta existente", "Elija un nombre nuevo para no sobrescribir resultados.")
            return
        os.makedirs(results_path)

        for name, content in self.reference_files.items():
            with open(os.path.join(results_path, name), 'wb') as out:
                out.write(content)
        from src import __author__, __version__
        import csv
        count = len(self.zernike_coeffs)-int(self.aggregate)
        if count:
            with open(os.path.join(results_path, 'zernike.csv'), 'w', newline='',
                      encoding='utf-8-sig') as file:
                writer = csv.writer(file)
                writer.writerow(['modo', 'nombre', 'activo', 'ondas', 'nm'])
                for i, value in enumerate(self.zernike_coeffs[:count]):
                    writer.writerow([i+1, self.mode_names[i], int(self.zernike_checks[i].isChecked()),
                                     value, value*self.wavelength_nm])
        np.savez_compressed(os.path.join(results_path, 'wavefront.npz'),
                            waves=self._active_map(), mask=self.annular_mask,
                            wavelength_nm=self.wavelength_nm,
                            interferogram=np.asarray(self._interferogram_im.get_array()),
                            psf_db=self._actual_db, psf_extent_lambda_D=self._extent)
        # Guardar las figuras
        self.wavefront_fig.savefig(os.path.join(results_path, 'wavefront.png'), dpi=300, bbox_inches='tight')
        self.interferogram_fig.savefig(os.path.join(results_path, 'interferogram.png'), dpi=300, bbox_inches='tight')
        self.histogram_fig.savefig(os.path.join(results_path, 'histogram.png'), dpi=300, bbox_inches='tight')
        # Always export both with the current field of view, regardless of the toggle.
        ideal = self.psf_ideal.isChecked()
        try:
            for flat, filename in ((False, 'psf.png'), (True, 'psf_ideal.png')):
                self.psf_ideal.setChecked(flat)
                self.psf_fig.savefig(os.path.join(results_path, filename), dpi=300, bbox_inches='tight')
        finally:
            self.psf_ideal.setChecked(ideal)
        # Guardar los coeficientes de Zernike en un archivo JSON
        zernike_data = {
            'coeficientes': self.zernike_coeffs[:len(self.zernike_coeffs)-int(self.aggregate)].tolist(),
            'motor': self.engine,
            'autor_software': __author__,
            'pyroddier_version': __version__,
            'diametro_pupila_px': float(self.diameter),
            'centro_xy_px': list(map(float, self.pupil_center)) if self.pupil_center is not None else None,
            'extraccion_fourier': self.extraction,
            'psf_z4_adicional_nm': (float(self.zernike_coeffs[3]*self.wavelength_nm)
                                    if self.psf_reference.isChecked() else 0.),
            'psf_vista': 'ideal' if self.psf_ideal.isChecked() else 'activa',
            'pico_psf_activa_relativo': float(self.peak_ratio),
            'convencion': ('OPD sin descomponer' if len(self.zernike_coeffs) == 1 and self.aggregate
                           else 'Mahajan · cos/sen' if self.aggregate else 'Noll'),
            'unidades': 'ondas',
            'componentes': list(self.mode_names[:len(self.zernike_coeffs)]),
            'wavelength_nm': self.wavelength_nm,
            'modos_activos': [i+1 for i, cb in enumerate(self.zernike_checks) if cb.isChecked()],
            'rms_ondas': float(np.std(self._active_map()[self.annular_mask.astype(bool)])),
            'ptv_ondas': float(calculate_ptv(self._active_map(), self.annular_mask)),
            'parametros_telescopio': self.telescope_params,
            'parametros_interferograma': self.interferogram_params
        }

        with open(os.path.join(results_path, 'zernike_coeffs.json'), 'w') as f:
            json.dump(zernike_data, f, indent=4)

        # Mostrar mensaje de éxito
        QMessageBox.information(
            self,
            "Éxito",
            f"Resultados guardados en:\n{results_path}"
        )

    def _set_modes(self, enabled):
        for j, cb in enumerate(self.zernike_checks, 1):
            cb.blockSignals(True)
            cb.setChecked(enabled(j))
            cb.blockSignals(False)
        self._on_checkbox_changed()

    def _restore_modes(self):
        self._set_modes(lambda j: j not in self.excluded)

    def _select_all_modes(self):
        self._set_modes(lambda j: True)

    def _deselect_all_modes(self):
        self._set_modes(lambda j: False)

    def _update_histogram(self):
        if self.zernike_coeffs is None:
            return

        count = len(self.zernike_coeffs) - int(self.aggregate)
        ax = self.histogram_ax
        ax.clear()
        if not count:
            ax.text(.5, .5, "OPD sin tabla de coeficientes", ha='center', color='#a6bad1')
            ax.set_axis_off()
            return
        values = self.zernike_coeffs[:count] * self.wavelength_nm
        active = [cb.isChecked() for cb in self.zernike_checks[:count]]
        values = np.where(active, values, 0)
        colors = np.where(values < 0, '#f4a680', '#63e0c3')
        ax.bar(np.arange(1, count+1), values, color=colors, width=.68)
        ax.set_xticks(np.arange(1, count+1))
        ax.set_xticklabels([str(i+1) for i in range(count)])
        ax.set_title("Modos activos de Zernike · nm", fontsize=11)
        style_plot(self.histogram_fig, ax)
        ax.axhline(0, color='#7c91ab', lw=.7)
        ax.grid(axis='y', color='#73859d', alpha=.2)
        ax.set_axisbelow(True)
        self.histogram_fig.subplots_adjust(left=.13, right=.97, bottom=.16, top=.86)
        self.histogram_canvas.draw_idle()
