# Copyright (c) 2025 Adrián Hernández Padrón
# Licensed under the MIT License. See LICENSE file in the project root for full license information.

"""
Worker threads for PyRoddier GUI.
Handles background processing to prevent GUI freezing.
"""

from PyQt5.QtCore import QThread, pyqtSignal
import numpy as np


class RoddierWorkerThread(QThread):
    """
    Worker thread for running Roddier test calculations in the background.

    Signals:
        progress: int - Progress percentage (0-100)
        status: str - Status message
        finished: dict - Results dictionary with all calculated data
        error: str - Error message if calculation fails
    """

    # Signals
    progress = pyqtSignal(int)
    status = pyqtSignal(str)
    finished = pyqtSignal(dict)
    error = pyqtSignal(str)

    def __init__(self, cropped_intra, cropped_extra, telescope_params, roddier_params):
        """
        Initialize the worker thread.

        Args:
            cropped_intra: Intra-focal image
            cropped_extra: Extra-focal image
            telescope_params: Dictionary with telescope parameters
            roddier_params: Dictionary with Roddier test parameters
        """
        super().__init__()
        self.cropped_intra = cropped_intra
        self.cropped_extra = cropped_extra
        self.telescope_params = telescope_params
        self.roddier_params = roddier_params
        self._is_running = True

    def run(self):
        """Execute the Roddier test calculations in the background."""
        try:
            # Extract parameters
            apertura = self.telescope_params.get('apertura', 900.0)
            focal = self.telescope_params.get('focal', 7200.0)
            pixel_scale = self.telescope_params.get('tamano_pixel', 15.0)
            binning = str(self.telescope_params.get('binning', '1x1')).lower().split('x')
            if len(binning) == 1:
                binning *= 2
            if len(binning) != 2 or int(binning[0]) != int(binning[1]) or int(binning[0]) < 1:
                raise ValueError("Se requiere binning cuadrado, por ejemplo 2x2")
            pixel_scale *= int(binning[0])
            max_order = self.roddier_params.get('max_order', 23)
            threshold = self.roddier_params.get('threshold', 0.5)
            wavelength_nm = self.roddier_params.get('wavelength_nm', 555)  # Por defecto 555nm (luz verde)

            engine = self.roddier_params.get('engine', 'modal')
            if engine == 'wine':
                from pathlib import Path
                from tempfile import TemporaryDirectory
                from src.core.wine_reference import run_original
                self.status.emit('WinRoddier 3.0 · reconstrucción y exportación con Wine…')
                self.progress.emit(10)
                with TemporaryDirectory() as output:
                    data = run_original(self.roddier_params['executable'],
                                        self.roddier_params['intra'], self.roddier_params['extra'],
                                        apertura, focal, pixel_scale, output,
                                        cancelled=lambda: not self._is_running)
                    data["reference_files"] = {p.name: p.read_bytes() for p in Path(output).iterdir()}
                if self._is_running:
                    self.progress.emit(100)
                    self.finished.emit(data)
                return
            if engine == 'iterative':
                from src.core.iterative import reconstruct_iterative
                self.status.emit('Fourier iterativo · extracción y compensación óptica…')
                data = reconstruct_iterative(
                    self.cropped_intra, self.cropped_extra, apertura, focal, pixel_scale,
                    wavelength_nm, cancelled=lambda: not self._is_running, progress=self.progress.emit)
                if self._is_running:
                    self.progress.emit(100)
                    self.finished.emit(data)
                return
            if engine == 'fourier':
                from src.core.fourier import reconstruct_fourier
                self.status.emit('Resolviendo el laplaciano sobre la pupila…')
                self.progress.emit(10)
                data = reconstruct_fourier(self.cropped_intra, self.cropped_extra, apertura,
                                           focal, pixel_scale, threshold, wavelength_nm,
                                           levels_adu=self.roddier_params.get("levels_adu"),
                                           chords=self.roddier_params.get("chords", False))
                if self._is_running:
                    self.progress.emit(100)
                    self.finished.emit(data)
                return

            from src.core.roddier import reconstruct_modes
            from src.core.optical_preprocessing import preprocess_roddier
            # Stage 1: Preprocessing (0-30%)
            self.status.emit("Preprocesando imágenes...")
            self.progress.emit(5)

            if not self._is_running:
                return

            delta_I_norm, annular_mask, center, R_out, dz_mm, img_avg = preprocess_roddier(
                self.cropped_intra,
                self.cropped_extra,
                apertura=apertura,
                focal=focal,
                pixel_scale=pixel_scale,
                threshold=threshold, return_intensity=True
            )

            self.progress.emit(30)

            # Validate preprocessing results
            if delta_I_norm is None or annular_mask is None:
                self.error.emit("Error en el preprocesamiento de imágenes.")
                return

            if not np.any(annular_mask):
                self.error.emit("No se encontraron píxeles válidos en la máscara anular.")
                return

            # Stage 2: Modal reconstruction (30-90%)
            self.status.emit("Calculando frente de onda...")
            self.progress.emit(35)

            if not self._is_running:
                return

            zernike_coeffs, zernike_base = reconstruct_modes(
                delta_I_norm, annular_mask, wavelength_nm, dz_mm,
                pixel_size_um=pixel_scale, center=center, radius=R_out,
                intensity=img_avg, max_order=max_order,
            )
            wavefront = np.einsum('i,ijk->jk', zernike_coeffs, zernike_base)
            if not np.all(np.isfinite(wavefront)):
                raise ValueError("Frente de onda no finito")

            self.progress.emit(90)

            # Validate coefficients
            if zernike_coeffs is None or len(zernike_coeffs) == 0:
                self.error.emit("Error en el ajuste de coeficientes de Zernike.")
                return

            # Stage 3: Finalization (90-100%)
            self.status.emit("Finalizando...")
            self.progress.emit(95)

            if not self._is_running:
                return

            # Prepare results
            results = {
                'zernike_coeffs': zernike_coeffs,
                'zernike_base': zernike_base,
                'annular_mask': annular_mask,
                'wavefront': wavefront,
                'img_avg': img_avg,
                'center': center,
                'R_out': R_out,
                'dz_mm': dz_mm,
                'wavelength_nm': wavelength_nm
            }

            self.progress.emit(100)
            self.status.emit("Completado")

            # Emit finished signal with results
            self.finished.emit(results)

        except InterruptedError:
            if self._is_running:
                self.error.emit("Cálculo interrumpido")
        except Exception as e:
            error_msg = f"Error durante el cálculo: {str(e)}"
            self.error.emit(error_msg)
            import traceback
            traceback.print_exc()

    def stop(self):
        """Stop the worker thread gracefully."""
        self._is_running = False
        self.requestInterruption()
