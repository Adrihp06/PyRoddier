# Copyright (c) 2025 Adrián Hernández Padrón
# Licensed under the MIT License. See LICENSE file in the project root for full license information.

from astropy.io import fits
import numpy as np


def find_center(img, threshold=0.1):
    """
    Calcula el centro de masa de una imagen con umbral para píxeles significativos.

    Parámetros:
    - img: array 2D - Imagen de entrada
    - threshold: float - Umbral relativo (0-1) para considerar píxeles significativos (default: 0.1)

    Retorna:
    - tuple (cx, cy) - Coordenadas del centro de masa en píxeles (x, y)

    Nota: Esta función normaliza la imagen y aplica un umbral antes de calcular
    el centro de masa para evitar que el ruido de fondo afecte el resultado.
    """
    # Momentos por bloques: no crear dos mallas de 2048×2048 en int64.
    low, high = float(np.min(img)), float(np.max(img))
    rows, cols = img.shape
    if high == low:
        return cols // 2, rows // 2
    total = mx = my = 0.0
    x = np.arange(cols, dtype=float)
    for start in range(0, rows, 128):
        mass = np.subtract(img[start:start+128], low, dtype=float)
        mass[mass <= threshold * (high - low)] = 0
        by_row = mass.sum(axis=1)
        total += by_row.sum()
        mx += x @ mass.sum(axis=0)
        my += np.arange(start, start+len(by_row)) @ by_row
    return (mx / total, my / total) if total else (cols // 2, rows // 2)


def load_fits_image(path, *, native=False):
    """
    Carga una imagen FITS. native conserva el tipo del sensor hasta el recorte.

    Parámetros:
    - path: str - Ruta al archivo FITS

    Retorna:
    - array 2D - Datos de la imagen en formato float64

    Raises:
    - FileNotFoundError: Si el archivo no existe
    - OSError: Si el archivo FITS está corrupto
    """
    with fits.open(path) as hdul:
        data = hdul[0].data
        if data is None or data.ndim != 2:
            raise ValueError("Se necesita una imagen FITS bidimensional")
        if not data.size or not np.isfinite(data).all():
            raise ValueError("El FITS está vacío o contiene muestras no finitas")
        return data.copy() if native else data.astype(np.float64)


def apply_mask(img, mask):
    """
    Aplica una máscara binaria a una imagen.

    Parámetros:
    - img: array 2D - Imagen de entrada
    - mask: array 2D - Máscara binaria (0 o 1)

    Retorna:
    - array 2D - Imagen enmascarada (píxeles fuera de la máscara = 0)
    """
    return img * mask


def calculate_center_of_mass(image):
    """
    Alias de find_center para retrocompatibilidad.

    DEPRECATED: Usar find_center() directamente.
    """
    cx, cy = find_center(image, threshold=0.1)
    return int(cy), int(cx)
