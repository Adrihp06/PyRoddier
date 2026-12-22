from scipy.fft import irfft2, next_fast_len, rfft2
from scipy.ndimage import shift
from src.common.utils import find_center
import numpy as np

def align_images(intra_img, extra_img):
    """
    Alinea dos imágenes usando correlación cruzada FFT.

    Calcula el desplazamiento necesario para alinear la imagen extra-focal con la intra-focal
    mediante correlación cruzada en el dominio de Fourier.

    Parámetros:
    - intra_img: array 2D - Imagen intra-focal de referencia
    - extra_img: array 2D - Imagen extra-focal a alinear

    Retorna:
    - extra_aligned: array 2D - Imagen extra-focal alineada
    - shift_values: array 1D - Vector de desplazamiento aplicado [dy, dx] en píxeles

    Nota: Usa interpolación cúbica (order=3) para el desplazamiento subpíxel.
    """
    # Linear cross-correlation with the same crop as fftconvolve(..., 'same').
    # Import the FFT module alone, not the complete signal processing package.
    height, width = intra_img.shape
    shape = (next_fast_len(2*height-1), next_fast_len(2*width-1))
    spectra = rfft2(intra_img, shape) * rfft2(extra_img[::-1, ::-1], shape)
    full = irfft2(spectra, shape)
    top, left = (height-1)//2, (width-1)//2
    corr = full[top:top+height, left:left+width]
    max_corr_pos = np.array(np.unravel_index(np.argmax(corr), corr.shape))
    center = np.array(intra_img.shape) // 2
    # El pico ya mide la corrección que se debe aplicar a extra.
    shift_values = (max_corr_pos - center).astype(float)
    for axis, pos in enumerate(max_corr_pos):
        if 0 < pos < corr.shape[axis] - 1:
            line = corr[:, max_corr_pos[1]] if axis == 0 else corr[max_corr_pos[0]]
            left, peak, right = line[pos-1:pos+2]
            curvature = left - 2 * peak + right
            if curvature < 0:
                shift_values[axis] += (left - right) / (2 * curvature)
    shift_values[np.abs(shift_values) < 1e-8] = 0
    extra_aligned = shift(extra_img, shift_values, order=3, mode='constant', cval=0)

    return extra_aligned, shift_values

def generate_annular_mask(intra, extra_aligned):
    """
    Genera una máscara anular basada en el umbral de intensidad de ambas imágenes.

    Crea una máscara binaria combinando las regiones donde ambas imágenes superan
    el 5% de su intensidad máxima.

    Parámetros:
    - intra: array 2D - Imagen intra-focal
    - extra_aligned: array 2D - Imagen extra-focal alineada

    Retorna:
    - array 2D - Máscara binaria (booleana) donde ambas imágenes son válidas

    Nota: Umbral fijo de 5% del máximo de cada imagen.
    """
    valid_intra = intra > (0.05 * intra.max())
    valid_extra = extra_aligned > (0.05 * extra_aligned.max())
    return valid_intra & valid_extra

def generate_perfect_annular_mask(cx, cy, R_in, R_out, img):
    """
    Genera una máscara anular perfecta (geométrica) centrada en (cx, cy).

    Crea una máscara binaria definida por dos radios (interior y exterior) centrada
    en un punto específico.

    Parámetros:
    - cx: float - Coordenada x del centro en píxeles
    - cy: float - Coordenada y del centro en píxeles
    - R_in: float - Radio interior del anillo en píxeles
    - R_out: float - Radio exterior del anillo en píxeles
    - img: array 2D - Imagen de referencia (solo para obtener dimensiones)

    Retorna:
    - array 2D - Máscara binaria (booleana): True donde R_in <= r <= R_out

    Nota: Útil para pupila anular (telescopios con obstrucción central).
    """
    y, x = np.indices(img.shape)
    r = np.sqrt((x - cx)**2 + (y - cy)**2)
    return (r >= R_in) & (r <= R_out)


def estimate_radii(img, cx, cy, threshold=0.5):
    """
    Estima los radios interior y exterior de la pupila anular a partir de una imagen.

    Interpola los cruces de umbral del perfil radial de intensidad media.

    Parámetros:
    - img: array 2D - Imagen de la pupila
    - cx: float - Coordenada x del centro en píxeles
    - cy: float - Coordenada y del centro en píxeles
    - threshold: float - Umbral relativo (0-1) respecto al máximo (default: 0.5)

    Retorna:
    - R_out: float - Radio exterior en píxeles (máximo)
    - R_in: float - Radio interior en píxeles (mínimo)

    Nota: Útil para telescopios con obstrucción central (diseño Cassegrain, etc.)
    """
    # Promediar en azimut reduce la influencia de extremos locales.
    y, x = np.indices(img.shape)
    bins = np.rint(np.hypot(x - cx, y - cy)).astype(int).ravel()
    counts = np.bincount(bins)
    profile = np.bincount(bins, img.ravel()) / np.maximum(counts, 1)
    above = np.flatnonzero(profile > threshold * profile.max())
    if not above.size:
        raise ValueError("No se detectó una pupila")
    lo, hi = above[0], above[-1]
    level = threshold * profile.max()
    inner = 0.0 if lo == 0 else lo - (profile[lo] - level) / (profile[lo] - profile[lo-1])
    outer = float(hi)
    if hi + 1 < len(profile):
        outer += (profile[hi] - level) / (profile[hi] - profile[hi+1])
    return outer, inner


def estimate_defocus_mm(r_px, pixel_size_um, focal_length_mm, aperture_mm):
    """
    Estima la cantidad de desenfoque (dz) en milímetros usando el radio observado de la imagen desenfocada.

    Parámetros:
    - r_px: radio en píxeles del patrón desenfocado (estimado sobre la imagen promedio)
    - pixel_size_um: tamaño de píxel en micras
    - focal_length_mm: focal del telescopio en mm
    - aperture_mm: apertura del telescopio en mm

    Retorna:
    - dz_mm: distancia de desenfoque en milímetros
    """
    pixel_size_mm = pixel_size_um / 1000
    theta = np.arctan((aperture_mm / 2) / focal_length_mm)
    dz_mm = (r_px * pixel_size_mm) / np.tan(theta)
    return dz_mm

def preprocess_roddier(intra_image, extra_image, apertura=900, focal=7200,
                          pixel_scale=15, threshold=0.5, *, return_intensity=False):
    """
    Preprocesa las imágenes intra y extra-focales para el análisis de Roddier.
    
    Args:
        intra_image: Imagen intra-focal
        extra_image: Imagen extra-focal
        apertura: Apertura del telescopio en mm
        focal: Distancia focal en mm
        pixel_scale: Escala de pixel en micras
        threshold: Umbral para estimación de radios
    
    Returns:
        Diferencia de flujos normalizados, máscara, (x,y), radio y dz en mm.
        return_intensity añade la intensidad media para la inversión ponderada.
    """
    # Validar entradas
    if intra_image is None or extra_image is None:
        raise ValueError("Las imágenes intra y extra no pueden ser None")
    
    if intra_image.shape != extra_image.shape:
        raise ValueError(f"Las imágenes deben tener el mismo tamaño: {intra_image.shape} vs {extra_image.shape}")
    
    if not np.isfinite([apertura, focal, pixel_scale]).all() or min(apertura, focal, pixel_scale) <= 0:
        raise ValueError("Los parámetros del telescopio deben ser positivos")
    
    if not (0 < threshold < 1):
        raise ValueError("El threshold debe estar entre 0 y 1")
    
    if not (np.all(np.isfinite(intra_image)) and np.all(np.isfinite(extra_image))):
        raise ValueError("Las imágenes contienen valores no finitos")

    def subtract_sky(image):
        data = np.asarray(image, dtype=float)
        sky = np.median(np.concatenate((data[0], data[-1], data[1:-1, 0], data[1:-1, -1])))
        return np.maximum(data - sky, 0)

    intra = subtract_sky(intra_image)
    extra = subtract_sky(extra_image)
    if min(intra.sum(), extra.sum()) <= 0:
        raise ValueError("No hay flujo positivo sobre el fondo")
    aligned, _ = align_images(intra, extra)
    aligned = np.maximum(aligned, 0)
    if not aligned.sum():
        raise ValueError("No hay flujo tras alinear")
    avg = (intra / intra.sum() + aligned / aligned.sum()) / 2
    cx, cy = find_center(avg)
    radius, inner = estimate_radii(avg, cx, cy, threshold)
    if not 0 <= inner < radius <= min(cx, cy, avg.shape[1]-cx, avg.shape[0]-cy):
        raise ValueError("Pupila inválida o recortada; amplíe el recorte")
    mask = generate_perfect_annular_mask(cx, cy, inner, radius, avg)
    if not mask.any():
        raise ValueError("La máscara anular está vacía")

    # Conservar el flujo desplazado en ambos bordes, no dividir por píxeles
    # casi negros. El margen abarca pequeños desplazamientos y desenfoque.
    margin = max(3, 0.15 * radius)
    support = generate_perfect_annular_mask(cx, cy, inner-margin, radius+margin, avg)
    intra *= support
    aligned *= support
    if min(intra.sum(), aligned.sum()) <= 0:
        raise ValueError("Sin flujo en la pupila")
    intra /= intra.sum()
    aligned /= aligned.sum()
    dz = estimate_defocus_mm(radius, pixel_scale, focal, apertura)
    result = (aligned - intra, mask, (cx, cy), radius, dz)
    if return_intensity:
        return (*result, (aligned + intra) / 2)
    return result
