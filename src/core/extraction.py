"""Independent NumPy implementation of the WinRoddier 3 default extraction geometry."""
import numpy as np


def extraction_level(frame):
    """Use complete blocks of the full unrotated sensor image, not the star crop."""
    if frame.ndim != 2 or min(frame.shape) < 16:
        raise ValueError('Se requiere una toma 2D de al menos 16 × 16 píxeles')
    h, w = (n//16 for n in frame.shape)
    cells = frame[:16*h, :16*w].reshape(16, h, 16, w).mean(axis=(1, 3), dtype=np.float64)
    if not np.isfinite(cells).all() or cells.max() == cells.min():
        raise ValueError('Sin contraste en la imagen reducida')
    return float((cells.min()+cells.max())/2)


def chord_geometry(image, level):
    """Centroid and area radius of horizontal spans in zero-based array coordinates."""
    mask = image >= level
    if not mask.any() or mask[[0, -1]].any() or mask[:, [0, -1]].any():
        raise ValueError('No se puede medir una pupila vacía o recortada')
    rows = np.flatnonzero(mask.any(axis=1))
    first = mask.argmax(axis=1)[rows]
    last = mask.shape[1]-1-mask[:, ::-1].argmax(axis=1)[rows]
    widths = last-first+1
    area = widths.sum()
    center = (np.average((first+last)/2, weights=widths), np.average(rows, weights=widths))
    return center, np.sqrt(area/np.pi)
