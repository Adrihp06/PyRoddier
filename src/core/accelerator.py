"""Optional local accelerator for the mixed precision inverse (never a different model)."""
import ctypes as ct
import os
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np


@lru_cache(maxsize=1)
def _library():
    extension = {'win32': 'dll', 'darwin': 'dylib'}.get(sys.platform, 'so')
    path = Path(__file__).with_name('_inverse.'+extension)
    if not path.is_file():
        return None
    library = ct.CDLL(str(path))
    matrix = np.ctypeslib.ndpointer(np.float64, ndim=2, flags=('C_CONTIGUOUS', 'ALIGNED'))
    mask = np.ctypeslib.ndpointer(np.bool_, ndim=2, flags='C_CONTIGUOUS')
    library.invert.argtypes = [matrix, mask, ct.c_int, ct.c_int, ct.c_double, matrix, matrix, ct.c_int]
    library.invert.restype = ct.c_int
    return library


def available(size, n):
    return (size % 2 == 0 and size+4 <= n and 128 <= n <= 4096 and not (n & (n-1))
            and _library() is not None)


def invert(signal, valid, inverse_k2, radius):
    size, n = len(signal), len(inverse_k2)
    if (signal.shape != (size, size) or valid.shape != signal.shape or
            inverse_k2.shape != (n, n) or not available(size, n)):
        raise ValueError('Malla incompatible con la inversión nativa')
    result = np.empty((size, size), dtype=np.float64)
    threads = min(12, os.cpu_count() or 1, n//32)
    steps = _library().invert(signal, valid, size, n, radius, inverse_k2/radius**2, result, threads)
    if steps < 1:
        raise RuntimeError('No se pudo completar la inversión nativa')
    return result, steps
