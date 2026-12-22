"""Radix-2 Fourier arithmetic for historical comparison, not a general FFT.

The legacy transforms store rows in double precision, but read each butterfly's
operands and write the rotated operand in single precision. A stock FFT, even
complex64, rounds at different points. This matters when comparing consecutive
curvature errors that differ by less than 1e-10.
"""
from functools import lru_cache

import numpy as np


@lru_cache(maxsize=6)
def _plan(n):
    bits = n.bit_length()-1
    if n < 4 or 1 << bits != n:
        raise ValueError('Se requiere una potencia de dos')
    order = np.array([int(f'{i:0{bits}b}'[::-1], 2) for i in range(n)])
    stages = []
    for bit in range(bits):
        half = 1 << bit
        theta = (np.pi*np.arange(half)/half).astype(np.float32).astype(np.float64)
        roots = np.exp(-1j*theta).astype(np.complex64).astype(np.complex128)
        if half == 2:
            roots[1] = -1j
        stages.append(roots)
    return order, stages


def _rows(data):
    n = data.shape[1]
    order, stages = _plan(n)
    out = np.empty(data.shape, dtype=np.complex128)
    # Blocking keeps the butterfly temporaries out of full-frame allocations.
    for start in range(0, len(data), 64):
        batch = slice(start, start+64)
        values = np.ascontiguousarray(data[batch, order], dtype=np.complex64)
        for roots in stages:
            pairs = values.reshape(-1, 2, len(roots))
            left = pairs[:, 0].copy()
            right = (pairs[:, 1]*roots).astype(np.complex64)
            if len(roots) == n//2:
                final = out[batch].reshape(-1, 2, len(roots))
                np.add(left, right, out=final[:, 0], dtype=np.complex128)
                np.subtract(left, right, out=final[:, 1], dtype=np.complex128)
            else:
                pairs[:, 0] = left+right
                pairs[:, 1] = left-right
    return out


def spectral_inverse(source, kernel):
    """Apply a symmetric, unshifted frequency filter to a square real array."""
    spectrum = _rows(_rows(source).T)
    spectrum *= kernel
    np.conjugate(spectrum, out=spectrum)
    intermediate = _rows(spectrum.T)
    del spectrum
    result = _rows(intermediate.T)
    return result.T.real/source.size
