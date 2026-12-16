"""Low-level helpers shared by the convolution and pooling layers.

Everything here is plain NumPy slicing and arithmetic: we never call a
convolution or pooling routine from a library.  The sliding window is
materialised by looping over the (small) kernel offsets and taking strided
slices of the input -- the "im2col" trick.  The two functions below are exact
adjoints of each other, which is what makes the backward pass correct.
"""
from typing import Tuple

import numpy as np

from .errors import ShapeError


def conv_output_size(size: int, kernel: int, stride: int, padding: int, axis: str = "height") -> int:
    """Output length of a sliding window along one axis.

    out = floor((size + 2*padding - kernel) / stride) + 1
    """
    padded = size + 2 * padding
    if kernel > padded:
        raise ShapeError(
            f"The window ({kernel}) is larger than the input {axis} ({size}"
            f"{' + padding ' + str(2 * padding) if padding else ''}). "
            f"Reduce the kernel/pool size, add padding, or remove an earlier pooling layer."
        )
    return (padded - kernel) // stride + 1


def pad_images(x: np.ndarray, padding: int) -> np.ndarray:
    """Zero-pad the two spatial axes of an NCHW tensor."""
    if padding == 0:
        return x
    return np.pad(x, ((0, 0), (0, 0), (padding, padding), (padding, padding)))


def extract_windows(xp: np.ndarray, kh: int, kw: int, stride: int, oh: int, ow: int) -> np.ndarray:
    """Gather every sliding window of an (already padded) NCHW tensor.

    Returns an array of shape (N, C, kh, kw, oh, ow) where
    ``out[n, c, i, j, y, x] = xp[n, c, y*stride + i, x*stride + j]``.
    """
    n, c = xp.shape[:2]
    cols = np.empty((n, c, kh, kw, oh, ow), dtype=xp.dtype)
    for i in range(kh):
        for j in range(kw):
            cols[:, :, i, j] = xp[:, :, i:i + stride * oh:stride, j:j + stride * ow:stride]
    return cols


def scatter_windows(
    dcols: np.ndarray,
    padded_shape: Tuple[int, int, int, int],
    stride: int,
) -> np.ndarray:
    """Adjoint of :func:`extract_windows` (a.k.a. col2im).

    Every window element adds its gradient back to the input pixel it was read
    from; overlapping windows therefore accumulate, which is exactly the chain
    rule for a pixel that contributes to several outputs.
    """
    _, _, kh, kw, oh, ow = dcols.shape
    dxp = np.zeros(padded_shape, dtype=dcols.dtype)
    for i in range(kh):
        for j in range(kw):
            dxp[:, :, i:i + stride * oh:stride, j:j + stride * ow:stride] += dcols[:, :, i, j]
    return dxp


def unpad_images(x: np.ndarray, padding: int) -> np.ndarray:
    if padding == 0:
        return x
    return x[:, :, padding:-padding, padding:-padding]
