"""QTT with x and p bits fused at each scale: R sites, local dimension 4.

Site l (coarsest first) has index s_l = 2 * xbit_l + pbit_l.
"""
import numpy as np


def fuse(rho):
    """(2^R, 2^R) array -> (4,)*R tensor."""
    R = int(np.log2(rho.shape[0]))
    if rho.shape != (2**R, 2**R):
        raise ValueError(f"expected a 2^R x 2^R array, got {rho.shape}")
    perm = [ax for l in range(R) for ax in (l, R + l)]
    return rho.reshape((2,) * (2 * R)).transpose(perm).reshape((4,) * R)


def unfuse(tensor):
    """Inverse of fuse."""
    R = tensor.ndim
    perm = list(range(0, 2 * R, 2)) + list(range(1, 2 * R, 2))
    return tensor.reshape((2,) * (2 * R)).transpose(perm).reshape(2**R, 2**R)


def tt_svd(tensor, eps=1e-8):
    """TT-SVD with relative Frobenius error at most eps. Returns the cores."""
    dims = tensor.shape
    delta = eps * np.linalg.norm(tensor) / np.sqrt(max(len(dims) - 1, 1))
    cores, r, rest = [], 1, tensor
    for d in dims[:-1]:
        u, s, vt = np.linalg.svd(rest.reshape(r * d, -1), full_matrices=False)
        tail = np.sqrt(np.cumsum(s[::-1] ** 2))[::-1]  # tail[k] = ||s[k:]||
        keep = max(int(np.sum(tail > delta)), 1)
        cores.append(u[:, :keep].reshape(r, d, keep))
        rest, r = s[:keep, None] * vt[:keep], keep
    cores.append(rest.reshape(r, dims[-1], 1))
    return cores


def to_dense(cores):
    out = cores[0]
    for c in cores[1:]:
        out = np.tensordot(out, c, axes=1)
    return out[0, ..., 0]


def bonds(cores):
    return [c.shape[2] for c in cores[:-1]]
