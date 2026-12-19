"""Area-preserving maps on the unit torus, and exact densities rho0 o F^-t."""
import numpy as np


def standard_map(x, p, K):
    """p' = p + K/(2 pi) sin(2 pi x),  x' = x + p'  (mod 1)."""
    p = (p + K / (2 * np.pi) * np.sin(2 * np.pi * x)) % 1.0
    return (x + p) % 1.0, p


def standard_map_inverse(x, p, K):
    x = (x - p) % 1.0
    return x, (p - K / (2 * np.pi) * np.sin(2 * np.pi * x)) % 1.0


def smooth_density(x, p, width=0.1, x0=0.5, p0=0.5):
    """Periodic (von Mises) bump; unnormalised, maximum 1."""
    k = 1.0 / (2 * np.pi * width) ** 2
    return np.exp(k * (np.cos(2 * np.pi * (x - x0)) + np.cos(2 * np.pi * (p - p0)) - 2))


def exact_density(R, K, t, rho0=smooth_density):
    """rho_t on the 2^R x 2^R grid, rho[ix, ip], by pulling points back t steps.

    No sampling noise, but the pullback is pointwise: structure finer than the
    grid is aliased, not averaged.
    """
    g = np.arange(2**R) / 2**R
    x, p = np.meshgrid(g, g, indexing="ij")
    for _ in range(t):
        x, p = standard_map_inverse(x, p, K)
    return rho0(x, p)
