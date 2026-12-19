import numpy as np
from cdtt.maps import exact_density, standard_map, standard_map_inverse
from cdtt.qtt import bonds, fuse, to_dense, tt_svd, unfuse


def test_map_inverse():
    x, p = np.random.default_rng(0).random((2, 1000))
    y = standard_map_inverse(*standard_map(x, p, 1.2), 1.2)
    for a, b in zip(y, (x, p)):
        d = np.abs(a - b)
        assert np.minimum(d, 1 - d).max() < 1e-12


def test_fuse_order_and_roundtrip():
    R = 5
    a = np.random.default_rng(1).random((2**R, 2**R))
    t = fuse(a)
    assert np.array_equal(unfuse(t), a)
    ix, ip = 0b10110, 0b01100
    s = tuple(2 * (ix >> (R - 1 - l) & 1) + (ip >> (R - 1 - l) & 1) for l in range(R))
    assert t[s] == a[ix, ip]


def test_tt_svd_error_bound():
    t = fuse(exact_density(6, 1.2, 3))
    for eps in (1e-2, 1e-6):
        err = np.linalg.norm(to_dense(tt_svd(t, eps)) - t) / np.linalg.norm(t)
        assert err <= eps * (1 + 1e-9)


def test_product_function_has_rank_one():
    g = np.arange(64) / 64
    f = np.exp(g)[:, None] * np.exp(-2 * g)[None, :]
    assert max(bonds(tt_svd(fuse(f), 1e-10))) == 1
