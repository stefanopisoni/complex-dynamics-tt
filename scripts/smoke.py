"""Smoke job: bond dimensions of exact standard-map densities, small grid."""
import argparse
import os
from pathlib import Path

import numpy as np
import teneva  # noqa: F401  (import check)
import tntorch  # noqa: F401  (import check)
import torch

from cdtt.maps import exact_density
from cdtt.qtt import bonds, fuse, to_dense, tt_svd

ap = argparse.ArgumentParser()
ap.add_argument("--R", type=int, default=8)
ap.add_argument("--K", type=float, default=1.2)
ap.add_argument("--steps", type=int, default=4)
ap.add_argument("--eps", type=float, default=1e-6)
a = ap.parse_args()

out = Path(os.environ.get("RUN_DIR", "results"))
out.mkdir(parents=True, exist_ok=True)
print(f"numpy={np.__version__} torch={torch.__version__} "
      f"R={a.R} K={a.K} eps={a.eps}")
rows = []
for t in range(a.steps + 1):
    T = fuse(exact_density(a.R, a.K, t))
    cores = tt_svd(T, a.eps)
    err = np.linalg.norm(to_dense(cores) - T) / np.linalg.norm(T)
    assert err <= a.eps * 1.001, f"TT-SVD error {err} above eps"
    rows.append(bonds(cores))
    print(f"t={t} bonds={rows[-1]} err={err:.2e}")
np.savez(out / "smoke.npz", bonds=np.array(rows), **vars(a))
print(f"saved {out / 'smoke.npz'}\nSMOKE OK")
