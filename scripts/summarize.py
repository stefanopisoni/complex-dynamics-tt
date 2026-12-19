"""Collect scan.h5 files into one CSV. Usage: summarize.py OUT.csv SCAN.h5 [...]

One row per density and cut. `cut` is l (scale cut), `xp` (Prosen's split) or
`c3-l` (scale cut after averaging away the 3 finest scales). Entropies in nats.
"""
import csv
import sys

import h5py
import numpy as np

EPS = (1e-1, 1e-2, 1e-3, 1e-6)


def stats(w):
    w = np.asarray(w)
    tail = np.cumsum(w[::-1])[::-1]
    return [float(-(w * np.log(w)).sum())] + [int((tail > e * e).sum()) for e in EPS]


with open(sys.argv[1], "w", newline="") as fh:
    out = csv.writer(fh)
    out.writerow("map rho0 R t cut norm2 fourier S".split() + [f"rank{e:g}" for e in EPS])
    for path in sys.argv[2:]:
        with h5py.File(path) as f:
            name, rho0 = (v.decode() if isinstance(v, bytes) else v
                          for v in (f.attrs["map"], f.attrs["rho0"]))
            for t, s in zip(f["stretch_t"][:], f["stretch"][:]):
                out.writerow([name, rho0, 0, t, "stretch", "", "", s, "", "", "", ""])
            for R in (k for k in f if k.startswith("R")):
                for tk, g in f[R].items():
                    head = [name, rho0, R[1:], tk[1:]]
                    for c in (k for k in g if k != "coarse3"):
                        out.writerow(head + [c.removeprefix("cut"), g.attrs["norm2"],
                                             g.attrs["fourier_entropy"], *stats(g[c][:])])
                    if "coarse3" in g:
                        cg = g["coarse3"]
                        for c in cg:
                            out.writerow(head + ["c3-" + c.removeprefix("cut"),
                                                 cg.attrs["norm2"], "", *stats(cg[c][:])])
