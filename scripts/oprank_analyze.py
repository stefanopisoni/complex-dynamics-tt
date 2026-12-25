"""Step 2 analysis: one-step operator ranks and kick-kernel ranks vs R and K.
usage: python oprank_analyze.py oprank.csv kernel.csv OUTDIR"""
import csv, sys, os, collections
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

def load(path, key, col):
    d = collections.defaultdict(dict)
    for r in csv.DictReader(open(path)):
        g = (r[key], r["map"]); R = int(r["R"])
        d[g][R] = max(d[g].get(R, 0), int(r[col]))
    return d

op_f, ker_f, out = sys.argv[1:4]; os.makedirs(out, exist_ok=True)
maps = ["cat", "std:0.1", "std:0.5", "std:1", "std:2", "std:5", "std:10", "pcat:0.5"]
cols = dict(zip(maps, plt.cm.viridis(np.linspace(0, 0.9, len(maps)))))
lines = []
def slope(d, Rs):
    Rs = [R for R in Rs if R in d]
    return np.polyfit(Rs, np.log2([d[R] for R in Rs]), 1)[0] if len(Rs) > 1 else np.nan

for tol in ["0.0001", "1.0e-8"]:
    op = load(op_f, "op", "rank" + tol)
    fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, name in zip(axs, ["step_rounded", "step"]):
        for m in maps:
            d = op[(name, m)]; Rs = sorted(d)
            ax.semilogy(Rs, [d[R] for R in Rs], "o-", color=cols[m], label=m)
            lines.append(f"{name:13s} {m:9s} tol={tol:7s} max rank R=3..7 {[d[R] for R in Rs]}  log2-slope R5-7 {slope(d,[5,6,7]):.2f}")
        ax.set_title(f"{name} (tol {tol})"); ax.set_xlabel("R")
    axs[0].set_ylabel("max scale-cut rank of one-step MPO"); axs[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(f"{out}/oprank_{tol}.png", dpi=150); plt.close(fig)

ker = load(ker_f, "order", "rank0.0001")
fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
for ax, order in zip(axs, ["natural", "reversed"]):
    for m in maps:
        d = ker[(order, m)]; Rs = sorted(d)
        ax.semilogy(Rs, [d[R] for R in Rs], "o-", color=cols[m], label=m)
        lines.append(f"kernel {order:8s} {m:9s} max rank(1e-4) R=6..12 {[d[R] for R in Rs]}  log2-slope R8-12 {slope(d,range(8,13)):.2f}")
    ax.set_title(f"kick phase kernel, {order} k-bit order"); ax.set_xlabel("R")
axs[0].set_ylabel("max cut rank (tol 1e-4)"); axs[1].legend(fontsize=7)
fig.tight_layout(); fig.savefig(f"{out}/kernel_rank.png", dpi=150); plt.close(fig)
open(f"{out}/step2_analysis.txt", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
