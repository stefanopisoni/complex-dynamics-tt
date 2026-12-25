"""Edge of chaos at fixed bond dimension. Usage: kanalyze.py DIR

DIR holds kscan.csv, trunc.csv and chaos.csv (concatenated job outputs).
Prints transition points and writes kscan_*.png into DIR.
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

d = Path(sys.argv[1])
KG = 0.971635  # Greene's critical K


def load(name, keys, vals):
    out = defaultdict(dict)
    for r in csv.DictReader(open(d / name)):
        out[tuple(int(r[k]) if k in ("R", "t", "chi") else r[k] for k in keys)][float(r["K"])] = \
            {v: float(r[v]) if r[v] else np.nan for v in vals}
    return {k: (np.array(sorted(v)), {q: np.array([v[K][q] for K in sorted(v)]) for q in vals})
            for k, v in out.items()}


ks = load("kscan.csv", ("rho0", "R", "t", "chi"), ("S_mid", "S_max", "kept"))
tr = load("trunc.csv", ("rho0", "R", "t", "chi"), ("S_mid", "norm2", "overlap", "coarse_err"))
ch = np.genfromtxt(d / "chaos.csv", delimiter=",", names=True)


def steepest(K, y, lo=0.5, hi=2.5, sign=1):
    """Midpoint of the K interval where y rises (sign=1) or falls fastest."""
    m = (K >= lo) & (K <= hi)
    K, y = K[m], y[m]
    s = sign * np.diff(y) / np.diff(K)
    i = int(np.argmax(s))
    return (K[i] + K[i + 1]) / 2


def kmin(K, y, lo=0.7, hi=1.6):
    m = (K >= lo) & (K <= hi)
    return K[m][int(np.argmin(y[m]))]


print(f"# Greene K_g = {KG}")
print("# connected chaotic sea (orbit from (0,0)) jumps between K = "
      f"{ch['K'][np.argmax(np.diff(ch['sea']))]} and {ch['K'][np.argmax(np.diff(ch['sea'])) + 1]}"
      f" ({ch['sea'][np.argmax(np.diff(ch['sea']))]:.3f} -> {ch['sea'][np.argmax(np.diff(ch['sea'])) + 1]:.3f})")
print(f"# steepest rise of the chaotic fraction (FTLE): K = {steepest(ch['K'], ch['frac_2T']):.3f}")
print("\n# exact middle-cut entropy: steepest rise, by R and t")
for rho in ("cos", "box"):
    for R in (6, 8, 10, 12):
        print(rho, R, " ".join(f"t={t}:{steepest(*[ks[rho, R, t, 0][0], ks[rho, R, t, 0][1]['S_mid']]):.3f}"
                               for t in (50, 100, 200, 400) if (rho, R, t, 0) in ks))
print("\n# one-shot truncation to chi, t = 200: K of minimum S_mid (0.7-1.6), "
      "steepest fall of the kept norm")
for rho in ("cos", "box"):
    for R in (8, 10, 12):
        for chi in (4, 8, 16, 32, 64, 128, 256, 512):
            if (rho, R, 200, chi) in ks:
                K, v = ks[rho, R, 200, chi]
                print(f"{rho} R={R:2d} chi={chi:3d}  Kmin(S)={kmin(K, v['S_mid']):.3f}  "
                      f"K(kept falls)={steepest(K, v['kept'], sign=-1):.3f}  "
                      f"kept at K=0.5,1,2: {np.interp(0.5, K, v['kept']):.2f} "
                      f"{np.interp(1, K, v['kept']):.2f} {np.interp(2, K, v['kept']):.2f}")
print("\n# truncated evolution, t = 200: overlap with the untruncated lattice evolution")
for rho in ("cos", "box"):
    for R in (8, 10):
        for chi in (4, 8, 16, 32, 64, 128):
            if (rho, R, 200, chi) in tr:
                K, v = tr[rho, R, 200, chi]
                o = v["overlap"]
                plateau = o[(K >= 0.5) & (K <= 0.9)].mean()
                below = K[(K > 0.5) & (o < plateau - 0.05)]
                knee = below[0] if len(below) else np.nan
                print(f"{rho} R={R:2d} chi={chi:3d} overlap plateau(0.5-0.9)={plateau:.2f} "
                      f"falls 0.05 below it at K={knee:.3f}; K(steepest fall)="
                      f"{steepest(K, o, sign=-1):.3f}; coarse err at K=0.5,1,2: "
                      f"{np.interp(0.5, K, v['coarse_err']):.2f} {np.interp(1, K, v['coarse_err']):.2f} "
                      f"{np.interp(2, K, v['coarse_err']):.2f}")

# ---- figures ----
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
BLUES = ["#b6d5f8", "#84b9f3", "#519ced", "#257de0", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]
plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.edgecolor": "#c2c2c2", "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "lines.linewidth": 2, "axes.titlesize": 10.5,
    "axes.titlelocation": "left", "legend.frameon": False, "savefig.dpi": 200,
    "savefig.bbox": "tight"})


def kg(ax):
    ax.axvline(KG, color=MUTED, lw=1, ls=":")
    ax.set_xlim(0.4, 2.6)
    ax.set_xlabel("kick strength K")


for rho in ("cos", "box"):
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.2))
    ax = axs[0]
    for R, c in zip((6, 8, 10, 12), BLUES[1::2]):
        K, v = ks[rho, R, 200, 0]
        s = v["S_mid"]
        ax.plot(K, (s - s[K == 0.5]) / (s[K == 5] - s[K == 0.5]), "-o", ms=3, color=c,
                label=f"exact, R = {R}")
    ax.plot(ch["K"], (ch["sea"] - ch["sea"][ch["K"] == 0.5]) /
            (ch["sea"][ch["K"] == 5] - ch["sea"][ch["K"] == 0.5]), "-s", ms=3, color="#f47230",
            label="chaotic sea area")
    kg(ax)
    ax.set(title="Exact density: middle-cut entropy, rescaled", ylabel="0 at K = 0.5, 1 at K = 5",
           ylim=(-0.15, 1.1))
    ax.legend(fontsize=8.5)
    for ax, q, ti in ((axs[1], "S_mid", "QTT cut to bond dimension χ: S_mid / ln χ"),
                      (axs[2], "kept", "Squared norm kept by the cut, 1 − error²")):
        for chi, c in zip((4, 8, 16, 32, 64, 128, 256, 512), BLUES):
            K, v = ks[rho, 12, 200, chi]
            y = v[q] / np.log(chi) if q == "S_mid" else v[q]
            ax.plot(K, y, "-o", ms=3, color=c, label=f"χ = {chi}")
        kg(ax)
        ax.set(title=ti + " (R = 12)")
    axs[2].legend(fontsize=8.5, loc="upper left", bbox_to_anchor=(1, 1))
    name = {"cos": "cosine density, mean removed", "box": "square of area 1/16"}[rho]
    fig.suptitle(f"Standard map after 200 kicks, {name}. Dotted line: Greene's K_g = 0.9716",
                 x=0.06, ha="left", color=MUTED, fontsize=10)
    fig.savefig(d / f"kscan_{rho}.png")

fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for ax, rho in zip(axs, ("cos", "box")):
    for chi, c in zip((4, 8, 16, 32, 64, 128), BLUES[1:]):
        K, v = tr[rho, 10, 200, chi]
        ax.plot(K, v["overlap"], "-o", ms=3, color=c, label=f"χ = {chi}")
    kg(ax)
    ax.set(title=f"Evolution truncated every kick, R = 10, {rho} start",
           ylabel="overlap with untruncated evolution, t = 200")
axs[1].legend(fontsize=8.5, loc="upper left", bbox_to_anchor=(1, 1))
fig.savefig(d / "kscan_truncated_evolution.png")
