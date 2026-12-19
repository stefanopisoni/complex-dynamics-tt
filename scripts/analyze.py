"""Fit entropy growth and plot it. Usage: analyze.py SUMMARY.csv OUTDIR [R]

R (default 12) is the grid used for the main fits and plots.
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LN2 = np.log(2)
TOP = int(sys.argv[3]) if len(sys.argv) > 3 else 12
src, outdir = sys.argv[1], Path(sys.argv[2])
outdir.mkdir(parents=True, exist_ok=True)

# D[map, rho0][R][t][cut] = row; stretch[map] = {t: mean ln|DF^t v|}
D = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
stretch = defaultdict(dict)
for r in csv.DictReader(open(src)):
    if r["cut"] == "stretch":
        stretch[r["map"]][int(r["t"])] = float(r["S"])
    else:
        row = {k: float(v) for k, v in r.items()
               if v and k not in ("map", "rho0", "R", "t", "cut")}
        D[r["map"], r["rho0"]][int(r["R"])][int(r["t"])][r["cut"]] = row

lyap_mean = {m: (s[2000] - s[1000]) / 1000 for m, s in stretch.items()}
# Exponent of the chaotic component (lyapunov.jl), else the phase-space mean.
lyap = dict(lyap_mean)
lyap_csv = Path(src).with_name("lyapunov.csv")
if lyap_csv.exists():
    lyap |= {r["map"]: float(r["lambda"]) for r in csv.DictReader(open(lyap_csv))}


def label(m):
    k, *a = m.split(":")
    return {"cat": "cat", "pcat": "perturbed cat", "prosen": "Prosen's standard map"}.get(
        k, f"standard, K={a[0] if a else ''}")


def cuts(row):
    return np.array([row[str(l)]["S"] for l in range(1, sum(c.isdigit() for c in row) + 1)])


def series(case, R, what):
    """(times, values) of S_max, h_xp, the Fourier entropy g, or a given cut."""
    d = D[case][R]
    ts = np.array(sorted(d))
    f = {"Smax": lambda r: cuts(r).max(), "xp": lambda r: r["xp"]["S"],
         "g": lambda r: r["xp"]["fourier"]}.get(what, lambda r: r[what]["S"])
    return ts, np.array([f(d[t]) for t in ts])


def ranks(row, eps, R):
    return [1] + [int(row[str(l)][f"rank{eps:g}"]) for l in range(1, R)] + [1]


def storage(row, eps, R):
    """QTT parameters over grid points, for relative error eps per cut."""
    chi = ranks(row, eps, R)
    return sum(4 * a * b for a, b in zip(chi, chi[1:])) / 4**R


def random_entropy(a, b):
    """Page/Marchenko-Pastur entropy of a random 4^a x 4^b matrix."""
    lo, hi = sorted((4.0**a, 4.0**b))
    return np.log(lo) - lo / (2 * hi)


def fit(case, what, R, tmin=None, tol=0.02):
    """Slope of a series on the times where grids R and R-1 agree within tol."""
    if tmin is None:  # skip the first kick, except where the window is very short
        tmin = 1 if case[0] in ("std:5", "std:7", "std:10") else 2
    ts, y = series(case, R, what)
    tc, yc = series(case, R - 1, what)
    n = 0
    while n < min(len(ts), len(tc)) and abs(y[n] - yc[n]) <= tol * y[n]:
        n += 1
    ok = (ts[:n] >= tmin)
    t, v = ts[:n][ok], y[:n][ok]
    if len(t) < 3:
        return None
    (a, b), cov = np.polyfit(t, v, 1, cov="unscaled")
    res = np.sum((v - a * t - b) ** 2) / max(len(t) - 2, 1)
    return a, np.sqrt(cov[0, 0] * res), b, t[0], t[-1]


def crossing(ts, y, level):
    i = int(np.argmax(y >= level))
    if y[i] < level or i == 0:
        return np.nan
    return ts[i - 1] + (level - y[i - 1]) / (y[i] - y[i - 1]) * (ts[i] - ts[i - 1])


# ---- numbers ---------------------------------------------------------------
order = ["cat", "std:0.5", "std:0.9716", "std:1.2", "std:2", "std:3", "std:5",
         "std:7", "std:10", "pcat:0.5", "prosen:2:2"]
chaotic = [m for m in order if m not in ("cat", "std:0.5", "std:0.9716", "std:1.2")]
fits = {}
print("# growth rates (nats per kick) on the resolved window")
print(f"{'case':26s} R  lambda (chaotic, mean)  " + "  ".join(f"{w:>20s}" for w in ("Smax", "xp", "g")))
for (m, r0) in sorted(D, key=lambda c: (c[1], order.index(c[0]))):
    for R in (TOP, TOP + 1):
        if R not in D[m, r0] or (m, r0) == ("cat", "cos") or m in order[1:4]:
            continue
        fs = {w: fit((m, r0), w, R) for w in ("Smax", "xp", "g")}
        fits[m, r0, R] = fs
        print(f"{m + ' ' + r0:26s} {R} {lyap[m]:.4f} {lyap_mean[m]:.4f}  " + "  ".join(
            f"{f[0]:.3f}±{f[1]:.3f} [{f[3]},{f[4]}]" if f else " " * 18
            for f in fs.values()))

print("\n# late-time entropy at the middle cut and x|p, against a random matrix")
for m in order:
    R = TOP
    if R in D[m, "cos"]:
        t = max(D[m, "cos"][R])
        row = D[m, "cos"][R][t]
        print(f"{m:12s} t={t:3d} S_mid={row[str(R // 2)]['S']:.3f} / {random_entropy(R // 2, R - R // 2):.3f}"
              f"  h_xp={row['xp']['S']:.3f} / {random_entropy(TOP / 2, TOP / 2):.3f}")

print("\n# time for the middle cut (even R) / xp to come within 1 nat of the random value")
tsat = {}
for m in chaotic:
    for what in ("mid", "xp"):
        pts = []
        for R in (8, 9, 10, 11, 12, 13):
            if R in D[m, "cos"] and (what == "xp" or R % 2 == 0):
                cut = "xp" if what == "xp" else str(R // 2)
                sat = random_entropy(R / 2, R / 2)
                pts.append((R, crossing(*series((m, "cos"), R, cut), sat - 1)))
        pts = np.array([p for p in pts if np.isfinite(p[1])])
        if len(pts) > 1:
            s = np.polyfit(pts[:, 0], pts[:, 1], 1)
            tsat[m, what] = pts, s
            print(f"{m:12s} {what:3s} t_sat=" + " ".join(f"{int(R)}:{t:.2f}" for R, t in pts)
                  + f"  dt/dR={s[0]:.3f}  ln2/lambda={LN2 / lyap[m]:.3f}"
                  f"  R ln2/lambda at R={int(pts[-1, 0])}: {pts[-1, 0] * LN2 / lyap[m]:.2f}")

print("\n# weakly chaotic / regular: S against t, log fit over t >= 8")
for m in order[1:4]:
    for R in (TOP - 1, TOP):
        if R in D[m, "cos"]:
            for w in ("Smax", "xp"):
                ts, y = series((m, "cos"), R, w)
                k = ts >= 8
                lin, log = np.polyfit(ts[k], y[k], 1), np.polyfit(np.log(ts[k]), y[k], 1)
                r2 = [1 - np.var(y[k] - np.polyval(c, x)) / np.var(y[k])
                      for c, x in ((lin, ts[k]), (log, np.log(ts[k])))]
                print(f"{m:12s} R={R} {w:4s} lambda={lyap[m]:.4f} S(t={ts[-1]})={y[-1]:.3f} "
                      f"log slope={log[0]:.3f} R2 log={r2[1]:.4f} lin={r2[0]:.4f}")

print("\n# QTT size / grid size at 1e-2 relative error per cut, and largest rank")
for m in order:
    for R in (TOP - 2, TOP):
        if R in D[m, "cos"]:
            d = D[m, "cos"][R]
            print(f"{m:12s} R={R} " + " ".join(
                f"{t}:{storage(d[t], 1e-2, R):.2g}({max(ranks(d[t], 1e-2, R))})"
                for t in sorted(d) if t in (2, 4, 6, 8, 12, 16, 32, 64, 128, 256)))

print("\n# control: average away the 3 finest of TOP scales. norm2 / initial, S_max")
for m in order:
    if TOP in D[m, "cos"] and "c3-1" in D[m, "cos"][TOP][0]:
        d = D[m, "cos"][TOP]
        n0 = d[0]["xp"]["norm2"]
        print(f"{m:12s} " + " ".join(
            f"{t}:{d[t]['c3-1']['norm2'] / n0:.2g},{max(d[t][f'c3-{l}']['S'] for l in range(1, TOP - 3)):.2f}"
            for t in sorted(d) if t in (0, 2, 4, 6, 8, 10, 12, 16, 64, 256)))

print("\n# S_max against g/2 while resolved (R = TOP)")
for m in chaotic:
    if TOP in D[m, "cos"]:
        ts, s = series((m, "cos"), TOP, "Smax")
        _, g = series((m, "cos"), TOP, "g")
        print(f"{m:12s} " + " ".join(f"{t}:{a:.2f}/{b / 2:.2f}" for t, a, b in zip(ts, s, g) if t <= 10))

# ---- figures ---------------------------------------------------------------
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BLUES = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96", "#0e3d7e"]
plt.rcParams.update({
    "font.size": 10, "font.family": "sans-serif", "text.color": INK, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": "#c2c2c2",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "lines.linewidth": 2,
    "axes.titlesize": 10.5, "axes.titlelocation": "left", "legend.frameon": False,
    "savefig.dpi": 200, "savefig.bbox": "tight"})
COL = {"cat": MUTED, "std:0.5": C[0], "std:0.9716": C[2], "std:1.2": C[3], "std:2": C[4],
       "std:5": C[1], "std:10": C[7], "pcat:0.5": C[6], "prosen:2:2": C[5]}


def fig_growth():
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    show = ["cat", "std:0.5", "std:0.9716", "std:2", "std:5", "pcat:0.5", "prosen:2:2"]
    for ax, w, ti in zip(axs, ("xp", "Smax"),
                         ("x | p cut (Prosen's split)", "Largest scale cut (QTT)")):
        for m in show:
            ts, y = series((m, "cos"), TOP, w)
            k = ts <= 14
            ax.plot(ts[k], y[k], "-o", ms=4, color=COL[m], label=label(m))
        ax.axhline(random_entropy(TOP / 2, TOP / 2), color=MUTED, lw=1, ls=":")
        ax.text(0, random_entropy(TOP / 2, TOP / 2) + .1, "random matrix", color=MUTED, fontsize=9)
        f = fit(("pcat:0.5", "cos"), "xp", TOP)
        x = np.array([2, 8])
        if w == "xp":
            ax.plot(x, f[2] + 1.0 * x + (f[0] - 1) * 4.5 + .5, "--", color=MUTED, lw=1.2)
            ax.text(4.1, 5.6, "slope 1.00\n(Prosen's $C_s$)", color=MUTED, fontsize=9, ha="right")
        ax.set(title=ti, xlabel="kicks t")
    axs[0].set_ylabel("Schmidt entropy (nats)")
    axs[1].legend(fontsize=9, loc="upper left", bbox_to_anchor=(1, 1))
    fig.savefig(outdir / "growth.png")


def fig_profile():
    show = ["std:0.5", "std:5", "pcat:0.5"]
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.9), sharey=True)
    l = np.arange(1, TOP)
    for ax, m in zip(axs, show):
        d = D[m, "cos"][TOP]
        tt = [1, 4, 16, 64, 256] if m == "std:0.5" else [1, 3, 5, 7, 12]
        for t, c in zip([t for t in tt if t in d], BLUES):
            ax.plot(l, cuts(d[t]), "-o", ms=4, color=c, label=f"t = {t}")
            if m != "std:0.5" and t in (3, 5, 7):
                g = d[t]["xp"]["fourier"]
                tent = np.minimum(2 * l * LN2, np.maximum(g - 2 * l * LN2, 0))
                ax.plot(l, tent, ":", color=c, lw=1.5)
        ax.plot(l, [random_entropy(a, TOP - a) for a in l], color=MUTED, lw=1, ls="--")
        ax.set(title=label(m), xlabel="scale cut l (coarse | fine)")
        ax.legend(fontsize=9)
    axs[0].set_ylabel("Schmidt entropy (nats)")
    fig.text(0.5, -0.06, "Dashed: random matrix. Dotted: counting estimate "
             "min(2l ln2, g(t) − 2l ln2), no fit parameter; g is the Fourier entropy.",
             ha="center", color=MUTED, fontsize=9)
    fig.savefig(outdir / "profile.png")


def fig_rates():
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    x = np.array([0, 1.75])
    ax.plot(x, x, color=MUTED, lw=1)
    ax.plot(x, 2 * x, color=MUTED, lw=1, ls="--")
    ax.text(1.62, 1.5, "λ", color=MUTED)
    ax.text(1.5, 3.15, "2λ", color=MUTED)
    for w, c, mk, n in (("g", C[2], "^", "Fourier entropy"), ("xp", C[0], "o", "x | p entropy"),
                        ("Smax", C[1], "s", "largest scale-cut entropy")):
        pts = [(lyap[m], *fits[m, "cos", TOP][w][:2]) for m in chaotic
               if fits.get((m, "cos", TOP), {}).get(w)]
        a = np.array(pts)
        ax.errorbar(a[:, 0], a[:, 1], a[:, 2], fmt=mk, ms=7, color=c, label=n, capsize=2, lw=1)
    ax.set(xlabel="Lyapunov exponent λ (per kick)", ylabel="growth rate (nats per kick)",
           title=f"Growth rates in the resolved window, R = {TOP}", xlim=(0, 1.75), ylim=(0, 3.5))
    ax.legend(fontsize=9, loc="upper left")
    fig.savefig(outdir / "rates.png")


def fig_saturation():
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    m = "pcat:0.5"
    for R, c in zip((8, 9, 10, 11, 12, 13), BLUES):
        if R in D[m, "cos"]:
            ts, y = series((m, "cos"), R, "xp")
            axs[0].plot(ts * lyap[m] / (R * LN2), y / random_entropy(R / 2, R / 2), "-o", ms=4,
                        color=c, label=f"R = {R}")
    axs[0].axvline(1, color=MUTED, lw=1, ls=":")
    axs[0].set(title="Perturbed cat, x | p entropy", xlabel="t λ / (R ln 2)", xlim=(0, 1.8),
               ylabel="entropy / random-matrix value")
    axs[0].legend(fontsize=9)
    for m in ("std:2", "std:5", "std:10", "pcat:0.5", "prosen:2:2"):
        pts, s = tsat[m, "xp"]
        axs[1].plot(pts[:, 0], pts[:, 1], "o", ms=6, color=COL[m], label=label(m))
        axs[1].plot(pts[:, 0], pts[:, 1].mean() + (pts[:, 0] - pts[:, 0].mean()) * LN2 / lyap[m],
                    "-", lw=1.2, color=COL[m])
    axs[1].set(title="x | p: time to within 1 nat of saturation. Lines: slope ln2/λ",
               xlabel="scales R", ylabel="kicks")
    axs[1].legend(fontsize=9, loc="upper left", bbox_to_anchor=(1, 1))
    fig.savefig(outdir / "saturation.png")


def fig_storage():
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    for m in ("cat", "std:0.5", "std:0.9716", "std:1.2", "std:2", "std:5", "pcat:0.5"):
        d = D[m, "cos"][TOP]
        ts = [t for t in sorted(d) if t]
        axs[0].loglog(ts, [storage(d[t], 1e-2, TOP) for t in ts], "-o", ms=4, color=COL[m],
                      label=label(m))
    axs[0].axhline(1, color=MUTED, lw=1, ls=":")
    axs[0].set(title=f"R = {TOP}, relative error 1e-2 per cut", xlabel="kicks t",
               ylabel="QTT parameters / grid points")
    axs[0].legend(fontsize=9, loc="lower right")
    for R, c in zip((8, 9, 10, 11, 12, 13), BLUES):
        if R in D["std:5", "cos"]:
            d = D["std:5", "cos"][R]
            ts = [t for t in sorted(d) if t <= 10]
            axs[1].semilogy(ts, [max(ranks(d[t], 1e-2, R)) for t in ts], "-o", ms=4, color=c,
                            label=f"R = {R}")
    axs[1].set(title="Standard map K=5: rank is set by t until the grid runs out",
               xlabel="kicks t", ylabel="largest QTT rank (error 1e-2)")
    axs[1].legend(fontsize=9)
    fig.savefig(outdir / "storage.png")


for f in (fig_growth, fig_profile, fig_rates, fig_saturation, fig_storage):
    f()
