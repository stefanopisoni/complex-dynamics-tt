"""Step 3 analysis: chi needed against the noise width sigma.
usage: python noisy_analyze.py noisy.csv spectrum.csv OUTDIR"""
import csv, sys, os, collections
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

noisy_f, spec_f, out = sys.argv[1:4]; os.makedirs(out, exist_ok=True)
D = collections.defaultdict(dict)
for r in csv.DictReader(open(noisy_f)):
    D[(r["map"], int(r["R"]), float(r["sigma"]), int(r["chi"]))][int(r["t"])] = r
cases = sorted({k[:3] for k in D})
maps = ["std:2", "std:10", "pcat:0.5"]
col = dict(zip(maps, ["#1f77b4", "#d62728", "#7f7f7f"]))
mark = {8: "s", 10: "o", 12: "^"}
lines = []

def summary(k):
    ex = D[k + (0,)]
    ok = [t for t in sorted(ex) if float(ex[t]["norm"]) >= 1e-8]   # above round-off
    late = [(int(ex[t]["r2"]), int(ex[t]["r4"])) for t in (12, 20, 30) if t in ok]
    errs = {}
    for chi in sorted(c for (*kk, c) in D if tuple(kk) == k and c > 0):
        d = D[k + (chi,)]
        errs[chi] = max(float(d[t]["err"]) / float(ex[t]["norm"]) for t in ok)
    return ok, late, errs

fig, axs = plt.subplots(1, 3, figsize=(15, 4.2))
fit = collections.defaultdict(list)
for k in cases:
    m, R, s = k
    ok, late, errs = summary(k)
    r2, r4 = max(a for a, b in late), max(b for a, b in late)
    chi2 = next((c for c, e in errs.items() if e <= 1e-2), None)
    lines.append(f"{m:9s} R={R:2d} sigma={s:<7} t<={max(ok):2d} exact late rank(1e-2)={r2:4d} rank(1e-4)={r4:4d} "
                 f"chi for 1% over all t: {chi2}   max rel err by chi: " +
                 " ".join(f"{c}:{e:.1e}" for c, e in errs.items()))
    axs[0].loglog(1 / s, r2, mark[R], color=col[m], mfc="none")
    axs[0].loglog(1 / s, r4, mark[R], color=col[m])
    if m != "pcat:0.5":
        fit[m].append((s, r2, r4))
    if m == "std:10":
        c = list(errs); axs[1].loglog(c, [errs[x] for x in c], mark[R] + "-", label=f"σ={s}, R={R}",
                                      color=plt.cm.viridis(np.log(s / 0.002) / np.log(30)))
for m, v in fit.items():
    s, r2, r4 = map(np.array, zip(*v))
    a2, a4 = -np.polyfit(np.log(s), np.log(r2), 1)[0], -np.polyfit(np.log(s), np.log(r4), 1)[0]
    lines.append(f"{m}: exact rank ~ sigma^-a, a = {a2:.2f} (1e-2), {a4:.2f} (1e-4)")
for m in maps:
    axs[0].plot([], [], "o", color=col[m], label=m)
axs[0].set_xlabel("1/σ"); axs[0].set_ylabel("max rank of exact noisy density, t ≥ 12")
axs[0].set_title("open: 1e-2 error, filled: 1e-4; ■ R=8 ● R=10 ▲ R=12"); axs[0].legend(fontsize=8)
axs[1].axhline(1e-2, color="k", lw=0.8, ls=":")
axs[1].set_xlabel("χ"); axs[1].set_ylabel("max relative error over 30 kicks"); axs[1].legend(fontsize=7)
axs[1].set_title("standard map K = 10, truncated noisy evolution")
# error of the correlation functions <cos 2pi x>_t, <cos 2pi p>_t, K = 10
for k in cases:
    m, R, s = k
    if m != "std:10":
        continue
    ex = D[k + (0,)]; ok = [t for t in sorted(ex) if float(ex[t]["norm"]) >= 1e-8]
    C = lambda d: np.array([[float(d[t]["Cx"]), float(d[t]["Cp"])] for t in ok])
    ce = {chi: np.linalg.norm(C(D[k + (chi,)]) - C(ex)) / np.linalg.norm(C(ex))
          for chi in sorted(c for (*kk, c) in D if tuple(kk) == k and c > 0)}
    lines.append(f"corr err {m} R={R} sigma={s}: " + " ".join(f"{c}:{e:.1e}" for c, e in ce.items()))
    c = list(ce); axs[2].loglog(c, [ce[x] for x in c], mark[R] + "-", label=f"σ={s}, R={R}",
                                color=plt.cm.viridis(np.log(s / 0.002) / np.log(30)))
axs[2].axhline(1e-2, color="k", lw=0.8, ls=":")
axs[2].set_xlabel("χ"); axs[2].set_ylabel("relative error of ⟨cos 2πx⟩_t, ⟨cos 2πp⟩_t")
axs[2].set_title("same runs: correlation functions"); axs[2].legend(fontsize=7)
from matplotlib.ticker import ScalarFormatter
axs[0].xaxis.set_major_formatter(ScalarFormatter()); axs[0].xaxis.set_minor_formatter(plt.NullFormatter())
fig.tight_layout(); fig.savefig(f"{out}/noisy_chi.png", dpi=150); plt.close(fig)

# Arnoldi reference: leading |lambda| against sigma
S = collections.defaultdict(dict)
for r in csv.DictReader(open(spec_f)):
    if r["n"] == "1":
        S[(r["map"], float(r["sigma"]))][int(r["R"])] = float(r["abs"])
fig, ax = plt.subplots(figsize=(5.5, 4))
for m in ["std:2", "std:5", "std:10", "pcat:0.5"]:
    ss = sorted(s for (mm, s) in S if mm == m)
    best = [S[(m, s)][max(S[(m, s)])] for s in ss]
    spread = [max(S[(m, s)].values()) - min(S[(m, s)].values()) for s in ss]
    ax.semilogx(ss, best, "o-", label=m)
    lines.append(f"{m}: sigma {ss} |lambda_2| (finest R) {np.round(best, 4).tolist()} spread over R {np.round(spread, 4).tolist()}")
ax.set_xlabel("σ"); ax.set_ylabel("|λ₂| of noisy transfer operator"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(f"{out}/noisy_spectrum.png", dpi=150); plt.close(fig)
open(f"{out}/step3_analysis.txt", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
