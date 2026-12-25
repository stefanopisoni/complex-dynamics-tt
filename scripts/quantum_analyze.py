"""Step 4 analysis: quantum standard map as an MPS.
usage: python quantum_analyze.py qent.csv qtrunc.csv qhusimi.csv OUTDIR"""
import csv, sys, os, collections, math
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ent_f, tr_f, hus_f, out = sys.argv[1:5]; os.makedirs(out, exist_ok=True)
lam = {0.5: 0.059, 2.0: 0.438, 5.0: 0.974, 10.0: 1.620}   # classical, chaotic component (step 1)
E = collections.defaultdict(dict)
for r in csv.DictReader(open(ent_f)):
    E[(float(r["K"]), int(r["n"]))][int(r["t"])] = r
lines = []
fig, axs = plt.subplots(1, 3, figsize=(15, 4.2))
cols = {0.5: "#7f7f7f", 2.0: "#1f77b4", 5.0: "#ff7f0e", 10.0: "#d62728"}
for (K, n), d in sorted(E.items()):
    ts = sorted(d); page = float(d[0]["page"])
    S = np.array([float(d[t]["S_mid"]) for t in ts])
    tE = n * math.log(2) / lam[K]
    axs[0].plot(np.array(ts) / tE if K > 1 else np.array(ts) / 60, S / page, "-", color=cols[K],
                alpha=0.35 + 0.03 * n, lw=1)
    tsat = next((t for t in ts if float(d[t]["S_mid"]) >= page - 0.3), None)
    grow = [(t, s) for t, s in zip(ts, S) if t >= 1 and s < 0.7 * page]
    slope = np.polyfit(*zip(*grow), 1)[0] if len(grow) >= 3 else float("nan")
    lines.append(f"K={K:<4} n={n:2d} S_mid late/Page = {S[-10:].mean()/page:.2f}  t_sat={tsat}  t_E/2={tE/2:.1f}  "
                 f"growth {slope:.2f} nats/kick (lambda {lam[K]})  rank(1e-4) at T = {d[ts[-1]]['r4']} of {2**(n//2)}")
for K in cols:
    axs[0].plot([], [], color=cols[K], label=f"K = {K}" + ("  (t / 60)" if K < 1 else ""))
axs[0].axvline(0.5, color="k", lw=0.8, ls=":")
axs[0].set_xlabel("t / t_E,  t_E = n ln2 / λ"); axs[0].set_ylabel("middle-cut entropy / Page value")
axs[0].set_title("ψ as a QTT, n = 8 to 22 qubits"); axs[0].legend(fontsize=8); axs[0].set_xlim(0, 3)

T = collections.defaultdict(dict)
for r in csv.DictReader(open(tr_f)):
    T[(float(r["K"]), int(r["n"]))][int(r["chi"])] = T[(float(r["K"]), int(r["n"]))].get(int(r["chi"]), {})
    T[(float(r["K"]), int(r["n"]))][int(r["chi"])][int(r["t"])] = float(r["fidelity"])
for (K, n), d in sorted(T.items()):
    chis = sorted(d)
    f = [d[c][40] for c in chis]
    axs[1].semilogx(np.array(chis) / 2 ** (n // 2), f, "o-", color=cols[K], alpha=0.4 + 0.03 * n,
                    label=f"K={K}, n={n}")
    lines.append(f"truncated K={K} n={n}: fidelity at t=40 by chi " + " ".join(f"{c}:{d[c][40]:.3f}" for c in chis))
axs[1].set_xlabel("χ / 2^{n/2}  (2^{n/2} = exact)"); axs[1].set_ylabel("fidelity after 40 kicks")
axs[1].set_title("truncated MPS evolution"); axs[1].legend(fontsize=7)

H = collections.defaultdict(dict)
for r in csv.DictReader(open(hus_f)):
    H[float(r["K"])][(int(r["n"]), int(r["t"]))] = int(r["r4"])
ns = sorted({n for (n, t) in H[-1.0]})
for K, lab, st in [(-1.0, "random state", "k--"), (10.0, "K = 10, t = 40", "o-"), (2.0, "K = 2, t = 40", "s-"),
                   (0.5, "K = 0.5, t = 40", "^-")]:
    y = [H[K][(n, -1 if K < 0 else 40)] for n in ns]
    axs[2].semilogy(ns, y, st, color=cols.get(K, "k"), label=lab)
    lines.append(f"Husimi rank(1e-4) {lab}: n {ns} -> {y}")
sH = [1 / math.sqrt(4 * math.pi * 2 ** n) for n in ns]
cl = [64 * (s / 0.01) ** -0.78 for s in sH]          # step-3 fit, K = 10
axs[2].semilogy(ns, cl, ":", color="#d62728", label="classical + noise σ = σ_H (step 3 fit)")
axs[2].set_xlabel("n  (N = 2^n, ħ_eff = 2π/N)"); axs[2].set_ylabel("max rank of Husimi function, 1e-4")
axs[2].set_title("phase-space QTT (fused q, p; R = n)"); axs[2].legend(fontsize=7)
fig.tight_layout(); fig.savefig(f"{out}/quantum.png", dpi=150); plt.close(fig)
open(f"{out}/step4_analysis.txt", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
