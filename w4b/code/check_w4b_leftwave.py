#!/usr/bin/env python3
"""W4b preliminary: state B weak-shock entropy signs and compression-fan candidate check."""
import sys, numpy as np
sys.path.append("../../w2/general_eos/code")
sys.path.append("../../w3/code")
sys.path.append("../../w4/code")
from scipy.optimize import brentq
from eos_models import VdW
from wave_curves import hugoniot_p2
from run_w4a_controls import analyze
from eos_kink2 import solve_2d

vw = VdW(cv=50.0)
T, v1 = 1.01 * vw.Tc, 1.2 * vw.vc
p1, h1, s1 = vw.p(v1, T), vw.h(v1, T), vw.s(v1, T)
print(f"state B: Gamma={vw.gamma(v1,T):.6f}, gamma_eff={vw.a(v1,T)**2/(p1*v1):.6f}, a={vw.a(v1,T):.6f}")

rows = []
for eps in [-0.02, -0.01, -0.005, 0.005, 0.01, 0.02]:
    v2 = v1 * (1.0 + eps)
    if eps < 0:
        p2 = hugoniot_p2(vw, v1, p1, h1, v2)
        if p2 is None:
            continue
        T2 = vw.T_from_pv(p2, v2)
        ds = vw.s(v2, T2) - s1
        rows.append((eps, p2 / p1, ds, "compression", "no" if ds < 0 else "yes"))
    else:
        def res(p):
            Tp = vw.T_from_pv(p, v2)
            return vw.h(v2, Tp) - h1 - 0.5 * (p - p1) * (v1 + v2)
        ps = np.linspace(0.5 * p1, 0.999999 * p1, 200)
        vals = np.array([res(p) for p in ps])
        for i in range(len(ps) - 1):
            if np.isfinite(vals[i]) and np.isfinite(vals[i + 1]) and vals[i] * vals[i + 1] < 0:
                p2 = brentq(res, ps[i], ps[i + 1])
                T2 = vw.T_from_pv(p2, v2)
                ds = vw.s(v2, T2) - s1
                rows.append((eps, p2 / p1, ds, "rarefaction", "yes" if ds > 0 else "no"))

np.savetxt("../figures/W4b_shock_entropy.csv", np.array(rows, dtype=object), delimiter=",",
           header="eps,p2_over_p1,s2_minus_s1,type,admissible", comments="", fmt="%s")
print("weak shock entropy:")
for r in rows:
    print(f"  eps={r[0]:+.3f} p2/p1={r[1]:.5f} ds={r[2]:.3e} {r[3]} admissible={r[4]}")

# stronger compression shocks: entropy sign can change
rows2 = []
for ratio in [0.99, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50, 0.45, 0.40, 0.35, 0.30]:
    v2 = v1 * ratio
    p2 = hugoniot_p2(vw, v1, p1, h1, v2)
    if p2 is None:
        continue
    T2 = vw.T_from_pv(p2, v2)
    ds = vw.s(v2, T2) - s1
    rows2.append((ratio, p2 / p1, ds, "compression", "yes" if ds > 0 else "no"))
np.savetxt("../figures/W4b_compression_entropy.csv", np.array(rows2, dtype=object), delimiter=",",
           header="v2_over_v1,p2_over_p1,s2_minus_s1,type,admissible", comments="", fmt="%s")
print("strong compression entropy:")
for r in rows2:
    print(f"  v2/v1={r[0]:.2f} p2/p1={r[1]:.4g} ds={r[2]:.3e} admissible={r[4]}")

# compression-fan candidate check at M=1.5
for s in [0.0005, 0.2]:
    roots = analyze(vw, s, nv=400)
    print(f"=== s={s}: wave-curve roots (compression-fan assumption)")
    for r in roots:
        sol = solve_2d(vw, v1, T, 1.5, s, x0=[r["v2"], r["v3"]], n=401)
        print("  wave", r["theta"], "2D", None if sol is None else (sol["theta"], sol["M3"], sol["residual"]))
