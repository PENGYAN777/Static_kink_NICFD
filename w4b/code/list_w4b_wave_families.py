#!/usr/bin/env python3
import sys, numpy as np
sys.path.append("../../w2/general_eos/code")
sys.path.append("../../w3/code")
sys.path.append(".")
from eos_models import VdW
from general_waves import shock_curve_general, fan_state
from find_w4b_intersections import split_curve, seg_intersections

vw = VdW(cv=50.0); T = 1.01 * vw.Tc; v1 = 1.2 * vw.vc; p1 = vw.p(v1, T)

def fan_rows(M, n=240):
    vs = np.concatenate((np.linspace(v1 * 0.999, v1 * 0.30, n // 2),
                         np.linspace(v1 * 1.001, v1 * 2.5, n // 2)))
    rows = []
    for v3 in vs:
        r = fan_state(vw, v1, T, M, v3)
        if r is None:
            continue
        # sign-constancy criterion; all-negative is retained as nonclassical fan
        if r["PM_min"] * r["PM_max"] > 0:
            rows.append((v3, r["p3"], r["theta"], r["M3"]))
    return np.array(rows) if rows else np.empty((0, 4))

def curves(M):
    sc = shock_curve_general(vw, v1, T, M); sc = sc[sc[:,3].astype(bool)]
    fc = fan_rows(M)
    return {"shock": split_curve(sc, v1), "fan": split_curve(fc, v1)}

for M, s in [(1.5, 0.2), (1.5, 0.05), (1.6, 0.2), (1.7, 0.2)]:
    print("=== M,s", M, s)
    M1, M4 = M - s, M + s
    cr = curves(M1); cl = curves(M4)
    for rname, rcurves in [("Rshock", cr["shock"]), ("Rfan", cr["fan"])]:
        for lname, lcurves in [("Lshock", cl["shock"]), ("Lfan", cl["fan"])]:
            for sign, ri in [("comp", 0), ("exp", 1)]:
                A = rcurves[ri]; B = lcurves[ri]
                if len(A) < 2 or len(B) < 2:
                    continue
                hits = seg_intersections(A, B)
                if hits:
                    print(f"--- {rname}+{lname} {sign}: {len(hits)} hits")
                    for h in hits[:6]:
                        th, p, vA, vB = h
                        print(f"  theta={th:.6f} p/p1={p/p1:.6f} vR/v1={vA/v1:.5f} vL/v1={vB/v1:.5f}")
