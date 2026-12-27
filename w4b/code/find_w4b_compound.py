#!/usr/bin/env python3
import sys, numpy as np
sys.path.append("../../w2/general_eos/code")
sys.path.append("../../w3/code")
sys.path.append(".")
from scipy.optimize import brentq, least_squares
from eos_models import VdW
from general_waves import hugoniot_roots, fan_state
from find_w4b_intersections import seg_intersections

vw = VdW(cv=50.0); T = 1.01 * vw.Tc; v1 = 1.2 * vw.vc; p1 = vw.p(v1, T)

def turning_point(M):
    s1 = vw.s(v1, T); h1 = vw.h(v1, T); a1 = vw.a(v1, T)
    H = h1 + 0.5 * (M * a1) ** 2
    vs = np.linspace(v1 * 0.70, v1 * 0.999, 600)
    vals = []
    for v in vs:
        Tt = vw.T_from_sv(s1, v); p = vw.p(v, Tt); h = vw.h(v, Tt); a = vw.a(v, Tt)
        if 2 * (H - h) <= 0: continue
        Mm = np.sqrt(2 * (H - h)) / a; g = vw.gamma(v, Tt)
        vals.append((v, p, 1 + Mm * (g - 1), Mm))
    for i in range(len(vals) - 1):
        if vals[i][2] * vals[i+1][2] < 0:
            z = vals[i][2] / (vals[i][2] - vals[i+1][2])
            v = vals[i][0] + z * (vals[i+1][0] - vals[i][0])
            Tt = vw.T_from_sv(s1, v); p = vw.p(v, Tt); h = vw.h(v, Tt); a = vw.a(v, Tt)
            Mm = np.sqrt(2 * (H - h)) / a
            fs = fan_state(vw, v1, T, M, v)
            if fs is None: return None
            return dict(v=v, p=p, T=Tt, M=Mm, theta=fs["theta"])
    return None

def left_compound_curve(M4, n=120):
    tp = turning_point(M4)
    if tp is None: return None, None
    vf = np.linspace(tp["v"] * 0.55, tp["v"], n)
    rows = []
    for v2 in vf:
        rr = [r for r in hugoniot_roots(vw, tp["v"], tp["T"], tp["M"], v2) if r["admissible"]]
        if len(rr) != 1: continue
        r = rr[0]
        # require compression shock from the turning point
        if v2 >= tp["v"]: continue
        rows.append((v2, r["p2"], tp["theta"] + r["theta"]))
    return tp, np.array(rows)

def right_shock_curve(M1, n=140):
    vs = np.linspace(v1 * 0.70, v1 * 1.15, n)
    rows = []
    for v2 in vs:
        rr = [r for r in hugoniot_roots(vw, v1, T, M1, v2) if r["admissible"]]
        if len(rr) != 1: continue
        r = rr[0]
        rows.append((v2, r["p2"], r["theta"]))
    return np.array(rows)

if __name__ == "__main__":
    M = 1.5; s = 0.2
    tp, L = left_compound_curve(M + s)
    R = right_shock_curve(M - s)
    print("turning point", tp)
    print("left rows", 0 if L is None else len(L), "right rows", len(R))
    if L is None: sys.exit()
    # intersections in (theta,p)
    hits = seg_intersections(L[:, [0,1,2]], R[:, [0,1,2]])
    print("hits", len(hits))
    for h in hits[:10]:
        th, p, vL, vR = h
        print(f"theta={th:.6f} p/p1={p/p1:.6f} vL/v1={vL/v1:.5f} vR/v1={vR/v1:.5f}")
