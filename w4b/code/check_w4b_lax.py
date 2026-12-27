#!/usr/bin/env python3
import sys, numpy as np
sys.path.append("../../w2/general_eos/code")
sys.path.append("../../w3/code")
sys.path.append(".")
from eos_models import VdW
from general_waves import hugoniot_roots

vw = VdW(cv=50.0); T = 1.01 * vw.Tc; v1 = 1.2 * vw.vc
p1 = vw.p(v1, T); a1 = vw.a(v1, T)

def root(M, v2):
    rr = [r for r in hugoniot_roots(vw, v1, T, M, v2) if r["admissible"]]
    if len(rr) != 1:
        return None
    return rr[0]

rows = []
for s, ratio_c, ratio_e in [(0.001, 0.72299, 1.11527), (0.2, 0.74225, 1.06459)]:
    M1, M4 = 1.5 - s, 1.5 + s
    for branch, ratio in [("compression", ratio_c), ("expansion", ratio_e)]:
        for side, M in [("right", M1), ("left", M4)]:
            r = root(M, v1 * ratio)
            if r is None:
                print("fail", s, branch, side); continue
            a2 = vw.a(r["v2"], r["T2"])
            un1, un2 = r["un1"], r["un2"]
            l1u, l1d = un1 - a1, un2 - a2
            l2u, l2d = un1, un2
            l3u, l3d = un1 + a1, un2 + a2
            lax1 = (l1u > 0) and (l1d < 0) and (l2u > 0) and (l2d > 0) and (l3u > 0) and (l3d > 0)
            entropy = r["ds"] > 0
            rows.append((s, branch, side, ratio, r["p2"]/p1, r["theta"], un1/a1, un2/a2,
                         r["ds"], l1u, l1d, l2u, l2d, l3u, l3d, lax1, entropy))
            print(f"s={s} {branch:11s} {side:5s}: p/p1={r['p2']/p1:.5f} "
                  f"Mn1={un1/a1:.4f} Mn2={un2/a2:.4f} ds={r['ds']:.2e} "
                  f"lambda1=({l1u:.3e},{l1d:.3e}) lax1={lax1} entropy={entropy}")

np.savetxt("../figures/W4b_lax_check.csv", np.array(rows, dtype=object), delimiter=",",
           header="s,branch,side,v_over_v1,p_over_p1,theta,Mn1,Mn2,ds,l1u,l1d,l2u,l2d,l3u,l3d,lax1,entropy",
           comments="", fmt="%s")
