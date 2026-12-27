#!/usr/bin/env python3
import sys, numpy as np
sys.path.append("../../w2/general_eos/code")
sys.path.append("../../w3/code")
sys.path.append(".")
from scipy.optimize import least_squares
from eos_models import VdW, CoolPropEOS
from general_waves import hugoniot_roots

def check(eos, v1, T, M, s, branch, v0_ratio, nv=2):
    M1, M4 = M - s, M + s
    p1 = eos.p(v1, T)
    def root(Mx, v2):
        rr = [r for r in hugoniot_roots(eos, v1, T, Mx, v2) if r["admissible"]]
        if len(rr) != 1:
            return None
        return rr[0]
    v0 = v1 * v0_ratio
    a0 = root(M1, v0); b0 = root(M4, v0)
    if a0 is None or b0 is None:
        print("seed fail", branch, v0_ratio); return None
    def res(x):
        a = root(M1, x[0]); b = root(M4, x[1])
        if a is None or b is None:
            return np.array([1e3, 1e3])
        return np.array([a["p2"] - b["p2"], a["theta"] - b["theta"]])
    sol = least_squares(res, [v0, v0], bounds=([v1 * 0.3] * 2, [v1 * 1.2] * 2),
                        xtol=1e-14, ftol=1e-14, gtol=1e-14, max_nfev=300)
    a = root(M1, sol.x[0]); b = root(M4, sol.x[1])
    out = dict(branch=branch, s=s, v2=sol.x[0]/v1, v3=sol.x[1]/v1,
               theta=a["theta"] if a else np.nan, p_over_p1=a["p2"]/p1 if a else np.nan,
               cost=sol.cost)
    print(out)
    return out

rows = []
# vdW state B, M=1.5
vw = VdW(cv=50.0); T = 1.01 * vw.Tc; v1 = 1.2 * vw.vc
for s, vc, ve in [(0.001, 0.72299, 1.11527), (0.2, 0.74225, 1.06459), (0.25, 0.75485, 1.03504)]:
    for branch, v0 in [("compression", vc), ("expansion", ve)]:
        r = check(vw, v1, T, 1.5, s, branch, v0)
        if r: rows.append(("vdW", 1.5, s, r["branch"], r["v2"], r["v3"], r["theta"], r["p_over_p1"], r["cost"]))
# D6, M=1.5, s=0.2 expansion
eos = CoolPropEOS("D6"); T6 = 639.62; v6 = 1.0 / 166.19
r = check(eos, v6, T6, 1.5, 0.2, "expansion", 1.09940)
if r: rows.append(("D6", 1.5, 0.2, r["branch"], r["v2"], r["v3"], r["theta"], r["p_over_p1"], r["cost"]))
np.savetxt("../figures/W4b_2d_validation.csv", np.array(rows, dtype=object), delimiter=",",
           header="case,M,s,branch,v2_over_v1,v3_over_v1,theta,p_over_p1,cost", comments="", fmt="%s")
