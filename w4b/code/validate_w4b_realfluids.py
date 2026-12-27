#!/usr/bin/env python3
import sys, numpy as np
sys.path.append("../../w2/general_eos/code")
sys.path.append("../../w3/code")
sys.path.append(".")
from scipy.optimize import least_squares
from eos_models import CoolPropEOS
from general_waves import hugoniot_roots

cases = {
    "D6": dict(fluid="D6", T=639.62, rho=166.19, path="../figures/W4b_D6_domain_fine.csv"),
    "D5": dict(fluid="D5", T=610.2620916152106, rho=157.14204167296293,
               path="../figures/W4b_D5_domain_fine.csv"),
}

def root(eos, v1, T, p1, Mx, v2):
    rr = [r for r in hugoniot_roots(eos, v1, T, Mx, v2) if r["admissible"]]
    return rr[0] if len(rr) == 1 else None

rows = []
for case, cfg in cases.items():
    eos = CoolPropEOS(cfg["fluid"]); T = cfg["T"]; v1 = 1.0 / cfg["rho"]
    p1 = eos.p(v1, T); a1 = eos.a(v1, T)
    d = np.genfromtxt(cfg["path"], delimiter=",", names=True, dtype=None, encoding="utf-8")
    for row in d:
        M = float(row["M"]); s = float(row["s"]); ratio = float(row["v_over_v1"])
        v2 = v1 * ratio; M1, M4 = M - s, M + s
        r1 = root(eos, v1, T, p1, M1, v2); r4 = root(eos, v1, T, p1, M4, v2)
        if r1 is None or r4 is None:
            print("root fail", case, M, s); continue
        a2 = eos.a(r1["v2"], r1["T2"])
        Mn1 = r1["un1"] / a1; Mn2 = r1["un2"] / a2
        la1 = r1["un1"] - a1; la2 = r1["un2"] - a2
        lax = (la1 > 0) and (la2 < 0) and (r1["un1"] > 0) and (r1["un2"] > 0)
        entropy = r1["ds"] > 0
        # 2D Newton validation
        def res(x):
            a = root(eos, v1, T, p1, M1, x[0]); b = root(eos, v1, T, p1, M4, x[1])
            if a is None or b is None:
                return np.array([1e3, 1e3])
            return np.array([a["p2"] - b["p2"], a["theta"] - b["theta"]])
        sol = least_squares(res, [v2, v2], bounds=([v1 * 0.9] * 2, [v1 * 1.2] * 2),
                            xtol=1e-13, ftol=1e-13, gtol=1e-13, max_nfev=200)
        phase = eos.phase(r1["v2"], r1["T2"])
        rows.append((case, M, s, ratio, r1["p2"] / p1, r1["theta"], Mn1, Mn2,
                     r1["ds"], lax, entropy, sol.cost, phase))
        print(f"{case} M={M} s={s}: Mn={Mn1:.5f}->{Mn2:.5f} ds={r1['ds']:.2e} "
              f"lax={lax} entropy={entropy} 2D={sol.cost:.2e} phase={phase}", flush=True)

np.savetxt("../figures/W4b_realfuild_validation.csv", np.array(rows, dtype=object), delimiter=",",
           header="fluid,M,s,v_over_v1,p_over_p1,theta,Mn1,Mn2,ds,lax,entropy,cost,phase",
           comments="", fmt="%s")
print("saved", len(rows))
