#!/usr/bin/env python3
"""Find both-shock kink solutions at state B, M=1.5.
For shock-shock, p2(v) is the same thermodynamic function for both streams; the
matching reduces to theta(M1,v)=theta(M4,v).
"""
import sys, numpy as np
sys.path.append("../../w2/general_eos/code")
sys.path.append("../../w3/code")
from scipy.optimize import brentq
from eos_models import VdW
from general_waves import hugoniot_roots

vw = VdW(cv=50.0); T = 1.01 * vw.Tc; v1 = 1.2 * vw.vc
p1 = vw.p(v1, T)

def theta_shock(M, v2):
    roots = [r for r in hugoniot_roots(vw, v1, T, M, v2) if r["admissible"]]
    if len(roots) != 1:
        return None
    return roots[0]["theta"], roots[0]["p2"], roots[0]["s2"]

def find_shock_shock(s, nv=600):
    M1, M4 = 1.5 - s, 1.5 + s
    if M1 <= 1.0:
        return []
    vmin = vw.b * 1.02
    vs = np.linspace(vmin, v1 * 1.15, nv)
    vals = []
    for v2 in vs:
        a = theta_shock(M1, v2); b = theta_shock(M4, v2)
        if a is None or b is None:
            vals.append(np.nan)
        else:
            vals.append(a[0] - b[0])
    vals = np.array(vals)
    roots = []
    for i in range(len(vs)-1):
        if np.isfinite(vals[i]) and np.isfinite(vals[i+1]) and vals[i]*vals[i+1] < 0:
            try:
                v = brentq(lambda x: theta_shock(M1, x)[0] - theta_shock(M4, x)[0],
                           vs[i], vs[i+1], xtol=1e-13)
            except Exception:
                continue
            a = theta_shock(M1, v); b = theta_shock(M4, v)
            roots.append((v, a[1], a[0], "compression" if v < v1 else "expansion"))
    return roots

if __name__ == "__main__":
    rows = []
    for s in [0.001, 0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5]:
        roots = find_shock_shock(s)
        for r in roots:
            rows.append((1.5, s, r[0]/v1, r[1]/p1, r[2], r[3]))
            print(f"s={s}:", round(r[0]/v1,5), round(r[1]/p1,5), round(r[2],5), r[3])
    if rows:
        np.savetxt("../figures/W4b_shock_shock_moderate.csv", np.array(rows, dtype=object),
                   delimiter=",", header="M,s,v_over_v1,p_over_p1,theta,branch", comments="", fmt="%s")
