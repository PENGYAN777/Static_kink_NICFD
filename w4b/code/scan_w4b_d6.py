#!/usr/bin/env python3
import sys, numpy as np
sys.path.append("../../w2/general_eos/code")
sys.path.append("../../w3/code")
sys.path.append(".")
from scipy.optimize import brentq
from eos_models import CoolPropEOS
from general_waves import hugoniot_roots

eos = CoolPropEOS("D6")
T = 639.62
v1 = 1.0 / 166.19
p1 = eos.p(v1, T)
print("D6 p1", p1, "a", eos.a(v1, T), "Gamma", eos.gamma(v1, T), "phase", eos.phase(v1, T))

def theta_shock(M, v2):
    try:
        roots = [r for r in hugoniot_roots(eos, v1, T, M, v2) if r["admissible"]]
    except Exception:
        return None
    if len(roots) != 1:
        return None
    return roots[0]["theta"], roots[0]["p2"]

def find(s, M=1.5, nv=350):
    M1, M4 = M - s, M + s
    if M1 <= 1.0:
        return []
    vs = np.linspace(v1 * 1.001, v1 * 1.15, nv)
    vals = []
    for v2 in vs:
        a = theta_shock(M1, v2); b = theta_shock(M4, v2)
        vals.append(np.nan if a is None or b is None else a[0] - b[0])
    vals = np.array(vals); roots = []
    for i in range(len(vs)-1):
        if np.isfinite(vals[i]) and np.isfinite(vals[i+1]) and vals[i]*vals[i+1] < 0:
            try:
                v = brentq(lambda x: theta_shock(M1, x)[0] - theta_shock(M4, x)[0],
                           vs[i], vs[i+1], xtol=1e-12)
            except Exception:
                continue
            th, p2 = theta_shock(M1, v)
            roots.append((v/v1, p2/p1, th, "expansion"))
    return roots

if __name__ == "__main__":
    rows = []
    for s in [0.001, 0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5]:
        roots = find(s)
        for r in roots:
            rows.append((s, r[0], r[1], r[2]))
            print(f"s={s}: v/v1={r[0]:.5f} p/p1={r[1]:.5f} theta={r[2]:.5f}", flush=True)
    np.savetxt("../figures/W4b_D6_expansion.csv", np.array(rows, dtype=object), delimiter=",",
               header="s,v_over_v1,p_over_p1,theta", comments="", fmt="%s")
    print("saved", len(rows))
