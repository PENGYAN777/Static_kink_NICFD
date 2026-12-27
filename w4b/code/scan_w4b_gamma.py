#!/usr/bin/env python3
import sys, numpy as np
sys.path.append("../../w2/general_eos/code")
sys.path.append("../../w3/code")
from scipy.optimize import brentq
from eos_models import VdW
from general_waves import hugoniot_roots

def theta_shock(eos, v1, T, p1, M, v2):
    roots = [r for r in hugoniot_roots(eos, v1, T, M, v2) if r["admissible"]]
    if len(roots) != 1:
        return None
    return roots[0]["theta"], roots[0]["p2"]

def find(eos, v1, T, s, M=1.5, nv=400):
    M1, M4 = M - s, M + s
    if M1 <= 1.0:
        return []
    p1 = eos.p(v1, T)
    vmin = eos.b * 1.02
    vs = np.linspace(vmin, v1 * 1.15, nv)
    vals = []
    for v2 in vs:
        a = theta_shock(eos, v1, T, p1, M1, v2)
        b = theta_shock(eos, v1, T, p1, M4, v2)
        vals.append(np.nan if a is None or b is None else a[0] - b[0])
    vals = np.array(vals); roots = []
    for i in range(len(vs)-1):
        if np.isfinite(vals[i]) and np.isfinite(vals[i+1]) and vals[i]*vals[i+1] < 0:
            try:
                v = brentq(lambda x: theta_shock(eos, v1, T, p1, M1, x)[0] - theta_shock(eos, v1, T, p1, M4, x)[0],
                           vs[i], vs[i+1], xtol=1e-12)
            except Exception:
                continue
            th, p2 = theta_shock(eos, v1, T, p1, M1, v)
            roots.append((v/v1, p2/p1, th, "compression" if v < v1 else "expansion"))
    return roots

vw0 = VdW(cv=1.5); T = 1.01 * vw0.Tc; v1 = 1.2 * vw0.vc
for target in [-0.5, -0.3, -0.1, 0.0, 0.1, 0.3, 0.5]:
    cv = brentq(lambda cv: VdW(cv=cv).gamma(v1, T) - target, 0.5, 1000)
    eos = VdW(cv=cv)
    print(f"=== target Gamma={target}, cv={cv:.4f}, gamma_eff={eos.a(v1,T)**2/(eos.p(v1,T)*v1):.4f}")
    for s in [0.001, 0.2]:
        roots = find(eos, v1, T, s)
        print(f" s={s}:", [(round(r[0],5), round(r[1],5), round(r[2],5), r[3]) for r in roots], flush=True)
