#!/usr/bin/env python3
"""D6 HEOS expansion shock-shock branch domain in (M,s)."""
import sys, numpy as np
sys.path.append("../../w2/general_eos/code")
sys.path.append("../../w3/code")
sys.path.append(".")
from scipy.optimize import brentq
from eos_models import CoolPropEOS

eos = CoolPropEOS("D6")
T = 639.62
v1 = 1.0 / 166.19
p1 = eos.p(v1, T)
a1 = eos.a(v1, T)
print("D6 p1", p1, "a1", a1, "Gamma", eos.gamma(v1, T), "phase", eos.phase(v1, T))

def thermo_roots(v2):
    h1 = eos.h(v1, T); s1 = eos.s(v1, T)
    ps = np.unique(np.concatenate((np.linspace(0.5 * p1, 0.75 * p1, 80),
                                   np.linspace(0.75 * p1, p1 * (1 - 1e-10), 220))))
    def F(p):
        try:
            T2 = eos.T_from_pv(p, v2)
            if not np.isfinite(T2) or T2 <= 0:
                return np.nan
            return eos.h(v2, T2) - h1 - 0.5 * (p - p1) * (v1 + v2)
        except Exception:
            return np.nan
    vals = np.array([F(p) for p in ps])
    roots = []
    for i in range(len(ps)-1):
        if np.isfinite(vals[i]) and np.isfinite(vals[i+1]) and vals[i]*vals[i+1] < 0:
            try:
                p2 = brentq(F, ps[i], ps[i+1], xtol=1e-12)
            except Exception:
                continue
            T2 = eos.T_from_pv(p2, v2)
            s2 = eos.s(v2, T2)
            j2 = (p2 - p1) / (v1 - v2)
            if j2 > 0 and s2 > s1:
                roots.append((p2, T2, s2, j2))
    return roots

def theta_for_M(M, v2, p2, T2, j2):
    V1 = M * a1
    j = np.sqrt(j2)
    un1, un2 = j * v1, j * v2
    if un1 >= V1:
        return None
    ut2 = V1 * V1 - un1 * un1
    if ut2 <= 0:
        return None
    ut = np.sqrt(ut2)
    return np.arctan2(ut * (un1 - un2), ut * ut + un1 * un2)

def find(M, s, nv=160):
    M1, M4 = M - s, M + s
    if M1 <= 1.0:
        return []
    vs = np.linspace(v1 * 1.0005, v1 * 1.15, nv)
    vals = []
    for v2 in vs:
        rr = thermo_roots(v2)
        if len(rr) != 1:
            vals.append(np.nan); continue
        p2, T2, s2, j2 = rr[0]
        a = theta_for_M(M1, v2, p2, T2, j2)
        b = theta_for_M(M4, v2, p2, T2, j2)
        vals.append(np.nan if a is None or b is None else a - b)
    vals = np.array(vals)
    roots = []
    for i in range(len(vs)-1):
        if np.isfinite(vals[i]) and np.isfinite(vals[i+1]) and vals[i]*vals[i+1] < 0:
            def f(x):
                rr = thermo_roots(x)
                if len(rr) != 1: return np.nan
                p2,T2,s2,j2 = rr[0]
                a = theta_for_M(M1,x,p2,T2,j2); b = theta_for_M(M4,x,p2,T2,j2)
                return np.nan if a is None or b is None else a-b
            try:
                v = brentq(f, vs[i], vs[i+1], xtol=1e-11)
            except Exception:
                continue
            rr = thermo_roots(v)
            if len(rr) != 1: continue
            p2,T2,s2,j2 = rr[0]
            th = theta_for_M(M1,v,p2,T2,j2)
            roots.append((v/v1, p2/p1, th))
    return roots

if __name__ == "__main__":
    rows = []
    for M in [1.5, 1.6, 1.7]:
        for s in [0.001, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55]:
            if M - s <= 1.0:
                continue
            for r in find(M, s):
                rows.append((M, s, r[0], r[1], r[2]))
                print(f"M={M} s={s}: v/v1={r[0]:.5f} p/p1={r[1]:.5f} theta={r[2]:.5f}", flush=True)
    np.savetxt("../figures/W4b_D6_domain.csv", np.array(rows, dtype=object), delimiter=",",
               header="M,s,v_over_v1,p_over_p1,theta", comments="", fmt="%s")
    print("saved", len(rows))
