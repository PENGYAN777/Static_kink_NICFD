#!/usr/bin/env python3
"""General shock/fan wave curves for BZT kink-mode work.

- general Hugoniot roots for compression and expansion (multiple p roots allowed)
- general isentropic fan states for v<v1 (compression) and v>v1 (expansion)
"""
import sys, numpy as np
sys.path.append("../../w2/general_eos/code")
sys.path.append("../../w3/code")
from scipy.optimize import brentq
from eos_models import VdW

def _F(eos, v1, p1, h1, v2, p):
    try:
        T2 = eos.T_from_pv(p, v2)
        if not np.isfinite(T2) or T2 <= 0:
            return np.nan
        h2 = eos.h(v2, T2)
        return h2 - h1 - 0.5 * (p - p1) * (v1 + v2)
    except Exception:
        return np.nan

def _p_grid(p1, compression, nweak=160, nstrong=500):
    if compression:
        weak = np.linspace(p1 * (1 + 1e-10), p1 * 1.25, nweak)
        strong = np.geomspace(p1 * 1.25, p1 * 1e7, nstrong)
    else:
        weak = np.linspace(p1 * 0.75, p1 * (1 - 1e-10), nweak)
        strong = np.geomspace(p1 * 1e-7, p1 * 0.75, nstrong)
    return np.unique(np.concatenate((weak, strong)))

def hugoniot_roots(eos, v1, T1, M1, v2, return_all=False):
    """All pressure roots of the Hugoniot at fixed v2, with shock geometry."""
    if v2 <= 0:
        return []
    if hasattr(eos, "b") and v2 <= eos.b * 1.000001:
        return []
    p1 = eos.p(v1, T1); h1 = eos.h(v1, T1); s1 = eos.s(v1, T1); a1 = eos.a(v1, T1)
    V1 = M1 * a1
    compression = v2 < v1
    ps = _p_grid(p1, compression)
    vals = np.array([_F(eos, v1, p1, h1, v2, p) for p in ps])
    roots = []
    for i in range(len(ps) - 1):
        if not (np.isfinite(vals[i]) and np.isfinite(vals[i+1])):
            continue
        if vals[i] == 0.0:
            roots.append(ps[i]); continue
        if vals[i] * vals[i+1] < 0:
            try:
                roots.append(brentq(lambda p: _F(eos, v1, p1, h1, v2, p),
                                    ps[i], ps[i+1], xtol=1e-13))
            except ValueError:
                pass
    out = []
    for p2 in np.unique(np.round(roots, 14)):
        if p2 <= 0:
            continue
        T2 = eos.T_from_pv(p2, v2)
        if not np.isfinite(T2) or T2 <= 0:
            continue
        s2 = eos.s(v2, T2)
        j2 = (p2 - p1) / (v1 - v2)
        if j2 <= 0:
            continue
        j = np.sqrt(j2)
        un1, un2 = j * v1, j * v2
        if un1 >= V1:
            continue
        ut2 = V1 * V1 - un1 * un1
        if ut2 <= 0:
            continue
        ut = np.sqrt(ut2)
        theta = np.arctan2(ut * (un1 - un2), ut * ut + un1 * un2)
        out.append(dict(v2=v2, p2=p2, T2=T2, s2=s2, ds=s2 - s1,
                        admissible=(s2 > s1), theta=theta, j=j,
                        un1=un1, un2=un2, ut=ut))
    return out

def fan_state(eos, v1, T1, M1, v3, n=201):
    """General isentropic simple-wave state; M>1 along fan required."""
    s1 = eos.s(v1, T1)
    p1 = eos.p(v1, T1)
    h1 = eos.h(v1, T1)
    a1 = eos.a(v1, T1)
    V1 = M1 * a1
    H = h1 + 0.5 * V1 * V1
    try:
        T3 = eos.T_from_sv(s1, v3)
    except Exception:
        return None
    if not np.isfinite(T3) or T3 <= 0:
        return None
    p3 = eos.p(v3, T3); h3 = eos.h(v3, T3); a3 = eos.a(v3, T3)
    if not (np.isfinite(p3) and np.isfinite(h3) and np.isfinite(a3)) or a3 <= 0:
        return None
    arg = 2.0 * (H - h3)
    if arg <= 0:
        return None
    V3 = np.sqrt(arg)
    M3 = V3 / a3
    if M3 <= 1.0 or not np.isfinite(M3):
        return None
    vs = np.linspace(v1, v3, n)
    Ts = np.array([eos.T_from_sv(s1, v) for v in vs])
    hs = np.array([eos.h(v, T) for v, T in zip(vs, Ts)])
    aas = np.array([eos.a(v, T) for v, T in zip(vs, Ts)])
    Vs = np.sqrt(np.maximum(2.0 * (H - hs), 0.0))
    Ms = Vs / aas
    if np.any(Ms <= 1.0) or np.any(~np.isfinite(Ms)):
        return None
    dV = np.gradient(Vs, vs)
    integrand = np.sqrt(Ms * Ms - 1.0) * dV / Vs
    nu = np.trapezoid(integrand, vs)
    theta = -nu
    # local PM sign along the fan
    sign = 1.0 + Ms * (np.array([eos.gamma(v, T) for v, T in zip(vs, Ts)]) - 1.0)
    return dict(v3=v3, p3=p3, T3=T3, M3=M3, V3=V3, theta=theta,
                PM_min=float(np.min(sign)), PM_max=float(np.max(sign)))

def shock_curve_general(eos, v1, T1, M1, nv=140, vmin_factor=0.30, vmax_factor=2.5):
    """Return rows (v,p,theta,admissible) for compression and expansion shocks."""
    vmin = max((eos.b * 1.01 if hasattr(eos, "b") else 1e-6), v1 * vmin_factor)
    vs = np.concatenate((np.linspace(v1 * 0.999, vmin, nv // 2),
                         np.linspace(v1 * 1.001, v1 * vmax_factor, nv // 2)))
    rows = []
    for v2 in vs:
        for r in hugoniot_roots(eos, v1, T1, M1, v2):
            rows.append((v2, r["p2"], r["theta"], r["admissible"]))
    return np.array(rows) if rows else np.empty((0, 4))

def fan_curve_general(eos, v1, T1, M1, n=200, vmin_factor=0.30, vmax_factor=2.5):
    """Return rows (v,p,theta,M) for compression/expansion fan states."""
    vmin = max((eos.b * 1.01 if hasattr(eos, "b") else 1e-6), v1 * vmin_factor)
    vs = np.concatenate((np.linspace(v1 * 0.999, vmin, n // 2),
                         np.linspace(v1 * 1.001, v1 * vmax_factor, n // 2)))
    rows = []
    for v3 in vs:
        r = fan_state(eos, v1, T1, M1, v3)
        if r is not None:
            rows.append((v3, r["p3"], r["theta"], r["M3"]))
    return np.array(rows) if rows else np.empty((0, 4))
