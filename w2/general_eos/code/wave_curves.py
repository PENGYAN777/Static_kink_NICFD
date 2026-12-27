#!/usr/bin/env python3
"""General-EOS oblique-shock and rarefaction wave curves.

The shock curve is obtained from the Rankine-Hugoniot relation
    h2 - h1 = 0.5 (p2 - p1) (v1 + v2)
for a given downstream specific volume v2.  The rarefaction/compression-fan
curve follows an isentrope and uses the general-EOS Prandtl-Meyer integral
    d(nu) = sqrt(M^2 - 1) dV / V.
"""
import numpy as np
from scipy.optimize import brentq


def hugoniot_p2(eos, v1, p1, h1, v2, p_hi_factor=1e4):
    """Solve the Hugoniot relation for p2 at fixed v2."""
    if v2 <= 0:
        return None
    if hasattr(eos, "b") and v2 <= eos.b:
        return None
    if hasattr(eos, "b"):
        vmin = eos.b * 1.000001
    else:
        vmin = 0.0

    def residual(p2):
        T2 = eos.T_from_pv(p2, v2)
        if not np.isfinite(T2) or T2 <= 0:
            return np.nan
        h2 = eos.h(v2, T2)
        return h2 - h1 - 0.5 * (p2 - p1) * (v1 + v2)

    # For compression v2 < v1, p2 > p1.  Scan upward for the physical root.
    ps = np.geomspace(p1, p1 * p_hi_factor, 400)
    vals = np.array([residual(p) for p in ps])
    roots = []
    for i in range(len(ps) - 1):
        if np.isfinite(vals[i]) and np.isfinite(vals[i + 1]) and vals[i] * vals[i + 1] < 0:
            try:
                roots.append(brentq(residual, ps[i], ps[i + 1], xtol=1e-12))
            except ValueError:
                pass
    if not roots:
        return None
    # The physical compression shock is the lowest pressure root above p1.
    roots = [r for r in roots if r > p1]
    return roots[0] if roots else None


def shock_curve(eos, v1, T1, M1=2.0, n=160, v2_min_factor=0.25, include_strong=False):
    p1 = eos.p(v1, T1)
    h1 = eos.h(v1, T1)
    s1 = eos.s(v1, T1)
    a1 = eos.a(v1, T1)
    V1 = M1 * a1

    if hasattr(eos, "b"):
        v_floor = max(eos.b * 1.01, v1 * v2_min_factor)
    else:
        v_floor = v1 * v2_min_factor
    v2s = np.linspace(v1 * 0.999, v_floor, n)
    rows = []
    for v2 in v2s:
        p2 = hugoniot_p2(eos, v1, p1, h1, v2)
        if p2 is None:
            continue
        T2 = eos.T_from_pv(p2, v2)
        if not np.isfinite(T2) or T2 <= 0:
            continue
        j2 = (p2 - p1) / (v1 - v2)
        if j2 <= 0:
            continue
        j = np.sqrt(j2)
        un1 = j * v1
        un2 = j * v2
        if un1 >= V1:
            continue
        ut = np.sqrt(V1 * V1 - un1 * un1)
        if ut <= 0:
            continue
        theta = np.arctan2(ut * (un1 - un2), ut * ut + un1 * un2)
        beta = np.arcsin(un1 / V1)
        V2 = np.sqrt(ut * ut + un2 * un2)
        a2 = eos.a(v2, T2)
        rows.append((v2, p2, T2, theta, beta, V2, a2, eos.s(v2, T2)))
    arr = np.array(rows)
    # Keep weak and optionally strong branches; for now return all points.
    return arr


def _nu_integral(v_arr, V_arr, a_arr):
    """Integrate d(nu) = sqrt(M^2-1) dV/V along a sampled isentrope."""
    # v_arr may be increasing or decreasing; integrate from index 0 along order.
    M = V_arr / a_arr
    mask = M > 1.0
    dV = np.gradient(V_arr, v_arr)
    integrand = np.where(mask, np.sqrt(np.maximum(M * M - 1.0, 0.0)) * dV / V_arr, 0.0)
    nu = np.concatenate(([0.0], np.cumsum(0.5 * (integrand[:-1] + integrand[1:]) * np.diff(v_arr))))
    return nu


def rarefaction_curve(eos, v1, T1, M1=2.0, n=200, v2_min_factor=0.25, v2_max_factor=2.5):
    p1 = eos.p(v1, T1)
    h1 = eos.h(v1, T1)
    s1 = eos.s(v1, T1)
    a1 = eos.a(v1, T1)
    V1 = M1 * a1
    H = h1 + 0.5 * V1 * V1

    if hasattr(eos, "b"):
        v_floor = max(eos.b * 1.01, v1 * v2_min_factor)
    else:
        v_floor = v1 * v2_min_factor
    # Include both compression (v<v1) and expansion (v>v1).
    v2s = np.concatenate((np.linspace(v1, v_floor, n // 2),
                          np.linspace(v1, v1 * v2_max_factor, n // 2)[1:]))
    rows = []
    for v2 in v2s:
        try:
            T2 = eos.T_from_sv(s1, v2)
        except Exception:
            continue
        if not np.isfinite(T2) or T2 <= 0:
            continue
        p2 = eos.p(v2, T2)
        h2 = eos.h(v2, T2)
        a2 = eos.a(v2, T2)
        if not np.isfinite(p2) or not np.isfinite(h2) or not np.isfinite(a2):
            continue
        arg = 2.0 * (H - h2)
        if arg <= 0:
            continue
        V2 = np.sqrt(arg)
        rows.append((v2, p2, T2, V2, a2))
    arr = np.array(rows)
    if len(arr) == 0:
        return arr
    # Sort by v so that the integral goes monotonically from v1 outward.
    # We compute nu on the full sorted array with the upstream point at v1.
    vv = arr[:, 0]
    VV = arr[:, 3]
    aa = arr[:, 4]
    order = np.argsort(vv)
    vv, VV, aa = vv[order], VV[order], aa[order]
    nu = _nu_integral(vv, VV, aa)
    # nu is relative to the smallest v (large compression); shift so nu(v1) = 0.
    i1 = np.argmin(np.abs(vv - v1))
    # Interpolate nu at v1 if needed; the grid includes v1 approximately.
    nu = nu - nu[i1]
    out = np.column_stack((vv, arr[order, 1], arr[order, 2], VV, aa, nu))
    return out


def verify_ideal_gas():
    from eos_models import IdealGas
    gamma = 5.0 / 3.0
    eos = IdealGas(gamma=gamma, R=1.0)
    v1, T1 = 1.0, 1.0
    p1 = eos.p(v1, T1)
    M1 = 2.0
    # shock pressure vs analytic Hugoniot for a few v2
    print("Ideal-gas shock Hugoniot check")
    for v2 in [0.9, 0.8, 0.7, 0.6, 0.5]:
        p2 = hugoniot_p2(eos, v1, p1, eos.h(v1, T1), v2)
        p2_an = p1 * ((gamma + 1) * v1 - (gamma - 1) * v2) / ((gamma + 1) * v2 - (gamma - 1) * v1)
        print(f"  v2={v2:.2f}: numeric p2={p2:.6f}, analytic={p2_an:.6f}, relerr={abs(p2-p2_an)/p2_an:.2e}")
    # rarefaction: compare integrated deflection with analytic nu(M)
    arr = rarefaction_curve(eos, v1, T1, M1=M1, n=200)
    # analytic Prandtl-Meyer
    def nu(M):
        a = np.sqrt((gamma + 1) / (gamma - 1))
        b = np.sqrt((gamma - 1) / (gamma + 1) * (M * M - 1))
        return a * np.arctan(b) - np.arctan(np.sqrt(M * M - 1))
    # select expansion points v>v1
    exp = arr[arr[:, 0] > v1 * 1.02]
    print("Ideal-gas rarefaction check (expansion)")
    for row in exp[::max(1, len(exp) // 6)][:6]:
        v2, p2, T2, V2, a2, nu_num = row
        M2 = V2 / a2
        dnu = nu(M2) - nu(M1)
        print(f"  v2={v2:.3f}, M2={M2:.3f}, theta_num={nu_num:.6f}, theta_analytic={dnu:.6f}, diff={nu_num-dnu:.2e}")


if __name__ == "__main__":
    verify_ideal_gas()
