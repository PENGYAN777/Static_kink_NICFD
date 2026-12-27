#!/usr/bin/env python3
"""2D Newton kink solver in (v2, v3) with direct shock/PM evaluation.

For fixed kink speed s:
  right stream -> shock (v2): p2 from Hugoniot, theta2 from shock geometry
  left stream  -> isentropic compression fan (v3): p3 from isentrope,
                  theta3 = -integral(sqrt(M^2-1) dV/V) from v1 to v3
Solve p2=p3 and theta2=theta3 for the nontrivial branch.

This is independent of the wave-curve interpolation used by eos_kink.py.
"""
import os, sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../w2/general_eos/code")))
import numpy as np
from scipy.optimize import least_squares, brentq
from wave_curves import hugoniot_p2



def T_from_sv_array(eos, s1, vs):
    """Isentropic temperature for an array of specific volumes."""
    vs = np.asarray(vs, dtype=float)
    if hasattr(eos, "b"):
        u = vs - eos.b
        out = np.full_like(vs, np.nan)
        mask = u > 0
        out[mask] = np.exp((s1 - eos.R * np.log(u[mask])) / eos.cv)
        return out
    if hasattr(eos, "gamma0") and hasattr(eos, "cv"):
        return np.exp((s1 - eos.R * np.log(vs)) / eos.cv)
    return np.array([eos.T_from_sv(s1, float(v)) for v in vs])


def eos_arrays(eos, vs, Ts):
    """Vectorized p,h,a for the vdW and ideal-gas models."""
    vs = np.asarray(vs, dtype=float)
    Ts = np.asarray(Ts, dtype=float)
    if hasattr(eos, "b"):
        u = vs - eos.b
        p = eos.R * Ts / u - eos.a_vdw / (vs * vs)
        h = eos.cv * Ts + eos.R * Ts * vs / u - 2.0 * eos.a_vdw / vs
        bracket = (eos.R * Ts / (u * u)) * (1.0 + eos.R / eos.cv) - 2.0 * eos.a_vdw / (vs ** 3)
        a = vs * np.sqrt(np.maximum(bracket, 0.0))
        return p, h, a
    if hasattr(eos, "gamma0") and hasattr(eos, "cv"):
        p = eos.R * Ts / vs
        h = eos.cp * Ts
        a = np.sqrt(eos.gamma0 * eos.R * Ts)
        return p, h, a
    p = np.array([eos.p(float(v), float(T)) for v, T in zip(vs, Ts)])
    h = np.array([eos.h(float(v), float(T)) for v, T in zip(vs, Ts)])
    a = np.array([eos.a(float(v), float(T)) for v, T in zip(vs, Ts)])
    return p, h, a

def upstream(eos, v1, T1, M1, M4):
    p1 = eos.p(v1, T1)
    h1 = eos.h(v1, T1)
    s1 = eos.s(v1, T1)
    a1 = eos.a(v1, T1)
    V1 = M1 * a1
    V4 = M4 * a1
    return p1, h1, s1, a1, V1, V4


def shock_state(eos, v1, T1, p1, h1, V1, v2):
    """Shock downstream pressure and deflection at specified v2."""
    if v2 <= 0 or v2 >= v1:
        return None
    p2 = hugoniot_p2(eos, v1, p1, h1, v2)
    if p2 is None:
        return None
    T2 = eos.T_from_pv(p2, v2)
    if not np.isfinite(T2) or T2 <= 0:
        return None
    j2 = (p2 - p1) / (v1 - v2)
    if j2 <= 0:
        return None
    j = np.sqrt(j2)
    un1 = j * v1
    un2 = j * v2
    if un1 >= V1:
        return None
    ut = np.sqrt(V1 * V1 - un1 * un1)
    theta = np.arctan2(ut * (un1 - un2), ut * ut + un1 * un2)
    return p2, theta, T2


def compression_state(eos, v1, T1, s1, h1, V4, v3, n=201):
    """Isentropic compression-fan pressure and deflection at v3<v1."""
    if v3 <= 0 or v3 >= v1:
        return None
    T3 = eos.T_from_sv(s1, v3)
    if not np.isfinite(T3) or T3 <= 0:
        return None
    p3 = eos.p(v3, T3)
    h3 = eos.h(v3, T3)
    a3 = eos.a(v3, T3)
    if not (np.isfinite(p3) and np.isfinite(h3) and np.isfinite(a3)):
        return None
    H = h1 + 0.5 * V4 * V4
    arg = 2.0 * (H - h3)
    if arg <= 0:
        return None
    V3 = np.sqrt(arg)
    M3 = V3 / a3
    if M3 <= 1.0:
        # The simple isentropic compression fan ends at M=1; do not use
        # a complex or imaginary continuation beyond the sonic point.
        return None
    # Direct PM integral on a local grid, independent of the wave-curve table.
    vs = np.linspace(v1, v3, n)
    Ts = T_from_sv_array(eos, s1, vs)
    ps, hs, aas = eos_arrays(eos, vs, Ts)
    Vs = np.sqrt(np.maximum(2.0 * (H - hs), 0.0))
    Ms = Vs / aas
    if np.any(Ms <= 1.0) or np.any(~np.isfinite(Ms)):
        return None
    dV = np.gradient(Vs, vs)
    integrand = np.sqrt(Ms * Ms - 1.0) * dV / Vs
    nu = np.trapezoid(integrand, vs)
    theta = -nu
    return p3, theta, M3, T3, V3


def sonic_v3(eos, v1, T1, s1, h1, V4, n=300, v_floor_factor=0.25):
    """Find the sonic limit v3 (M=1) of the isentropic compression fan."""
    if hasattr(eos, "b"):
        vmin = max(eos.b * 1.00001, v1 * v_floor_factor)
    else:
        vmin = v1 * v_floor_factor
    vs = np.geomspace(v1, vmin, n)
    H = h1 + 0.5 * V4 * V4
    vals = []
    for v in vs:
        T = eos.T_from_sv(s1, v)
        h = eos.h(v, T)
        a = eos.a(v, T)
        arg = 2.0 * (H - h)
        M = np.sqrt(arg) / a if arg > 0 and np.isfinite(arg) and np.isfinite(a) else np.nan
        vals.append(M)
    vals = np.array(vals)
    # M(v1)>1; find the first crossing from >1 to <1 going down in v.
    for i in range(len(vs) - 1):
        if np.isfinite(vals[i]) and np.isfinite(vals[i + 1]) and vals[i] > 1.0 and vals[i + 1] <= 1.0:
            def f(v):
                T = eos.T_from_sv(s1, v)
                h = eos.h(v, T)
                a = eos.a(v, T)
                arg = 2.0 * (H - h)
                return np.sqrt(arg) / a - 1.0
            try:
                return brentq(f, vs[i + 1], vs[i], xtol=1e-10)
            except ValueError:
                return vs[i + 1]
    return vs[-1]


def solve_2d(eos, v1, T1, M, s, x0=None, theta_guess=None, n=201, verbose=False, vmax_factor=1.0):
    M1 = M - s
    M4 = M + s
    if M1 <= 1.0 or M4 <= 1.0:
        return None
    p1, h1, s1, a1, V1, V4 = upstream(eos, v1, T1, M1, M4)
    v3_sonic = sonic_v3(eos, v1, T1, s1, h1, V4)
    if x0 is None:
        if theta_guess is None:
            raise ValueError("need x0 or theta_guess")
        # get an initial guess from the wave-curve arrays
        from eos_kink import shock_branches, compression_branch
        weak, strong = shock_branches(eos, v1, T1, M1, n=200)
        comp = compression_branch(eos, v1, T1, M4, n=400)
        if weak is None or comp is None:
            return None
        # use weak if theta_guess is below its max, otherwise strong
        arr = weak
        if theta_guess > weak[:, 3].max() and strong is not None:
            arr = strong
        i2 = np.argmin(np.abs(arr[:, 3] - theta_guess))
        i3 = np.argmin(np.abs(-comp[:, 5] - theta_guess))
        x0 = np.array([arr[i2, 0], comp[i3, 0]])
    # bounds: v2 between b and v1; v3 above the sonic point and below v1
    lo2 = (eos.b * 1.00001 if hasattr(eos, "b") else 1e-8)
    hi2 = v1 * (1.0 - 1e-7) if vmax_factor >= 1.0 else v1 * vmax_factor
    lo3 = max(v3_sonic * (1.0 + 1e-8), (eos.b * 1.00001 if hasattr(eos, "b") else 1e-8))
    hi3 = v1 * (1.0 - 1e-7) if vmax_factor >= 1.0 else v1 * vmax_factor
    if x0[0] <= lo2 or x0[0] >= hi2 or x0[1] <= lo3 or x0[1] >= hi3:
        x0 = np.array([np.clip(x0[0], lo2 * 1.001, hi2 * 0.999),
                       np.clip(x0[1], lo3 * 1.001, hi3 * 0.999)])

    def residual(x):
        v2, v3 = x
        sh = shock_state(eos, v1, T1, p1, h1, V1, v2)
        cp = compression_state(eos, v1, T1, s1, h1, V4, v3, n=n)
        if sh is None or cp is None:
            return np.array([1e3, 1e3])
        return np.array([sh[0] - cp[0], sh[1] - cp[1]])

    if verbose:
        print(f"  solve s={s}: M1={M1:.6f}, M4={M4:.6f}, v3_sonic={v3_sonic:.8f}, x0={x0}")
    res = least_squares(residual, x0, bounds=([lo2, lo3], [hi2, hi3]),
                        xtol=1e-13, ftol=1e-13, gtol=1e-13, max_nfev=200)
    v2, v3 = res.x
    sh = shock_state(eos, v1, T1, p1, h1, V1, v2)
    cp = compression_state(eos, v1, T1, s1, h1, V4, v3, n=n)
    if sh is None or cp is None:
        return None
    p2, th2, T2 = sh
    p3, th3, M3, T3, V3 = cp
    det_jac = float(np.linalg.det(res.jac)) if res.jac is not None else np.nan
    return dict(s=s, v2=v2, v3=v3, p2=p2, p3=p3, theta=0.5 * (th2 + th3),
                theta_shock=th2, theta_comp=th3, M3=M3, T2=T2, T3=T3,
                residual=res.cost, success=res.success, v3_sonic=v3_sonic,
                det_jac=det_jac, nfev=res.nfev)


if __name__ == "__main__":
    from eos_models import IdealGas
    eos = IdealGas(gamma=5.0 / 3.0, R=1.0)
    v1, T1, M = 1.0, 1.0, 2.45
    from eos_kink import pressure_roots
    for s in [0.92, 0.49, 0.14, 0.05]:
        roots = pressure_roots(eos, v1, T1, M, s, n=200, ntheta=1000)
        th = max(r[0] for r in roots) if roots else None
        sol = solve_2d(eos, v1, T1, M, s, theta_guess=th, verbose=True) if th else None
        if sol:
            print(f"s={s}: theta={sol['theta']:.8f}, M3={sol['M3']:.8f}, p2={sol['p2']:.8f}, p3={sol['p3']:.8f}")
        else:
            print(f"s={s}: no solution")
