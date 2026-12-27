#!/usr/bin/env python3
"""General-EOS kink-mode pressure balance.

For a fixed kink speed s (scaled by the upstream sound speed a1), the right
stream sees a shock and the left stream sees an isentropic compression fan
(the 'expansion fan' of Artola-Majda 1989a, which is a compression fan in the
sign convention of their Eqs. (7)-(8)).  We compute the two wave curves from
the general-EOS module and find nontrivial theta roots of

    p_shock(s,theta) - p_compression(s,theta) = 0.
"""
import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../w2/general_eos/code")))
import numpy as np
from wave_curves import shock_curve, rarefaction_curve


def _prepend(arr, row):
    return np.vstack([np.array([row]), arr])


def shock_branches(eos, v1, T1, M1, n=120):
    sc = shock_curve(eos, v1, T1, M1=M1, n=n)
    if len(sc) < 3:
        return None, None
    imax = np.argmax(sc[:, 3])
    weak = sc[:imax + 1]
    strong = sc[imax:]
    p1 = eos.p(v1, T1)
    # weak branch connects to the trivial state (theta=0, p=p1)
    weak = _prepend(weak, (v1, p1, T1, 0.0, 0.0, M1 * eos.a(v1, T1), eos.a(v1, T1), eos.s(v1, T1)))
    return weak, strong


def compression_branch(eos, v1, T1, M4, n=240):
    rc = rarefaction_curve(eos, v1, T1, M1=M4, n=n)
    if len(rc) == 0:
        return None
    comp = rc[(rc[:, 0] < v1) & (rc[:, 5] < 0)]
    if len(comp) == 0:
        return None
    M = comp[:, 3] / comp[:, 4]
    comp = comp[M > 1.0]
    if len(comp) == 0:
        return None
    p1 = eos.p(v1, T1)
    # comp columns: v,p,T,V,a,nu; prepend upstream
    comp = _prepend(comp, (v1, p1, T1, M4 * eos.a(v1, T1), eos.a(v1, T1), 0.0))
    return comp


def _interp_pressure_vs_theta(arr, theta, nu_col=None):
    """Interpolate pressure from a wave-curve array at a given theta."""
    th = -arr[:, 5] if nu_col == 5 else arr[:, 3]
    order = np.argsort(th)
    th = th[order]
    p = arr[order, 1]
    # duplicates can occur at the turning point; keep unique
    keep = np.concatenate(([True], np.diff(th) > 1e-10))
    return np.interp(theta, th[keep], p[keep], left=np.nan, right=np.nan)


def pressure_roots(eos, v1, T1, M, s, n=120, ntheta=300):
    M1 = M - s
    M4 = M + s
    if M1 <= 1.0 or M4 <= 1.0:
        return []
    weak, strong = shock_branches(eos, v1, T1, M1, n=n)
    comp = compression_branch(eos, v1, T1, M4, n=2 * n)
    if weak is None or comp is None:
        return []
    # common theta range
    th_w = weak[:, 3]
    th_s = (-strong[:, 3]) if len(strong) else np.array([])
    th_c = -comp[:, 5]
    th_max = min(np.nanmax(th_w), np.nanmax(th_c))
    if th_max <= 1e-4:
        return []
    th_grid = np.linspace(1e-4, th_max * 0.9999, ntheta)
    roots = []
    for branch, arr in [("weak", weak), ("strong", strong)]:
        if arr is None or len(arr) < 2:
            continue
        p2 = np.array([_interp_pressure_vs_theta(arr, th, nu_col=3) for th in th_grid])
        p3 = np.array([_interp_pressure_vs_theta(comp, th, nu_col=5) for th in th_grid])
        # note: arr's theta column is 3 for weak/strong; compression uses nu
        F = p2 - p3
        for i in range(len(th_grid) - 1):
            if np.isfinite(F[i]) and np.isfinite(F[i + 1]) and F[i] * F[i + 1] < 0:
                # linear interpolation for theta
                th0 = th_grid[i] + (th_grid[i + 1] - th_grid[i]) * (-F[i]) / (F[i + 1] - F[i])
                roots.append((th0, branch, p2[i], p3[i]))
    return roots


if __name__ == "__main__":
    from eos_models import IdealGas
    eos = IdealGas(gamma=5.0 / 3.0, R=1.0)
    v1, T1 = 1.0, 1.0
    M = 2.45
    for s in [0.05, 0.14, 0.49, 0.92, 1.30]:
        roots = pressure_roots(eos, v1, T1, M, s, n=160, ntheta=400)
        print(f"s={s:.2f}: roots={[(round(r[0],4), r[1]) for r in roots]}")
