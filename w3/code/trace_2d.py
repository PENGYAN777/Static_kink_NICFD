#!/usr/bin/env python3
"""Trace the vdW A/B left branch with the 2D Newton solver and check
whether the branch terminates at M3=1 (sonic limit) or at an interior fold."""
import os, sys
import numpy as np
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../w2/general_eos/code")))
from eos_models import VdW, IdealGas
from eos_kink import pressure_roots
from eos_kink2 import solve_2d


def trace(eos, v1, T1, M, s_start, s_end, ds, name, n=201):
    s_values = np.arange(s_start, s_end - 1e-12, -ds)
    rows = []
    x0 = None
    theta = None
    for s in s_values:
        if x0 is None:
            roots = pressure_roots(eos, v1, T1, M, s, n=200, ntheta=1200)
            if not roots:
                print(name, f"s={s:.5f}: no wave-curve root to initialize", flush=True)
                break
            theta = max(r[0] for r in roots)
            sol = solve_2d(eos, v1, T1, M, s, theta_guess=theta, n=n)
        else:
            sol = solve_2d(eos, v1, T1, M, s, x0=x0, n=n)
        if sol is None:
            print(name, f"s={s:.5f}: 2D solve failed", flush=True)
            break
        # reject if the v3 bound was active (no root strictly inside M3>1)
        margin = sol["v3"] - sol["v3_sonic"]
        rows.append((s, sol["theta"], sol["M3"], margin, sol["det_jac"], sol["success"], sol["nfev"], sol["v2"], sol["v3"], sol["residual"]))
        x0 = np.array([sol["v2"], sol["v3"]])
        print(name, f"s={s:.5f}: theta={sol['theta']:.8f}, M3={sol['M3']:.8f}, "
                    f"v3-vs={margin:.3e}, detJ={sol['det_jac']:.3e}, cost={sol['residual']:.3e}", flush=True)
        # If the root is at the sonic boundary, stop after recording.
        if sol["M3"] < 1.000001 or margin < 1e-8:
            print(name, "  reached sonic limit", flush=True)
            break
    arr = np.array(rows)
    np.savetxt(f"../figures/{name}.csv", arr, delimiter=",", header="s,theta,M3,v3_minus_v3sonic,detJ,success,nfev,v2,v3,cost", comments="")
    print(name, "saved", len(arr), "points", flush=True)
    return arr


if __name__ == "__main__":
    M = 2.45
    vw = VdW(cv=1.5)
    # vdW A: start on the left branch at s=0.05
    trace(vw, 2.0 * vw.vc, 1.1 * vw.Tc, M, 0.05, 0.020, 0.002, "W3_2d_vdW_A")
    # vdW B: start on the left branch at s=0.30
    trace(vw, 1.2 * vw.vc, 1.01 * vw.Tc, M, 0.30, 0.150, 0.005, "W3_2d_vdW_B")
