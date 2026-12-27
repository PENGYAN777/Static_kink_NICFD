#!/usr/bin/env python3
"""Fine continuation near the true near-sonic fold to bracket where the 2D
Newton residual stops being machine-small."""
import os, sys
import numpy as np
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../w2/general_eos/code")))
from eos_models import VdW
from eos_kink2 import solve_2d


def refine(csv, eos, v1, T1, M, s_target, ds, name, n=401, start_s=None):
    arr = np.loadtxt(csv, delimiter=",", skiprows=1)
    # start from the row at s closest to the first target value, with theta>0.1
    finite = arr[arr[:, 1] > 0.1]
    # choose the row closest to the starting s = s_target + ds
    s0 = (start_s if start_s is not None else s_target + ds)
    row = finite[np.argmin(np.abs(finite[:, 0] - s0))]
    x0 = np.array([row[7], row[8]])
    s = row[0]
    rows = []
    while s >= s_target - 1e-12:
        sol = solve_2d(eos, v1, T1, M, s, x0=x0, n=n)
        if sol is None:
            print(name, f"s={s:.7f}: failed", flush=True)
            break
        rows.append((s, sol["theta"], sol["M3"], sol["v3"] - sol["v3_sonic"], sol["det_jac"], sol["residual"], sol["success"], sol["nfev"], sol["v2"], sol["v3"]))
        print(name, f"s={s:.7f}: theta={sol['theta']:.9f}, M3={sol['M3']:.9f}, detJ={sol['det_jac']:.3e}, cost={sol['residual']:.3e}", flush=True)
        x0 = np.array([sol["v2"], sol["v3"]])
        s -= ds
    arr = np.array(rows)
    np.savetxt(f"../figures/{name}.csv", arr, delimiter=",", header="s,theta,M3,v3_minus_v3sonic,detJ,cost,success,nfev,v2,v3", comments="")
    print(name, "saved", len(arr), flush=True)


if __name__ == "__main__":
    M = 2.45
    vw = VdW(cv=1.5)
    refine("../figures/W3_2d_vdW_A_fine.csv", vw, 2.0*vw.vc, 1.1*vw.Tc, M, 0.0240, 0.0001, "W3_fold_A", n=401, start_s=0.0260)
    refine("../figures/W3_2d_vdW_B_fine.csv", vw, 1.2*vw.vc, 1.01*vw.Tc, M, 0.1440, 0.0001, "W3_fold_B", n=401, start_s=0.1480)
