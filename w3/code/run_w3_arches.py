#!/usr/bin/env python3
"""W3: same (P,T) comparison of PIG and vdW kink arches.

No gamma/ gamma_eff scan or matching.  PIG uses the same R and c_v as the vdW
model (gamma0 = 1 + R/c_v = 5/3); only the EOS differs (Z=1 vs Z<1).
"""
import os, sys
import numpy as np
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../w2/general_eos/code")))
from eos_models import IdealGas, VdW
from eos_kink import pressure_roots

M = 2.45
S_VALUES = np.concatenate(([0.001, 0.005], np.arange(0.01, 1.401, 0.02)))


def arch(eos, v, T, name, n=160, ntheta=1000):
    rows = []
    for s in S_VALUES:
        roots = pressure_roots(eos, v, T, M, s, n=n, ntheta=ntheta)
        for th, branch, p2, p3 in roots:
            if th > 0.01:
                rows.append((s, th, 1 if branch == "strong" else 0))
    arr = np.array(rows)
    np.savetxt(f"../figures/{name}.csv", arr, delimiter=",", header="s,theta,strong", comments="")
    print(name, "points", len(arr), "theta max", arr[:, 1].max() if len(arr) else None, flush=True)
    return arr


if __name__ == "__main__":
    # PIG reference: same R and c_v as vdW -> gamma0=5/3
    arch(IdealGas(gamma=5.0 / 3.0, R=1.0), 1.0, 1.0, "IG_gamma_5_3")
    # vdW c_v/R=1.5 at two thermal states (same P,T for vdW and PIG in each pair)
    vw = VdW(cv=1.5)
    arch(vw, 2.0 * vw.vc, 1.1 * vw.Tc, "vdW_A_cv1p5_Z0p689_G1p674")
    arch(vw, 1.2 * vw.vc, 1.01 * vw.Tc, "vdW_B_cv1p5_Z0p456_G2p326")
