#!/usr/bin/env python3
"""Direct 1D scan of the kink residual at fixed s, solving the compression
pressure exactly for each shock pressure and evaluating PM directly."""
import os, sys
import numpy as np
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../w2/general_eos/code")))
from scipy.optimize import brentq
from eos_models import VdW
from eos_kink2 import upstream, shock_state, compression_state, sonic_v3, T_from_sv_array


def scan_direct(eos, v1, T1, M, s, v2_lo, v2_hi, nv2=200, name=""):
    M1 = M - s
    M4 = M + s
    p1, h1, s1, a1, V1, V4 = upstream(eos, v1, T1, M1, M4)
    v3s = sonic_v3(eos, v1, T1, s1, h1, V4, n=300)
    # slightly above sonic
    v3_lo = v3s * (1.0 + 1e-7)
    def p_of_v(v):
        T = eos.T_from_sv(s1, v)
        return eos.p(v, T)
    v2s = np.linspace(v2_lo, v2_hi, nv2)
    rows = []
    for v2 in v2s:
        sh = shock_state(eos, v1, T1, p1, h1, V1, v2)
        if sh is None:
            continue
        p2, th2, T2 = sh
        p3max = p_of_v(v3_lo)
        if p2 > p3max or p2 < p1:
            continue
        try:
            v3 = brentq(lambda v: p_of_v(v) - p2, v3_lo, v1 * (1.0 - 1e-8), xtol=1e-13)
        except ValueError:
            continue
        cp = compression_state(eos, v1, T1, s1, h1, V4, v3, n=301)
        if cp is None:
            continue
        p3, th3, M3, T3, V3 = cp
        rows.append((v2, p2, th2, v3, p3, th3, M3, th2 - th3))
    arr = np.array(rows)
    roots = []
    for i in range(len(arr) - 1):
        if arr[i, 7] * arr[i + 1, 7] < 0:
            v2r = arr[i, 0] - arr[i, 7] * (arr[i + 1, 0] - arr[i, 0]) / (arr[i + 1, 7] - arr[i, 7])
            roots.append((v2r, np.interp(v2r, arr[:, 0], arr[:, 2])))
    print(name, "roots", roots, "G range", arr[:, 7].min(), arr[:, 7].max(), flush=True)
    return arr, roots


if __name__ == "__main__":
    M = 2.45
    vw = VdW(cv=1.5)
    arrA, rootsA = scan_direct(vw, 2.0*vw.vc, 1.1*vw.Tc, M, 0.005, 3.25, 3.38, nv2=160, name="A s=0.005")
    np.savetxt("../figures/W3_scalar_direct_A_s0p005.csv", arrA, delimiter=",", header="v2,p2,theta_shock,v3,p3,theta_comp,M3,G", comments="")
    arrB, rootsB = scan_direct(vw, 1.2*vw.vc, 1.01*vw.Tc, M, 0.09, 2.30, 2.42, nv2=160, name="B s=0.09")
    np.savetxt("../figures/W3_scalar_direct_B_s0p09.csv", arrB, delimiter=",", header="v2,p2,theta_shock,v3,p3,theta_comp,M3,G", comments="")
