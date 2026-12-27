#!/usr/bin/env python3
"""Locate the near-sonic fold by solving F=0 together with det(dF/d(v2,v3))=0."""
import os, sys
import numpy as np
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../w2/general_eos/code")))
from scipy.optimize import root, least_squares
from eos_models import VdW
from eos_kink2 import upstream, shock_state, compression_state

def kink_F(eos, v1, T1, M, x, n=301):
    s, v2, v3 = x
    M1 = M - s
    M4 = M + s
    if M1 <= 1.000001 or M4 <= 1.000001:
        return np.array([1e3, 1e3])
    p1, h1, s1, a1, V1, V4 = upstream(eos, v1, T1, M1, M4)
    sh = shock_state(eos, v1, T1, p1, h1, V1, v2)
    cp = compression_state(eos, v1, T1, s1, h1, V4, v3, n=n)
    if sh is None or cp is None:
        return np.array([1e3, 1e3])
    return np.array([sh[0] - cp[0], sh[1] - cp[1]])



def det_v(eos, v1, T1, M, x, n=301, hv=1e-5):
    x = np.asarray(x, dtype=float)
    Fp2 = kink_F(eos, v1, T1, M, x + np.array([0.0, hv, 0.0]), n=n)
    Fm2 = kink_F(eos, v1, T1, M, x - np.array([0.0, hv, 0.0]), n=n)
    Fp3 = kink_F(eos, v1, T1, M, x + np.array([0.0, 0.0, hv]), n=n)
    Fm3 = kink_F(eos, v1, T1, M, x - np.array([0.0, 0.0, hv]), n=n)
    d2 = (Fp2 - Fm2) / (2 * hv)
    d3 = (Fp3 - Fm3) / (2 * hv)
    return d2[0] * d3[1] - d2[1] * d3[0]


def residual_fold(eos, v1, T1, M, x, n=301):
    F = kink_F(eos, v1, T1, M, x, n=n)
    D = det_v(eos, v1, T1, M, x, n=n)
    return np.array([F[0], F[1], D])


def solve_fold(eos, v1, T1, M, x0, n=301):
    x0 = np.asarray(x0, dtype=float)
    print("x0", x0, "res0", residual_fold(eos, v1, T1, M, x0, n=n))
    sol = root(lambda x: residual_fold(eos, v1, T1, M, x, n=n), x0, method="hybr", options={"xtol": 1e-12, "maxfev": 500})
    print("root success", sol.success, sol.message)
    print("x", sol.x, "res", residual_fold(eos, v1, T1, M, sol.x, n=n))
    if not sol.success:
        # try least_squares with bounds
        lo_s, hi_s = 1e-6, M - 1.0 - 1e-6
        lo_v = eos.b * 1.00001 if hasattr(eos, "b") else 1e-8
        hi_v = v1 * (1.0 - 1e-7)
        res = least_squares(lambda x: residual_fold(eos, v1, T1, M, x, n=n), x0,
                            bounds=([lo_s, lo_v, lo_v], [hi_s, hi_v, hi_v]),
                            xtol=1e-13, ftol=1e-13, gtol=1e-13, max_nfev=500)
        print("least_squares success", res.success, "x", res.x, "cost", res.cost)
        sol_x = res.x
    else:
        sol_x = sol.x
    s, v2, v3 = sol_x
    M1, M4 = M - s, M + s
    p1, h1, s1, a1, V1, V4 = upstream(eos, v1, T1, M1, M4)
    sh = shock_state(eos, v1, T1, p1, h1, V1, v2)
    cp = compression_state(eos, v1, T1, s1, h1, V4, v3, n=n)
    print("final s", s, "v2", v2, "v3", v3)
    if sh and cp:
        print("theta", 0.5*(sh[1]+cp[1]), "p2", sh[0], "p3", cp[0], "M3", cp[2])
    return sol_x


if __name__ == "__main__":
    M = 2.45
    vw = VdW(cv=1.5)
    A = np.loadtxt("../figures/W3_fold_A.csv", delimiter=",", skiprows=1)
    B = np.loadtxt("../figures/W3_fold_B.csv", delimiter=",", skiprows=1)
    # choose the true root at s=0.0252 for A and s=0.1467 for B
    arow = A[np.argmin(np.abs(A[:, 0] - 0.0252))]
    brow = B[np.argmin(np.abs(B[:, 0] - 0.1467))]
    print("A row", arow)
    print("B row", brow)
    solve_fold(vw, 2.0*vw.vc, 1.1*vw.Tc, M, [arow[0], arow[8], arow[9]], n=401)
    solve_fold(vw, 1.2*vw.vc, 1.01*vw.Tc, M, [brow[0], brow[8], brow[9]], n=401)
