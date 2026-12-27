#!/usr/bin/env python3
"""Scan compression-fan + compression-shock kink candidates at state B, M=1.5."""
import sys, numpy as np
sys.path.append("../../w2/general_eos/code")
sys.path.append("../../w3/code")
sys.path.append("../../w4/code")
from eos_models import VdW
from run_w4a_controls import analyze
from eos_kink2 import solve_2d

vw = VdW(cv=50.0)
T, v = 1.01 * vw.Tc, 1.2 * vw.vc
for s in [0.005, 0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5]:
    roots = analyze(vw, s, nv=400)
    if not roots:
        print(f"s={s}: no wave-curve root")
        continue
    for r in roots:
        sol = solve_2d(vw, v, T, 1.5, s, x0=[r["v2"], r["v3"]], n=401)
        if sol is None:
            print(f"s={s}: wave theta={r['theta']:.5f}; 2D fail")
        else:
            finite = abs(sol["theta"]) > 1e-3 and abs(sol["theta"] - s) > 1e-3
            print(f"s={s}: wave theta={r['theta']:.5f}; 2D theta={sol['theta']:.6f}, "
                  f"M3={sol['M3']:.4f}, cost={sol['residual']:.2e}, finite={finite}")
