#!/usr/bin/env python3
"""Normal-shock Liu diagnostic for both-shock kink branches (vdW state B, M=1.5, s=0.2).
Uses all Hugoniot roots (including entropy-negative intermediate states)."""
import sys, numpy as np
sys.path.append("../../w2/general_eos/code")
sys.path.append("../../w3/code")
sys.path.append(".")
from eos_models import VdW
from general_waves import hugoniot_roots

vw = VdW(cv=50.0); T = 1.01 * vw.Tc; v1 = 1.2 * vw.vc; p1 = vw.p(v1, T)
M1 = 1.3

def all_roots(v2):
    return hugoniot_roots(vw, v1, T, M1, v2)

rows = []
for branch, vf_ratio in [("expansion", 1.064585113), ("compression", 0.742252585)]:
    vf = vf_ratio * v1
    rf = [r for r in all_roots(vf) if r["admissible"]]
    if len(rf) != 1:
        print("final fail", branch); continue
    jf = rf[0]["j"]; u1 = jf * v1
    print(f"=== {branch}: final j={jf:.5f}, u1={u1:.5f}")
    ratios = (np.linspace(1.001, vf_ratio, 60) if branch == "expansion"
              else np.linspace(vf_ratio, 0.999, 60))
    smin, smax, nneg = 1e9, -1e9, 0
    for ratio in ratios:
        for r in all_roots(v1 * ratio):
            sn = u1 - r["j"] * v1
            smin = min(smin, sn); smax = max(smax, sn)
            if sn < -1e-9:
                nneg += 1
            rows.append((branch, ratio, r["p2"]/p1, r["j"], sn, r["ds"], r["admissible"]))
    print(f"  all intermediate roots: s_n min={smin:.3e}, max={smax:.3e}, negative={nneg}")

np.savetxt("../figures/W4b_liu_check.csv", np.array(rows, dtype=object), delimiter=",",
           header="branch,v_over_v1,p_over_p1,j,s_n,ds,admissible", comments="", fmt="%s")
print("saved", len(rows))
