#!/usr/bin/env python3
import sys, numpy as np
sys.path.append(".")
from scan_w4b_d5 import find
specs = {
    1.45: [0.001,0.02,0.05,0.08,0.1,0.15,0.2],
    1.48: [0.001,0.02,0.05,0.08,0.1,0.15,0.2],
    1.50: [0.15,0.16,0.18,0.2,0.22,0.24,0.25,0.26,0.28,0.3],
    1.60: [0.35,0.38,0.4,0.42,0.44,0.45,0.46,0.48],
    1.70: [0.50,0.52,0.54,0.55,0.56,0.58,0.60],
}
rows = []
for M, slist in specs.items():
    for s in slist:
        for r in find(M, s, nv=120):
            rows.append((M, s, r[0], r[1], r[2]))
            print(f"M={M} s={s}: v/v1={r[0]:.5f} p/p1={r[1]:.5f} theta={r[2]:.5f}", flush=True)
np.savetxt("../figures/W4b_D5_domain_fine.csv", np.array(rows, dtype=object), delimiter=",",
           header="M,s,v_over_v1,p_over_p1,theta", comments="", fmt="%s")
print("saved", len(rows))
