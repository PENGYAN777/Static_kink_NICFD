#!/usr/bin/env python3
import sys, numpy as np
sys.path.append(".")
from scan_w4b_domain import find

specs = {
    1.5: [-0.2,-0.1,-0.05,-0.001,0.0001,0.0005,0.001,0.005,0.01,0.05,0.1,0.15,0.2,0.21,0.22,0.23,0.24,0.25,0.26,0.27,0.28,0.29],
    1.55: [0.05,0.1,0.15,0.2,0.25,0.3,0.35,0.4],
    1.6: [0.1,0.15,0.2,0.22,0.24,0.26,0.28,0.3,0.32,0.34,0.36,0.38,0.4,0.42,0.44,0.46,0.48],
    1.65: [0.2,0.25,0.3,0.35,0.4,0.45,0.5,0.55],
    1.7: [0.3,0.35,0.4,0.42,0.44,0.46,0.48,0.5,0.52,0.54,0.56,0.58,0.6],
}
rows = []
for M, slist in specs.items():
    for s in slist:
        for r in find(M, s, nv=300):
            rows.append((M, s, r[0], r[1], r[2], r[3]))
            print(f"M={M} s={s}: v/v1={r[0]:.5f} p/p1={r[1]:.5f} theta={r[2]:.5f} {r[3]}", flush=True)
np.savetxt("../figures/W4b_domain_scan_fine.csv", np.array(rows, dtype=object), delimiter=",",
           header="M,s,v_over_v1,p_over_p1,theta,branch", comments="", fmt="%s")
print("saved", len(rows))
