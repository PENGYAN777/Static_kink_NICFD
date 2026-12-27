#!/usr/bin/env python3
import sys, numpy as np
sys.path.append(".")
from scan_w4b_d6_domain import find
specs = {
    1.5: [0.10,0.12,0.14,0.15,0.16,0.18,0.20,0.22,0.24,0.25,0.26,0.28,0.30],
    1.6: [0.30,0.32,0.34,0.36,0.38,0.40,0.42,0.44,0.45,0.46,0.48],
    1.7: [0.44,0.46,0.48,0.50,0.52,0.54,0.55,0.56,0.58,0.60],
}
rows = []
for M, slist in specs.items():
    for s in slist:
        for r in find(M, s, nv=120):
            rows.append((M, s, r[0], r[1], r[2]))
            print(f"M={M} s={s}: v/v1={r[0]:.5f} p/p1={r[1]:.5f} theta={r[2]:.5f}", flush=True)
np.savetxt("../figures/W4b_D6_domain_fine.csv", np.array(rows, dtype=object), delimiter=",",
           header="M,s,v_over_v1,p_over_p1,theta", comments="", fmt="%s")
print("saved", len(rows))
