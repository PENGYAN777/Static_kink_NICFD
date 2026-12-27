#!/usr/bin/env python3
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = np.genfromtxt("../figures/W4b_domain_scan_fine.csv", delimiter=",", names=True, dtype=None, encoding="utf-8")
fig, ax = plt.subplots(figsize=(7.2, 5.2))
for branch, color, marker in [("compression", "tab:blue", "o"), ("expansion", "tab:red", "s")]:
    m = d["branch"] == branch
    s = d["s"][m].astype(float); M = d["M"][m].astype(float)
    # plot positive s; branches are even in s (verified at M=1.5)
    pos = s >= 0
    ax.plot(s[pos], M[pos], marker, ms=4, color=color, label=branch)
# linear kink bifurcation s_bif(M)
Mv = np.linspace(1.43, 1.72, 300)
sb = np.sqrt(Mv**2 + 1.0 - np.sqrt(4.0*Mv**2 + 1.0))
ax.plot(sb, Mv, "k--", lw=1.2, label=r"$s_{\rm bif}(M)$")
ax.set_xlabel("$s$"); ax.set_ylabel("$M$")
ax.set_title("W4b both-shock kink branches (state B)")
ax.set_xlim(-0.02, 0.64); ax.set_ylim(1.42, 1.72)
ax.grid(alpha=0.3); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig("../figures/W4b_domain_map.png", dpi=200)
print("saved")
