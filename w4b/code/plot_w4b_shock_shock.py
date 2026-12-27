#!/usr/bin/env python3
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = np.genfromtxt("../figures/W4b_shock_shock_moderate.csv", delimiter=",", names=True, dtype=None, encoding="utf-8")
fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
for branch, color, marker in [("compression", "tab:blue", "o"), ("expansion", "tab:red", "s")]:
    m = d["branch"] == branch
    s = d["s"][m].astype(float); th = d["theta"][m].astype(float); pp = d["p_over_p1"][m].astype(float)
    ax[0].plot(s, th, marker=marker, ms=4, lw=1.4, color=color, label=branch)
    ax[1].plot(s, pp, marker=marker, ms=4, lw=1.4, color=color, label=branch)
ax[0].set_xlabel("$s$"); ax[0].set_ylabel(r"$\theta$"); ax[0].set_title("both-shock kink branches (state B, M=1.5)")
ax[1].set_xlabel("$s$"); ax[1].set_ylabel("$p/p_1$"); ax[1].set_title("pressure")
for a in ax:
    a.grid(alpha=0.3); a.legend(fontsize=8)
fig.tight_layout(); fig.savefig("../figures/W4b_shock_shock_branches.png", dpi=200)
print("saved")
