#!/usr/bin/env python3
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_true(path, cost_max=1e-18):
    a = np.loadtxt(path, delimiter=",", skiprows=1)
    # columns: s,theta,M3,...,cost at index 5
    a = a[a[:, 5] < cost_max]
    return a[np.argsort(a[:, 0])]


A = load_true("../figures/W3_fold_A.csv")
B = load_true("../figures/W3_fold_B.csv")

fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.4))

ax[0].plot(A[:, 0], A[:, 1], "-", color="tab:blue", lw=1.8)
ax[0].axvline(0.025197, color="tab:red", ls="--", lw=1.2, label="fold $s=0.025197$")
ax[0].set_xlim(0.0248, 0.0262)
ax[0].set_ylim(0.2998, 0.30056)
ax[0].set_xlabel("$s$")
ax[0].set_ylabel(r"$\theta$")
ax[0].set_title("vdW A: true near-sonic fold")
ax[0].grid(alpha=0.3)
ax[0].legend(fontsize=8, loc="lower right")

ax[1].plot(B[:, 0], B[:, 1], "-", color="tab:red", lw=1.8)
ax[1].axvline(0.146634, color="tab:green", ls="--", lw=1.2, label="fold $s=0.146634$")
ax[1].axvline(0.1474, color="tab:blue", ls=":", lw=1.2, label=r"$\theta$ max at $s\approx0.1474$")
ax[1].set_xlim(0.14655, 0.14815)
ax[1].set_ylim(0.20778, 0.20783)
ax[1].set_xlabel("$s$")
ax[1].set_ylabel(r"$\theta$")
ax[1].set_title("vdW B: true near-sonic fold")
ax[1].grid(alpha=0.3)
ax[1].legend(fontsize=8, loc="lower left")

fig.tight_layout()
fig.savefig("../figures/W3_2d_fold.png", dpi=200)
print("saved W3_2d_fold.png")
