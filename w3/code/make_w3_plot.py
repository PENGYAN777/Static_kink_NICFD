#!/usr/bin/env python3
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def load(name):
    return np.loadtxt(f"../figures/{name}.csv", delimiter=",", skiprows=1)

def true_2d(name):
    a = load(name)
    a = a[a[:, 5] < 1e-18]
    return a[np.argsort(a[:, 0])]

pig = load("IG_gamma_5_3")
vwA = load("vdW_A_cv1p5_Z0p689_G1p674")
vwB = load("vdW_B_cv1p5_Z0p456_G2p326")
A2d = true_2d("W3_2d_vdW_A_fine")
B2d = true_2d("W3_2d_vdW_B_fine")
foldA = (0.02519705, 0.30054627)
foldB = (0.14663407, 0.20779746)

fig, ax = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
for j, (vw, a2d, fold, label) in enumerate([
        (vwA, A2d, foldA, r"vdW A: $Z=0.689$"),
        (vwB, B2d, foldB, r"vdW B: $Z=0.456$")]):
    ax[j].plot(pig[:, 0], pig[:, 1], "--", color="black", lw=1.8, label=r"PIG (same $P,T$, same $M$)")
    ax[j].plot(vw[:, 0], vw[:, 1], "-", color=("tab:blue" if j == 0 else "tab:red"), lw=2.2, label=label)
    ax[j].plot(a2d[:, 0], a2d[:, 1], "-", color=("tab:blue" if j == 0 else "tab:red"), lw=2.2)
    ax[j].plot([fold[0]], [fold[1]], "*", color="black", ms=12, label="2D near-sonic fold")
    ax[j].set_xlabel("$s$ (kink speed / $a_1$)")
    ax[j].grid(alpha=0.3)
    ax[j].legend(fontsize=8.5, loc="upper right")
    ax[j].set_xlim(-0.02, 1.45)
    ax[j].set_ylim(0, 0.47)
ax[0].set_ylabel(r"$\theta$")
ax[0].set_title("W3: same $P,T$; PIG vs vdW A")
ax[1].set_title("W3: same $P,T$; PIG vs vdW B")
fig.tight_layout()
fig.savefig("../figures/W3_arches.png", dpi=200)
print("saved W3_arches.png")
