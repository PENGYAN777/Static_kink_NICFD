#!/usr/bin/env python3
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from eos_models import VdW
from wave_curves import shock_curve

vw = VdW()
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
data = {}
for name, Tr, vr, title in [
    ("classical", 1.10, 2.0, "vdW classical ($\\Gamma=+0.55$)"),
    ("BZT", 1.01, 1.2, "vdW BZT ($\\Gamma=-0.50$)"),
]:
    T = Tr * vw.Tc
    v = vr * vw.vc
    s1 = vw.s(v, T)
    sc = shock_curve(vw, v, T, M1=2.0, n=1000)
    imax = np.argmax(sc[:, 3])
    weak = sc[:imax + 1]
    ds = weak[:, 7] - s1
    data[name] = (weak[:, 3], ds)

ax[0].plot(data["classical"][0], data["classical"][1], "-", lw=2)
ax[0].axhline(0.0, color="k", lw=0.8)
ax[0].set_xlabel(r"$\theta$")
ax[0].set_ylabel(r"$s_2-s_1$")
ax[0].set_title("(a) " + "vdW classical ($\\Gamma=+0.55$)")
ax[0].grid(alpha=0.3)

ax[1].plot(data["BZT"][0], data["BZT"][1], "-", lw=2)
ax[1].axhline(0.0, color="k", lw=0.8)
ax[1].set_xlabel(r"$\theta$")
ax[1].set_ylabel(r"$s_2-s_1$")
ax[1].set_title("(b) " + "vdW BZT ($\\Gamma=-0.50$)")
ax[1].grid(alpha=0.3)

th, ds = data["BZT"]
mask = (th <= 0.08)
ax[2].plot(th[mask], ds[mask], "-", lw=2)
ax[2].axhline(0.0, color="k", lw=0.8)
ax[2].fill_between(th[mask], ds[mask], 0.0, where=(ds[mask] < 0), color="tab:red", alpha=0.3)
ax[2].set_xlim(0, 0.08)
ax[2].set_ylim(-5e-6, 5e-6)
ax[2].set_xlabel(r"$\theta$")
ax[2].set_ylabel(r"$s_2-s_1$")
ax[2].set_title("(c) BZT zoom: weak-shock entropy violation")
ax[2].grid(alpha=0.3)
idx = np.where((ds[:-1] < 0) & (ds[1:] >= 0))[0]
if len(idx):
    i = idx[0]
    th0 = th[i] + (th[i + 1] - th[i]) * (-ds[i]) / (ds[i + 1] - ds[i])
    ax[2].axvline(th0, color="tab:red", ls="--", lw=1)
    ax[2].text(th0 + 0.003, -4e-6, f"$\\theta\\approx{th0:.3f}$", color="tab:red", fontsize=9)

fig.suptitle("Entropy jump along the weak compression-shock branch ($M=2$)")
fig.tight_layout()
fig.savefig("../figures/entropy_jump_zoom.png", dpi=200)
plt.close(fig)
print("saved zoomed entropy plot")
