#!/usr/bin/env python3
import sys, numpy as np
sys.path.append("../../w2/general_eos/code")
sys.path.append("../../w3/code")
from eos_models import VdW
from general_waves import shock_curve_general, fan_curve_general
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

vw = VdW(cv=50.0); T = 1.01 * vw.Tc; v = 1.2 * vw.vc
M, s = 1.5, 0.2
M1, M4 = M - s, M + s
p1 = vw.p(v, T)
scR = shock_curve_general(vw, v, T, M1)
fcR = fan_curve_general(vw, v, T, M1)
scL = shock_curve_general(vw, v, T, M4)
fcL = fan_curve_general(vw, v, T, M4)
print("rows", len(scR), len(fcR), len(scL), len(fcL))

fig, ax = plt.subplots(figsize=(7.5, 5.5))
# shock curves: solid admissible, dotted inadmissible
for arr, color, name in [(scR, "tab:blue", "right shock"), (scL, "tab:red", "left shock")]:
    ad = arr[arr[:, 3].astype(bool)]
    inad = arr[~arr[:, 3].astype(bool)]
    if len(ad): ax.plot(ad[:, 2], ad[:, 1] / p1, "-", color=color, lw=1.6, label=name + " admissible")
    if len(inad): ax.plot(inad[:, 2], inad[:, 1] / p1, ":", color=color, lw=1.0, alpha=0.7, label=name + " inadmissible")
for arr, color, name in [(fcR, "tab:blue", "right fan"), (fcL, "tab:red", "left fan")]:
    if len(arr): ax.plot(arr[:, 2], arr[:, 1] / p1, "--", color=color, lw=1.3, label=name)
ax.plot([0], [1], "ko", ms=4)
ax.axhline(1.0, color="gray", ls=":", lw=0.8)
ax.set_xlabel(r"$\theta$"); ax.set_ylabel("$p/p_1$")
ax.set_title(r"state B, $M=1.5$, $s=0.2$ wave curves")
ax.legend(fontsize=7)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("../figures/W4b_wave_curves_s0p2.png", dpi=200)
print("saved")
