#!/usr/bin/env python3
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

vw = np.genfromtxt("../figures/W4b_shock_shock_moderate.csv", delimiter=",", names=True, dtype=None, encoding="utf-8")
d6 = np.genfromtxt("../figures/W4b_D6_expansion.csv", delimiter=",", names=True, dtype=None, encoding="utf-8")
mv = (vw["M"].astype(float) == 1.5) & (vw["branch"] == "expansion")
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].plot(vw["s"][mv].astype(float), vw["p_over_p1"][mv].astype(float), "o-", color="tab:blue", ms=3, label="vdW")
ax[0].plot(d6["s"].astype(float), d6["p_over_p1"].astype(float), "s-", color="tab:red", ms=5, label="D6 HEOS")
ax[0].set_xlabel("$s$"); ax[0].set_ylabel("$p/p_1$"); ax[0].set_title("expansion branch pressure")
ax[1].plot(vw["s"][mv].astype(float), vw["theta"][mv].astype(float), "o-", color="tab:blue", ms=3, label="vdW")
ax[1].plot(d6["s"].astype(float), d6["theta"].astype(float), "s-", color="tab:red", ms=5, label="D6 HEOS")
ax[1].set_xlabel("$s$"); ax[1].set_ylabel(r"$\theta$"); ax[1].set_title("expansion branch deflection")
for a in ax:
    a.grid(alpha=0.3); a.legend(fontsize=8)
fig.tight_layout(); fig.savefig("../figures/W4b_D6_vs_vdW.png", dpi=200)
print("saved")
