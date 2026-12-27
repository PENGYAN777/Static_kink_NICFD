#!/usr/bin/env python3
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

v = np.genfromtxt("../figures/W4b_domain_scan_fine.csv", delimiter=",", names=True, dtype=None, encoding="utf-8")
d6 = np.genfromtxt("../figures/W4b_D6_domain_fine.csv", delimiter=",", names=True, dtype=None, encoding="utf-8")
d5 = np.genfromtxt("../figures/W4b_D5_domain_fine.csv", delimiter=",", names=True, dtype=None, encoding="utf-8")
fig, ax = plt.subplots(figsize=(7.0, 4.8))
mv = (v["branch"] == "expansion") & (v["s"].astype(float) >= 0)
ax.plot(v["s"][mv].astype(float), v["M"][mv].astype(float), "o", ms=4, color="tab:blue", label="vdW")
ax.plot(d6["s"].astype(float), d6["M"].astype(float), "s", ms=5, color="tab:red", label="D6 HEOS")
ax.plot(d5["s"].astype(float), d5["M"].astype(float), "^", ms=5, color="tab:green", label="D5 HEOS")
M = np.linspace(1.43, 1.72, 300)
sb = np.sqrt(M**2 + 1.0 - np.sqrt(4.0 * M**2 + 1.0))
ax.plot(sb, M, "k--", lw=1.2, label=r"$s_{\rm bif}(M)$")
ax.set_xlabel("$s$"); ax.set_ylabel("$M$")
ax.set_title("expansion branch domain: vdW vs D6 vs D5")
ax.set_xlim(0, 0.62); ax.set_ylim(1.43, 1.72)
ax.grid(alpha=0.3); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig("../figures/W4b_domain_compare.png", dpi=200)
print("saved")
