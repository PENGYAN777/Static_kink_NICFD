#!/usr/bin/env python3
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
d=np.genfromtxt("../figures/W4c_gamma_scan.csv",delimiter=",",names=True,dtype=None,encoding="utf-8")
fig,ax=plt.subplots(figsize=(6.4,4.2))
for s,col in [(0.001,"tab:blue"),(0.2,"tab:red")]:
    m=np.abs(d["s"].astype(float)-s)<1e-9
    ax.plot(d["Gamma_upstream"][m].astype(float), -d["theta"][m].astype(float), "o-", ms=4, color=col, label=f"s={s}")
ax.set_xlabel(r"upstream $\Gamma$"); ax.set_ylabel(r"$|\theta|$")
ax.set_title("W4c: vdW Gamma scan at M=1.5")
ax.grid(alpha=0.3); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig("../figures/W4c_gamma_scan.png",dpi=200)
print("saved")
