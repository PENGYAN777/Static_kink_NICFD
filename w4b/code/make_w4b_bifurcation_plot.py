#!/usr/bin/env python3
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

Mc = np.sqrt(2.0)
onset = {
    "vdW": (np.array([1.415,1.4155,1.4157,1.4159,1.416,1.4162,1.4165,1.417]),
            np.array([0.00055207,0.00090261,0.00104263,0.00118253,0.00125244,0.00139217,0.00160156,0.00194998])),
    "D6": (np.array([1.4145,1.415,1.4155,1.416,1.417,1.418,1.42]),
           np.array([0.00027694,0.00076212,0.00124727,0.00173237,0.00270249,0.0036725,0.00561235])),
    "D5": (np.array([1.4145,1.416,1.418,1.42,1.43,1.44,1.45]),
           np.array([0.00034165,0.00213714,0.00453042,0.00692314,0.01888626,0.03086851,0.04289503])),
}
upper = {
    "vdW": (np.array([0.280,0.285,0.290,0.292,0.294,0.295,0.2955,0.2956]),
            np.array([0.00615821,0.00431138,0.00241537,0.00164259,0.00086133,0.00046745,0.00026968,0.00023006])),
    "D6": (np.array([0.280,0.285,0.290,0.292,0.294,0.295,0.2955,0.2956]),
           np.array([0.00888858,0.00619376,0.00345262,0.00234308,0.001226,0.00066462,0.00038323,0.00032689])),
    "D5": (np.array([0.280,0.285,0.290,0.292,0.294,0.295,0.2955,0.2956,0.2958]),
           np.array([0.01122052,0.00782615,0.00436671,0.00296454,0.00155176,0.00084138,0.00048519,0.00041387,0.00027115])),
}
colors = {"vdW":"tab:blue","D6":"tab:red","D5":"tab:green"}
fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
for name,(M,A) in onset.items():
    ax[0].loglog(M-Mc, A, "o-", ms=4, color=colors[name], label=name)
    # guide slope 1
m = np.geomspace(3e-4, 0.04, 50)
ax[0].loglog(m, 0.8*m, "k--", lw=1, label="slope 1")
ax[0].set_xlabel("$M-M_c$"); ax[0].set_ylabel(r"$|\theta|$")
ax[0].set_title("onset scaling at s=0.001")
ax[0].grid(alpha=0.3, which="both"); ax[0].legend(fontsize=8)
for name,(s,A) in upper.items():
    ax[1].plot(s, A, "o-", ms=4, color=colors[name], label=name)
ax[1].axvline(0.29558, color="k", ls="--", lw=1, label=r"$s_{\rm bif}$")
ax[1].set_xlabel("$s$"); ax[1].set_ylabel(r"$|\theta|$")
ax[1].set_title("upper edge at M=1.5")
ax[1].grid(alpha=0.3); ax[1].legend(fontsize=8)
fig.tight_layout(); fig.savefig("../figures/W4b_bifurcation.png", dpi=200)
print("saved")
