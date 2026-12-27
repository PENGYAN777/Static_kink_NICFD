#!/usr/bin/env python3
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from CoolProp.CoolProp import PropsSI
from eos_models import VdW

# ---------- van der Waals Gamma map (supercritical region) ----------
vw = VdW()
Tr = np.linspace(1.00, 1.10, 61)
vr = np.linspace(1.10, 2.20, 61)
TR, VR = np.meshgrid(Tr, vr)
G = np.full_like(TR, np.nan)
for i in range(TR.shape[0]):
    for j in range(TR.shape[1]):
        T = TR[i, j] * vw.Tc
        v = VR[i, j] * vw.vc
        G[i, j] = vw.gamma(v, T)

fig, ax = plt.subplots(figsize=(6.2, 4.8))
levels = [-0.8, -0.5, -0.3, -0.1, 0.0, 0.1, 0.3, 0.5, 0.8, 1.2]
cf = ax.contourf(TR, VR, G, levels=levels, cmap="RdBu_r", extend="both")
cs = ax.contour(TR, VR, G, levels=[0.0], colors="k", linewidths=2)
ax.clabel(cs, fmt="0", fontsize=9)
ax.plot([1.01], [1.20], marker="*", color="yellow", markersize=16, markeredgecolor="k", label="BZT state")
ax.set_xlabel("$T/T_c$")
ax.set_ylabel("$v/v_c$")
ax.set_title("van der Waals $(c_v/R=50)$: fundamental derivative $\\Gamma$")
ax.legend(loc="upper right", fontsize=9)
fig.colorbar(cf, ax=ax, label="$\\Gamma$")
fig.tight_layout()
fig.savefig("../figures/vdW_Gamma_map.png", dpi=200)
plt.close(fig)

# ---------- D6 HEOS Gamma map ----------
fluid = "D6"
Tc = PropsSI("Tcrit", fluid)
Pc = PropsSI("Pcrit", fluid)
Tr = np.linspace(0.970, 1.000, 31)
Pr = np.linspace(0.780, 1.000, 31)
TR, PR = np.meshgrid(Tr, Pr)
G = np.full_like(TR, np.nan)
for i in range(TR.shape[0]):
    for j in range(TR.shape[1]):
        T = TR[i, j] * Tc
        P = PR[i, j] * Pc
        try:
            phase = PropsSI("Phase", "T", T, "P", P, fluid)
            if phase not in (2, 3, 5):
                continue
            G[i, j] = PropsSI("fundamental_derivative_of_gas_dynamics", "T", T, "P", P, fluid)
        except Exception:
            pass

fig, ax = plt.subplots(figsize=(6.2, 4.8))
levels = [-0.25, -0.10, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7]
cf = ax.contourf(TR, PR, G, levels=levels, cmap="RdBu_r", extend="both")
cs = ax.contour(TR, PR, G, levels=[0.0], colors="k", linewidths=2)
ax.clabel(cs, fmt="0", fontsize=9)
# saturation curve
Ts = np.linspace(0.970 * Tc, 0.999 * Tc, 100)
Ps = []
for T in Ts:
    try:
        Ps.append(PropsSI("P", "T", T, "Q", 0, fluid) / Pc)
    except Exception:
        Ps.append(np.nan)
ax.plot(Ts / Tc, Ps, "k--", lw=1.5, label="saturation")
ax.plot([0.9905], [0.912], marker="*", color="yellow", markersize=16, markeredgecolor="k", label="BZT state")
ax.set_xlabel("$T/T_c$")
ax.set_ylabel("$p/p_c$")
ax.set_title("D6 (CoolProp HEOS): fundamental derivative $\\Gamma$")
ax.legend(loc="lower right", fontsize=9)
fig.colorbar(cf, ax=ax, label="$\\Gamma$")
fig.tight_layout()
fig.savefig("../figures/D6_Gamma_map.png", dpi=200)
plt.close(fig)
print("saved maps")
