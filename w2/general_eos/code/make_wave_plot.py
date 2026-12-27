#!/usr/bin/env python3
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from eos_models import IdealGas, VdW
from wave_curves import shock_curve, rarefaction_curve

def compare(eos, v, T, M1=2.0, n=800):
    p1 = eos.p(v, T)
    sc = shock_curve(eos, v, T, M1=M1, n=n)
    imax = np.argmax(sc[:, 3])
    weak = sc[:imax + 1]
    rc = rarefaction_curve(eos, v, T, M1=M1, n=2 * n)
    comp = rc[(rc[:, 0] < v) & (rc[:, 5] < 0)]
    M = comp[:, 3] / comp[:, 4]
    comp = comp[M > 1.0]
    defl = -comp[:, 5]
    pcomp = comp[:, 1]
    th_max = min(weak[:, 3].max(), defl.max())
    th = np.linspace(1e-4, th_max * 0.98, 200)
    idx = np.argsort(weak[:, 3])
    psh = np.interp(th, weak[idx, 3], weak[idx, 1])
    idx2 = np.argsort(defl)
    pisen = np.interp(th, defl[idx2], pcomp[idx2])
    return th, psh, pisen, p1, weak[:, 3].max(), defl.max()

ig = IdealGas(gamma=5.0 / 3.0, R=1.0)
vw = VdW()
T_bzt = 1.01 * vw.Tc
v_bzt = 1.20 * vw.vc

th_ig, psh_ig, pis_ig, p1_ig, wmax_ig, imax_ig = compare(ig, 1.0, 1.0, M1=2.0)
th_vw, psh_vw, pis_vw, p1_vw, wmax_vw, imax_vw = compare(vw, v_bzt, T_bzt, M1=2.0)

fig, ax = plt.subplots(2, 2, figsize=(11, 7.2), sharex="col")
for j, (name, th, psh, pis, p1, wmax, imax, gamma_label) in enumerate([
    ("ideal gas, $\\gamma=5/3$", th_ig, psh_ig, pis_ig, p1_ig, wmax_ig, imax_ig, ""),
    ("vdW BZT, $\\Gamma=-0.50$", th_vw, psh_vw, pis_vw, p1_vw, wmax_vw, imax_vw, ""),
]):
    ax[0, j].plot(th, psh / p1, "-", lw=2, label="shock (weak)")
    ax[0, j].plot(th, pis / p1, "--", lw=2, label="isentropic compression")
    ax[0, j].set_title(name)
    ax[0, j].set_ylabel("$p_2/p_1$")
    ax[0, j].grid(alpha=0.3)
    ax[0, j].legend(fontsize=8)
    ax[1, j].plot(th, (psh - pis) / p1, "-", lw=2, color="tab:red")
    ax[1, j].axhline(0.0, color="k", lw=0.8)
    ax[1, j].set_xlabel(r"$\theta$")
    ax[1, j].set_ylabel("$(p_{shock}-p_{isen})/p_1$")
    ax[1, j].grid(alpha=0.3)

fig.suptitle("M=2.0: shock vs isentropic compression (general-EOS wave curves)")
fig.tight_layout()
fig.savefig("../figures/wave_curves_compare.png", dpi=200)
plt.close(fig)
print("saved wave-curve comparison")
print("ig diff at theta=0.2:", np.interp(0.2, th_ig, (psh_ig - pis_ig) / p1_ig))
print("vdw diff at theta=0.15:", np.interp(0.15, th_vw, (psh_vw - pis_vw) / p1_vw))
