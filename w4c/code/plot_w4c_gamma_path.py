#!/usr/bin/env python3
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
a=np.genfromtxt("../figures/W4c_gamma_scan.csv",delimiter=",",names=True,dtype=None,encoding="utf-8")
b=np.genfromtxt("../figures/W4c_gamma_path.csv",delimiter=",",names=True,dtype=None,encoding="utf-8")
# same row order; combine
rows=[]
for ra,rb in zip(a,b):
    rows.append((float(ra['s']),float(ra['cv_over_R']),float(ra['Gamma_upstream']),float(rb['Gamma_min_path']),-float(ra['theta'])))
rows=np.array(rows)
np.savetxt("../figures/W4c_gamma_path_theta.csv",rows,delimiter=',',header='s,cv_over_R,Gamma_upstream,Gamma_min_path,abs_theta',comments='')
fig,ax=plt.subplots(figsize=(6.4,4.2))
for s,col in [(0.001,'tab:blue'),(0.2,'tab:red')]:
    m=np.abs(rows[:,0]-s)<1e-9
    ax.plot(rows[m,3],rows[m,4],"o-",ms=4,color=col,label=f"s={s}")
ax.set_xlabel(r"$\Gamma_{\min}$ along shock path"); ax.set_ylabel(r"$|\theta|$")
ax.set_title("W4c: path Gamma scan at M=1.5")
ax.grid(alpha=0.3); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig("../figures/W4c_gamma_path.png",dpi=200)
print("saved")
