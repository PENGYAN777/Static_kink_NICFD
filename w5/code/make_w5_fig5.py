#!/usr/bin/env python3
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
d=np.genfromtxt('../w4c/figures/W4c_pressure_matching.csv',delimiter=',',names=True,dtype=None,encoding='utf-8')
fig,ax=plt.subplots(figsize=(5.8,4.6))
colors={'vdW':'tab:blue','D6':'tab:red','D5':'tab:green'}
for f in colors:
    m=d['fluid']==f
    ax.scatter(d['exact_x'][m].astype(float),d['pred_x'][m].astype(float),s=40,color=colors[f],label=f,alpha=0.9)
lo=min(d['exact_x'].astype(float).min(),d['pred_x'].astype(float).min())-0.004
hi=max(d['exact_x'].astype(float).max(),d['pred_x'].astype(float).max())+0.004
ax.plot([lo,hi],[lo,hi],'k--',lw=1,label='1:1')
ax.set_xlabel(r'exact $x$'); ax.set_ylabel(r'predicted $x$'); ax.set_title('Fan-family pressure-matching parity')
ax.grid(alpha=0.3); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig('figures/W5_fig5_pressure_matching.png',dpi=220)
print('saved fig5')
