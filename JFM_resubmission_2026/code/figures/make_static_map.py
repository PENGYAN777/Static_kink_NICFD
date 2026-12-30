import csv, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

def read(path):
    with open(path) as f: return list(csv.DictReader(f))
both=read('figures/both_branch_data.csv')
fan=read('figures/fan_branch_data.csv')
comp=read('figures/compound_branch_data.csv')
fig=plt.figure(figsize=(9.2,6.3))
gs=fig.add_gridspec(2,2,height_ratios=[1.25,1])
ax=fig.add_subplot(gs[0,:]); ax5=fig.add_subplot(gs[1,0]); ax6=fig.add_subplot(gs[1,1])
colors={'D5':'tab:blue','D6':'tab:red'}
# full map
for f in ['D5','D6']:
    d=[r for r in both if r['fluid']==f]
    ax.plot([float(r['s']) for r in d],[float(r['theta']) for r in d],'o-',color=colors[f],ms=4,lw=1.2,zorder=2)
fmark={'shock+fan':'v','fan+shock':'s','fan+fan':'^'}
for f in ['D5','D6']:
    for kind,mk in fmark.items():
        d=[r for r in fan if r['fluid']==f and r['kind']==kind]
        ax.plot([float(r['s']) for r in d],[float(r['theta']) for r in d],mk,color=colors[f],ms=7,ls='none',markeredgecolor='k',markeredgewidth=.25,zorder=4)
for f,color in [('D5','tab:green'),('D6','tab:red')]:
    d=[r for r in comp if r['fluid']==f]
    ax.plot([float(r['s']) for r in d],[float(r['theta']) for r in d],'*--',color=color,ms=8,lw=1.2,zorder=3)
ax.set_xlabel('$s$'); ax.set_ylabel(r'$\theta$'); ax.set_title('(a) full static branch map')
ax.set_xlim(0.17,0.405); ax.set_ylim(-0.075,0.285); ax.grid(alpha=.3)
# zooms
for f,axz,title,ylim in [('D5',ax5,'(b) D5 zoom at $s=0.2$',(-0.0579,-0.0562)),('D6',ax6,'(c) D6 zoom at $s=0.2$',(-0.0504,-0.0482))]:
    d=[r for r in both if r['fluid']==f and abs(float(r['s'])-0.2)<1e-9]
    axz.plot([float(r['s']) for r in d],[float(r['theta']) for r in d],'o',color=colors[f],ms=7,zorder=2)
    for kind,mk in fmark.items():
        d=[r for r in fan if r['fluid']==f and r['kind']==kind and abs(float(r['s'])-0.2)<1e-9]
        axz.plot([float(r['s']) for r in d],[float(r['theta']) for r in d],mk,color=colors[f],ms=11,markeredgecolor='k',markeredgewidth=.4,zorder=5)
    axz.set_xlabel('$s$'); axz.set_ylabel(r'$\theta$'); axz.set_title(title)
    axz.set_xlim(0.196,0.204); axz.set_ylim(*ylim); axz.grid(alpha=.3)
# legends
state_handles=[
 Line2D([0],[0],color='tab:blue',marker='o',lw=1.2,label='D5 (direct)'),
 Line2D([0],[0],color='tab:red',marker='o',lw=1.2,label='D6 (unified)'),
 Line2D([0],[0],color='tab:green',marker='*',lw=1.2,ls='--',label='D5 (compound)')]
l1=ax.legend(handles=state_handles,loc='upper left',fontsize=8,framealpha=.9); ax.add_artist(l1)
marker_handles=[
 Line2D([0],[0],color='k',marker='o',ls='-',label='both-rarefaction'),
 Line2D([0],[0],color='k',marker='v',ls='none',label='shock+fan'),
 Line2D([0],[0],color='k',marker='s',ls='none',label='fan+shock'),
 Line2D([0],[0],color='k',marker='^',ls='none',label='fan+fan'),
 Line2D([0],[0],color='k',marker='*',ls='--',label='compound')]
ax.legend(handles=marker_handles,loc='lower right',fontsize=8,framealpha=.9)
fig.tight_layout(); fig.savefig('figures/fig8_static_map.png',dpi=220)
print('saved')
