#!/usr/bin/env python3
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
Mc=np.sqrt(2)

# ---------- Fig2: both-rarefaction branch in (M,s) ----------
d=np.genfromtxt('../w4b/figures/W4b_domain_scan_fine.csv',delimiter=',',names=True,dtype=None,encoding='utf-8')
m=(d['branch']=='expansion') & (d['s']>0)
fig,ax=plt.subplots(figsize=(5.6,4.3))
ax.scatter(d['M'][m].astype(float),d['s'][m].astype(float),s=26,color='tab:blue',label='both-rarefaction')
MM=np.linspace(Mc,1.7,200)
sb=np.sqrt(MM**2+1-np.sqrt(4*MM**2+1))
ax.plot(MM,sb,'k--',lw=1.2,label=r'$s_{\rm bif}$')
ax.plot([Mc],[0],'r*',ms=9,label=r'$M_c=\sqrt{2}$')
ax.set_xlabel(r'$M$'); ax.set_ylabel(r'$s$')
ax.set_title('Both-rarefaction branch (vdW)')
ax.grid(alpha=0.25); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig('figures/fig2_both_rarefaction.png',dpi=220)

# ---------- Fig3: onset + s_bif ----------
data={
'vdW':(np.array([1.415,1.4155,1.4157,1.4159,1.416,1.4162,1.4165,1.417]),
       np.array([-0.00055207,-0.00090261,-0.00104263,-0.00118253,-0.00125244,-0.00139217,-0.00160156,-0.00194998])),
'D6':(np.array([1.4145,1.415,1.4155,1.416,1.417,1.418,1.42]),
      np.array([-0.00027694,-0.00076212,-0.00124727,-0.00173237,-0.00270249,-0.0036725,-0.00561235])),
'D5':(np.array([1.4145,1.416,1.418,1.42,1.43,1.44,1.45]),
      np.array([-0.00034165,-0.00213714,-0.00453042,-0.00692314,-0.01888626,-0.03086851,-0.04289503]))}
G={'vdW':-0.5042812497441176,'D6':-0.2286274148633729,'D5':-0.09061568242088414}
colors={'vdW':'tab:blue','D6':'tab:red','D5':'tab:green'}
fig,axs=plt.subplots(1,2,figsize=(9.6,3.9))
ax=axs[0]
for name,(M,th) in data.items():
    dd=M-Mc; ax.plot(dd,th,'o',ms=3.5,color=colors[name],label=name)
    xx=np.linspace(0,max(dd),50); ax.plot(xx,np.sqrt(2)/(2*G[name]-1)*xx,'-',lw=1,color=colors[name])
ax.set_xlabel(r'$M-M_c$'); ax.set_ylabel(r'$\theta$'); ax.set_title('(a) onset')
ax.grid(alpha=0.25); ax.legend(fontsize=7)
ax=axs[1]
Mv=np.array([1.415,1.42,1.43,1.45,1.5])
ex=np.sqrt(Mv**2+1-np.sqrt(4*Mv**2+1)); nf=np.sqrt((2*np.sqrt(2)/3)*(Mv-Mc))
ax.plot(Mv,ex,'o',color='k',label='exact')
ax.plot(Mv,nf,'s--',color='tab:purple',label='normal form')
ax.set_xlabel(r'$M$'); ax.set_ylabel(r'$s_{\rm bif}$'); ax.set_title('(b) linear neutral curve')
ax.grid(alpha=0.25); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig('figures/fig3_onset.png',dpi=220)

# ---------- Fig4: D5/D6 domains + fan-family ----------
fig,axs=plt.subplots(1,2,figsize=(9.6,4.0))
ax=axs[0]
for name,fn,col in [('D6','../w4b/figures/W4b_D6_domain_fine.csv','tab:red'),('D5','../w4b/figures/W4b_D5_domain_fine.csv','tab:green')]:
    d=np.genfromtxt(fn,delimiter=',',names=True,dtype=None,encoding='utf-8')
    m=d['s']>0
    ax.scatter(d['M'][m].astype(float),d['s'][m].astype(float),s=18,color=col,label=name)
ax.set_xlabel(r'$M$'); ax.set_ylabel(r'$s$'); ax.set_title('(a) both-rarefaction domains')
ax.grid(alpha=0.25); ax.legend(fontsize=8)
ax=axs[1]
d=np.genfromtxt('../w4c/figures/W4c_realfan_domain.csv',delimiter=',',names=True,dtype=None,encoding='utf-8')
kindmark={'shock_fan':'o','fan_shock':'s','fan_fan':'^'}
for fluid,col in [('D6','tab:red'),('D5','tab:green')]:
    for kind,mk in kindmark.items():
        m=(d['fluid']==fluid)&(d['kind']==kind)
        if np.any(m):
            ax.plot(d['s'][m].astype(float),d['theta'][m].astype(float),mk,ms=3.5,color=col,alpha=0.8)
ax.set_xlabel(r'$s$'); ax.set_ylabel(r'$\theta$'); ax.set_title('(b) fan-family domain')
ax.grid(alpha=0.25)
fig.tight_layout(); fig.savefig('figures/fig4_domains.png',dpi=220)
