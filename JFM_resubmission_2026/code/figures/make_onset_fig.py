import sys, csv, numpy as np
sys.path.append('../stability/code'); sys.path.append('../compound/code')
from fast_waves import E, hugoniot_roots_fast
from scipy.optimize import least_squares
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

states=[('D5',610.2620916152106,157.14204167296293,-0.09061568242088414),('D6',641.3993929793198,170.44724504671282,-0.16749526378291923)]
Mcl=np.sqrt(2.0); s=0.02
Ms=[1.417,1.420,1.425,1.430,1.435,1.440,1.445,1.450]
def root(eos,v1,T,Mx,v):
    try:
        rr=[r for r in hugoniot_roots_fast(eos,v1,T,Mx,v) if r['admissible']]
    except Exception: return None
    return rr[0] if len(rr)==1 else None
rows=[]
for fluid,T,rho,G in states:
    eos=E(fluid); v1=1/rho; p1=eos.p(v1,T)
    for M in Ms:
        def res(x):
            a=root(eos,v1,T,M-s,x[0]); b=root(eos,v1,T,M+s,x[1])
            if a is None or b is None: return np.array([1e3,1e3])
            return np.array([a['p2']-b['p2'],a['theta']-b['theta']])
        sol=least_squares(res,[1.05*v1,1.05*v1],xtol=1e-13,ftol=1e-13,gtol=1e-13,max_nfev=200)
        a=root(eos,v1,T,M-s,sol.x[0])
        if a is None: print('fail',fluid,M); continue
        rows.append((fluid,M,M-Mcl,a['theta'],sol.cost))
        print(fluid,M,a['theta'],sol.cost)
with open('figures/onset_scaling_data.csv','w',newline='') as f:
    w=csv.writer(f); w.writerow(['fluid','M','M_minus_Mc','theta','cost']); w.writerows(rows)
fig,ax=plt.subplots(figsize=(7.0,4.6))
for fluid,G,color in [('D6',states[1][3],'tab:red'),('D5',states[0][3],'tab:green')]:
    d=[r for r in rows if r[0]==fluid]
    x=np.array([r[2] for r in d]); th=np.array([r[3] for r in d])
    ax.plot(x,th,'o',color=color,label=fluid)
    xx=np.linspace(0,0.037,100)
    ax.plot(xx,np.sqrt(2)/(2*G-1)*xx,'-',color=color,lw=1)
ax.set_xlabel('$M-M_c$'); ax.set_ylabel(r'$\theta$')
ax.set_xlim(0,0.037); ax.set_ylim(-0.045,0.003); ax.grid(alpha=.3); ax.legend()
fig.tight_layout(); fig.savefig('figures/fig3_onset_scaling.png',dpi=220)
print('saved')
