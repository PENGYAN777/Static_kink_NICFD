import sys, csv, numpy as np
sys.path.append('../stability/code')
sys.path.append('../compound/code')
from fast_waves import E, hugoniot_roots_fast
from scipy.optimize import least_squares
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

states=[('D5',610.2620916152106,157.14204167296293),('D6',641.3993929793198,170.44724504671282)]
M=1.5
ss=[0.18,0.20,0.22,0.24,0.26,0.28]

def root(eos,v1,T,Mx,v):
    try:
        rr=[r for r in hugoniot_roots_fast(eos,v1,T,Mx,v) if r['admissible']]
    except Exception:
        return None
    return rr[0] if len(rr)==1 else None

def solve(eos,v1,T,s,v0):
    def res(x):
        a=root(eos,v1,T,M-s,x[0]); b=root(eos,v1,T,M+s,x[1])
        if a is None or b is None: return np.array([1e3,1e3])
        return np.array([a['p2']-b['p2'],a['theta']-b['theta']])
    sol=least_squares(res,[v0*v1,v0*v1],xtol=1e-13,ftol=1e-13,gtol=1e-13,max_nfev=300)
    return sol

rows=[]
for fluid,T,rho in states:
    eos=E(fluid); v1=1.0/rho; p1=eos.p(v1,T)
    vseed=1.10
    for s in ss:
        sol=solve(eos,v1,T,s,vseed)
        vseed=sol.x[0]/v1
        a=root(eos,v1,T,M-s,sol.x[0]); b=root(eos,v1,T,M+s,sol.x[1])
        if a is None or b is None:
            print('fail',fluid,s); continue
        rows.append((fluid,s,sol.x[0]/v1,a['p2']/p1,a['theta'],sol.cost))
        print(fluid,s,a['p2']/p1,a['theta'],sol.cost)
with open('figures/both_branch_data.csv','w',newline='') as f:
    w=csv.writer(f); w.writerow(['fluid','s','v_over_v1','p_over_p1','theta','cost']); w.writerows(rows)
arr=np.array([[float(r[1]),float(r[3]),float(r[4])] for r in rows])
# separate by fluid
fig,ax=plt.subplots(1,2,figsize=(9.2,3.6))
for fluid,color in [('D5','tab:blue'),('D6','tab:red')]:
    d=[r for r in rows if r[0]==fluid]
    s=np.array([r[1] for r in d]); p=np.array([r[3] for r in d]); th=np.array([r[4] for r in d])
    lab=fluid
    ax[0].plot(s,th,'o-',color=color,label=lab)
    ax[1].plot(s,p,'o-',color=color,label=lab)
ax[0].set_xlabel('$s$'); ax[0].set_ylabel(r'$\theta$'); ax[0].set_title('both-rarefaction, $M=1.5$')
ax[1].set_xlabel('$s$'); ax[1].set_ylabel('$p_2/p_1$'); ax[1].set_title('downstream pressure')
for a in ax:
    a.grid(alpha=.3); a.legend()
fig.tight_layout(); fig.savefig('figures/fig2_both_branch.png',dpi=220)
print('saved')
