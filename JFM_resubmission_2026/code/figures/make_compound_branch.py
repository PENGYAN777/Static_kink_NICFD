import sys, csv, numpy as np
sys.path.append('../compound/code')
from fast_waves import E, left_curve_fast, right_curve_fast
from find_w4b_intersections import seg_intersections
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

cases=[('D5',613.0985428262387,162.8188677891653,0.34,0.39),('D6',641.3993929793198,170.44724504671282,0.27,0.38)]
rows=[]
for fluid,T,rho,lo,hi in cases:
    eos=E(fluid); v1=1/rho; p1=eos.p(v1,T)
    for s in np.arange(lo,hi+1e-9,0.01):
        s=round(float(s),3)
        tp,L=left_curve_fast(eos,v1,T,1.5+s)
        R=right_curve_fast(eos,v1,T,1.5-s)
        hits=[]
        if L is not None and R is not None and len(L)>1 and len(R)>1:
            hits=seg_intersections(L[:,[0,1,2]],R[:,[0,1,2]])
        if not hits: print('no',fluid,s); continue
        h=hits[0]
        rows.append((fluid,s,float(h[0]),float(h[1]/p1),float(tp['v']/v1) if tp else np.nan))
        print(fluid,s,'theta',h[0],'p',h[1]/p1,'vt',None if tp is None else tp['v']/v1)
with open('figures/compound_branch_data.csv','w',newline='') as f:
    w=csv.writer(f); w.writerow(['fluid','s','theta','p_over_p1','vturn_over_v1']); w.writerows(rows)
fig,ax=plt.subplots(1,2,figsize=(9.2,3.6))
for fluid,color in [('D5','tab:blue'),('D6','tab:red')]:
    d=[r for r in rows if r[0]==fluid]
    s=[r[1] for r in d]; th=[r[2] for r in d]; p=[r[3] for r in d]
    ax[0].plot(s,th,'o-',color=color,label=fluid)
    ax[1].plot(s,p,'o-',color=color,label=fluid)
ax[0].set_xlabel('$s$'); ax[0].set_ylabel(r'$\theta$'); ax[0].set_title('compound branch, $M=1.5$')
ax[1].set_xlabel('$s$'); ax[1].set_ylabel('$p_2/p_1$'); ax[1].set_title('downstream pressure')
for a in ax:
    a.grid(alpha=.3); a.legend()
fig.tight_layout(); fig.savefig('figures/fig7_compound_branch.png',dpi=220)
print('saved')
