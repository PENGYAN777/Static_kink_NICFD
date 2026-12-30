import sys, csv, numpy as np
sys.path.append('../stability/code'); sys.path.append('../compound/code')
from fast_waves import E, hugoniot_roots_fast
from general_waves import fan_state
from find_w4b_intersections import seg_intersections
from scipy.optimize import least_squares
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

M=1.5; s=0.2
states={
 'D5':dict(T=610.2620916152106,rho=157.14204167296293,G=-0.09061568242088414,Ls=-0.22687713403192847,Lf=-0.2263714276277867),
 'D6':dict(T=641.3993929793198,rho=170.44724504671282,G=-0.16749526378291923,Ls=-0.14333298651681203,Lf=-0.14271174536053352),
}

def shock_rows(eos,T,v1,Mx,n=140):
    rows=[]
    for v in np.linspace(v1*1.001,v1*1.16,n):
        try: rr=[r for r in hugoniot_roots_fast(eos,v1,T,Mx,v) if r['admissible']]
        except Exception: continue
        if len(rr)==1: rows.append((v,rr[0]['p2'],rr[0]['theta']))
    return np.array(rows) if rows else np.empty((0,3))

def fan_rows(eos,T,v1,Mx,n=160):
    rows=[]
    for v in np.linspace(v1*1.001,v1*1.16,n):
        r=fan_state(eos,v1,T,Mx,v,n=101)
        if r is not None and r['PM_min']*r['PM_max']>0: rows.append((v,r['p3'],r['theta']))
    return np.array(rows) if rows else np.empty((0,3))

def exact_branches(fluid,cfg):
    eos=E(fluid); T=cfg['T']; v1=1/cfg['rho']
    scR=shock_rows(eos,T,v1,M-s); fcR=fan_rows(eos,T,v1,M-s)
    scL=shock_rows(eos,T,v1,M+s); fcL=fan_rows(eos,T,v1,M+s)
    out={}
    for rn,A in [('shock',scR),('fan',fcR)]:
        for ln,B in [('shock',scL),('fan',fcL)]:
            hits=seg_intersections(A,B)
            if not hits: continue
            h=hits[0]
            out[rn+'+'+ln]=1-float(h[2]/v1)
    return out

def C1(M,G): return np.sqrt(M*M-1)/(M*M)
def C2(M,G): return C1(M,G)*(1/(M*M)+G/2*(M*M-2)/(M*M-1))
def C3s(M,G,L):
    return (1/(8*M**6*(M*M-1)**1.5))*(-G*G*M**8+12*G*M**6-28*G*M**4+16*G*M**2+4*L*M**8-12*L*M**6+8*L*M**4+8*M**4-16*M**2+8) - C1(M,G)**3/3
def C3f(M,G,L):
    return -(1/(6*M**6*(M*M-1)**1.5))*(G*G*M**8-10*G*M**6+22*G*M**4-12*G*M**2-3*L*M**8+9*L*M**6-6*L*M**4+2*M**6-12*M**4+18*M**2-8)

def theta(Mx,x,typ,G,Ls,Lf):
    if typ=='s': return C1(Mx,G)*x+C2(Mx,G)*x*x+C3s(Mx,G,Ls)*x**3
    return C1(Mx,G)*x+C2(Mx,G)*x*x+C3f(Mx,G,Lf)*x**3

def ppoly(x,G,L): return x+G*x*x+L*x**3

def predicted(kind,cfg):
    G,Ls,Lf=cfg['G'],cfg['Ls'],cfg['Lf']
    tr,tl={'shock+fan':('s','f'),'fan+shock':('f','s'),'fan+fan':('f','f')}[kind]
    Ltr=Ls if tr=='s' else Lf; Ltl=Ls if tl=='s' else Lf
    def res(z):
        xR,xL=z
        return np.array([ppoly(xR,G,Ltr)-ppoly(xL,G,Ltl),theta(M-s,xR,tr,G,Ls,Lf)-theta(M+s,xL,tl,G,Ls,Lf)])
    sol=least_squares(res,[-0.1,-0.1],xtol=1e-13,ftol=1e-13,gtol=1e-13,max_nfev=300)
    return sol.x[0]

rows=[]
for f,cfg in states.items():
    ex=exact_branches(f,cfg)
    for kind in ['shock+fan','fan+shock','fan+fan']:
        if kind not in ex: print('missing exact',f,kind); continue
        pred=predicted(kind,cfg)
        rows.append((f,kind,ex[kind],pred,100*(pred-ex[kind])/ex[kind]))
        print(f,kind,'exact',ex[kind],'pred',pred,'err%',100*(pred-ex[kind])/ex[kind])
with open('figures/fan_pressure_parity.csv','w',newline='') as f:
    w=csv.writer(f); w.writerow(['fluid','branch','exact_x','pred_x','rel_error_percent']); w.writerows(rows)
fig,ax=plt.subplots(figsize=(5.8,4.6))
colors={'D5':'tab:green','D6':'tab:red'}; markers={'shock+fan':'o','fan+shock':'s','fan+fan':'^'}
for f in colors:
    for kind in markers:
        d=[r for r in rows if r[0]==f and r[1]==kind]
        for r in d:
            ax.scatter(r[2],r[3],s=45,color=colors[f],marker=markers[kind],label=f+' '+kind if f+kind not in [a.get_label() for a in ax.collections] else None)
lo=min(min(r[2],r[3]) for r in rows)-0.002; hi=max(max(r[2],r[3]) for r in rows)+0.002
ax.plot([lo,hi],[lo,hi],'k--',lw=1)
ax.set_xlabel('exact $x$'); ax.set_ylabel('predicted $x$'); ax.set_title('Fan-family pressure-matching parity')
ax.grid(alpha=.3); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig('figures/fig6_pressure_parity.png',dpi=220)
print('saved')
