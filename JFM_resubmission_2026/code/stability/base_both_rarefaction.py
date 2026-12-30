#!/usr/bin/env python3
import sys, json, numpy as np
sys.path.append('../compound/code')
from fast_waves import E, hugoniot_roots_fast
from scipy.optimize import least_squares

FLUID='D6'; T=641.3993929793198; RHO=170.44724504671282
M=1.5; S=0.2

def root(eos,v1,T,M,v):
    try:
        rr=[r for r in hugoniot_roots_fast(eos,v1,T,M,v) if r['admissible']]
    except Exception:
        return None
    return rr[0] if len(rr)==1 else None

def main():
    eos=E(FLUID); v1=1.0/RHO; p1=eos.p(v1,T); a1=eos.a(v1,T); h1=eos.h(v1,T); s1=eos.s(v1,T)
    # initial from the known intersection for this state
    vR=1.10765*v1; vL=1.10765*v1
    def res(x):
        a=root(eos,v1,T,M-S,x[0]); b=root(eos,v1,T,M+S,x[1])
        if a is None or b is None: return np.array([1e3,1e3])
        return np.array([a['p2']-b['p2'], a['theta']-b['theta']])
    sol=least_squares(res,[vR,vL],xtol=1e-14,ftol=1e-14,gtol=1e-14,max_nfev=200)
    r=root(eos,v1,T,M-S,sol.x[0]); l=root(eos,v1,T,M+S,sol.x[1])
    print('cost',sol.cost,'vR/v1',sol.x[0]/v1,'vL/v1',sol.x[1]/v1)
    for name,rr,Min in [('right',r,M-S),('left',l,M+S)]:
        j2=(rr['p2']-p1)/(v1-rr['v2']); j=np.sqrt(j2); Sbeta=j*v1/a1
        beta=np.arcsin(min(1,max(-1,Sbeta/Min)))
        print(name,'p/p1',rr['p2']/p1,'theta',rr['theta'],'v/v1',rr['v2']/v1,'T',rr['T2'],'phase',eos.phase(rr['v2'],rr['T2']),'Gamma',eos.gamma(rr['v2'],rr['T2']),'ds',rr['ds'],'beta',beta,'Sbeta',Sbeta,'un1/c1',rr['un1']/a1,'un2/c2',rr['un2']/eos.a(rr['v2'],rr['T2']))
    out=dict(fluid=FLUID,T=T,rho=RHO,v1=v1,p1=p1,a1=a1,h1=h1,s1=s1,M=M,s=S,
             vR_over_v1=sol.x[0]/v1,vL_over_v1=sol.x[1]/v1,
             p_over_p1=r['p2']/p1,theta=r['theta'],
             right=dict(p=r['p2'],v=r['v2'],T=r['T2'],theta=r['theta'],phase=eos.phase(r['v2'],r['T2']),Gamma=eos.gamma(r['v2'],r['T2']),ds=r['ds'],beta=float(np.arcsin(min(1,max(-1,np.sqrt((r['p2']-p1)/(v1-r['v2']))*v1/a1/(M-S)))))),
             left=dict(p=l['p2'],v=l['v2'],T=l['T2'],theta=l['theta'],phase=eos.phase(l['v2'],l['T2']),Gamma=eos.gamma(l['v2'],l['T2']),ds=l['ds'],beta=float(np.arcsin(min(1,max(-1,np.sqrt((l['p2']-p1)/(v1-l['v2']))*v1/a1/(M+S)))))),
             cost=float(sol.cost))
    json.dump(out,open('data/d6_both_rarefaction_M1.5_s0.2.json','w'),indent=2)
    print(json.dumps(out,indent=2))
if __name__=='__main__': main()
