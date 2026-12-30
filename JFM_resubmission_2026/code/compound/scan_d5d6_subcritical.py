#!/usr/bin/env python3
import sys, numpy as np, csv
sys.path.append('/home/user/AImodel/DS/ChatLog/ideas/NICFD/KHI/inviscid_nonli/routeA_scoping/paper-jfm/data-and-code/w2/general_eos/code')
from eos_models import CoolPropEOS
from CoolProp.CoolProp import PropsSI
class E(CoolPropEOS):
    def T_from_sv(self,s,v): return PropsSI('T','S',s,'D',1/v,self.fluid)

def assess(eos,T,rho,M4=1.7,n=220):
    v1=1/rho; p1=eos.p(v1,T); h1=eos.h(v1,T); s1=eos.s(v1,T); a1=eos.a(v1,T); H=h1+0.5*(M4*a1)**2
    rows=[]
    for r in np.linspace(0.35,0.999,n):
        v=r*v1
        try:
            Tt=eos.T_from_sv(s1,v); ph=eos.phase(v,Tt)
        except Exception:
            continue
        if int(ph)==6:
            rows.append((r,ph,np.nan,np.nan,np.nan)); continue
        try:
            p=eos.p(v,Tt); h=eos.h(v,Tt); a=eos.a(v,Tt); g=eos.gamma(v,Tt)
            arg=2*(H-h)
            if arg<=0: continue
            Mm=np.sqrt(arg)/a; PM=1+Mm*(g-1)
            rows.append((r,ph,p/p1,PM,Mm))
        except Exception:
            pass
    # root crossings
    roots=[]
    for i in range(len(rows)-1):
        a=rows[i]; b=rows[i+1]
        if np.isfinite(a[3]) and np.isfinite(b[3]) and a[3]*b[3]<0:
            roots.append(a[0])
    if not roots: return None
    # earliest from upstream
    rmax=max(roots)
    # phases from upstream to rmax
    phases={int(x[1]) for x in rows if x[0]>=rmax}
    return rmax, phases, roots, rows

cands=[]
for fluid in ['D5','D6']:
    eos=E(fluid); Tc=PropsSI('Tcrit',fluid); rhoc=PropsSI('rhomass_critical',fluid)
    for Tr in np.linspace(0.96,0.9999,25):
        for rr in np.linspace(0.2,0.85,20):
            T=Tr*Tc; rho=rr*rhoc
            try:
                ph=eos.phase(1/rho,T); g=eos.gamma(1/rho,T)
            except Exception: continue
            if not np.isfinite(g) or g>=0: continue
            res=assess(eos,T,rho)
            if res is None:
                print(fluid,'Tr',round(Tr,4),'rr',round(rr,3),'G',round(g,4),'phase',int(ph),'no turning')
                continue
            rmax,phases,roots,_=res
            single = not (6 in phases)
            print(fluid,'Tr',round(Tr,4),'rr',round(rr,3),'G',round(g,4),'phase',int(ph),'turn',round(rmax,4),'phases',sorted(phases),'single',single)
            if single:
                cands.append((fluid,Tr,rr,T,rho,g,int(ph),rmax))
print('SINGLE-PHASE CANDIDATES',cands)
