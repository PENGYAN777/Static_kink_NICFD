#!/usr/bin/env python3
import sys, numpy as np, csv
from pathlib import Path
ROOT=Path('/home/user/AImodel/DS/ChatLog/ideas/NICFD/KHI/inviscid_nonli/routeA_scoping')
sys.path.append(str(ROOT/'paper-jfm/data-and-code/w2/general_eos/code'))
from eos_models import CoolPropEOS
from CoolProp.CoolProp import PropsSI, PhaseSI

class E(CoolPropEOS):
    def T_from_sv(self,s,v): return PropsSI('T','S',s,'D',1/v,self.fluid)

def turning(eos,T,rho,M4=1.7,n=200):
    v1=1/rho; p1=eos.p(v1,T); a1=eos.a(v1,T); h1=eos.h(v1,T); s1=eos.s(v1,T)
    H=h1+0.5*(M4*a1)**2
    vs=np.linspace(0.4*v1,0.999*v1,n)
    rows=[]
    for v in vs:
        try:
            ph=eos.phase(v, eos.T_from_sv(s1,v))
            Tt=eos.T_from_sv(s1,v)
            p=eos.p(v,Tt); h=eos.h(v,Tt); a=eos.a(v,Tt); g=eos.gamma(v,Tt)
            arg=2*(H-h)
            if arg<=0: continue
            M=np.sqrt(arg)/a
            rows.append((v/v1,p/p1,ph,1+M*(g-1),M,g))
        except Exception:
            pass
    rows=sorted(rows)
    roots=[]
    for i in range(len(rows)-1):
        if rows[i][3]*rows[i+1][3]<0:
            roots.append(rows[i][0])
    if not roots: return None
    # earliest crossing from upstream (largest v)
    r=max(roots)
    # phase along from upstream down to root
    phases=set(int(x[2]) for x in rows if x[0]>=r)
    return r, phases, roots, rows, p1

out=[]
for fluid in ['D5','D6']:
    eos=E(fluid)
    Tc=PropsSI('Tcrit',fluid); rhoc=PropsSI('rhomass_critical',fluid)
    for Tr in [1.00,1.01,1.02,1.03,1.05,1.08,1.10]:
        T=Tr*Tc
        for rr in [0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9]:
            rho=rr*rhoc
            try:
                ph=eos.phase(1/rho,T); g=eos.gamma(1/rho,T)
            except Exception:
                continue
            if not np.isfinite(g) or g>=0: continue
            try:
                res=turning(eos,T,rho)
            except Exception as e:
                print('ERR',fluid,Tr,rr,e); continue
            if res is None:
                print(fluid,'Tr',Tr,'rr',rr,'Gamma',round(g,4),'phase',int(ph),'no turning'); continue
            r, phases, roots, rows, p1=res
            ok = phases <= {1,2,3,4,5}  # single-phase CoolProp phases; 6 is two-phase
            print(fluid,'Tr',Tr,'rr',rr,'Gamma',round(g,4),'phase',int(ph),'turn v/v1',round(r,4),'phases',sorted(phases),'p/p1',round(res[4],4))
            out.append((fluid,Tr,rr,T,rho,g,int(ph),r,','.join(map(str,sorted(phases)))))
with open('data/supercritical_scan.csv','w',newline='') as f:
    w=csv.writer(f); w.writerow(['fluid','Tr','rhor','T','rho','Gamma','phase','v_turn_over_v1','phases']); w.writerows(out)
print('candidates',len(out))
