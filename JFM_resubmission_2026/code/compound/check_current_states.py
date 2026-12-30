#!/usr/bin/env python3
import sys, numpy as np
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path.append(str(ROOT/'paper-jfm/data-and-code/w2/general_eos/code'))
sys.path.append(str(ROOT/'paper-jfm/data-and-code/w4b/code'))
from eos_models import CoolPropEOS
from CoolProp.CoolProp import PropsSI

class CoolPropEOS2(CoolPropEOS):
    def T_from_sv(self, s, v):
        return PropsSI('T','S',s,'D',1.0/v,self.fluid)

def check(fluid,T,rho,M=1.5,s=0.2):
    eos=CoolPropEOS2(fluid); v1=1.0/rho; p1=eos.p(v1,T); a1=eos.a(v1,T); h1=eos.h(v1,T); s1=eos.s(v1,T)
    M4=M+s; H=h1+0.5*(M4*a1)**2
    print(f'--- {fluid} T={T} rho={rho} phase={eos.phase(v1,T)} p={p1:.6g} a={a1:.6g} Gamma={eos.gamma(v1,T):.6g} M4={M4}')
    vs=np.linspace(0.55*v1,0.999*v1,300)
    rows=[]
    for v in vs:
        try:
            Tt=eos.T_from_sv(s1,v); p=eos.p(v,Tt); h=eos.h(v,Tt); a=eos.a(v,Tt); ph=eos.phase(v,Tt); g=eos.gamma(v,Tt)
            arg=2*(H-h)
            if arg<=0: continue
            Mm=np.sqrt(arg)/a
            PM=1+Mm*(g-1)
            rows.append((v,Tt,p,ph,g,Mm,PM))
        except Exception:
            pass
    rows=np.array(rows)
    # phase changes
    phases=rows[:,3].astype(int)
    print('v/v1 range', rows[0,0]/v1, rows[-1,0]/v1, 'phase counts', {int(x):int((phases==x).sum()) for x in np.unique(phases)})
    # first non-5 from upstream downwards
    ph5=(phases==5)
    if not ph5.all():
        idx=np.where(~ph5)[0]
        print('first non-5 v/v1', rows[idx[0],0]/v1, 'phase', int(phases[idx[0]]), 'p/p1', rows[idx[0],2]/p1)
    # PM sign changes
    pm=rows[:,6]
    roots=[]
    for i in range(len(pm)-1):
        if pm[i]*pm[i+1]<0:
            roots.append(rows[i,0]/v1)
    print('PM roots v/v1', roots)
    if roots:
        # nearest row
        r=roots[0]; j=np.argmin(np.abs(rows[:,0]/v1-r)); print('root phase', int(phases[j]), 'p/p1', rows[j,2]/p1)
    print('min phase from upstream to first PM root:', end=' ')
    if roots:
        j=np.argmin(np.abs(rows[:,0]/v1-roots[0])); print(set(phases[:j+1].astype(int)))
    print()

for fluid,T,rho in [('D5',610.2620916152106,157.14204167296293),('D6',639.62,166.19)]:
    check(fluid,T,rho)
