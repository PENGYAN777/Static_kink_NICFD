#!/usr/bin/env python3
import sys, numpy as np
sys.path.append("../../w2/general_eos/code")
from eos_models import VdW, CoolPropEOS

def vdw_data():
    vw=VdW(cv=50); T=1.01*vw.Tc; v=1.2*vw.vc; s=vw.s(v,T)
    G=vw.gamma(v,T); a=vw.a(v,T); pT=vw.R/(v-vw.b); cv=vw.cv
    h=1e-3*v
    def gs(x): return vw.gamma(x, vw.T_from_sv(s,x))
    Gv=(gs(v+h)-gs(v-h))/(2*h)
    Lam=(G+2*G*G-v*Gv)/3 + G*v*pT/(6*cv)
    return G,Lam

def cp_data(fluid,T,rho):
    eos=CoolPropEOS(fluid); v=1/rho; s=eos.s(v,T)
    G=eos.gamma(v,T); pT=(eos.p(v,T*1.001)-eos.p(v,T*0.999))/(0.002*T)
    try: cv=eos.PropsSI("CVMASS","D",rho,"T",T,fluid)
    except Exception: cv=eos.PropsSI("CV","D",rho,"T",T,fluid)
    # one-sided forward derivative (lower density side is single phase)
    h=1e-3*v
    def gs(x):
        TT=eos.PropsSI("T","D",1/x,"S",s,fluid)
        return eos.gamma(x,TT)
    G0=G; G1=gs(v+h); G2=gs(v+2*h)
    Gv=(-3*G0+4*G1-G2)/(2*h)
    Lam=(G+2*G*G-v*Gv)/3 + G*v*pT/(6*cv)
    return G,Lam

def summarize(name,G,Lam,Mnum):
    Mc=np.sqrt(2)
    C2p=np.sqrt(2)*(2*G-1)/4
    C3th=(-3*G*G+3*G+1)/12
    C3p=np.sqrt(2)*(2*G*G+2*Lam-1)/4
    delta=-(C2p**2)/(4*C3p)  # C1''=-1
    Mfold=Mc+delta
    return dict(fluid=name,Gamma=G,Lambda=Lam,C3theta=C3th,C2prime=C2p,C3prime=C3p,M_fold_cubic=Mfold,M_fold_num=Mnum)

if __name__=='__main__':
    rows=[]
    G,L=vdw_data(); rows.append(summarize('vdW',G,L,1.5255))
    for fluid,T,rho,Mnum in [('D6',639.62,166.19,1.485),('D5',610.2620916152106,157.14204167296293,1.472)]:
        G,L=cp_data(fluid,T,rho); rows.append(summarize(fluid,G,L,Mnum))
    for r in rows:
        print(r)
    keys=['fluid','Gamma','Lambda','C3theta','C2prime','C3prime','M_fold_cubic','M_fold_num']
    np.savetxt('../figures/W4c_cubic_validation.csv',np.array([[r[k] for k in keys] for r in rows],dtype=object),
               delimiter=',',header=','.join(keys),comments='',fmt='%s')
