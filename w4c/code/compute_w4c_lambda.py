#!/usr/bin/env python3
import sys, numpy as np
sys.path.append("../../w2/general_eos/code")
from eos_models import VdW, CoolPropEOS

def lambda_vdw(vw,v,T,hs):
    s=vw.s(v,T); a=vw.a(v,T); G=vw.gamma(v,T); pT=vw.R/(v-vw.b); cv=vw.cv
    out=[]
    for h in hs:
        def ps(x):
            return vw.p(x, vw.T_from_sv(s,x))
        pvvv=(ps(v+2*h)-2*ps(v+h)+2*ps(v-h)-ps(v-2*h))/(2*h**3)
        Lam=-v**4*pvvv/(6*a**2)+G*v*pT/(6*cv)
        out.append((h,pvvv,Lam))
    return G,a,pT,cv,out

def lambda_cp(fluid,T,rho,hs):
    eos=CoolPropEOS(fluid); v=1/rho; G=eos.gamma(v,T); a=eos.a(v,T); s=eos.s(v,T)
    # pT finite difference
    pT=(eos.p(v,T*1.001)-eos.p(v,T*0.999))/(0.002*T)
    try:
        cv=eos.PropsSI("CVMASS","D",rho,"T",T,fluid)
    except Exception as ex:
        print('CVMASS fail',ex); cv=eos.PropsSI("CV","D",rho,"T",T,fluid)
    out=[]
    for h in hs:
        def ps(x):
            TT=eos.PropsSI("T","D",1/x,"S",s,fluid)
            return eos.p(x,TT)
        pvvv=(ps(v+2*h)-2*ps(v+h)+2*ps(v-h)-ps(v-2*h))/(2*h**3)
        Lam=-v**4*pvvv/(6*a**2)+G*v*pT/(6*cv)
        out.append((h,pvvv,Lam))
    return G,a,pT,cv,out

if __name__=='__main__':
    vw=VdW(cv=50); T=1.01*vw.Tc; v=1.2*vw.vc
    hs=[1e-2,3e-3,1e-3,3e-4,1e-4]
    G,a,pT,cv,out=lambda_vdw(vw,v,T,hs)
    print('vdW G,a,pT,cv',G,a,pT,cv)
    for r in out: print('vdW h,pvvv,Lam',r)
    for fluid,T,rho in [('D6',639.62,166.19),('D5',610.2620916152106,157.14204167296293)]:
        hs=[1e-2,3e-3,1e-3,3e-4,1e-4]
        try:
            G,a,pT,cv,out=lambda_cp(fluid,T,rho,hs)
            print(fluid,'G,a,pT,cv',G,a,pT,cv)
            for r in out: print(fluid,'h,pvvv,Lam',r)
        except Exception as e:
            print(fluid,'ERR',e)
