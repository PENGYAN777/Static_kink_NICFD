#!/usr/bin/env python3
import sys, numpy as np
sys.path.append("../../w2/general_eos/code")
sys.path.append("../../w3/code")
sys.path.append(".")
from eos_models import VdW
from general_waves import shock_curve_general, fan_state
from find_w4b_intersections import split_curve, seg_intersections

def fan_rows(eos, v1, T, M, n=180):
    vs = np.concatenate((np.linspace(v1*0.999, v1*0.30, n//2),
                         np.linspace(v1*1.001, v1*2.5, n//2)))
    rows=[]
    for v3 in vs:
        r=fan_state(eos,v1,T,M,v3)
        if r is None: continue
        if r["PM_min"]*r["PM_max"] > 0:
            rows.append((v3,r["p3"],r["theta"],r["M3"]))
    return np.array(rows) if rows else np.empty((0,4))

def families(eos,v1,T,M,s):
    M1,M4=M-s,M+s
    out={}
    for side,Ms in [("R",M1),("L",M4)]:
        sc=shock_curve_general(eos,v1,T,Ms); sc=sc[sc[:,3].astype(bool)]
        fc=fan_rows(eos,v1,T,Ms)
        out[side]={"shock":split_curve(sc,v1),"fan":split_curve(fc,v1)}
    return out

if __name__=="__main__":
    states=[("W3",VdW(cv=1.5),2.0,1.1),("W4a",VdW(cv=127.57),2.0,1.1),("B",VdW(cv=50.0),1.2,1.01)]
    M,s=1.5,0.2
    for name,eos,vr,Tr in states:
        v1=vr*eos.vc; T=Tr*eos.Tc; p1=eos.p(v1,T); print("===",name,"Gamma",eos.gamma(v1,T),"p1",p1, flush=True)
        cr=families(eos,v1,T,M,s)
        for rname in ["shock","fan"]:
            for lname in ["shock","fan"]:
                for sign,ri in [("comp",0),("exp",1)]:
                    A=cr["R"][rname][ri]; B=cr["L"][lname][ri]
                    if len(A)<2 or len(B)<2: continue
                    hits=seg_intersections(A,B)
                    if hits:
                        print(f"  R{rname}+L{lname} {sign}: {len(hits)} hits", flush=True)
                        for h in hits[:3]:
                            print(f"    th={h[0]:.5f} p/p1={h[1]/p1:.5f} vR={h[2]/v1:.4f} vL={h[3]/v1:.4f}")
