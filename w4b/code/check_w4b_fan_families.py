#!/usr/bin/env python3
import sys, numpy as np
sys.path.append("../../w2/general_eos/code")
sys.path.append("../../w3/code")
sys.path.append(".")
from eos_models import VdW
from general_waves import shock_curve_general, fan_state, hugoniot_roots
from find_w4b_intersections import split_curve, seg_intersections

vw = VdW(cv=50.0); T = 1.01 * vw.Tc; v1 = 1.2 * vw.vc; p1 = vw.p(v1, T)

def fan_rows(M, n=200):
    vs = np.concatenate((np.linspace(v1*0.999, v1*0.30, n//2),
                         np.linspace(v1*1.001, v1*2.5, n//2)))
    rows=[]
    for v3 in vs:
        r=fan_state(vw,v1,T,M,v3)
        if r is None: continue
        if r["PM_min"]*r["PM_max"] > 0:
            rows.append((v3,r["p3"],r["theta"],r["M3"]))
    return np.array(rows) if rows else np.empty((0,4))

def shock_lax(M,v2):
    rr=[r for r in hugoniot_roots(vw,v1,T,M,v2) if r["admissible"]]
    if len(rr)!=1: return None
    r=rr[0]; a1=vw.a(v1,T); a2=vw.a(r["v2"],r["T2"])
    return (r["un1"]/a1, r["un2"]/a2, r["un1"]>a1 and r["un2"]<a2, r["ds"])

for M,s in [(1.5,0.05),(1.5,0.2),(1.6,0.2),(1.7,0.2)]:
    print("=== M,s",M,s, flush=True)
    M1,M4=M-s,M+s
    # build curves
    scR=shock_curve_general(vw,v1,T,M1); scR=scR[scR[:,3].astype(bool)]
    fcR=fan_rows(M1)
    scL=shock_curve_general(vw,v1,T,M4); scL=scL[scL[:,3].astype(bool)]
    fcL=fan_rows(M4)
    CR={"shock":split_curve(scR,v1),"fan":split_curve(fcR,v1)}
    CL={"shock":split_curve(scL,v1),"fan":split_curve(fcL,v1)}
    for rn in ["shock","fan"]:
        for ln in ["shock","fan"]:
            # only expansion branches for now
            A=CR[rn][1]; B=CL[ln][1]
            if len(A)<2 or len(B)<2: continue
            hits=seg_intersections(A,B)
            for h in hits[:3]:
                th,p,vR,vL=h
                # shock side
                if rn=="shock": sl=shock_lax(M1,vR)
                elif ln=="shock": sl=shock_lax(M4,vL)
                else: sl=None
                # fan side(s)
                fans=[]
                if rn=="fan":
                    fr=fan_state(vw,v1,T,M1,vR); fans.append(("R",fr))
                if ln=="fan":
                    fr=fan_state(vw,v1,T,M4,vL); fans.append(("L",fr))
                print(f"  {rn}+{ln}: th={th:.5f} p/p1={p/p1:.5f} vR={vR/v1:.4f} vL={vL/v1:.4f} shock={sl} fans={[(a,None if f is None else (round(f['PM_min'],3),round(f['PM_max'],3),round(f['M3'],3))) for a,f in fans]}")
