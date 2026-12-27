#!/usr/bin/env python3
import sys, numpy as np
sys.path.append("../../w2/general_eos/code")
sys.path.append("../../w3/code")
sys.path.append(".")
from eos_models import VdW
from general_waves import shock_curve_general, fan_state
from find_w4b_intersections import split_curve, seg_intersections
from validate_w4b_fan_2d_wide import shock, fan, solve, vw, v1, p1, T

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

def scan(M,s):
    M1,M4=M-s,M+s
    scR=shock_curve_general(vw,v1,T,M1); scR=scR[scR[:,3].astype(bool)]
    fcR=fan_rows(M1); scL=shock_curve_general(vw,v1,T,M4); scL=scL[scL[:,3].astype(bool)]; fcL=fan_rows(M4)
    CR={"shock":split_curve(scR,v1),"fan":split_curve(fcR,v1)}
    CL={"shock":split_curve(scL,v1),"fan":split_curve(fcL,v1)}
    out=[]
    for kind,(rn,ln) in [("shock_fan",("shock","fan")),("fan_shock",("fan","shock")),("fan_fan",("fan","fan"))]:
        A=CR[rn][1]; B=CL[ln][1]
        if len(A)<2 or len(B)<2: continue
        hits=seg_intersections(A,B)
        for h in hits:
            sol=solve(M1,M4,kind,h[2],h[3])
            vR,vL=sol.x
            a=shock(M1,vR) if kind=="shock_fan" else fan(M1,vR)
            b=fan(M4,vL) if kind=="shock_fan" else (shock(M4,vL) if kind=="fan_shock" else fan(M4,vL))
            if a is None or b is None: continue
            p=a["p2"] if "p2" in a else a["p3"]; th=a["theta"]
            # validate fan PM sign and M>1
            fans=[]
            if kind in ("shock_fan","fan_fan"):
                fr=fan(M1,vR); fans.append(fr)
            if kind in ("fan_shock","fan_fan"):
                fr=fan(M4,vL); fans.append(fr)
            if any(f is None or f["PM_min"]*f["PM_max"]<=0 or f["M3"]<=1 for f in fans): continue
            # skip trivial root
            if abs(p/p1-1)<1e-7 and abs(th)<1e-7: continue
            out.append((M,s,kind,vR/v1,vL/v1,p/p1,th,sol.cost))
    # deduplicate
    uniq=[]
    for r in out:
        if not any(abs(r[3]-q[3])<1e-4 and abs(r[4]-q[4])<1e-4 for q in uniq):
            uniq.append(r)
    return uniq

if __name__=="__main__":
    rows=[]
    M=1.5
    for s in [0.01,0.02,0.05,0.08,0.1,0.15,0.2,0.25,0.28,0.29]:
        for r in scan(M,s):
            rows.append(r); print(f"M={M} s={s}: {r[2]} vR={r[3]:.5f} vL={r[4]:.5f} p/p1={r[5]:.6f} th={r[6]:.6f} cost={r[7]:.2e}", flush=True)
    np.savetxt("../figures/W4b_fan_family_scan.csv", np.array(rows,dtype=object), delimiter=",",
               header="M,s,kind,vR_over_v1,vL_over_v1,p_over_p1,theta,cost", comments="", fmt="%s")
    print("saved",len(rows))
