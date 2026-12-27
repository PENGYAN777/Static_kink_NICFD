#!/usr/bin/env python3
import sys, numpy as np
sys.path.append("../../w2/general_eos/code"); sys.path.append("../../w3/code"); sys.path.append(".")
from scipy.optimize import least_squares
from validate_w4b_fan_2d_wide import shock, fan, v1, p1

M=1.5

def residual(kind, fixed, x):
    s, v = x
    M1,M4=M-s,M+s
    if kind=="shock_fan":
        a=shock(M1,v); b=fan(M4,fixed)
    elif kind=="fan_shock":
        a=fan(M1,fixed); b=shock(M4,v)
    else:
        a=fan(M1,fixed); b=fan(M4,v)
    if a is None or b is None: return np.array([1e3,1e3])
    pa = a["p2"] if "p2" in a else a["p3"]
    pb = b["p2"] if "p2" in b else b["p3"]
    return np.array([pa-pb, a["theta"]-b["theta"]])

def solve_fixed(kind,fixed,guess_s,guess_v):
    sol=least_squares(lambda x: residual(kind,fixed,x), [guess_s,guess_v],
                      bounds=([0.0005,0.95],[0.45,1.8]), xtol=1e-12,ftol=1e-12,gtol=1e-12,max_nfev=300)
    return sol

def trace(kind,fixed0,s0,v0):
    rows=[]; s,v=s0,v0; fixed=fixed0
    # trace upward then downward around fixed0
    for direction in [1,-1]:
        fixed=fixed0; s=s0; v=v0; step=0.005
        while True:
            f2=fixed+direction*step
            if f2<1.0005 or f2>1.25: break
            sol=solve_fixed(kind,f2,s,v)
            if sol.cost>1e-8:
                step*=0.5
                if step<1e-4: break
                continue
            s2,v2=sol.x; rows.append((kind,M,f2,s2,v2,sol.cost))
            s,v=s2,v2; fixed=f2
    return rows

if __name__=="__main__":
    cases=[("shock_fan",1.06527,0.2,1.06527),("fan_shock",1.06282,0.2,1.06282),("fan_fan",1.06343,0.2,1.06343)]
    allrows=[]
    for kind,fixed,s0,v0 in cases:
        print("=== trace",kind, flush=True)
        rows=trace(kind,fixed,s0,v0)
        allrows+=rows
        for r in rows:
            print(f"{r[0]} fixed={r[2]:.4f} s={r[3]:.6f} v={r[4]:.6f} cost={r[5]:.2e}", flush=True)
    np.savetxt("../figures/W4b_fan_family_param.csv", np.array(allrows,dtype=object), delimiter=",",
               header="kind,M,fixed_param,s,v,cost", comments="", fmt="%s")
    print("saved",len(allrows))
