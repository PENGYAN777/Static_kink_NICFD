#!/usr/bin/env python3
import sys, numpy as np
sys.path.append("../../w2/general_eos/code")
sys.path.append("../../w3/code")
from eos_models import VdW
from general_waves import shock_curve_general, fan_curve_general

def split_curve(arr, v1):
    # arr columns v,p,theta,...; keep compression (v<v1) and expansion (v>v1)
    comp = arr[arr[:,0] < v1]
    exp = arr[arr[:,0] > v1]
    return comp, exp

def seg_intersections(A, B, tol=1e-7):
    # A/B rows: (v,p,theta,meta); use x=theta, y=p
    out = []
    for i in range(len(A)-1):
        x1,y1 = A[i,2], A[i,1]; x2,y2 = A[i+1,2], A[i+1,1]
        dx1,dy1 = x2-x1, y2-y1
        for j in range(len(B)-1):
            x3,y3 = B[j,2], B[j,1]; x4,y4 = B[j+1,2], B[j+1,1]
            dx2,dy2 = x4-x3, y4-y3
            den = dx1*dy2 - dy1*dx2
            if abs(den) < 1e-14:
                continue
            t = ((x3-x1)*dy2 - (y3-y1)*dx2)/den
            u = ((x3-x1)*dy1 - (y3-y1)*dx1)/den
            if -tol <= t <= 1+tol and -tol <= u <= 1+tol:
                x = x1 + t*dx1; y = y1 + t*dy1
                vA = A[i,0] + t*(A[i+1,0]-A[i,0])
                vB = B[j,0] + u*(B[j+1,0]-B[j,0])
                out.append((x, y, vA, vB))
    # deduplicate
    uniq = []
    for o in out:
        if not any(abs(o[0]-q[0])<1e-7 and abs(o[1]-q[1])<1e-7 for q in uniq):
            uniq.append(o)
    return uniq

if __name__ == "__main__":
    vw = VdW(cv=50.0); T = 1.01 * vw.Tc; v = 1.2 * vw.vc
    M, s = 1.5, 0.2
    M1, M4 = M - s, M + s
    p1 = vw.p(v, T)
    curves = {}
    for side, Ms in [("R", M1), ("L", M4)]:
        sc = shock_curve_general(vw, v, T, Ms)
        fc = fan_curve_general(vw, v, T, Ms)
        sc = sc[sc[:,3].astype(bool)]  # admissible shocks only
        curves[side+"shock"] = split_curve(sc, v)
        curves[side+"fan"] = split_curve(fc, v)
    for rname, rcurves in [("Rshock", curves["Rshock"]), ("Rfan", curves["Rfan"])]:
        for lname, lcurves in [("Lshock", curves["Lshock"]), ("Lfan", curves["Lfan"])]:
            for sign, ri in [("comp",0),("exp",1)]:
                A = rcurves[ri]; B = lcurves[ri]
                if len(A)<2 or len(B)<2:
                    continue
                hits = seg_intersections(A, B)
                if hits:
                    print(f"=== {rname} + {lname} ({sign}) {len(hits)} hits")
                    for h in hits[:20]:
                        print(f"  theta={h[0]:.5f}, p/p1={h[1]/p1:.5f}, vR/v1={h[2]/v:.4f}, vL/v1={h[3]/v:.4f}")
