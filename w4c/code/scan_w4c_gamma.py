#!/usr/bin/env python3
"""W4c: vdW Gamma scan at fixed M=1.5, s=0.001 (cv/R varied at fixed T_r,v_r)."""
import sys, numpy as np
sys.path.append("../../w2/general_eos/code")
sys.path.append("../../w3/code")
sys.path.append("../../w4b/code")
from scipy.optimize import brentq
from eos_models import VdW
from general_waves import hugoniot_roots

def theta_shock(vw, v1, T, M, v2):
    rr=[r for r in hugoniot_roots(vw,v1,T,M,v2) if r['admissible']]
    return rr[0]['theta'] if len(rr)==1 else None

def find_exp(cv, M=1.5, s=0.001, nv=600):
    vw=VdW(cv=cv); T=1.01*vw.Tc; v1=1.2*vw.vc; p1=vw.p(v1,T)
    M1,M4=M-s,M+s
    vs=np.linspace(v1*1.0005,v1*1.15,nv)
    vals=[]
    for v2 in vs:
        a=theta_shock(vw,v1,T,M1,v2); b=theta_shock(vw,v1,T,M4,v2)
        vals.append(np.nan if a is None or b is None else a-b)
    vals=np.array(vals); out=[]
    for i in range(len(vs)-1):
        if np.isfinite(vals[i]) and np.isfinite(vals[i+1]) and vals[i]*vals[i+1]<0:
            try:
                v=brentq(lambda x: (theta_shock(vw,v1,T,M1,x)-theta_shock(vw,v1,T,M4,x)),
                         vs[i],vs[i+1],xtol=1e-12)
            except Exception:
                continue
            a=theta_shock(vw,v1,T,M1,v); b=theta_shock(vw,v1,T,M4,v)
            rr=[r for r in hugoniot_roots(vw,v1,T,M1,v) if r['admissible']]
            out.append((v/v1, rr[0]['p2']/p1, a, 'expansion'))
    return vw.gamma(v1,T), out

if __name__=='__main__':
    rows=[]
    for cv in [50,47,45,43,42,41,40,39,38,37,36,35,34,33,32,31,30]:
        G,roots=find_exp(cv)
        for r in roots:
            rows.append((cv,G,r[0],r[1],r[2]))
            print(f"cv={cv} Gamma={G:.6f} v/v1={r[0]:.6f} p/p1={r[1]:.6f} theta={r[2]:.6f}", flush=True)
        if not roots: print(f"cv={cv} Gamma={G:.6f} no expansion root", flush=True)
    np.savetxt('../figures/W4c_gamma_scan.csv', np.array(rows,dtype=object), delimiter=',',
               header='cv_over_R,Gamma,v_over_v1,p_over_p1,theta', comments='', fmt='%s')
    print('saved',len(rows))
