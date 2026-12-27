#!/usr/bin/env python3
import sys, numpy as np
sys.path.append("../../w2/general_eos/code"); sys.path.append("../../w3/code"); sys.path.append("../../w4b/code")
from eos_models import VdW
from general_waves import hugoniot_roots

def path_gamma(cv, s, v2_ratio, n=160):
    vw=VdW(cv=cv); T=1.01*vw.Tc; v1=1.2*vw.vc; p1=vw.p(v1,T)
    v2=v1*v2_ratio
    vs=np.linspace(v1*1.001, v2, n)
    gmin=1e9; gmax=-1e9; vals=[]
    for v in vs:
        rr=[r for r in hugoniot_roots(vw,v1,T,1.5,v) if r['admissible']]
        if len(rr)!=1: continue
        r=rr[0]; g=vw.gamma(r['v2'],r['T2'])
        vals.append(g); gmin=min(gmin,g); gmax=max(gmax,g)
    return gmin,gmax,len(vals)

if __name__=='__main__':
    d=np.genfromtxt('../figures/W4c_gamma_scan.csv',delimiter=',',names=True,dtype=None,encoding='utf-8')
    rows=[]
    for row in d:
        s=float(row['s']); cv=float(row['cv_over_R']); G=float(row['Gamma_upstream']); v=float(row['v_over_v1'])
        gmin,gmax,n=path_gamma(cv,s,v)
        rows.append((s,cv,G,gmin,gmax,n))
        print(f"s={s} cv={cv} Gup={G:.4f} Gmin={gmin:.4f} Gmax={gmax:.4f} n={n}", flush=True)
    np.savetxt('../figures/W4c_gamma_path.csv',np.array(rows,dtype=object),delimiter=',',
               header='s,cv_over_R,Gamma_upstream,Gamma_min_path,Gamma_max_path,n',comments='',fmt='%s')
