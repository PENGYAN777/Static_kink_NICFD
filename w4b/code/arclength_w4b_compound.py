#!/usr/bin/env python3
import sys, numpy as np
sys.path.append("../../w2/general_eos/code"); sys.path.append("../../w3/code"); sys.path.append(".")
from scipy.optimize import least_squares
from eos_models import VdW
from general_waves import hugoniot_roots
from find_w4b_compound import turning_point
from validate_w4b_compound import M, v1, T, p1, vw

def state(s,vL,vR):
    tp=turning_point(M+s)
    if tp is None: return None
    a=[r for r in hugoniot_roots(vw,tp['v'],tp['T'],tp['M'],vL) if r['admissible']]
    b=[r for r in hugoniot_roots(vw,v1,T,M-s,vR) if r['admissible']]
    if len(a)!=1 or len(b)!=1: return None
    a=a[0]; b=b[0]
    return lambda: np.array([a['p2']-b['p2'], (tp['theta']+a['theta'])-b['theta']])

def residual(u):
    r=state(u[0],v1*u[1],v1*u[2])
    if r is None: return np.array([1e3,1e3])
    return r()
def jacobian(u,du=1e-5):
    J=np.zeros((2,3)); r0=residual(u)
    for j in range(3):
        up=u.copy(); up[j]+=du; J[:,j]=(residual(up)-r0)/du
    return J
def tangent(u,prev=None):
    J=jacobian(u); _,_,Vt=np.linalg.svd(J); t=Vt[-1]; t=t/np.linalg.norm(t)
    if prev is not None and np.dot(t,prev)<0: t=-t
    return t
def correct(u_pred,t):
    def fun(x): return np.concatenate([residual(x),[np.dot(t,x-u_pred)]])
    return least_squares(fun,u_pred,bounds=([-0.49,0.55,0.55],[0.49,1.15,1.15]),xtol=1e-12,ftol=1e-12,gtol=1e-12,max_nfev=200)

if __name__=='__main__':
    u0=np.array([0.2,0.74138,0.74143]); rows=[]
    for direction in [1,-1]:
        u=u0.copy(); t=tangent(u)
        if direction==-1: t=-t
        ds=0.005
        for n in range(80):
            u_pred=u+ds*t
            if u_pred[0]<-0.489 or u_pred[0]>0.489 or u_pred[1]<0.551 or u_pred[1]>1.149 or u_pred[2]<0.551 or u_pred[2]>1.149: break
            sol=correct(u_pred,t)
            if sol.cost>1e-9:
                ds*=0.5
                if ds<1e-6: break
                continue
            u=sol.x; t=tangent(u,t); rows.append((u[0],u[1],u[2],sol.cost))
            if n%5==0: print('s',round(u[0],6),'vL',round(u[1],6),'vR',round(u[2],6),'cost',f'{sol.cost:.1e}', flush=True)
    np.savetxt('../figures/W4b_arclength_compound.csv', np.array(rows,dtype=object), delimiter=',', header='s,vL_over_v1,vR_over_v1,cost', comments='', fmt='%s')
    print('saved',len(rows),'last',rows[-1] if rows else None)
