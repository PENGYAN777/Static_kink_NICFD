#!/usr/bin/env python3
import sys, numpy as np
sys.path.append("../../w2/general_eos/code"); sys.path.append("../../w3/code"); sys.path.append(".")
from scipy.optimize import least_squares
from validate_w4b_fan_2d_wide import shock, fan, v1, p1

def state(M,kind,s,vR,vL):
    M1,M4=M-s,M+s
    if kind=='shock_fan': a=shock(M1,vR); b=fan(M4,vL)
    elif kind=='fan_shock': a=fan(M1,vR); b=shock(M4,vL)
    else: a=fan(M1,vR); b=fan(M4,vL)
    if a is None or b is None: return None
    if kind=='shock_fan': fans=[b]
    elif kind=='fan_shock': fans=[a]
    else: fans=[a,b]
    if any((f['PM_min']*f['PM_max']<=0 or f['M3']<=1) for f in fans): return None
    pa=a['p2'] if 'p2' in a else a['p3']; pb=b['p2'] if 'p2' in b else b['p3']
    return lambda: np.array([pa-pb,a['theta']-b['theta']])

def residual(M,kind,u):
    r=state(M,kind,u[0],v1*u[1],v1*u[2])
    return np.array([1e3,1e3]) if r is None else r()
def jacobian(M,kind,u,du=1e-5):
    J=np.zeros((2,3)); r0=residual(M,kind,u)
    for j in range(3):
        up=u.copy(); up[j]+=du; J[:,j]=(residual(M,kind,up)-r0)/du
    return J
def tangent(M,kind,u,prev=None):
    J=jacobian(M,kind,u); _,_,Vt=np.linalg.svd(J); t=Vt[-1]; t/=np.linalg.norm(t)
    if prev is not None and np.dot(t,prev)<0: t=-t
    return t
def correct(M,kind,u_pred,t):
    def fun(x): return np.concatenate([residual(M,kind,x),[np.dot(t,x-u_pred)]])
    return least_squares(fun,u_pred,bounds=([-0.49,0.4,0.4],[0.49,1.9,1.9]),xtol=1e-12,ftol=1e-12,gtol=1e-12,max_nfev=250)

def trace(M,kind,u0):
    rows=[]
    for direction in [1,-1]:
        u=np.array(u0); t=tangent(M,kind,u)
        if direction==-1: t=-t
        ds=0.008
        for n in range(90):
            u_pred=u+ds*t
            if u_pred[0]<-0.489 or u_pred[0]>0.489 or u_pred[1]<0.401 or u_pred[1]>1.899 or u_pred[2]<0.401 or u_pred[2]>1.899: break
            sol=correct(M,kind,u_pred,t)
            if sol.cost>1e-9:
                ds*=0.5
                if ds<1e-6: break
                continue
            u=sol.x; t=tangent(M,kind,u,t); rows.append((M,kind,u[0],u[1],u[2],sol.cost))
            if n%10==0: print(M,kind,'dir',direction,'s',round(u[0],6),'vR',round(u[1],6),'cost',f'{sol.cost:.1e}', flush=True)
    return rows

if __name__=='__main__':
    rows=[]
    for M,u0 in [(1.6,(0.2,1.19795,1.19795)),(1.7,(0.2,1.35077,1.35077))]:
        print('=== M',M, flush=True)
        rows+=trace(M,'fan_fan',u0)
    np.savetxt('../figures/W4b_arclength_fanfan_M.csv', np.array(rows,dtype=object), delimiter=',', header='M,kind,s,vR_over_v1,vL_over_v1,cost', comments='', fmt='%s')
    print('saved',len(rows))
