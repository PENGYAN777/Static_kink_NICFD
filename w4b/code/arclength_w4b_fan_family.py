#!/usr/bin/env python3
import sys, numpy as np
sys.path.append("../../w2/general_eos/code"); sys.path.append("../../w3/code"); sys.path.append(".")
from scipy.optimize import least_squares
from validate_w4b_fan_2d_wide import shock, fan, v1, p1

M=1.5

def state(kind,s,vR,vL):
    M1,M4=M-s,M+s
    if kind=='shock_fan':
        a=shock(M1,vR); b=fan(M4,vL)
    elif kind=='fan_shock':
        a=fan(M1,vR); b=shock(M4,vL)
    else:
        a=fan(M1,vR); b=fan(M4,vL)
    if a is None or b is None: return None
    # fan admissibility
    if kind=='shock_fan':
        fans=[b]
    elif kind=='fan_shock':
        fans=[a]
    else:
        fans=[a,b]
    if any((f['PM_min']*f['PM_max']<=0 or f['M3']<=1) for f in fans): return None
    pa=a['p2'] if 'p2' in a else a['p3']
    pb=b['p2'] if 'p2' in b else b['p3']
    return lambda: np.array([pa-pb,a['theta']-b['theta']])

def residual(kind,u):
    s,vR,vL=u
    r=state(kind,s,v1*vR,v1*vL)
    if r is None: return np.array([1e3,1e3])
    return r()

def jacobian(kind,u,du=1e-5):
    J=np.zeros((2,3))
    r0=residual(kind,u)
    for j in range(3):
        up=u.copy(); up[j]+=du
        J[:,j]=(residual(kind,up)-r0)/du
    return J

def tangent(kind,u,prev=None):
    J=jacobian(kind,u)
    _,_,Vt=np.linalg.svd(J)
    t=Vt[-1]
    # normalize in u-space
    t=t/np.linalg.norm(t)
    if prev is not None and np.dot(t,prev)<0: t=-t
    return t

def correct(kind,u_pred,t):
    def fun(x):
        return np.concatenate([residual(kind,x), [np.dot(t,x-u_pred)]])
    sol=least_squares(fun,u_pred,bounds=([-0.49,0.60,0.60],[0.49,1.8,1.8]),xtol=1e-13,ftol=1e-13,gtol=1e-13,max_nfev=200)
    return sol

def trace(kind,u0,steps=120,ds=0.007):
    u=np.array(u0); t=tangent(kind,u)
    rows=[]; rows.append((kind,u[0],u[1],u[2],*residual(kind,u),0.0))
    for direction in [1,-1]:
        u=np.array(u0); t=tangent(kind,u); 
        if direction==-1: t=-t
        for n in range(steps):
            u_pred=u+ds*t
            if u_pred[0]<-0.489 or u_pred[0]>0.489 or u_pred[1]<0.601 or u_pred[1]>1.799 or u_pred[2]<0.601 or u_pred[2]>1.799:
                break
            sol=correct(kind,u_pred,t)
            if sol.cost>1e-9:
                ds*=0.5
                if ds<1e-5: break
                continue
            u_new=sol.x; t=tangent(kind,u_new,t); u=u_new
            rows.append((kind,u[0],u[1],u[2],*residual(kind,u),sol.cost))
            print(f"{kind} dir={direction} s={u[0]:.6f} vR={u[1]:.6f} vL={u[2]:.6f} F={residual(kind,u)[0]:.2e},{residual(kind,u)[1]:.2e} cost={sol.cost:.2e}", flush=True)
    return rows

if __name__=='__main__':
    starts={'fan_fan':(0.2,1.06343,1.06343)}
    allrows=[]
    for kind,u0 in starts.items():
        print('=== orient',kind, flush=True)
        allrows+=trace(kind,u0)
    np.savetxt("../figures/W4b_arclength_fan_family.csv", np.array(allrows,dtype=object), delimiter=",",
               header="kind,s,vR_over_v1,vL_over_v1,F0,F1,cost", comments="", fmt="%s")
    print('saved',len(allrows))
