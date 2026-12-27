#!/usr/bin/env python3
import sys, numpy as np
sys.path.append("../../w2/general_eos/code"); sys.path.append("../../w3/code"); sys.path.append(".")
from scipy.optimize import least_squares
from eos_models import VdW
from general_waves import hugoniot_roots, fan_state
from find_w4b_compound import turning_point, left_compound_curve, right_shock_curve, vw, v1, T, p1

M=1.5; s=0.2
tp=turning_point(M+s)
print('tp',tp)
def left_state(vL):
    rr=[r for r in hugoniot_roots(vw,tp['v'],tp['T'],tp['M'],vL) if r['admissible']]
    return rr[0] if len(rr)==1 else None
def right_state(vR):
    rr=[r for r in hugoniot_roots(vw,v1,T,M-s,vR) if r['admissible']]
    return rr[0] if len(rr)==1 else None
# 2D refine vL,vR
def res(x):
    a=left_state(x[0]); b=right_state(x[1])
    if a is None or b is None: return np.array([1e3,1e3])
    return np.array([a['p2']-b['p2'], (tp['theta']+a['theta'])-b['theta']])
sol=least_squares(res,[0.74141*v1,0.74147*v1],bounds=([tp['v']*0.6]*2,[tp['v']*0.99]*2),xtol=1e-13,ftol=1e-13,gtol=1e-13,max_nfev=200)
vL,vR=sol.x; a=left_state(vL); b=right_state(vR)
print('vL',vL/v1,'vR',vR/v1,'cost',sol.cost,'p/p1',a['p2']/p1,'theta',tp['theta']+a['theta'])
# Lax checks
a1=vw.a(v1,T); at=vw.a(tp['v'],tp['T'])
print('left shock Mn',a['un1']/at,'->',a['un2']/vw.a(a['v2'],a['T2']),'ds',a['ds'])
print('right shock Mn',b['un1']/a1,'->',b['un2']/vw.a(b['v2'],b['T2']),'ds',b['ds'])
# fan to tp PM sign range
fs=fan_state(vw,v1,T,M+s,tp['v'])
print('fan tp',fs['PM_min'],fs['PM_max'],fs['M3'])
