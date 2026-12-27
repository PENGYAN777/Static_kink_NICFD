#!/usr/bin/env python3
import sys, numpy as np
sys.path.append('.')
from arclength_w4b_fan_family import residual, tangent, correct
kind='fan_fan'; u=np.array([0.2,1.06343,1.06343]); t=tangent(kind,u)
if t[0]<0: t=-t
ds=0.007; rows=[]
for n in range(100):
    u_pred=u+ds*t
    if u_pred[0]<-0.489 or u_pred[0]>0.489 or u_pred[1]<0.601 or u_pred[1]>1.799 or u_pred[2]<0.601 or u_pred[2]>1.799: break
    sol=correct(kind,u_pred,t)
    if sol.cost>1e-9:
        ds*=0.5
        if ds<1e-6: break
        continue
    u=sol.x; t=tangent(kind,u,t)
    rows.append((u[0],u[1],u[2],sol.cost))
    if n%5==0: print('s',round(u[0],6),'vR',round(u[1],6),'cost',f'{sol.cost:.2e}', flush=True)
np.savetxt('../figures/W4b_arclength_fanfan_positive.csv', np.array(rows,dtype=object), delimiter=',', header='s,vR_over_v1,vL_over_v1,cost', comments='', fmt='%s')
print('saved',len(rows),'last',rows[-1] if rows else None)
