#!/usr/bin/env python3
import sys, numpy as np
sys.path.append('.')
from arclength_w4b_fan_family import residual, tangent, correct
kind_list=[('shock_fan',[0.2,1.06527,1.06527]),('fan_shock',[0.2,1.06282,1.06282])]
def trace_dir(kind,u0,direction):
    u=np.array(u0); t=tangent(kind,u)
    if (t[0]<0) == (direction>0): t=-t   # make t[0] same sign as direction
    ds=0.008; rows=[]
    for n in range(90):
        u_pred=u+ds*t
        if u_pred[0]<-0.489 or u_pred[0]>0.489 or u_pred[1]<0.601 or u_pred[1]>1.799 or u_pred[2]<0.601 or u_pred[2]>1.799: break
        sol=correct(kind,u_pred,t)
        if sol.cost>1e-9:
            ds*=0.5
            if ds<1e-6: break
            continue
        u=sol.x; t=tangent(kind,u,t)
        rows.append((kind,u[0],u[1],u[2],sol.cost))
        if n%10==0: print(kind,'dir',direction,'s',round(u[0],6),'vR',round(u[1],6),'cost',f'{sol.cost:.1e}', flush=True)
    return rows
if __name__=='__main__':
    rows=[]
    for kind,u0 in kind_list:
        print('===',kind, flush=True)
        for d in [1,-1]:
            rows+=trace_dir(kind,u0,d)
    np.savetxt('../figures/W4b_arclength_shockfan_fanshock.csv', np.array(rows,dtype=object), delimiter=',', header='kind,s,vR_over_v1,vL_over_v1,cost', comments='', fmt='%s')
    print('saved',len(rows))
