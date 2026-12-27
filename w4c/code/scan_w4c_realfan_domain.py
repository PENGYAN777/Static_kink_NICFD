#!/usr/bin/env python3
import sys, numpy as np
sys.path.append('../../w2/general_eos/code'); sys.path.append('../../w3/code'); sys.path.append('../../w4b/code')
from find_w4b_realfan import make_eos, shock_rows, fan_rows
from find_w4b_intersections import seg_intersections
from validate_w4b_realfan import validate

CASES=[('D6',639.62,166.19),('D5',610.2620916152106,157.14204167296293)]
POINTS=[(1.5,0.2),(1.6,0.4),(1.6,0.42),(1.6,0.45),(1.7,0.55),(1.7,0.58)]
if __name__=='__main__':
    rows=[]
    for fluid,T,rho in CASES:
        eos=make_eos(fluid); v1=1/rho
        for M,s in POINTS:
            M1,M4=M-s,M+s
            scR=shock_rows(eos,v1,T,M1); fcR=fan_rows(eos,v1,T,M1)
            scL=shock_rows(eos,v1,T,M4); fcL=fan_rows(eos,v1,T,M4)
            print(fluid,M,s,'rows',len(scR),len(fcR),len(scL),len(fcL),flush=True)
            for rn,A,ln,B,kind in [('shock',scR,'shock',scL,'both'),('shock',scR,'fan',fcL,'shock_fan'),('fan',fcR,'shock',scL,'fan_shock'),('fan',fcR,'fan',fcL,'fan_fan')]:
                if kind=='both': continue
                hits=seg_intersections(A,B)
                for h in hits[:1]:
                    try:
                        r=validate(fluid,T,rho,M,s,kind,h[2]/v1,h[3]/v1)
                    except Exception as e:
                        print(' validate err',kind,e,flush=True); continue
                    if r is None: print(' validate none',kind,flush=True); continue
                    row=(fluid,M,s,kind,r['vR'],r['vL'],r['p'],r['theta'],r['cost'],r['lax'],r['phaseR'],r['phaseL'])
                    rows.append(row)
                    print(' ',kind,'vR,vL',round(r['vR'],6),round(r['vL'],6),'p',round(r['p'],6),'th',round(r['theta'],6),'cost',f"{r['cost']:.2e}",'lax',r['lax'],'ph',r['phaseR'],r['phaseL'],flush=True)
    if rows:
        np.savetxt('../figures/W4c_realfan_domain.csv',np.array(rows,dtype=object),delimiter=',',
                   header='fluid,M,s,kind,vR_over_v1,vL_over_v1,p_over_p1,theta,cost,lax,phaseR,phaseL',comments='',fmt='%s')
        print('saved',len(rows))
