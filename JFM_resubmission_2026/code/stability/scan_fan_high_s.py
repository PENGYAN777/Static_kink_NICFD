#!/usr/bin/env python3
import sys, time, numpy as np, csv
sys.path.append('../compound/code'); sys.path.append('code')
from fast_waves import E, hugoniot_roots_fast
from general_waves import fan_state
from find_w4b_intersections import seg_intersections
from contact_khi_general import growth

T=641.3993929793198; RHO=170.44724504671282; eos=E('D6'); v1=1/RHO

def shock_rows(M,n=140):
    rows=[]
    for v in np.linspace(v1*1.001,v1*1.16,n):
        try: rr=[r for r in hugoniot_roots_fast(eos,v1,T,M,v) if r['admissible']]
        except Exception: continue
        if len(rr)==1:
            r=rr[0]; rows.append((v,r['p2'],r['theta']))
    return np.array(rows) if rows else np.empty((0,3))

def fan_rows(M,n=160):
    rows=[]
    for v in np.linspace(v1*1.001,v1*1.16,n):
        r=fan_state(eos,v1,T,M,v,n=101)
        if r is not None and r['PM_min']*r['PM_max']>0:
            rows.append((v,r['p3'],r['theta']))
    return np.array(rows) if rows else np.empty((0,3))

def run(M,s):
    scR=shock_rows(M-s); fcR=fan_rows(M-s); scL=shock_rows(M+s); fcL=fan_rows(M+s)
    out=[]
    for rn,A in [('shock',scR),('fan',fcR)]:
        for ln,B in [('shock',scL),('fan',fcL)]:
            if len(A)<2 or len(B)<2: continue
            hits=seg_intersections(A,B)
            for h in hits:
                vR,vL=h[2],h[3]
                # states
                if rn=='shock':
                    rr=[r for r in hugoniot_roots_fast(eos,v1,T,M-s,vR) if r['admissible']]
                    if len(rr)!=1: continue
                    r=rr[0]; Vr=np.hypot(r['un2'],r['ut']); rho_r=1/r['v2']; cr=eos.a(r['v2'],r['T2'])
                else:
                    r=fan_state(eos,v1,T,M-s,vR,n=201)
                    if r is None: continue
                    Vr=r['V3']; rho_r=1/vR; cr=eos.a(vR,r['T3'])
                if ln=='shock':
                    ll=[r for r in hugoniot_roots_fast(eos,v1,T,M+s,vL) if r['admissible']]
                    if len(ll)!=1: continue
                    l=ll[0]; Vl=np.hypot(l['un2'],l['ut']); rho_l=1/l['v2']; cl=eos.a(l['v2'],l['T2'])
                else:
                    l=fan_state(eos,v1,T,M+s,vL,n=201)
                    if l is None: continue
                    Vl=l['V3']; rho_l=1/vL; cl=eos.a(vL,l['T3'])
                w,resid,ok=growth(Vr,-Vl,rho_r,rho_l,cr,cl)
                out.append(dict(M=M,s=s,kind=rn+'+'+ln,theta=float(h[0]),p_over_p1=float(h[1]/eos.p(v1,T)),vR=float(vR/v1),vL=float(vL/v1),Vr=float(Vr),Vl=float(Vl),rho_r=float(rho_r),rho_l=float(rho_l),cr=float(cr),cl=float(cl),omega_re=float(w.real),gamma=float(w.imag),resid=float(resid),ok=bool(ok)))
    return out

if __name__=='__main__':
    allrows=[]
    for M,s in [(1.5,0.20),(1.6,0.40),(1.7,0.55),(1.6,0.44),(1.7,0.58)]:
        t=time.time(); rows=run(M,s); allrows+=rows
        print('=== M,s',M,s,'time',round(time.time()-t,1))
        for r in rows: print(r['kind'],'gamma',r['gamma'],'Vr,Vl',r['Vr'],r['Vl'],'rho',r['rho_r'],r['rho_l'],'c',r['cr'],r['cl'])
    if allrows:
        with open('data/fan_high_s_contact.csv','w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(allrows[0].keys())); w.writeheader(); w.writerows(allrows)
