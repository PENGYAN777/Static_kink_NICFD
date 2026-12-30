#!/usr/bin/env python3
import sys, numpy as np, csv
sys.path.append('../compound/code'); sys.path.append('code')
from fast_waves import E, hugoniot_roots_fast
from compound_real import E as E2, left_curve, right_curve
from find_w4b_intersections import seg_intersections
from scipy.optimize import least_squares
from contact_khi_general import growth

T=641.3993929793198; RHO=170.44724504671282; M=1.5; eos=E('D6'); v1=1/RHO

def solve_compound(s, seed=None):
    tp,L=left_curve(E2('D6'),v1,T,M+s)
    R=right_curve(E2('D6'),v1,T,M-s)
    if tp is None or L is None or R is None: return None
    hits=seg_intersections(L[:,[0,1,2]],R[:,[0,1,2]])
    if not hits: return None
    h=hits[0]
    def root(Min,v):
        rr=[r for r in hugoniot_roots_fast(eos,v1,T,Min,v) if r['admissible']]
        return rr[0] if len(rr)==1 else None
    def res(x):
        a=[r for r in hugoniot_roots_fast(eos,tp['v'],tp['T'],tp['M'],x[0]) if r['admissible']]
        b=root(M-s,x[1])
        if not a or b is None: return np.array([1e3,1e3])
        a=a[0]
        return np.array([a['p2']-b['p2'],(tp['theta']+a['theta'])-b['theta']])
    sol=least_squares(res,[h[2],h[3]],xtol=1e-13,ftol=1e-13,gtol=1e-13,max_nfev=200)
    a=[r for r in hugoniot_roots_fast(eos,tp['v'],tp['T'],tp['M'],sol.x[0]) if r['admissible']][0]
    b=root(M-s,sol.x[1])
    return tp,a,b,sol

rows=[]
for s in [0.28,0.30,0.32,0.34,0.36,0.38]:
    sol=solve_compound(s)
    if sol is None: print('s',s,'no'); continue
    tp,a,b,sol=sol
    V2=np.hypot(a['un2'],a['ut']); V3=np.hypot(b['un2'],b['ut'])
    rho2=1/a['v2']; rho3=1/b['v2']; c2=eos.a(a['v2'],a['T2']); c3=eos.a(b['v2'],b['T2'])
    mc=(V2+V3)/2
    # general KHI with opposite streams; use local Mach of each
    w,resid,ok=growth(V3,-V2,rho3,rho2,c3,c2)
    rows.append((s,float(V2),float(V3),float(rho2),float(rho3),float(c2),float(c3),float(mc),float(w.imag),float(sol.cost)))
    print('s',s,'V2,V3',V2,V3,'rho',rho2,rho3,'c',c2,c3,'Mcontact',mc,'gamma',w.imag,'cost',sol.cost)
with open('data/compound_high_s_contact.csv','w',newline='') as f:
    w=csv.writer(f); w.writerow(['s','V2','V3','rho2','rho3','c2','c3','Mcontact_avg','gamma_imag','cost']); w.writerows(rows)
