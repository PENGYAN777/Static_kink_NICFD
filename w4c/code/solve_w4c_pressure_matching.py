#!/usr/bin/env python3
import sys, numpy as np, sympy as sp
from scipy.optimize import least_squares
sys.path.append('../../w2/general_eos/code')
from eos_models import VdW, CoolPropEOS
M,G,L=sp.symbols('M Gamma Lambda',positive=True)
C1=sp.sqrt(M**2-1)/M**2
C2=C1*(1/M**2+G/2*(M**2-2)/(M**2-1))
C3s=(-G**2*M**8 + 12*G*M**6 - 28*G*M**4 + 16*G*M**2 + 4*L*M**8 - 12*L*M**6 + 8*L*M**4 + 8*M**4 - 16*M**2 + 8)/(8*M**6*(M**2-1)**sp.Rational(3,2))
C3s=sp.simplify(C3s-C1**3/3)
C1pm=-sp.sqrt(M**2-1)/M**2
C2pm=(-G*M**4/2+G*M**2-M**2+1)/(M**4*sp.sqrt(M**2-1))
C3pm=(G**2*M**8 -10*G*M**6+22*G*M**4-12*G*M**2 -3*L*M**8+9*L*M**6-6*L*M**4+2*M**6-12*M**4+18*M**2-8)/(6*M**6*(M**2-1)**sp.Rational(3,2))
C1f=-C1pm; C2f=-C2pm; C3f=-C3pm
FUN=[sp.lambdify((M,G,L),e,'numpy') for e in [C1,C2,C3s,C1f,C2f,C3f]]

def theta(Mv,x,typ,Gv,Ls,Lf):
    if typ=='s': return FUN[0](Mv,Gv,Ls)*x+FUN[1](Mv,Gv,Ls)*x*x+FUN[2](Mv,Gv,Ls)*x*x*x
    return FUN[3](Mv,Gv,Lf)*x+FUN[4](Mv,Gv,Lf)*x*x+FUN[5](Mv,Gv,Lf)*x*x*x

def ppoly(x,Gv,L):
    return x+Gv*x*x+L*x*x*x

def solve_pressure(kind,M=1.5,s=0.2,Gv=-0.5042812497441176,Ls=0.9957816589725142,Lf=0.9981091108944101,guess=None):
    tr,tl={'shock_fan':('s','f'),'fan_shock':('f','s'),'fan_fan':('f','f')}[kind]
    Ltr=Ls if tr=='s' else Lf; Ltl=Ls if tl=='s' else Lf
    def res(z):
        xR,xL=z
        return np.array([ppoly(xR,Gv,Ltr)-ppoly(xL,Gv,Ltl),
                         theta(M-s,xR,tr,Gv,Ls,Lf)-theta(M+s,xL,tl,Gv,Ls,Lf)])
    sol=least_squares(res,guess,xtol=1e-13,ftol=1e-13,gtol=1e-13)
    xR,xL=sol.x
    return xR,xL,sol.cost,res(sol.x)

if __name__=='__main__':
    for kind,guess in [('shock_fan',(-0.0653,-0.0653)),('fan_shock',(-0.0628,-0.0628)),('fan_fan',(-0.0634,-0.0634))]:
        xR,xL,cost,r=solve_pressure(kind,guess=guess)
        print(kind,'xR,xL',xR,xL,'cost',cost,'res',r)
