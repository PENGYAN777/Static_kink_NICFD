#!/usr/bin/env python3
"""Local KHI dispersion relation for a contact discontinuity with general density/sound speeds."""
import numpy as np
from scipy.optimize import root

def alpha(omega,k,U,rho,c):
    a=np.sqrt(k*k-(omega-k*U)**2/c**2+0j)
    if a.real<0: a=-a
    return a

def disp(omega,k,U1,U2,rho1,rho2,c1,c2):
    return rho1*(omega-k*U1)**2/alpha(omega,k,U1,rho1,c1) + rho2*(omega-k*U2)**2/alpha(omega,k,U2,rho2,c2)

def growth(U1,U2,rho1,rho2,c1,c2,k=1.0,guess=None):
    if guess is None:
        # incompressible-like guess, plus a small compressible correction
        Ubar=0.5*(U1+U2)
        dU=0.5*abs(U1-U2)
        c=0.5*(c1+c2)
        M=dU/c
        if M<=1/np.sqrt(2):
            g=dU
        else:
            g=dU*np.sqrt(max(0,1-M*M))
        guess=Ubar+1j*g
    def f(x):
        w=x[0]+1j*x[1]
        d=disp(w,k,U1,U2,rho1,rho2,c1,c2)
        return [d.real,d.imag]
    sol=root(f,[guess.real,guess.imag],tol=1e-10)
    w=sol.x[0]+1j*sol.x[1]
    return w,float(np.max(np.abs(sol.fun))),sol.success

if __name__=='__main__':
    # test equal D6 contact values at s=0.2
    U1=54.58128188313516; U2=69.57515757291328; rho=153.88143913920277; c=44.21711030549081
    w,res,ok=growth(U1,U2,rho,rho,c,c)
    print('omega',w,'growth',w.imag,'res',res,'ok',ok)
    print('equal formula',np.sqrt(max(0,np.sqrt(1+4*((U2-U1)/(2*c))**2)-(1+((U2-U1)/(2*c))**2)))*c)
