#!/usr/bin/env python3
"""Validation benchmarks for the stability project.

1. Compressible KHI of the equal-state vortex sheet.
2. Static linear neutral curve of the kink matching problem.
"""
import numpy as np, csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import root

def growth_formula(M):
    x=np.sqrt(1+4*M*M)-(1+M*M)
    return np.sqrt(x) if x>=0 else np.nan

def dispersion_residual(omega,k,U1,U2,rho1,rho2,c1,c2):
    a=np.sqrt(k*k-(omega-k*U1)**2/c1**2+0j)
    b=np.sqrt(k*k-(omega-k*U2)**2/c2**2+0j)
    if a.real<0: a=-a
    if b.real<0: b=-b
    return rho1*(omega-k*U1)**2/a + rho2*(omega-k*U2)**2/b

def find_complex_root(M,k=1.0):
    U=M; c=1.0
    omega0=1j*growth_formula(M)
    def f(x):
        r=dispersion_residual(x[0]+1j*x[1],k,U,-U,1,1,c,c)
        return [r.real,r.imag]
    sol=root(f,[omega0.real,omega0.imag],tol=1e-12)
    return sol.x[0]+1j*sol.x[1], float(np.max(np.abs(sol.fun)))

def s_bif(M):
    return np.sqrt(M*M+1-np.sqrt(4*M*M+1))

if __name__=='__main__':
    rows=[]
    for M in np.linspace(0.1,1.6,61):
        g=growth_formula(M)
        # numerical root check is done at selected points below
        sb=s_bif(M) if M>=np.sqrt(2) else np.nan
        rows.append((M,g,sb))
    with open('data/linear_validation.csv','w',newline='') as f:
        w=csv.writer(f); w.writerow(['M','gamma_over_kc','s_bif']); w.writerows(rows)
    print('formula growth at selected M:')
    for M in [0.5,1.0,1.3,1.4142135623730951,1.5]:
        g=growth_formula(M); sb=s_bif(M) if M>=np.sqrt(2) else float('nan')
        print(M,g,sb)
    print('numerical dispersion roots:')
    for M in [0.5,1.0,1.3]:
        w,cost=find_complex_root(M); print(M,w,'residual',cost,'formula imag',growth_formula(M))
    # figure
    M=np.array([r[0] for r in rows]); g=np.array([r[1] for r in rows]); sb=np.array([r[2] for r in rows])
    fig,ax=plt.subplots(1,2,figsize=(9,3.6))
    ax[0].plot(M,g); ax[0].axvline(np.sqrt(2),ls='--',c='k'); ax[0].set_xlabel('M'); ax[0].set_ylabel(r'$\gamma/(kc)$'); ax[0].set_title('Compressible KHI growth')
    ax[1].plot(M,sb); ax[1].axvline(np.sqrt(2),ls='--',c='k'); ax[1].set_xlabel('M'); ax[1].set_ylabel(r'$s_{\rm bif}$'); ax[1].set_title('Static kink neutral curve')
    fig.tight_layout(); fig.savefig('figures/linear_validation.png',dpi=200); print('saved figure')
