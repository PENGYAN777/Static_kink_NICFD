import csv, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# equal-state compressible vortex-sheet growth
M=np.linspace(0,1.41421356237,400)
g=np.sqrt(np.maximum(0,np.sqrt(1+4*M*M)-(1+M*M)))
rows=[]
# lower-s data from contact_scan_s
for r in csv.DictReader(open('../stability/data/contact_scan_s.csv')):
    s=float(r['s']); rows.append((s,float(r['V2']),float(r['V3']),float(r['c2']),float(r['c3'])))
# high-s data from stable_window
for r in csv.DictReader(open('../stability/data/stable_window.csv')):
    if abs(float(r['M'])-1.5)<1e-9:
        s=float(r['s']); rows.append((s,float(r['V2']),float(r['V3']),float(r['a_d']),float(r['a_d'])))
# deduplicate and add s=0 from the symmetric contact value
d={round(s,4):(s,V1,V2,c1,c2) for s,V1,V2,c1,c2 in rows}
d[0.0]=(0.0,64.718,64.718,48.015,48.015)
data=sorted(d.values())
s=np.array([q[0] for q in data]); mc=np.array([(q[1]+q[2])/(q[3]+q[4]) for q in data])
fig,ax=plt.subplots(1,2,figsize=(9.2,3.7))
ax[0].plot(M,g,color='tab:blue',lw=1.8)
ax[0].axvline(np.sqrt(2),ls='--',c='k',lw=1)
ax[0].set_xlabel(r'$M_{\rm contact}$'); ax[0].set_ylabel(r'$\gamma/(k a)$')
ax[0].set_title('(a) equal-state contact KHI')
ax[0].set_xlim(0,1.5); ax[0].set_ylim(0,0.6); ax[0].grid(alpha=.3)
ax[1].plot(s,mc,'o-',color='tab:red',lw=1.5,ms=4)
ax[1].axhline(np.sqrt(2),ls='--',c='k',lw=1)
ax[1].axvline(0.214,ls=':',c='k',lw=1)
ax[1].set_xlabel('$s$'); ax[1].set_ylabel(r'$M_{\rm contact}$')
ax[1].set_title('(b) D6 both-rarefaction, $M=1.5$')
ax[1].set_xlim(-0.005,0.29); ax[1].set_ylim(1.33,1.49); ax[1].grid(alpha=.3)
fig.tight_layout(); fig.savefig('figures/fig9_contact_mechanism.png',dpi=220)
print('saved',len(data))
