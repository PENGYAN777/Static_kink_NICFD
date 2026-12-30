import csv, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sqrt2=np.sqrt(2)
# D6 both
d6b=[r for r in csv.DictReader(open('../stability/data/stable_window.csv')) if abs(float(r['M'])-1.5)<1e-9]
# D5 both
d5b=[r for r in csv.DictReader(open('../stability/data/d5_phase_M1.5.csv')) if r['kind']=='both-rarefaction']
# compound
d6c=list(csv.DictReader(open('../stability/data/compound_high_s_contact.csv')))
d5c=list(csv.DictReader(open('../stability/data/d5_compound_high_s.csv')))
fig,ax=plt.subplots(1,2,figsize=(10,3.9))
# panel a direct
ax[0].plot([float(r['s']) for r in d6b],[float(r['Mcontact']) for r in d6b],'o-',color='tab:red',label='D6 both-rarefaction')
ax[0].plot([float(r['s']) for r in d5b],[float(r['Mcontact']) for r in d5b],'s--',color='tab:blue',label='D5 both-rarefaction')
ax[0].axhline(sqrt2,ls='--',c='k',lw=1)
ax[0].axvline(0.214,ls=':',c='k',lw=1)
ax[0].set_xlabel('$s$'); ax[0].set_ylabel(r'$M_{\rm contact}$')
ax[0].set_title('(a) direct branches, $M=1.5$')
ax[0].set_xlim(0.17,0.29); ax[0].set_ylim(1.38,1.49); ax[0].grid(alpha=.3); ax[0].legend(fontsize=8)
# panel b compound
ax[1].plot([float(r['s']) for r in d6c],[(float(r['V2'])+float(r['V3']))/(float(r['c2'])+float(r['c3'])) for r in d6c],'o-',color='tab:red',label='D6 compound')
ax[1].plot([float(r['s']) for r in d5c],[float(r['Mcontact']) for r in d5c],'s--',color='tab:blue',label='D5 compound')
ax[1].axhline(sqrt2,ls='--',c='k',lw=1)
ax[1].set_xlabel('$s$'); ax[1].set_ylabel(r'$M_{\rm contact}$')
ax[1].set_title('(b) compound branch, $M=1.5$')
ax[1].set_xlim(0.26,0.40); ax[1].set_ylim(1.25,1.75); ax[1].grid(alpha=.3); ax[1].legend(fontsize=8)
# mark representative high-s states
ax[0].plot([0.28,0.28],[1.4784,1.4784],'*',color='k',ms=11,zorder=5)
ax[1].plot([0.38,0.39],[1.578,1.715],'*',color='k',ms=11,zorder=5)
fig.tight_layout(); fig.savefig('figures/fig10_phase_windows.png',dpi=220)
print('saved')
