#!/usr/bin/env python3
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
Mc=np.sqrt(2)
data={
'vdW':(np.array([1.415,1.4155,1.4157,1.4159,1.416,1.4162,1.4165,1.417]),
       np.array([-0.00055207,-0.00090261,-0.00104263,-0.00118253,-0.00125244,-0.00139217,-0.00160156,-0.00194998])),
'D6':(np.array([1.4145,1.415,1.4155,1.416,1.417,1.418,1.42]),
      np.array([-0.00027694,-0.00076212,-0.00124727,-0.00173237,-0.00270249,-0.0036725,-0.00561235])),
'D5':(np.array([1.4145,1.416,1.418,1.42,1.43,1.44,1.45]),
      np.array([-0.00034165,-0.00213714,-0.00453042,-0.00692314,-0.01888626,-0.03086851,-0.04289503]))
}
G={'vdW':-0.5042812497441176,'D6':-0.2286274148633729,'D5':-0.09061568242088414}
colors={'vdW':'tab:blue','D6':'tab:red','D5':'tab:green'}
fig,ax=plt.subplots(figsize=(6.4,4.2))
rows=[]
for name,(M,th) in data.items():
    d=M-Mc; sel=d<=0.005; slope=np.polyfit(d[sel],th[sel],1)[0]; pred=np.sqrt(2)/(2*G[name]-1)
    rows.append((name,G[name],pred,slope,(slope-pred)/pred))
    ax.plot(d,th,'o',ms=4,color=colors[name],label=name)
    xx=np.linspace(0,max(d),50); ax.plot(xx,pred*xx,'-',color=colors[name],lw=1)
ax.set_xlabel(r'$M-M_c$'); ax.set_ylabel(r'$\theta$'); ax.set_title('W4c onset normal form: numerical vs predicted slope')
ax.grid(alpha=0.3); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig('../figures/W4c_onset_scaling.png',dpi=200)
np.savetxt('../figures/W4c_onset_validation.csv',np.array(rows,dtype=object),delimiter=',',
           header='fluid,Gamma,predicted_dtheta_dM,numerical_linear_slope,relative_error',comments='',fmt='%s')
for r in rows: print(r)
