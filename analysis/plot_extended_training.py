from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent
x=pd.read_csv(root.parent/'results'/'additional'/'ABC_MAPPO_extended_tests.csv')
methods=['mappo','abc_t','abc_tw_v2']
x=x[x.method.isin(methods)]
assert len(x)==36 and not x.duplicated(['seed','method','steps']).any()
assert (x.groupby(['method','steps']).size()==3).all()
assert (x.n==500).all() and np.allclose(x.wr,100*x.wins/x.n)
g=x.groupby(['method','steps'])[['wr','ret']].agg(['mean','std'])
print(g.to_string())
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(figsize=(7,3.9))
for m,l,c,ls,mk in zip(methods,['MAPPO','ABC-T','ABC-TW'],['#555555','#2878B5','#32936F'],['--','-','-.'],['o','s','D']):
 d=g.loc[m]; t=d.index.to_numpy()/1e6; y=d[('wr','mean')].to_numpy(); sd=d[('wr','std')].to_numpy()
 ax.plot(t,y,label=l,color=c,linestyle=ls,marker=mk,linewidth=1.8,markersize=5)
 ax.fill_between(t,y-sd,y+sd,color=c,alpha=.10,linewidth=0)
ax.set(xlabel='Environment steps (million)',ylabel='Win rate (%)',xticks=[.5,1,1.5,2],ylim=(0,25),xlim=(.44,2.06))
ax.grid(axis='y',alpha=.2); ax.legend(frameon=False,loc='upper left',ncol=3);fig.tight_layout()
fig.savefig(root/'extended_training_wr.pdf');fig.savefig(root/'extended_training_wr.png',dpi=600);plt.close(fig)
