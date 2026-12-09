from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent
x=pd.read_csv(root.parent/'results'/'main'/'ABC_MAPPO_validation_curves.csv')
scenarios=['terran5','protoss5','zerg5','terran10','protoss10','zerg10']
methods=['mappo','ucb_tr','thompson_tr','exp3_tr','abc_t','abc_tr','abc_tw_v2']
labels=['MAPPO','UCB-TR','Thompson-TR','EXP3-TR','ABC-T','ABC-TR','ABC-TW']
colors=['#555555','#8B76B5','#B65B63','#78909C','#2878B5','#D68C32','#32936F']
styles=['--',':','-.',(0,(3,1,1,1)),'-','-','-']
markers=['o','x','+','v','s','^','D']
assert len(x)==4200 and not x.duplicated(['scenario','seed','method','steps']).any()
assert set(x.method)==set(methods)
assert all(set(g.steps)==set(range(50000,500001,50000)) for _,g in x.groupby(['scenario','seed','method']))
assert (x.groupby(['scenario','method','steps']).size()==10).all()
assert np.allclose(x.win_rate,x.wins/x.n)
x['wr']=100*x.win_rate
rows=[]
for (s,m,seed),g in x.groupby(['scenario','method','seed']):
 g=g.sort_values('steps'); e=g[g.steps<=250000]
 rows.append([s,m,seed,np.trapz(g.wr,g.steps)/450000,np.trapz(g.mean_return,g.steps)/450000,np.trapz(e.wr,e.steps)/200000])
a=pd.DataFrame(rows,columns=['scenario','method','seed','wr_auc','return_auc','early_auc'])
for col in ['wr_auc','early_auc','return_auc']:
 print(col); print(a.groupby(['method','scenario'])[col].mean().unstack().reindex(index=methods,columns=scenarios).round(3).to_string())
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'axes.labelsize':10})
for metric,ylabel,filename in [('wr','Win rate (%)','learning_curves_win_rate')]:
 fig,axes=plt.subplots(2,3,figsize=(11,5.8),sharex=True,sharey='row')
 for i,(s,ax) in enumerate(zip(scenarios,axes.flat)):
  for m,l,c,ls,mk in zip(methods,labels,colors,styles,markers):
   g=x[(x.scenario==s)&(x.method==m)].groupby('steps')[metric].mean()
   ax.plot(g.index/1000,g.values,label=l,color=c,linestyle=ls,marker=mk,markersize=3.2,linewidth=1.5 if m.startswith('abc') else 1.15)
  ax.text(.02,.97,f'({chr(97+i)})',transform=ax.transAxes,ha='left',va='top',fontsize=10,fontweight='bold')
  ax.grid(axis='y',alpha=.19,linewidth=.6); ax.set_xlim(42,508); ax.set_xticks([50,150,250,350,500]); ax.tick_params(labelsize=8)
  if i%3==0: ax.set_ylabel(ylabel)
  if i>=3: ax.set_xlabel('Environment steps (k)')
  if metric=='wr': ax.set_ylim(bottom=0)
 handles,lab=axes[0,0].get_legend_handles_labels()
 fig.legend(handles,lab,loc='lower center',ncol=7,frameon=False,bbox_to_anchor=(.5,.008),fontsize=9,columnspacing=1.1,handletextpad=.45)
 fig.subplots_adjust(left=.08,right=.985,bottom=.16,top=.97,wspace=.16,hspace=.22)
 fig.savefig(root/(filename+'.pdf')); fig.savefig(root/(filename+'.png'),dpi=600); plt.close(fig)
