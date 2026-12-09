from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
root=Path(__file__).resolve().parent
s=pd.read_csv(root.parent/'results'/'main'/'ABC_MAPPO_stability_bootstrap.csv')
scenarios=['terran5','protoss5','zerg5','terran10','protoss10','zerg10']
labels=['Terran 5v5','Protoss 5v5','Zerg 5v5','Terran 10v10','Protoss 10v10','Zerg 10v10']
methods=['abc_t','abc_tr','abc_tw']; names=['ABC-T','ABC-TR','ABC-TW']; colors=['#2878B5','#D68C32','#32936F']; marks=['o','s','^']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
fig,axs=plt.subplots(1,2,figsize=(9,4.6),sharey=True)
for ax,metric,xlabel in zip(axs,['win_rate','mean_return'],['Win rate SD difference (pp)','Episode return SD difference']):
    for i,sc in enumerate(scenarios):
        for j,m in enumerate(methods):
            r=s[(s.scenario==sc)&(s.metric==metric)&(s.method==m)].iloc[0]
            x=r.sd_difference; y=i+(j-1)*.22
            ax.errorbar(x,y,xerr=[[x-r.ci_low],[r.ci_high-x]],fmt=marks[j],color=colors[j],markersize=4,capsize=2,elinewidth=1.25)
    ax.axvline(0,color='#555555',ls='--',lw=1)
    ax.axhline(2.5,color='#dddddd',lw=.8)
    ax.set_xlabel(xlabel);ax.grid(axis='x',alpha=.17);ax.set_axisbelow(True)
    ax.set_yticks(range(6),labels);ax.set_ylim(5.5,-.5)
    ax.tick_params(axis='y',length=0)
fig.legend(handles=[Line2D([0],[0],color=c,marker=m,label=n,lw=1.2) for c,m,n in zip(colors,marks,names)],loc='upper center',ncol=3,frameon=False,bbox_to_anchor=(.55,.99))
fig.subplots_adjust(left=.16,right=.98,bottom=.13,top=.88,wspace=.17)
fig.savefig(root/'stability_confidence_intervals.pdf',bbox_inches='tight')
fig.savefig(root/'stability_confidence_intervals.png',dpi=600,bbox_inches='tight')
