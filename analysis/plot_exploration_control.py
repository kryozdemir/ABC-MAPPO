from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
root=Path(__file__).resolve().parent
x=pd.read_csv(root.parent/'results'/'main'/'ABC_MAPPO_mechanism_seedwise.csv')
w=pd.read_csv(root.parent/'results'/'main'/'ABC_MAPPO_mechanism_training_windows.csv')
assert len(x)==160 and len(w)==800
assert not w.duplicated(['scenario','seed','method','end_step']).any()
assert w.groupby(['scenario','seed','method']).size().eq(5).all()
g=w.groupby(['method','end_step']).mean(numeric_only=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
fig,axs=plt.subplots(1,3,figsize=(10.1,3.15),layout='constrained')
blue,orange,green='#2878B5','#D68C32','#32936F'
def draw(ax,method,col,label,color,marker,ls='-'):
 d=g.loc[method];ax.plot(d.index/1000,d[col],label=label,color=color,marker=marker,linestyle=ls,linewidth=1.7,markersize=4.5)
draw(axs[0],'abc_t','temperature','ABC-T',blue,'s');draw(axs[0],'abc_tr','temperature','ABC-TR',orange,'^','--');axs[0].axhline(1,color='#777777',linestyle=':',linewidth=1);axs[0].set_ylabel('Mean temperature');axs[0].set_ylim(.8,1.12);axs[0].legend(frameon=False,fontsize=9,loc='lower right')
draw(axs[1],'abc_tw_v2','delay','Delay',green,'D');draw(axs[1],'abc_tw_v2','duration','Duration','#555555','o','--');axs[1].set_ylabel('Environment steps');axs[1].set_ylim(4,10);axs[1].legend(frameon=False,fontsize=9,loc='lower right')
draw(axs[2],'abc_tw_v2','intervention','ABC-TW',green,'D');axs[2].set_ylabel('Intervention fraction (%)');axs[2].set_ylim(0,12)
for i,ax in enumerate(axs):
 ax.set(xlabel='Training interval (k steps)',xticks=[100,200,300,400,500],xlim=(75,525));ax.grid(axis='y',alpha=.18);ax.text(.015,.97,f'({chr(97+i)})',transform=ax.transAxes,va='top',fontweight='bold')
fig.savefig(root/'exploration_control.pdf');fig.savefig(root/'exploration_control.png',dpi=600);fig.savefig(root/'exploration_control_preview.png',dpi=140);plt.close(fig)
