import copy
import numpy as np
from fresh_training import require
BANDITS=('ucb_tr','thompson_tr','exp3_tr')
SCALE=20.; GAMMA=.2
def arms(n):return ((.7,max(1,round(.4*n))),(1.,n),(1.4,max(1,round(.6*n))),(1.8,n))

class EpisodeBandit:
    def __init__(self,method,n,seed,samples=8,limit=5):
        require(method in BANDITS and n in (5,10),'Invalid bandit setup')
        self.method,self.n,self.samples,self.limit=method,n,samples,limit
        self.sources=list(arms(n))
        self.rng,self.mask_rng,self.feedback_rng=[np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3)]
        self.counts=[0]*4;self.sums=np.zeros(4);self.a=np.ones(4);self.b=np.ones(4)
        self.logw=np.zeros(4);self.events=[];self.episode=0;self.pending=None
    def start(self):
        require(self.pending is None,'Unfinished episode')
        p=None
        if self.method=='ucb_tr':
            unseen=[j for j,c in enumerate(self.counts) if c==0]
            if unseen:i=int(self.rng.choice(unseen))
            else:
                counts=np.asarray(self.counts,dtype=float)
                score=self.sums/counts+np.sqrt(2*np.log(self.episode)/counts)
                i=int(self.rng.choice(np.flatnonzero(score==score.max())))
        elif self.method=='thompson_tr':i=int(np.argmax(self.rng.beta(self.a,self.b)))
        else:
            w=np.exp(self.logw-self.logw.max());p=(1-GAMMA)*w/w.sum()+GAMMA/4
            i=int(self.rng.choice(4,p=p))
        t,k=self.sources[i];temps=np.ones((self.n,1),np.float32)
        if k==self.n:temps[:]=t
        else:temps[self.mask_rng.choice(self.n,k,replace=False)]=t
        self.pending=(i,None if p is None else float(p[i]))
        return dict(i=i,phase='episode_bandit',side='parent',t=t,k=k,temps=temps)
    def observe(self,control,reward):
        require(np.isfinite(reward) and self.pending is not None and control['i']==self.pending[0],'Invalid bandit feedback')
        i,prob=self.pending;x=float(np.clip(reward/SCALE,0.,1.));draw=None
        self.episode+=1;self.counts[i]+=1;self.sums[i]+=x
        if self.method=='thompson_tr':
            draw=int(self.feedback_rng.random()<x);self.a[i]+=draw;self.b[i]+=1-draw
        if self.method=='exp3_tr':
            self.logw[i]+=(GAMMA/4)*x/prob;self.logw-=self.logw.max()
        self.events.append(dict(episode=self.episode,source=i,temperature=control['t'],selected_agents=control['k'],raw_return=float(reward),scaled_feedback=x,selection_probability=prob,ts_bernoulli=draw,source_count=self.counts[i],source_mean=self.sums[i]/self.counts[i]))
        self.pending=None
    def drain(self):e=self.events;self.events=[];return e
    def state(self):return copy.deepcopy(self.__dict__)
    def restore(self,state):self.__dict__.update(copy.deepcopy(state))
