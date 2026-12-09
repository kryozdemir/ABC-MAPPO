import copy
import numpy as np
from fresh_training import require
BANDITS=('random_tr',)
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
        p=np.full(4,.25);i=int(self.rng.choice(4,p=p))
        t,k=self.sources[i];temps=np.ones((self.n,1),np.float32)
        if k==self.n:temps[:]=t
        else:temps[self.mask_rng.choice(self.n,k,replace=False)]=t
        self.pending=(i,None if p is None else float(p[i]))
        return dict(i=i,phase='episode_bandit',side='parent',t=t,k=k,temps=temps)
    def observe(self,control,reward):
        require(np.isfinite(reward) and self.pending is not None and control['i']==self.pending[0],'Invalid bandit feedback')
        i,prob=self.pending;x=float(np.clip(reward/SCALE,0.,1.));draw=None
        self.episode+=1;self.counts[i]+=1;self.sums[i]+=x
        self.events.append(dict(episode=self.episode,source=i,temperature=control['t'],selected_agents=control['k'],raw_return=float(reward),scaled_feedback=x,selection_probability=prob,ts_bernoulli=draw,source_count=self.counts[i],source_mean=self.sums[i]/self.counts[i]))
        self.pending=None
    def drain(self):e=self.events;self.events=[];return e
    def state(self):return copy.deepcopy(self.__dict__)
    def restore(self,state):self.__dict__.update(copy.deepcopy(state))
