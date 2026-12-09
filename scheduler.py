import numpy as np
import copy
class Colony:
    def __init__(self,method,n,seed,samples=8,limit=5):
        self.method=method;self.n=n;self.rng=np.random.default_rng(seed);self.samples=samples;self.limit=limit
        self.sources=[(.7,n),(1.,n),(1.4,n),(1.8,n)] if method=='abc_t' else [(.7,max(1,round(.4*n))),(1.,n),(1.4,max(1,round(.6*n))),(1.8,n)]
        self.fit=[None]*4;self.trials=[0]*4;self.queue=[('warmup',i) for i in range(4)];self.job=None;self.phase='warmup';self.cycle=0;self.events=[];self.episode=0;self.counts=[0]*4
    def mutate(self,i):
        old=self.sources[i]
        for _ in range(50):
            k=int(self.rng.choice([j for j in range(4) if j!=i]));d=int(self.rng.integers(1 if self.method=='abc_t' else 2));phi=self.rng.uniform(-1,1);t,c=old
            if d==0:
                x=np.log(t);t=float(np.exp(np.clip(x+phi*(x-np.log(self.sources[k][0])),np.log(.5),np.log(2.))))
                if abs(t-old[0])<.015:continue
            else:
                c=int(np.clip(round(c+phi*(c-self.sources[k][1])),1,self.n))
                if c==old[1]:continue
            return t,c
        return float(np.clip(old[0]+(.05 if old[0]<1.95 else -.05),.5,2.)),old[1]
    def choose_source(self):
        f=np.asarray(self.fit,dtype=float);w=f-min(0.,float(f.min()))+1e-6;p=.85*w/w.sum()+.15/4;return int(self.rng.choice(4,p=p))
    def new_job(self):
        if not self.queue:
            if self.phase in ('warmup','scout'):
                self.cycle+=1;self.phase='employed';self.queue=[('employed',i) for i in (0,2,3)]
            elif self.phase=='employed':self.phase='onlooker';self.queue=[('onlooker',None)]*4
            else:
                self.phase='scout';self.queue=[('scout',i) for i in (0,2,3) if self.trials[i]>=self.limit]
                if not self.queue:return self.new_job()
        phase,i=self.queue.pop(0)
        if i is None:i=self.choose_source()
        old=self.sources[i];candidate=None
        if phase=='scout':candidate=(float(np.exp(self.rng.uniform(np.log(.5),np.log(2.)))),self.n if self.method=='abc_t' else int(self.rng.integers(1,self.n+1)))
        elif phase in ('employed','onlooker') and i!=1:candidate=self.mutate(i)
        order=['parent']*self.samples if candidate is None else (['parent','candidate'] if self.rng.integers(2)==0 else ['candidate','parent'])*self.samples
        if phase=='scout':order=['candidate']*self.samples
        self.job=dict(phase=phase,i=i,old=old,candidate=candidate,order=order,results={'parent':[],'candidate':[]})
    def start(self):
        if self.method=='mappo':return dict(i=1,phase='standard',side='parent',t=1.,k=self.n,temps=np.ones((self.n,1),np.float32))
        if self.job is None:self.new_job()
        j=self.job;side=j['order'][sum(map(len,j['results'].values()))];t,k=j['old'] if side=='parent' else j['candidate'];temps=np.ones((self.n,1),np.float32)
        if k==self.n:temps[:]=t
        else:temps[self.rng.choice(self.n,k,replace=False)]=t
        return dict(i=j['i'],phase=j['phase'],side=side,t=t,k=k,temps=temps)
    def observe(self,control,reward):
        if not np.isfinite(reward):raise ValueError('Nonfinite return')
        self.episode+=1;self.counts[control['i']]+=1
        if self.method=='mappo':return
        j=self.job;i=j['i'];j['results'][control['side']].append(float(reward))
        if sum(map(len,j['results'].values()))<len(j['order']):return
        p,c=(j['results'][s] for s in ('parent','candidate'));pm=float(np.mean(p)) if p else None;cm=float(np.mean(c)) if c else None;accepted=None
        if j['phase']=='scout' or (c and cm>pm):
            self.sources[i]=j['candidate'];self.trials[i]=0;self.fit[i]=cm;accepted=True
        else:
            if c:self.trials[i]+=1;accepted=False
            for r in p:self.fit[i]=r if self.fit[i] is None else .9*self.fit[i]+.1*r
        self.events.append(dict(cycle=self.cycle,phase=j['phase'],source=i,episode=self.episode,parent_t=j['old'][0],parent_k=j['old'][1],candidate_t=j['candidate'][0] if c else None,candidate_k=j['candidate'][1] if c else None,parent_n=len(p),candidate_n=len(c),parent_return=pm,candidate_return=cm,accepted=accepted,fitness=self.fit[i],trial=self.trials[i]));self.job=None
    def drain(self):e=self.events;self.events=[];return e
    def state(self):return copy.deepcopy(self.__dict__)
    def restore(self,state):self.__dict__.update(copy.deepcopy(state))
