import argparse,csv,json,math,random,sys,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT/'upstream'))
import gymnasium as gym
from algos.mappo import MAPPO
from buffers.rollout_storage import RolloutStorage
from utils.reward_normalization_new import StandardNormalizer,normalise_shared_reward
from standard_env import make_env,provenance,sha
from training_core import atomic,load,snapshot,restore_rng
from scheduler import Colony
FORMAT='ABC-TR-v1';SCENARIO='protoss_5_vs_5';METHODS=('mappo','abc_t','abc_tr')
def seed_all(s):random.seed(s);np.random.seed(s);torch.manual_seed(s)
def rng_state():return dict(torch_rng=torch.get_rng_state(),numpy_rng=np.random.get_state(),python_rng=random.getstate())
def restore_global(s):torch.set_rng_state(s['torch_rng']);np.random.set_state(s['numpy_rng']);random.setstate(s['python_rng'])
def append(path,rows):
    if not rows:return
    with path.open('a',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));
        if f.tell()==0:w.writeheader()
        w.writerows(rows)
def config(seed):
    c=json.loads((ROOT/'config.json').read_text());c['seed']=seed;return c
class Storage(RolloutStorage):
    def __init__(self,m):
        ob,st,ac=m.sp;super().__init__(m.args,m.info['n_agents'],ob,ac,st,'cpu');self.actor=m.agent.actor;self.as_critic_rnn=np.zeros_like(self.actor_rnn_states);self.temperatures=np.ones_like(self.action_log_probs)
    def get_critic_rnn(self,t=slice(None),*,replicate=False):return self.as_critic_rnn[t]
    def insert(self,*a,**kw):
        h=kw['critic_rnn_states'];super().insert(*a,**kw);self.as_critic_rnn[self.step]=h
    def after_update(self):self.as_critic_rnn[0]=self.as_critic_rnn[-1].copy();super().after_update()
    def get_minibatches_seq_first(self,*a,**kw):
        try:
            for batch in super().get_minibatches_seq_first(*a,**kw):
                self.actor.temperature=self.batch_temperature;yield batch
        finally:self.actor.temperature=None
class Model:
    def __init__(self,cfg,info,payload=None):
        self.args=SimpleNamespace(**cfg);self.info=info;self.cfg=cfg;assert info['n_agents']==cfg['n_agents'] and info['n_actions']==6+info['n_agents']
        ob=gym.spaces.Box(-np.inf,np.inf,shape=(info['obs_shape'],),dtype=np.float32);st=gym.spaces.Box(-np.inf,np.inf,shape=(info['state_shape'],),dtype=np.float32);ac=gym.spaces.Discrete(info['n_actions']);self.sp=(ob,st,ac)
        self.agent=MAPPO(self.args,ob,st,ac,torch.device('cpu'));actor=self.agent.actor;actor.temperature=None;original=actor.forward
        def forward(*args,**kw):
            z,h=original(*args,**kw);t=actor.temperature
            if t is None:return z,h
            if t.shape!=(len(z),1):raise ValueError('Temperature shape mismatch')
            return z/t,h
        actor.forward=forward;self.norm=StandardNormalizer(clip=None)
        if payload is not None:
            actor.load_state_dict(payload['actor'],strict=True);self.agent.critic.load_state_dict(payload['critic'],strict=True);self.agent.actor_optimizer.load_state_dict(payload['ao']);self.agent.critic_optimizer.load_state_dict(payload['co']);self.norm.load_state_dict(payload['reward_norm'])
    def payload(self):
        a=self.agent;return dict(actor=a.actor.state_dict(),critic=a.critic.state_dict(),ao=a.actor_optimizer.state_dict(),co=a.critic_optimizer.state_dict(),reward_norm=self.norm.state_dict())
    def hidden(self):return torch.zeros(self.info['n_agents'],self.args.rnn_layers,self.args.hidden_size)
class Trainer:
    def __init__(self,m,env,scheduler):
        self.m=m;self.env=env;self.s=scheduler;self.n=m.info['n_agents'];self.b=Storage(m);self.steps=0;self.ep_ret=0.;self.ep_len=0;self.control=None
        env.reset();self.b.obs[0,0],self.b.env_state[0,0],self.b.available_actions[0,0]=self.read();self.b.masks[0,0]=0.
    def read(self):return tuple(np.asarray(x,dtype=np.float32) for x in (self.env.get_obs(),self.env.get_state(),self.env.get_avail_actions()))
    def values(self,o,s,h,mask):return self.m.agent.get_values(torch.as_tensor(np.broadcast_to(s,(self.n,len(s))).copy()),torch.as_tensor(o),torch.ones(self.n,1),h,mask)
    def rollout(self,verify=False):
        m=self.m;b=self.b;agent=m.agent;n=self.n;rows=[];t0=time.perf_counter()
        for t in range(m.args.n_steps):
            if self.control is None:self.control=self.s.start()
            c=self.control;o=b.obs[t,0];s=b.env_state[t,0];avail=torch.from_numpy(b.available_actions[t,0]);mask=torch.from_numpy(b.masks[t,0]);ah=torch.from_numpy(b.actor_rnn_states[t,0]);ch=torch.from_numpy(b.as_critic_rnn[t,0]);ot=torch.from_numpy(o)
            b.temperatures[t,0]=c['temps'];agent.actor.temperature=torch.from_numpy(c['temps'])
            with torch.no_grad():a,lp,an=agent.actor.get_actions(ot,ah,mask,avail);v,cn=self.values(o,s,ch,mask)
            agent.actor.temperature=None
            r,done,inf=self.env.step(a.squeeze(-1).tolist());self.steps+=1;self.ep_ret+=float(r);self.ep_len+=1
            rew=normalise_shared_reward(np.full((1,n,1),r,dtype=np.float32),m.norm).copy();o2,s2,a2=self.read()
            if done:
                if inf.get('episode_limit',False):
                    vv,_=self.values(o2,s2,cn,torch.ones(n,1));rew[0]+=m.args.gamma*vv.numpy()
                rows.append(dict(env_steps=self.steps,episode=self.s.episode+1,source=c['i'],phase=c['phase'],side=c['side'],temperature=c['t'],selected_agents=c['k'],agent_temperatures=';'.join(map(str,c['temps'].ravel())),steps=self.ep_len,return_=self.ep_ret,win=int(inf.get('battle_won',False))))
                self.s.observe(c,self.ep_ret);self.control=None;self.ep_ret=0.;self.ep_len=0;self.env.reset();o2,s2,a2=self.read();an=torch.zeros_like(an);cn=torch.zeros_like(cn)
            b.insert(obs=o2[None],global_state=s2[None],actions=a.numpy()[None],action_log_probs=lp.numpy()[None],values=v.numpy()[None],rewards=rew,masks=np.full((1,n,1),0 if done else 1,dtype=np.float32),truncates=np.zeros((1,n,1),dtype=bool),actor_rnn_states=an.numpy()[None],critic_rnn_states=cn.numpy()[None],active_masks=np.ones((1,n,1),dtype=np.float32),available_actions=a2[None])
        nv,_=self.values(b.obs[-1,0],b.env_state[-1,0],torch.from_numpy(b.as_critic_rnn[-1,0]),torch.from_numpy(b.masks[-1,0]));b.compute_returns_and_advantages(nv.numpy()[None],m.args.gamma,m.args.gae_lambda,m.args.use_gae);cs=time.perf_counter()-t0
        if verify:
            rs=rng_state()
            with torch.no_grad():
                for batch in b.get_minibatches_seq_first(1,m.args.data_chunk_length):
                    o,s,ah,ch,a,v,ret,mask,active,lp,adv,avail=batch;v2,lp2,_=agent.evaluate_actions(s,o,a,avail,mask,active,ah,ch)
                    torch.testing.assert_close(lp,lp2,atol=5e-5,rtol=5e-5);torch.testing.assert_close(v,v2,atol=5e-5,rtol=5e-5)
            restore_global(rs);print('PASS_PPO_LOGPROB_VALUE_REPLAY',flush=True)
        t0=time.perf_counter()
        if getattr(self,'before_update',None) is not None:self.before_update(rows,self.steps)
        stats=agent.train(b);us=time.perf_counter()-t0
        if not all(math.isfinite(float(x)) for x in stats.values()):raise RuntimeError('Nonfinite PPO statistics')
        b.after_update();return rows,stats,cs,us
@torch.no_grad()
def evaluate(m,seed,n,factory):
    rs=rng_state();env=None;rows=[];actor=m.agent.actor
    try:
        seed_all(seed);env,_=factory(SCENARIO,seed);assert env.get_env_info()==m.info;actor.temperature=None
        for e in range(n):
            env.reset();h=m.hidden();ret=0.;done=False;mask=torch.zeros(m.info['n_agents'],1)
            for t in range(m.info['episode_limit']):
                o=torch.as_tensor(np.asarray(env.get_obs()),dtype=torch.float32);av=torch.as_tensor(np.asarray(env.get_avail_actions()),dtype=torch.float32);a,_,h=actor.get_actions(o,h,mask,av,deterministic=True);mask.fill_(1.)
                r,done,inf=env.step(a.squeeze(-1).tolist());ret+=float(r)
                if done:break
            if not done:raise RuntimeError('Incomplete evaluation episode')
            rows.append(dict(episode=e+1,win=int(inf.get('battle_won',False)),return_=ret,steps=t+1))
        return rows
    finally:
        if env is not None:env.close()
        restore_global(rs)
def metrics(rows):return dict(n=len(rows),wins=sum(r['win'] for r in rows),win_rate=float(np.mean([r['win'] for r in rows])),mean_return=float(np.mean([r['return_'] for r in rows])),eval_steps=sum(r['steps'] for r in rows))
def save(path,m,env,trainer,method,source_steps,train_seed):
    atomic(path,dict(format=FORMAT,method=method,config=m.cfg,info=m.info,source_steps=source_steps,steps=trainer.steps,train_seed=train_seed,model=m.payload(),capability_rng=snapshot(env),colony=trainer.s.state(),partial_episode_steps=trainer.ep_len,**rng_state()))
def arm(a,method,out,factory,source=None,resume=None):
    out.mkdir(parents=True,exist_ok=False);cfg=config(a.seed) if source is None and resume is None else (source or resume)['config'];seed=a.seed if a.mode=='pretrain' else a.seed+1000000
    if len({seed,a.val_seed,a.test_seed})!=3:raise ValueError('Distinct train/validation/test seeds required')
    if resume is not None and (resume['method']!=method or resume['train_seed']!=seed or resume['format']!=FORMAT):raise ValueError('Resume mismatch')
    p=resume or source;seed_all(seed);env=None;t0=time.perf_counter()
    try:
        env,_=factory(SCENARIO,seed);info=env.get_env_info();assert info['n_agents']==cfg['n_agents'] and info['n_actions']==6+info['n_agents']
        if p is not None and p['info']!=info:raise ValueError('Checkpoint/environment mismatch')
        m=Model(cfg,info,p['model'] if p else None);s=Colony(method,info['n_agents'],seed+271,a.samples,a.scout_limit);start=resume['steps'] if resume else 0;source_steps=resume['source_steps'] if resume else (source['steps'] if source else 0)
        if resume:
            if resume['colony']['samples']!=a.samples or resume['colony']['limit']!=a.scout_limit:raise ValueError('Scheduler mismatch')
            s.restore(resume['colony']);restore_rng(env,resume['capability_rng']);restore_global(resume)
        else:seed_all(seed)
        b=Trainer(m,env,s);b.steps=start
        if a.steps<=start or any(x%cfg['n_steps'] for x in (start,a.steps,a.eval_every)):raise ValueError('Budget and eval interval must be multiples of rollout length')
        (out/'experiment.json').write_text(json.dumps(dict(args=vars(a),method=method,config=cfg,info=info,source_steps=source_steps,train_seed=seed,source_sha256=sha(a.source) if a.source else None,resume_sha256=sha(a.resume) if a.resume else None,resume_partial_episode_steps=resume['partial_episode_steps'] if resume else 0,environment=provenance(SCENARIO)),indent=2))
        val_steps=0
        while b.steps<a.steps:
            rows,stats,cs,us=b.rollout(verify=b.steps==start);append(out/'train.csv',rows);append(out/'operators.csv',s.drain());append(out/'updates.csv',[dict(steps=b.steps,collect_seconds=cs,update_seconds=us,**stats)])
            if b.steps%10000==0 or b.steps==a.steps:
                save(out/'latest.pt',m,env,b,method,source_steps,seed);print(f'{method} {b.steps}/{a.steps} | episodes {s.episode} | actor loss {stats["actor_loss"]:.4f}',flush=True)
            if b.steps%a.eval_every==0 or b.steps==a.steps:
                er=evaluate(m,a.val_seed,a.eval_episodes,factory);r=metrics(er);val_steps+=r['eval_steps'];append(out/'validation.csv',[dict(training_steps=b.steps,**x) for x in er]);append(out/'metrics.csv',[dict(steps=b.steps,**r)]);save(out/f'checkpoint_{b.steps}.pt',m,env,b,method,source_steps,seed);print(f'VALID {method} {b.steps}: WR {r["win_rate"]:.3f}, return {r["mean_return"]:.3f}',flush=True)
        er=evaluate(m,a.test_seed,a.test_episodes,factory);append(out/'test.csv',er);r=metrics(er);report=dict(method=method,source_steps=source_steps,ppo_steps=b.steps,segment_steps=b.steps-start,search_steps=0,validation_steps=val_steps,**r,elapsed_seconds=time.perf_counter()-t0,source_episode_counts=str(s.counts));(out/'report.json').write_text(json.dumps(report,indent=2));print('FINAL',json.dumps(report),flush=True);return report
    finally:
        if env is not None:env.close()
