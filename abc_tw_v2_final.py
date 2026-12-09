import argparse, json, math, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import main
import fresh_training as fresh
from native_monitor import NativeTransitionMonitor, read_rows, equal_tree
from scheduler import Colony
from standard_env import SCENARIOS
from scenario import select_scenario
from main import rng_state, restore_global
from utils.reward_normalization_new import normalise_shared_reward

METHOD='abc_tw_v2'
TEMP=.7
ANCHOR=(0,0,0)
INITIAL=((0,0,12),ANCHOR,(1,0,12),(1,8,12))
require=fresh.require

class TemporalColony(Colony):
    def __init__(self,method,n,seed,samples=8,limit=5):
        require(method==METHOD and n in (5,10),'Only approved 5v5/10v10')
        super().__init__('abc_tr',n,seed,samples,limit)
        self.method=method; self.sources=list(INITIAL); self.k=2 if n==5 else 4
        self.total_agent_steps=0; self.intervened_agent_steps=0; self.active_window_steps=0; self.total_steps=0
    def mutate(self,i):
        old=self.sources[i]
        for _ in range(50):
            peer=self.sources[int(self.rng.choice([j for j in range(4) if j!=i]))]
            d=int(self.rng.integers(3)); phi=self.rng.uniform(-1,1); v=list(old)
            if d==0: v[0]=1-v[0]
            elif d==1: v[1]=int(np.clip(round(v[1]+phi*(v[1]-peer[1])),0,24))
            else: v[2]=int(np.clip(round(v[2]+phi*(v[2]-peer[2])),4,12))
            if tuple(v)!=old:return tuple(v)
        return (1-old[0],old[1],old[2])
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
        if phase=='scout':candidate=(int(self.rng.integers(2)),int(self.rng.integers(25)),int(self.rng.integers(4,13)))
        elif phase in ('employed','onlooker') and i!=1:candidate=self.mutate(i)
        order=['parent']*self.samples if candidate is None else (['parent','candidate'] if self.rng.integers(2)==0 else ['candidate','parent'])*self.samples
        if phase=='scout':order=['candidate']*self.samples
        self.job=dict(phase=phase,i=i,old=old,candidate=candidate,order=order,results={'parent':[],'candidate':[]})
    def start(self):
        if self.job is None:self.new_job()
        j=self.job;side=j['order'][sum(map(len,j['results'].values()))];p,s,d=j['old'] if side=='parent' else j['candidate']
        ids=tuple(sorted(map(int,self.rng.choice(self.n,self.k,replace=False)))) if d else ()
        return dict(i=j['i'],phase=j['phase'],side=side,t=TEMP if d else 1.,k=len(ids),trigger=p,delay=s,duration=d,ids=ids,contact_step=None,active_steps=0,agent_steps=0,alive_agent_steps=0,first_active_step=None,temps=np.ones((self.n,1),np.float32))
    def observe(self,control,reward):
        require(np.isfinite(reward),'Nonfinite return')
        self.episode+=1;self.counts[control['i']]+=1
        j=self.job;i=j['i'];j['results'][control['side']].append(float(reward))
        if sum(map(len,j['results'].values()))<len(j['order']):return
        p,c=(j['results'][s] for s in ('parent','candidate'));pm=float(np.mean(p)) if p else None;cm=float(np.mean(c)) if c else None;accepted=None
        if j['phase']=='scout' or (c and cm>pm):
            self.sources[i]=j['candidate'];self.trials[i]=0;self.fit[i]=cm;accepted=True
        else:
            if c:self.trials[i]+=1;accepted=False
            for r in p:self.fit[i]=r if self.fit[i] is None else .9*self.fit[i]+.1*r
        old=j['old'];new=j['candidate'] if c else (None,None,None)
        self.events.append(dict(cycle=self.cycle,phase=j['phase'],source=i,episode=self.episode,parent_trigger=old[0],parent_delay=old[1],parent_duration=old[2],candidate_trigger=new[0],candidate_delay=new[1],candidate_duration=new[2],parent_n=len(p),candidate_n=len(c),parent_return=pm,candidate_return=cm,accepted=accepted,fitness=self.fit[i],trial=self.trials[i]));self.job=None
    def step_temperature(self,c,step,avail,attack_rows=None):
        a=np.asarray(avail,dtype=bool)
        require(a.shape==(self.n,6+self.n),'Unexpected action mask')

        alive=a[:,1:].any(axis=1)
        if attack_rows is None:attack_rows=np.ones(self.n,dtype=bool)
        attack_rows=np.asarray(attack_rows,dtype=bool)
        require(attack_rows.shape==(self.n,),'Invalid attack row mask')
        if c['contact_step'] is None and a[alive & attack_rows,6:].any():c['contact_step']=step
        origin=0 if c['trigger']==0 else c['contact_step']
        active=bool(c['duration'] and origin is not None and origin+c['delay']<=step<origin+c['delay']+c['duration'])
        temps=np.ones((self.n,1),np.float32)
        if active:
            for i in c['ids']:
                if alive[i]:temps[i,0]=TEMP
            c['active_steps']+=1
            if c['first_active_step'] is None:c['first_active_step']=step
        count=int(np.count_nonzero(temps!=1));c['agent_steps']+=count;c['alive_agent_steps']+=int(alive.sum())
        self.total_steps+=1;self.total_agent_steps+=int(alive.sum());self.intervened_agent_steps+=count;self.active_window_steps+=int(active)
        c['temps']=temps
        return temps

def enemy_attack_rows(env,n,scenario):


    if not scenario.startswith('terran_'):return None
    inner=env._wrapped.env if isinstance(env,NativeTransitionMonitor) else env.env
    units=inner.agents
    require(set(units)==set(range(n)), 'Unexpected Terran agent slots')
    med=int(inner.medivac_id)
    require(med>0,'Uninitialized Medivac ID; inspect installed SMACv2')
    return np.asarray([int(units[i].unit_type)!=med for i in range(n)],dtype=bool)

class TemporalTrainer(main.Trainer):
    def rollout(self,verify=False):
        m=self.m;b=self.b;agent=m.agent;n=self.n;rows=[];t0=time.perf_counter()
        for t in range(m.args.n_steps):
            if self.control is None:self.control=self.s.start()
            c=self.control;o=b.obs[t,0];s=b.env_state[t,0];avail=torch.from_numpy(b.available_actions[t,0]);mask=torch.from_numpy(b.masks[t,0]);ah=torch.from_numpy(b.actor_rnn_states[t,0]);ch=torch.from_numpy(b.as_critic_rnn[t,0]);ot=torch.from_numpy(o)
            temps=self.s.step_temperature(c,self.ep_len,avail.numpy(),enemy_attack_rows(self.env,n,main.SCENARIO));b.temperatures[t,0]=temps;agent.actor.temperature=torch.from_numpy(temps)
            with torch.no_grad():a,lp,an=agent.actor.get_actions(ot,ah,mask,avail);v,cn=self.values(o,s,ch,mask)
            agent.actor.temperature=None
            r,done,inf=self.env.step(a.squeeze(-1).tolist());self.steps+=1;self.ep_ret+=float(r);self.ep_len+=1
            rew=normalise_shared_reward(np.full((1,n,1),r,dtype=np.float32),m.norm).copy();o2,s2,a2=self.read()
            if done:
                if inf.get('episode_limit',False):
                    vv,_=self.values(o2,s2,cn,torch.ones(n,1));rew[0]+=m.args.gamma*vv.numpy()
                rows.append(dict(env_steps=self.steps,episode=self.s.episode+1,source=c['i'],phase=c['phase'],side=c['side'],temperature=c['t'],selected_agents=c['k'],selected_ids=';'.join(map(str,c['ids'])),trigger=c['trigger'],delay=c['delay'],duration=c['duration'],contact_step=c['contact_step'],first_active_step=c['first_active_step'],active_window_steps=c['active_steps'],intervened_agent_steps=c['agent_steps'],alive_agent_steps=c['alive_agent_steps'],steps=self.ep_len,return_=self.ep_ret,win=int(inf.get('battle_won',False))))
                self.s.observe(c,self.ep_ret);self.control=None;self.ep_ret=0.;self.ep_len=0;self.env.reset();o2,s2,a2=self.read();an=torch.zeros_like(an);cn=torch.zeros_like(cn)
            b.insert(obs=o2[None],global_state=s2[None],actions=a.numpy()[None],action_log_probs=lp.numpy()[None],values=v.numpy()[None],rewards=rew,masks=np.full((1,n,1),0 if done else 1,dtype=np.float32),truncates=np.zeros((1,n,1),dtype=bool),actor_rnn_states=an.numpy()[None],critic_rnn_states=cn.numpy()[None],active_masks=np.ones((1,n,1),dtype=np.float32),available_actions=a2[None])
        nv,_=self.values(b.obs[-1,0],b.env_state[-1,0],torch.from_numpy(b.as_critic_rnn[-1,0]),torch.from_numpy(b.masks[-1,0]));b.compute_returns_and_advantages(nv.numpy()[None],m.args.gamma,m.args.gae_lambda,m.args.use_gae);cs=time.perf_counter()-t0
        if verify or self.steps==2*m.args.n_steps or (not getattr(self,'verified_intervention',False) and np.any(b.temperatures!=1)):
            rs=rng_state()
            with torch.no_grad():
                for batch in b.get_minibatches_seq_first(1,m.args.data_chunk_length):
                    o,s,ah,ch,a,v,ret,mask,active,lp,adv,avail=batch;v2,lp2,_=agent.evaluate_actions(s,o,a,avail,mask,active,ah,ch)
                    torch.testing.assert_close(lp,lp2,atol=5e-5,rtol=5e-5);torch.testing.assert_close(v,v2,atol=5e-5,rtol=5e-5)
            restore_global(rs);self.verified_intervention=getattr(self,'verified_intervention',False) or bool(np.any(b.temperatures!=1));print('PASS_PPO_LOGPROB_VALUE_REPLAY',flush=True)
        t0=time.perf_counter();stats=agent.train(b);us=time.perf_counter()-t0
        if not all(math.isfinite(float(x)) for x in stats.values()):raise RuntimeError('Nonfinite PPO statistics')
        b.after_update();return rows,stats,cs,us

def run(args, factory=main.make_env):
    root=Path(args.out);out=root/METHOD
    require(args.scenario in SCENARIOS and main.SCENARIO==args.scenario,'Call select_scenario first')
    n=int(args.scenario.split('_')[1]);k=2 if n==5 else 4
    require(args.steps>=400 and args.steps%400==0 and args.every>0 and args.every%400==0 and min(args.val_n,args.test_n)>0,'Invalid budget')
    require(args.seed>0 and args.seed not in (32001,54001),'Invalid seed')
    root.mkdir(parents=True,exist_ok=False)
    design=dict(method=METHOD,scenario=args.scenario,seed=args.seed,steps=args.steps,every=args.every,val_n=args.val_n,test_n=args.test_n,temperature=TEMP,k=k,agent_ratio=.4,contact_rule='enemy attack available; Terran heal rows excluded',initial_sources=INITIAL,trigger={'0':'episode start','1':'first available enemy attack'},delay_bounds=[0,24],duration_bounds=[4,12],anchor=ANCHOR,dead_agent='skip; no replacement',fitness='native mean episode return, original ABC rules',samples=8,scout_limit=5,validation_seed=32001,test_seed=54001,evaluation='original deterministic MAPPO, T=1',resume=False)
    (root/'design.json').write_text(json.dumps(design,indent=2))
    orig_trainer,orig_colony,orig_model=main.Trainer,main.Colony,main.Model
    counts=dict(train=0,validation=0,test=0);aborts=counts.copy()
    race=args.scenario.split('_')[0];reference=main.ROOT/'runs'/f'{race}{n}_s{args.seed}_500k'/'mappo'/'initial.pt'
    reference_status='not_present'
    def make(scenario,seed):
        require(seed in (args.seed,32001,54001),'Unexpected seed')
        role='train' if seed==args.seed else ('validation' if seed==32001 else 'test')
        env,caps=factory(scenario,seed);counts[role]+=1
        return NativeTransitionMonitor(env,out/'native_aborts.jsonl',seed,role,aborts),caps
    def model(cfg,info,payload=None):
        require(payload is None,'Fresh only');m=orig_model(cfg,info,None);p=m.payload()
        require(not p['ao']['state'] and not p['co']['state'] and p['reward_norm']['count']==0,'Nonfresh initialization')
        state=dict(model=p,config=cfg,info=info,**main.rng_state())
        nonlocal reference_status
        if reference.is_file():
            require(equal_tree(state,main.load(reference)),'MAPPO initial model/RNG mismatch: '+str(reference))
            reference_status='exact_match';print('PASS_MATCHED_MAPPO_INITIAL',flush=True)
        main.atomic(out/'initial.pt',state);return m
    a=SimpleNamespace(mode='pretrain',source=None,resume=None,out=str(root),seed=args.seed,threads=args.threads,steps=args.steps,eval_every=args.every,eval_episodes=args.val_n,test_episodes=args.test_n,val_seed=32001,test_seed=54001,samples=8,scout_limit=5,arms=[METHOD])
    main.Trainer,main.Colony,main.Model=TemporalTrainer,TemporalColony,model
    try:report=main.arm(a,METHOD,out,make,source=None,resume=None)
    finally:main.Trainer,main.Colony,main.Model=orig_trainer,orig_colony,orig_model
    require(report['ppo_steps']==args.steps and report['source_steps']==0 and report['search_steps']==0 and report['n']==args.test_n,'Budget mismatch')
    require(counts==dict(train=1,validation=math.ceil(args.steps/args.every),test=1),'Environment count mismatch')
    require(not aborts['validation'] and not aborts['test'],'Evaluation abort; pilot invalid')
    cp=main.load(out/f'checkpoint_{args.steps}.pt');initial=main.load(out/'initial.pt');s=cp['colony']
    require(cp['model']['reward_norm']['count']==args.steps and len(read_rows(out/'updates.csv'))==args.steps//400,'PPO count mismatch')
    require(not equal_tree(initial['model']['actor'],cp['model']['actor']),'Actor unchanged')
    require(s['total_steps']==args.steps and s['intervened_agent_steps']>0 and s['sources'][1]==ANCHOR,'Window not exercised or anchor drift')
    require(s['intervened_agent_steps']<=k*s['active_window_steps']<=k*args.steps,'Intervention accounting mismatch')
    rows=read_rows(out/'train.csv')
    for r in rows:
        require(int(r['intervened_agent_steps'])<=int(r['selected_agents'])*int(r['active_window_steps'])<=k*int(r['steps']),'Invalid window log')
        if int(r['source'])==1:require(int(r['intervened_agent_steps'])==0,'Anchor intervened')
    audit=dict(initial_mappo_reference=reference_status,native_aborts=aborts,environment_counts=counts,ppo_updates=args.steps//400,training_steps=s['total_steps'],active_window_steps=s['active_window_steps'],intervened_agent_steps=s['intervened_agent_steps'],alive_agent_steps=s['total_agent_steps'],intervention_fraction_alive=s['intervened_agent_steps']/max(s['total_agent_steps'],1),intervention_fraction_all_slots=s['intervened_agent_steps']/(n*args.steps),final_sources=s['sources'],completed_episodes=len(rows),partial_episode_steps=cp['partial_episode_steps'])
    (out/'tw_audit.json').write_text(json.dumps(audit,indent=2));main.append(root/'summary.csv',[report]);print('TW_AUDIT',json.dumps(audit),flush=True);print('PASS_ABC_TW_V2_COMPLETE',flush=True)
    return report

def cli():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--scenario',choices=SCENARIOS,required=True);p.add_argument('--seed',type=int,default=10001);p.add_argument('--threads',type=int,default=2);p.add_argument('--steps',type=int,default=500000);p.add_argument('--every',type=int,default=50000);p.add_argument('--val-n',type=int,default=100);p.add_argument('--test-n',type=int,default=500);p.add_argument('--out',required=True);a=p.parse_args()
    require(__debug__ and a.threads==2,'Use two threads, without python -O');select_scenario(a.scenario);torch.set_num_threads(a.threads);run(a)
if __name__=='__main__':cli()
