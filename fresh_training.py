import math, json
from types import SimpleNamespace
import main
import native_monitor as v2

def require(ok,msg):
    if not ok:raise RuntimeError(msg)

def run_arm(args,root,method,steps,every,val_n,test_n,factory,reference=None):
    out=root/method;counts=dict(train=0,validation=0,test=0);aborts=counts.copy()
    def make(scenario,seed):
        require(seed in (args.seed,32001,54001),'Unexpected seed')
        role='train' if seed==args.seed else ('validation' if seed==32001 else 'test')
        env,caps=factory(scenario,seed);counts[role]+=1
        return v2.NativeTransitionMonitor(env,out/'native_aborts.jsonl',seed,role,aborts),caps
    a=SimpleNamespace(mode='pretrain',source=None,resume=None,out=str(root),seed=args.seed,threads=args.threads,steps=steps,eval_every=every,eval_episodes=val_n,test_episodes=test_n,val_seed=32001,test_seed=54001,samples=8,scout_limit=5,arms=[method])
    orig=main.Model
    def fresh(cfg,info,payload=None):
        require(payload is None,'Checkpoint loading prohibited')
        m=orig(cfg,info,None);initial=m.payload()
        require(not initial['ao']['state'] and not initial['co']['state'] and initial['reward_norm']['count']==0,'Nonfresh optimizer/normalizer')
        state=dict(model=initial,config=cfg,info=info,**main.rng_state())
        if reference is not None:require(v2.equal_tree(state,main.load(reference)),'Initial model/RNG mismatch: '+method)
        main.atomic(out/'initial.pt',state);print('PASS_FRESH_INITIAL',method,flush=True)
        return m
    main.Model=fresh
    try:rep=main.arm(a,method,out,make,source=None,resume=None)
    finally:main.Model=orig
    require(rep['method']==method and rep['source_steps']==0 and rep['ppo_steps']==steps and rep['segment_steps']==steps and rep['search_steps']==0 and rep['n']==test_n,'Budget mismatch')
    require(counts==dict(train=1,validation=math.ceil(steps/every),test=1),'Environment count mismatch')
    require(not aborts['validation'] and not aborts['test'],'Evaluation abort: comparison invalid')
    cp=main.load(out/f'checkpoint_{steps}.pt')
    require(cp['source_steps']==0 and cp['train_seed']==args.seed and cp['method']==method and cp['model']['reward_norm']['count']==steps,'Checkpoint mismatch')
    require(len(v2.read_rows(out/'updates.csv'))==steps//400,'PPO count mismatch')
    require(not v2.equal_tree(main.load(out/'initial.pt')['model']['actor'],cp['model']['actor']),'Actor unchanged')
    rows=v2.read_rows(out/'train.csv');require(bool(rows),'No completed episodes');n=cp['info']['n_agents']
    for r in rows:
        t=float(r['temperature']);k=int(r['selected_agents'])
        require(.5<=t<=2.000001 and 1<=k<=n,'ABC bounds mismatch')
        if method=='mappo':require(t==1 and k==n,'Baseline control mismatch')
        if method=='abc_t':require(k==n,'ABC-T agent count mismatch')
    if method!='mappo':require(any(abs(float(r['temperature'])-1)>1e-6 for r in rows),'ABC not activated')
    (out/'fresh.json').write_text(json.dumps(dict(method=method,training_seed=args.seed,source_steps=0,native_aborts=aborts,counters=counts,ppo_updates=steps//400,samples=8,scout_limit=5,reward='native'),indent=2))
    main.append(root/'summary.csv',[rep]);print('PASS_FRESH_ARM',method,flush=True)
    return rep
