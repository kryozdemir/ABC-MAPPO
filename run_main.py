import argparse, json
from pathlib import Path
import torch
import main
import fresh_training as fresh
import native_monitor as monitor
from scenario import select_scenario
from standard_env import SCENARIOS
from bandits import EpisodeBandit, BANDITS, arms, SCALE, GAMMA

METHODS=('mappo','abc_t','abc_tr','ucb_tr','thompson_tr','exp3_tr')

def run_method(args,root,method,steps,every,val_n,test_n,ref,factory=main.make_env):
    orig=main.Colony
    if method in BANDITS: main.Colony=EpisodeBandit
    try:
        rep=fresh.run_arm(args,root,method,steps,every,val_n,test_n,factory,ref)
    finally:
        main.Colony=orig
    if method in BANDITS:
        out=root/method
        rows=monitor.read_rows(out/'train.csv'); events=monitor.read_rows(out/'operators.csv')
        assert len(rows)==len(events)
        n=int(main.SCENARIO.split('_')[1])
        for r,e in zip(rows,events):
            assert r['episode']==e['episode'] and r['source']==e['source'] and float(r['return_'])==float(e['raw_return'])
            assert (float(r['temperature']),int(r['selected_agents']))==arms(n)[int(r['source'])]
        state=main.load(out/f'checkpoint_{steps}.pt')['colony']
        assert sum(state['counts'])==len(rows) and state['episode']==len(rows)
        (out/'bandit.json').write_text(json.dumps(dict(method=method,arms=arms(n),feedback='clip(native episode return / 20,0,1)',exp3_gamma=GAMMA,ts='Beta(1,1); Bernoulli draw from scaled feedback',ucb='UCB1',counts=state['counts']),indent=2))
    return rep

def run(args, factory=main.make_env):
    select_scenario(args.scenario)
    torch.set_num_threads(2)
    root=Path(args.out); root.mkdir(parents=True,exist_ok=False)
    pre=root/'preflight'; pre.mkdir(); ref=pre/'mappo'/'initial.pt'
    assert args.steps>=800 and args.steps%400==0 and args.every>0 and args.every%400==0
    assert len(set(args.methods))==len(args.methods)
    (root/'design.json').write_text(json.dumps(vars(args),indent=2))
    for method in ('mappo',)+tuple(m for m in args.methods if m!='mappo'):
        run_method(args,pre,method,800,800,2,2,None if method=='mappo' else ref,factory)
        assert not any(json.loads((pre/method/'fresh.json').read_text())['native_aborts'].values())
    for method in args.methods:
        run_method(args,root,method,args.steps,args.every,args.val_n,args.test_n,ref,factory)
        assert [r for r in monitor.read_rows(root/method/'train.csv') if int(r['env_steps'])<=800]==monitor.read_rows(pre/method/'train.csv')

def cli():
    p=argparse.ArgumentParser(); p.add_argument('--scenario',choices=SCENARIOS,required=True); p.add_argument('--seed',type=int,required=True); p.add_argument('--out',required=True); p.add_argument('--methods',nargs='+',choices=METHODS,default=list(METHODS)); p.add_argument('--steps',type=int,default=500000); p.add_argument('--every',type=int,default=50000); p.add_argument('--val-n',type=int,default=100); p.add_argument('--test-n',type=int,default=500); p.add_argument('--threads',type=int,default=2)
    a=p.parse_args(); assert __debug__ and a.threads==2 and a.seed>0 and a.seed not in (32001,54001); run(a)

if __name__=='__main__': cli()
