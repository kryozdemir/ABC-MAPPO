import argparse, json
from pathlib import Path
from types import SimpleNamespace
import torch
import main
import fresh_training as fresh
import native_monitor as monitor
import abc_tw_v2_final as tw
from scenario import select_scenario

METHODS=('mappo','abc_t','abc_tw_v2')

def run(args):
    select_scenario('terran_10_vs_10'); torch.set_num_threads(2)
    root=Path(args.out); ref=Path(args.reference)
    assert ref.is_file()
    a=SimpleNamespace(scenario=main.SCENARIO,seed=args.seed,threads=2,steps=2000000,every=50000,val_n=100,test_n=500,out=str(root))
    if args.method=='abc_tw_v2':
        rep=tw.run(a)
    else:
        root.mkdir(parents=True,exist_ok=False)
        rep=fresh.run_arm(a,root,args.method,a.steps,a.every,a.val_n,a.test_n,main.make_env,ref)
    out=root/args.method
    assert monitor.equal_tree(main.load(ref),main.load(out/'initial.pt'))
    tests=[]
    for step in (500000,1000000,1500000):
        cp=main.load(out/f'checkpoint_{step}.pt'); m=main.Model(cp['config'],cp['info'],cp['model']); counters=dict(train=0,validation=0,test=0)
        def factory(scenario,seed):
            env,caps=main.make_env(scenario,seed)
            return monitor.NativeTransitionMonitor(env,out/f'test_{step}_native_aborts.jsonl',seed,'test',counters),caps
        er=main.evaluate(m,54001,500,factory); assert len(er)==500 and not counters['test']; main.append(out/f'test_{step}.csv',er); tests.append(dict(training_steps=step,**main.metrics(er)))
    tests.append(dict(training_steps=2000000,**{k:rep[k] for k in ('n','wins','win_rate','mean_return','eval_steps')}))
    (root/'LONG_COMPLETE.json').write_text(json.dumps(dict(final=rep,tests=tests),indent=2))

def cli():
    p=argparse.ArgumentParser(); p.add_argument('--method',choices=METHODS,required=True); p.add_argument('--seed',type=int,choices=(10006,10007,10008),required=True); p.add_argument('--reference',required=True); p.add_argument('--out',required=True); run(p.parse_args())

if __name__=='__main__': cli()
