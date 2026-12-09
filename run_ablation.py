import argparse, csv, datetime, hashlib, json
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parent
SCENARIO="terran_10_vs_10"
STEPS=2000000
EVERY=50000
VAL_N=100
TEST_N=500
CHECKPOINTS=(500000,1000000,1500000)
RUNS=ROOT/"runs"/"ablation"
def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)

def say(*parts):
    print(datetime.datetime.now().isoformat(timespec='seconds'), *parts, flush=True)

def write_json(path, data):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)

def rows(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def reference(seed):
    return ROOT / 'runs' / f'terran10_s{seed}_500k' / 'mappo' / 'initial.pt'

def run_worker(method, seed, smoke=False, smoke_root=None):
    import numpy as np
    import torch
    import main
    from ablation.random_controls import controls
    import fresh_training as fresh
    import abc_tw_v2_final as tw
    import native_monitor as v2
    from scenario import select_scenario
    require(__debug__, 'Do not run Python with -O')
    select_scenario(SCENARIO)
    torch.set_num_threads(2)
    ref = reference(seed)
    require(ref.is_file(), f'Missing paired 500k initialization: {ref}')
    root = (Path(smoke_root) if smoke else RUNS) / f's{seed}' / method
    steps, every, vn, tn = (3200, 3200, 3, 5) if smoke else (STEPS, EVERY, VAL_N, TEST_N)
    a = SimpleNamespace(scenario=SCENARIO, seed=seed, threads=2, steps=steps,
                        every=every, val_n=vn, test_n=tn, out=str(root))
    RandomT, RandomTW = controls()
    orig_colony, orig_tw_colony, orig_tw_method = main.Colony, tw.TemporalColony, tw.METHOD
    try:
        if method in ('abc_tw_v2', 'random_tw'):
            if method == 'random_tw':
                tw.METHOD = method
                tw.TemporalColony = RandomTW
            rep = tw.run(a)
        else:
            root.mkdir(parents=True, exist_ok=False)
            if method == 'random_t':
                main.Colony = RandomT
            rep = fresh.run_arm(a, root, method, steps, every, vn, tn, main.make_env, ref)
    finally:
        main.Colony = orig_colony
        tw.TemporalColony = orig_tw_colony
        tw.METHOD = orig_tw_method
    out = root / method
    require(v2.equal_tree(main.load(ref), main.load(out / 'initial.pt')), 'Paired initialization mismatch')
    require(rep['method'] == method and rep['ppo_steps'] == steps and rep['source_steps'] == 0 and rep['search_steps'] == 0 and rep['n'] == tn, 'Report mismatch')
    require(len(rows(out/'test.csv')) == tn and len(rows(out/'updates.csv')) == steps//400, 'Raw row counts')
    require([int(r['steps']) for r in rows(out/'metrics.csv')] == list(range(every, steps+1, every)), 'Validation schedule')
    if method == 'random_t':
        require(all(int(r['selected_agents']) == 10 for r in rows(out/'train.csv')), 'Random-T agent count')
    design = dict(method=method, scenario=SCENARIO, seed=seed, fresh=True,
                  steps=steps, validation_every=every, val_n=vn, test_n=tn,
                  validation_seed=32001, test_seed=54001, threads=2,
                  source_sha256=sha(Path(__file__)), paired_initial=str(ref),
                  control_definition=('independent coordinate proposal + uniform onlooker; same anchor, parent/candidate episodes, greedy acceptance, scout, PPO' if method.startswith('random_') else 'unchanged original method'),
                  per_parent_candidate_episodes=8, scout_limit=5,
                  intermediate_test_steps=list(CHECKPOINTS) if not smoke else [])
    write_json(root/'long_design.json', design)
    tests = []
    if not smoke:

        for step in CHECKPOINTS:
            cp = main.load(out/f'checkpoint_{step}.pt')
            require(cp['method'] == method and cp['steps'] == step and cp['train_seed'] == seed, 'Intermediate checkpoint mismatch')
            m = main.Model(cp['config'], cp['info'], cp['model'])
            counters = dict(train=0, validation=0, test=0)
            def factory(scenario, env_seed):
                env, caps = main.make_env(scenario, env_seed)
                return v2.NativeTransitionMonitor(env, out/f'test_{step}_native_aborts.jsonl', env_seed, 'test', counters), caps
            er = main.evaluate(m, 54001, TEST_N, factory)
            require(len(er) == TEST_N and not counters['test'], f'Intermediate test invalid: {step}')
            main.append(out/f'test_{step}.csv', er)
            result = dict(training_steps=step, **main.metrics(er))
            tests.append(result)
            say('LONG_TEST', method, seed, json.dumps(result))
    tests.append(dict(training_steps=steps, **{k: rep[k] for k in ('n', 'wins', 'win_rate', 'mean_return', 'eval_steps')}))
    write_json(root/'LONG_COMPLETE.json', dict(design=design, final=rep, tests=tests))
    say('PASS_LONG_COMPLETE', method, seed, steps)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--method',choices=('random_t','random_tw'),required=True); p.add_argument('--seed',type=int,choices=(10006,10007,10008),required=True); a=p.parse_args(); run_worker(a.method,a.seed)
