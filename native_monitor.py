import csv
import json
import math
from pathlib import Path

def is_native_abort(raw, done, info):
    return bool(done) and isinstance(info, dict) and not info and float(raw) == 0.0

class NativeTransitionMonitor:
    def __init__(self, env, log, seed, role, counters):
        self._wrapped = env
        self.log = Path(log)
        self.seed, self.role, self.counters = seed, role, counters
        self.steps = self.episodes = 0
        self.ep_steps = 0

    def __getattr__(self, name):
        return getattr(self._wrapped, name)

    def reset(self, *args, **kwargs):
        result = self._wrapped.reset(*args, **kwargs)
        self.ep_steps = 0
        return result

    def step(self, actions):
        raw, done, info = self._wrapped.step(actions)
        self.steps += 1
        self.ep_steps += 1
        if not math.isfinite(float(raw)) or not isinstance(info, dict):
            raise RuntimeError(f'Invalid native transition: raw={raw!r}, done={done!r}, info={info!r}')
        if is_native_abort(raw, done, info):
            self.counters[self.role] += 1
            row = dict(role=self.role, seed=self.seed, local_step=self.steps,
                       local_episode=self.episodes+1, episode_steps=self.ep_steps,
                       raw=float(raw), done=bool(done), info=info,
                       interpretation='native_restart_terminal_not_verified_battle')
            with self.log.open('a') as fh:
                fh.write(json.dumps(row)+'\n')
            print('SMAC_NATIVE_ABORT', json.dumps(row), flush=True)
        elif 'battle_won' not in info:
            raise RuntimeError(f'Unexpected native transition: raw={raw!r}, done={done!r}, info={info!r}')
        if done:
            self.episodes += 1
        return raw, done, info

def read_rows(path):
    with Path(path).open(newline='') as f:
        return list(csv.DictReader(f))

def equal_tree(a,b):
    import numpy as np
    import torch
    if torch.is_tensor(a): return torch.is_tensor(b) and torch.equal(a,b)
    if isinstance(a,np.ndarray): return isinstance(b,np.ndarray) and np.array_equal(a,b)
    if isinstance(a,np.random.Generator): return isinstance(b,np.random.Generator) and equal_tree(a.bit_generator.state,b.bit_generator.state)
    if isinstance(a,dict): return isinstance(b,dict) and a.keys()==b.keys() and all(equal_tree(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)): return isinstance(b,type(a)) and len(a)==len(b) and all(equal_tree(x,y) for x,y in zip(a,b))
    return a==b
