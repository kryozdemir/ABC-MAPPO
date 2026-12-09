import sys,tempfile,types
from pathlib import Path
import numpy as np
import torch
if '--test-space-stub' in sys.argv:
    class Box:
        def __init__(self,low,high,shape,dtype):self.shape=shape;self.dtype=dtype
    class Discrete:
        def __init__(self,n):self.n=n
    gym=types.ModuleType('gymnasium');gym.spaces=types.SimpleNamespace(Box=Box,Discrete=Discrete);sys.modules['gymnasium']=gym
import main
from scheduler import Colony
class Dist:
    def __init__(self,seed):self.rng=np.random.default_rng(seed)
class Env:
    def __init__(self,seed):self.info=dict(n_agents=5,n_actions=11,obs_shape=42,state_shape=70,episode_limit=11);self.env_key_to_distribution_map={'team_gen':Dist(seed+2000),'start_positions':Dist(seed+3000)}
    def get_env_info(self):return self.info.copy()
    def reset(self):self.t=0;self.target=int(self.env_key_to_distribution_map['start_positions'].rng.integers(5,12));self.next()
    def next(self):
        rng=self.env_key_to_distribution_map['team_gen'].rng;self.o=rng.normal(size=(5,42)).astype(np.float32);self.s=rng.normal(size=70).astype(np.float32)
    def get_obs(self):return self.o
    def get_state(self):return self.s
    def get_avail_actions(self):
        a=np.ones((5,11),bool);a[:,3]=False;return a
    def step(self,a):
        assert self.get_avail_actions()[np.arange(5),a].all();self.t+=1;done=self.t==self.target;self.next();return .1+float(np.mean(np.array(a)==1)),done,{'battle_won':done and self.target<8,'episode_limit':done and self.target==11}
    def close(self):pass


if __name__=='__main__':
    from run_main import run, METHODS
    from scenario import select_scenario
    import abc_tw_v2_final as tw
    from ablation.random_controls import operator_test
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory() as d:
        root=Path(d)
        args=types.SimpleNamespace(scenario='protoss_5_vs_5',seed=10001,threads=2,steps=800,every=800,val_n=2,test_n=2,methods=list(METHODS),out=str(root/'main'))
        run(args,lambda scenario,seed:(Env(seed),None))
        args.out=str(root/'tw'); tw.run(args,lambda scenario,seed:(Env(seed),None))
        operator_test()
    print('PASS_SYNTHETIC_PIPELINE')
