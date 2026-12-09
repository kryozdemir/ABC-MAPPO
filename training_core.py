import copy, os
import numpy as np
import torch

def rng_nodes(env):
    out={};seen=set()
    def walk(o,p):
        if id(o) in seen:return
        seen.add(id(o));r=getattr(o,'rng',None)
        if isinstance(r,np.random.Generator):out[p]=r
        for k in ('surrounded_distribution','reflect_distribution','pos_generator','enemy_pos_generator'):
            c=getattr(o,k,None)
            if c is not None:walk(c,p+'.'+k)
    for k,v in sorted(env.env_key_to_distribution_map.items()):walk(v,k)
    if not out:raise RuntimeError('No capability RNG found')
    return out

def snapshot(env):return {k:copy.deepcopy(v.bit_generator.state) for k,v in rng_nodes(env).items()}

def restore_rng(env,s):
    nodes=rng_nodes(env)
    if set(nodes)!=set(s):raise RuntimeError('Capability RNG mismatch')
    for k,v in nodes.items():v.bit_generator.state=s[k]

def atomic(path,obj):
    tmp=path.with_suffix('.tmp');torch.save(obj,tmp);os.replace(tmp,path)

def load(path):return torch.load(path,map_location='cpu',weights_only=False)
