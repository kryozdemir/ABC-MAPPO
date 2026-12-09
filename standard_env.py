import copy
import hashlib
import importlib.metadata as md
import importlib.util
import inspect
import os
import platform
from pathlib import Path
import numpy as np

SCENARIOS = tuple(f'{race}_{n}_vs_{n}' for n in (5,10) for race in ('protoss','terran','zerg'))
TEAMS = {
    'protoss': (['stalker','zealot','colossus'], [.45,.45,.1], []),
    'terran': (['marine','marauder','medivac'], [.45,.45,.1], ['medivac']),
    'zerg': (['zergling','baneling','hydralisk'], [.45,.1,.45], ['baneling']),
}

def environment_args(scenario):
    if scenario not in SCENARIOS:
        raise ValueError(f'Not an approved scenario: {scenario}')
    race, n, _, _ = scenario.split('_'); n=int(n)
    units, weights, exceptions=TEAMS[race]
    team=dict(dist_type='weighted_teams',unit_types=list(units),weights=list(weights),observe=True)
    if exceptions: team['exception_unit_types']=list(exceptions)
    cap=dict(n_units=n,n_enemies=n,team_gen=team,start_positions=dict(dist_type='surrounded_and_reflect',p=.5,map_x=32,map_y=32))
    return dict(map_name='10gen_'+race, continuing_episode=False, difficulty='7',game_version=None,
        move_amount=2,obs_all_health=True,obs_instead_of_state=False,obs_last_action=False,
        obs_own_health=True,obs_pathing_grid=False,obs_terrain_height=False,obs_timestep_number=False,
        reward_death_value=10,reward_defeat=0,reward_negative_scale=.5,reward_only_positive=True,
        reward_scale=True,reward_scale_rate=20,reward_sparse=False,reward_win=200,
        replay_dir='',replay_prefix='',conic_fov=False,use_unit_ranges=True,min_attack_range=2,
        num_fov_actions=12,obs_own_pos=True,capability_config=cap,state_last_action=True,
        state_timestep_number=False,step_mul=8,heuristic_ai=False,debug=False,
        prob_obs_enemy=1.,action_mask=True)

def make_env(scenario,seed):
    from smacv2.env.starcraft2.wrapper import StarCraftCapabilityEnvWrapper
    from smacv2.env.starcraft2.starcraft2 import StarCraft2Env
    args=environment_args(scenario)


    supported=inspect.signature(StarCraft2Env.__init__).parameters
    for key in ('prob_obs_enemy','action_mask'):
        if key not in supported: args.pop(key)
    args['seed']=seed
    e=StarCraftCapabilityEnvWrapper(**copy.deepcopy(args))
    def descend(obj,s,visited):
        if id(obj) in visited:return
        visited.add(id(obj))
        if hasattr(obj,'rng'):obj.rng=np.random.default_rng(s)
        for k,childname in enumerate(('surrounded_distribution','reflect_distribution','pos_generator','enemy_pos_generator'),1):
            child=getattr(obj,childname,None)
            if child is not None:descend(child,s+k,visited)
    try:
        mp=e.env_key_to_distribution_map
        if set(mp)!={'team_gen','start_positions'}:raise RuntimeError('Unexpected SMACv2 capability map')
        for idx,name in enumerate(sorted(mp)):
            base=seed+(2000 if name=='team_gen' else 3000)+idx*10
            descend(mp[name],base,set())
        info=e.get_env_info();n=args['capability_config']['n_units']
        if info['n_agents']!=n or info['n_actions']!=6+n or e.n_enemies!=n:
            raise RuntimeError(f'Unexpected dimensions: {info}')
        return e, args['capability_config']
    except Exception:
        e.close();raise

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def provenance(scenario):
    race=scenario.split('_')[0]; root=Path(__file__).resolve().parent
    versions={}
    for pkg in ('smacv2','pysc2','s2clientprotocol','torch','numpy','protobuf'):
        try:versions[pkg]=md.version(pkg)
        except md.PackageNotFoundError:versions[pkg]=None
    env_files={}; flags={}
    spec=importlib.util.find_spec('smacv2')
    if spec and spec.origin:
        base=Path(spec.origin).parent/'env'/'starcraft2'
        for f in ('starcraft2.py','wrapper.py','distributions.py','maps/smac_maps.py'):
            p=base/f
            if p.is_file():env_files[f]=sha(p)
        from smacv2.env.starcraft2.starcraft2 import StarCraft2Env
        supported=inspect.signature(StarCraft2Env.__init__).parameters
        flags={k:k in supported for k in ('prob_obs_enemy','action_mask')}
    scpath=Path(os.environ.get('SC2PATH','/missing'))
    maps={str(p.relative_to(scpath)):sha(p) for p in scpath.glob('Maps/**/32x32_flat.SC2Map') if p.is_file()}
    return dict(scenario=scenario,official_config=f'https://github.com/oxwhirl/smacv2/blob/main/smacv2/examples/configs/sc2_gen_{race}.yaml',
        environment_args=environment_args(scenario),optional_flags_supported=flags,
        python=platform.python_version(),platform=platform.platform(),packages=versions,smac_source_sha256=env_files,
        sc2_versions=sorted(p.name for p in (scpath/'Versions').glob('Base*')),map_sha256=maps,
        local_source_sha256={p.name:sha(p) for p in sorted(root.glob('*.py'))})
