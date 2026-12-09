import main
from standard_env import SCENARIOS

def select_scenario(scenario):
    if scenario not in SCENARIOS:
        raise ValueError('Only approved scenarios are supported')
    original_config=main.config
    def config(seed):
        cfg=original_config(seed)
        cfg['map_name']=scenario
        cfg['n_agents']=int(scenario.split('_')[1])
        return cfg
    main.config=config
    main.SCENARIO=scenario
    print('SCENARIO',scenario,flush=True)
