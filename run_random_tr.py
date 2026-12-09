import argparse
from pathlib import Path
import torch
import main
import fresh_training as fresh
from scenario import select_scenario
from standard_env import SCENARIOS
from ablation.random_tr import EpisodeBandit
from native_monitor import read_rows

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--scenario',choices=SCENARIOS,required=True); p.add_argument('--seed',type=int,required=True); p.add_argument('--reference',required=True); p.add_argument('--out',required=True); a=p.parse_args()
    a.threads=2; select_scenario(a.scenario); torch.set_num_threads(2)
    root=Path(a.out); root.mkdir(parents=True,exist_ok=False); ref=Path(a.reference)
    assert ref.is_file(); main.Colony=EpisodeBandit
    fresh.run_arm(a,root,'random_tr',500000,50000,100,500,main.make_env,ref)
    rows=read_rows(root/'random_tr'/'train.csv'); events=read_rows(root/'random_tr'/'operators.csv'); assert len(rows)==len(events)
