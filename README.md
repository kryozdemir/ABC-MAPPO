# ABC-MAPPO

Research code and experimental records for adaptive exploration control in cooperative multi-agent reinforcement learning using Artificial Bee Colony optimization.

## Methods and experimental scope

- MAPPO, UCB-TR, Thompson-TR, EXP3-TR, ABC-T, ABC-TR, ABC-TW.
- Six SMACv2 scenarios: Terran, Protoss and Zerg, 5v5 and 10v10; seeds 10001–10010; 500,000 training interactions per run; 100 validation episodes every 50,000 steps; 500 final test episodes.
- Extended Terran 10v10 runs: seeds 10006–10008, MAPPO, ABC-T and ABC-TW, 2M training steps, separate tests at 500k, 1M, 1.5M and 2M.
- Randomized controls are isolated from the main runner. Completed random results, including additional checkpoints and Random-TR, are retained separately for transparency. The current manuscript draft presents Random-T and Random-TW at 500k only.

## Installation

Use Linux, Python 3.10 and a local StarCraft II installation (archived runs record Base75689). Install the official SMACv2 maps and package. The exact package metadata and source hashes recorded during training are available in `logs/environment_provenance.json`. The gymnasium version and SMACv2 commit were not recorded in the available metadata; verify SMACv2 file hashes before claiming exact environment reproduction.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install --no-deps git+https://github.com/oxwhirl/smacv2.git
export SC2PATH=/path/to/StarCraftII
```

The SMACv2 package may require additional dependencies; follow its official installation instructions. The archive does not contain StarCraft II binaries, maps or model checkpoints.

## Run the main experiments

```bash
python run_main.py --scenario terran_10_vs_10 --seed 10006 --out runs/terran10_s10006_500k
python abc_tw_v2_final.py --scenario terran_10_vs_10 --seed 10006 --out runs/tw_v2_final_terran10_s10006_500k
```

`run_main.py` trains six non-temporal methods with a matched initialization and short preflight; the separate temporal runner trains ABC-TW. Execute each command for all six scenarios and ten seeds. Output directories must not already exist. The temporal runner checks the baseline initialization if the corresponding main run exists at the conventional path. All algorithms use two CPU threads. Preflight interactions are separate from the reported training budget.

## Extended experiments and controls

First reproduce the corresponding 500k MAPPO initialization using the main command above. Extended runs start fresh; the reference is an initialization check, not a trained checkpoint.

```bash
python run_extended.py --method abc_t --seed 10006 --reference runs/terran10_s10006_500k/mappo/initial.pt --out runs/extended/s10006/abc_t
python run_ablation.py --method random_t --seed 10006
python run_ablation.py --method random_tw --seed 10006
python run_random_tr.py --scenario terran_10_vs_10 --seed 10006 --reference runs/terran10_s10006_500k/mappo/initial.pt --out runs/random_tr/terran10_s10006
```

The isolated Random-T/TW runner uses a full 2M training budget and evaluates intermediate checkpoints, as in the recorded runs. Random-TR is the uniform episode-level bandit, not an independent-coordinate mutation ablation.

## Results and logs

`results/main/` contains the original analysis CSVs for 420 main final evaluations, 4,200 validation checkpoints, learning AUC, 160 mechanism records, 800 mechanism windows and all reported statistical comparisons. `results/additional/` contains extended, random-TR and computational records. CSV files preserve original values and original method identifiers (`abc_tw` and `abc_tw_v2` both denote the final ABC-TW method). Win rates may be fractions or percentages depending on the column; use the header and associated units.

`logs/` contains compressed per-scenario archives with original available method-level training, operator, validation, test, update and metadata files. `main_coverage.csv` lists all 420 main runs and whether a raw report is present. Detailed logs are available for 360 main runs, 50 additional Random-TR runs and 15 extended runs. The missing detailed logs are not reconstructed; final and validation summaries remain available for all main runs. Preflight, pilot and failed/unused versions are not included. Historical metadata inside the original logs is not edited, including original filenames and hashes. `inventory.csv` lists archived files. Extract archives individually using `tar -xzf logs/terran10.tar.gz -C /your/output/directory`.

## Analysis

Run the scripts in `analysis/` from the repository root (e.g. `python analysis/plot_learning_curves.py`). They read the supplied analysis CSVs. These are figure-generation scripts, not a complete raw-log-to-statistics pipeline. Statistical CSVs are retained as calculated for the manuscript.

## Release preparation and attribution

This is a cleaned research-code release candidate, not a byte-identical archive of the original experimental directory. Unused pilots and alternative algorithms were removed, the main and randomized entry points were separated, and source comments and docstrings were removed. Original hard-coded source integrity checks were replaced by the release provenance manifest and the separate `python verify_release.py` check; original experiment hashes in the logs remain unchanged. Core training functions and operators were retained from the supplied source archives. The upstream MAPPO implementation is adapted from https://github.com/legalaspro/marl-ppo-suite; its original MIT license is preserved in `upstream/LICENSE`. A license for the new research code has not been selected.

Native SC2 execution must be validated on the target machine. Synthetic test: `python test_mock.py --test-space-stub`. Do not interpret a synthetic pass as reproduction of the reported game scores.
