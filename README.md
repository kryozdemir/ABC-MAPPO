# ABC-MAPPO: Artificial Bee Colony as an Exploration Meta-Layer for MAPPO

Research implementation and experimental data accompanying **Artificial Bee Colony as an Exploration Meta-Layer for MAPPO in Cooperative Multi-Agent Systems**.

**Koray Özdemir, Muhammed Şara, Adem Tuncer, and Süleyman Eken**

ABC-MAPPO integrates Artificial Bee Colony (ABC) optimization into Multi-Agent Proximal Policy Optimization (MAPPO) as an online exploration controller under centralized training with decentralized execution (CTDE). It adapts action-sampling temperatures using feedback from ordinary training episodes, without additional search-specific environment interactions or policy networks. The shared recurrent actor, centralized recurrent critic, and PPO training budget are preserved. Temperatures used during rollout collection are reused in PPO updates.

## System architecture

<p align="center">
  <img src="figures/ABC_MAPPO_architecture.png" alt="ABC-MAPPO architecture showing the ABC exploration controller, shared recurrent actor, centralized critic and PPO update" width="950">
</p>

*Architecture of ABC-MAPPO. The controller uses raw episodic returns to adapt action-sampling temperatures while the shared recurrent actor and centralized critic retain the original PPO learning mechanism.*

## Overview

| Method | Exploration control |
| --- | --- |
| MAPPO | Original action distribution, temperature 1 |
| ABC-T | Adaptive temperature for all agents |
| ABC-TR | Joint temperature and number of selected agents |
| ABC-TW | Adaptive activation trigger, delay and duration; fixed temperature 0.7 and coverage 0.4 |
| UCB-TR, Thompson-TR, EXP3-TR | Episode-level selection over fixed temperature–coverage configurations |

ABC uses employed, onlooker and scout phases, interleaved parent–candidate evaluations, fitness memory and a protected neutral reference configuration. All methods use the same deterministic evaluation protocol with temperature 1.

## Main results

Six SMACv2 scenarios, seven methods and ten matched training seeds per method–scenario pair yield 420 main training runs. Each run uses 500,000 training environment steps and 1,250 PPO updates, followed by 500 final evaluation episodes. Values below are means ± sample standard deviations across training seeds; bold indicates the highest mean in each column, not statistical significance.

### Final win rate (%)

| Method | Terran 5v5 | Protoss 5v5 | Zerg 5v5 | Terran 10v10 | Protoss 10v10 | Zerg 10v10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MAPPO | 18.58 ± 2.28 | 19.68 ± 3.32 | 11.80 ± 1.44 | 9.34 ± 2.44 | 8.52 ± 3.44 | **9.30 ± 3.93** |
| UCB-TR | 18.94 ± 2.11 | 19.46 ± 2.86 | 13.10 ± 3.35 | 10.70 ± 1.93 | 8.18 ± 2.09 | 7.24 ± 3.18 |
| Thompson-TR | 18.10 ± 1.46 | **19.84 ± 3.87** | 12.08 ± 2.92 | 10.62 ± 2.65 | **9.40 ± 3.23** | 6.00 ± 2.26 |
| EXP3-TR | 17.98 ± 2.59 | 19.34 ± 2.39 | 12.64 ± 2.08 | 10.52 ± 2.53 | 8.30 ± 3.30 | 8.06 ± 2.45 |
| ABC-T | 18.26 ± 2.80 | 17.96 ± 3.08 | 11.88 ± 2.03 | **10.80 ± 0.93** | 8.84 ± 2.71 | 8.80 ± 1.95 |
| ABC-TR | 18.46 ± 3.15 | 19.54 ± 2.47 | 12.66 ± 3.04 | 10.00 ± 1.65 | 7.44 ± 1.80 | 9.18 ± 3.29 |
| ABC-TW | **19.48 ± 1.27** | 18.54 ± 2.78 | **13.24 ± 2.89** | 8.96 ± 1.32 | 8.54 ± 1.69 | 8.02 ± 3.82 |

### Final mean episodic return

| Method | Terran 5v5 | Protoss 5v5 | Zerg 5v5 | Terran 10v10 | Protoss 10v10 | Zerg 10v10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MAPPO | 11.283 ± 0.448 | 15.055 ± 0.395 | 12.466 ± 0.278 | 11.726 ± 0.458 | 14.911 ± 0.514 | 14.032 ± 0.804 |
| UCB-TR | 11.282 ± 0.390 | 14.973 ± 0.267 | **12.652 ± 0.617** | 12.034 ± 0.391 | 14.907 ± 0.470 | 13.637 ± 0.592 |
| Thompson-TR | 11.171 ± 0.228 | **15.073 ± 0.386** | 12.477 ± 0.468 | 11.976 ± 0.558 | 14.936 ± 0.533 | 13.387 ± 0.435 |
| EXP3-TR | 11.095 ± 0.465 | 14.966 ± 0.368 | 12.563 ± 0.444 | 11.951 ± 0.376 | 14.808 ± 0.505 | 13.787 ± 0.615 |
| ABC-T | 11.251 ± 0.420 | 14.880 ± 0.408 | 12.441 ± 0.377 | **12.111 ± 0.216** | **14.978 ± 0.349** | **14.077 ± 0.444** |
| ABC-TR | 11.218 ± 0.416 | 15.026 ± 0.234 | 12.571 ± 0.613 | 11.797 ± 0.327 | 14.921 ± 0.409 | 13.972 ± 0.631 |
| ABC-TW | **11.405 ± 0.187** | 14.849 ± 0.391 | 12.579 ± 0.554 | 11.767 ± 0.351 | 14.932 ± 0.377 | 13.755 ± 0.717 |

### Validation learning curves

<p align="center">
  <img src="figures/learning_curves_win_rate.png" alt="Mean validation win-rate curves for seven methods across six SMACv2 scenarios" width="950">
</p>

*Mean validation win rate across ten training seeds, evaluated every 50,000 environment steps: (a) Terran 5v5, (b) Protoss 5v5, (c) Zerg 5v5, (d) Terran 10v10, (e) Protoss 10v10, and (f) Zerg 10v10. These intermediate validation results are distinct from the final 500-episode test results above.*

### Findings

- The ABC family achieves the highest observed mean win rate in three of six scenarios and the highest mean return in four of six scenarios.
- All three ABC variants have lower observed win-rate variability than MAPPO in the 10v10 scenarios; ABC-T reduces the Terran 10v10 win-rate standard deviation by 61.7%.
- ABC-TW improves early win-rate AUC by 18.9% relative to MAPPO in Zerg 10v10 (50k–250k) and intervenes during approximately 7–10% of alive-agent steps across scenarios.
- In the three-seed Terran 10v10 extended experiments, ABC-TW reduces win-rate and return standard deviations by 58.3% and 71.9% at 2M steps relative to MAPPO. These results are descriptive.
- Recorded average execution-time changes across 45 matched scenario–seed pairs are +1.41% for ABC-T and +1.76% for ABC-TR. ABC-TW was executed in separate batches, so its observed times should not be interpreted as a controlled speedup.

**Statistical interpretation:** all main paired Wilcoxon comparisons have Holm-adjusted p-values of 1.0. The observed mean differences do not establish statistically significant superiority or equivalence. Pointwise bootstrap intervals and effect sizes are available in `results/main/`. Extended and random-control results should be interpreted in light of the small seed counts and checkpoint-dependent outcomes; all available results are retained, including those not favoring ABC.

## Citation

If you use this implementation, experimental data or exploration-control approach in your research, please cite the accompanying manuscript. Publication details and DOI will be added once available. Until then, use the following provisional BibTeX entry for the manuscript and its associated repository:

```bibtex
@unpublished{ozdemir_abc_mappo,
  author = {Özdemir, Koray and Şara, Muhammed and Tuncer, Adem and Eken, Süleyman},
  title  = {Artificial Bee Colony as an Exploration Meta-Layer for MAPPO in Cooperative Multi-Agent Systems},
  note   = {Manuscript and associated research code},
  url    = {https://github.com/kryozdemir/MAPPO-ABC}
}
```

For reproducibility, also report the Git commit used in your experiments and cite the original MAPPO, SMACv2 and ABC publications where relevant.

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

This is a cleaned research-code release candidate, not a byte-identical archive of the original experimental directory. Unused pilots and alternative algorithms were removed, the main and randomized entry points were separated, and source comments and docstrings were removed. Original hard-coded source integrity checks were replaced by the release provenance manifest and the separate `python verify_release.py` check; original experiment hashes in the logs remain unchanged. Core training functions and operators were retained from the supplied source archives. The upstream MAPPO implementation is adapted from https://github.com/legalaspro/marl-ppo-suite; its original MIT license is preserved in `upstream/LICENSE`. See the repository-level `LICENSE` and the upstream license in `upstream/LICENSE` for licensing information.

Native SC2 execution must be validated on the target machine. Synthetic test: `python test_mock.py --test-space-stub`. Do not interpret a synthetic pass as reproduction of the reported game scores.
