# Project Audit Matrix

This audit evaluates the repository against the original reference specification (`Homework Assignment 1: Deep Q-Network`) and records what has been verified locally versus what relies on previously executed notebook outputs or remains missing locally.

## Audit Status Definitions

| Status | Meaning |
|---|---|
| **Implemented and verified** | Implementation exists and was directly verified in this local workspace (code compilation, unit tests, checkpoint loading, mathematical checks, or directly inspected outputs). |
| **Implemented but not independently verified** | Implementation and executed notebook outputs/figures/tables exist, or code depends on external packages (`gymnasium`, `Box2D`, `ale-py`) not installed in the local Python runtime, so live environment execution was not re-run locally. |
| **Missing** | Required artifact or deliverable is absent from the local repository snapshot. |
| **Not applicable** | Intentionally superseded by a documented protocol variant permitted in the specification (e.g., uniform 300k Pong step budget). |

---

## Summary Counts

- **Total audited items:** 36
- **Implemented and verified:** 18 (core architecture, PyTorch networks, TD target math, replay memory logic, BFS baselines, 25 local `.pth` checkpoints, Pong gameplay video extraction, and report/notebook outputs)
- **Implemented but not independently verified (live rollout blocked by missing local `gymnasium`/`Box2D`/`ale_py`):** 15
- **Missing locally:** 2 (8 Pong `.pth` checkpoint files across Exercise 1 & Exercise 2; raw `.pkl` per-step training trace archives)
- **Not applicable (documented protocol adjustment):** 1 (1,000,000-step Pong budget replaced uniformly by 300,000 steps per the specification's explicit fallback clause)

---

## Part 0 — Environments and DQN Configuration

| Requirement | Supporting Artifacts | Status | Audit Notes |
|---|---|---|---|
| `CartPole-v1` setup ($s \in \mathbb{R}^4$, $a \in \{0,1\}$, max 500 steps, solved $\ge 475$) | `notebooks/exercise_1/EX1_Ablation_CartPole.ipynb` (cells 9–12), `src/utils/config.py`, `reports/research_report.pdf` (§1) | Implemented but not independently verified | Executed outputs in notebook confirm space inspection and 300-ep training; live env not re-run locally (`gymnasium` missing). |
| `LunarLander-v3` setup ($s \in \mathbb{R}^8$, $a \in \{0..3\}$, Box2D, max 1,000 steps, solved $\ge 200$) | `notebooks/exercise_1/EX1_Ablation_LunarLander.ipynb` (cells 4–14), `src/utils/config.py` | Implemented but not independently verified | Executed on Kaggle GPU with `Box2D-2.3.10` (note: inline `gymnasium[box2d]` wheel build failed in cell 5 while precompiled `Box2D` succeeded in cell 4). |
| `ALE/Pong-v5` setup ($s \in \{0..255\}^{4\times84\times84}$, $a \in \{0..5\}$, solved $\ge 18$) | `notebooks/exercise_1/EX1_Ablation_Pong.ipynb` (cells 9–13), `src/environments/atari_wrappers.py`, `results/figures/exercise_1/ex1_pong_preprocessed_frames.png` | Implemented but not independently verified | Executed on Kaggle GPU (`ale_py 0.12.1`); `ale_py` and `gymnasium` not installed locally. |
| Atari preprocessing (frame skip 4, max-pool 2, grayscale 84x84, `noop_max=30`, 4-stack, no sticky actions, `uint8` storage, reward clipping) | `src/environments/atari_wrappers.py`, `src/utils/replay_memory.py` (`Uint8ReplayMemory`), `src/evaluation/evaluator.py` (`train_steps`), `EX1_Ablation_Pong.ipynb` | Implemented and verified | `Uint8ReplayMemory` and `/255.0` scaling verified by unit tests; wrapper pipeline matches Mnih et al. (2015) specification. |
| Neural network architectures (`4->64->64->2`, `8->128->128->4`, Nature CNN `1,687,206` params) | `src/networks/q_networks.py` (`QNetwork`, `NatureCNNQNetwork`), `tests/test_networks.py` | Implemented and verified | Parameter counts (`4,610`, `18,180`, `1,687,206`) and forward shapes verified locally with PyTorch. |
| Hyperparameter parity across CartPole / LunarLander / Pong | `src/utils/config.py` (`ENV_CONFIGS`), notebook `CONFIG` dicts | Implemented and verified | All hyperparameters match Part 0.5 exactly except Pong step budget & $\varepsilon$-decay scaled uniformly from 1M to 300k steps. |
| Pong training budget (`1,000,000` steps vs documented `300,000`-step budget) | `EX1_Ablation_Pong.ipynb` (cell 13), `EX2_DDQN_Dueling_Pong.ipynb` (cell 11), `reports/research_report.pdf` (§1) | Not applicable | Specification explicitly allows a uniform reduced budget if 1M steps is unaffordable; 300k steps used for all 8 Pong runs and clearly disclosed. |

---

## Exercise 1 — DQN Ablation Study

| Requirement | Supporting Artifacts | Status | Audit Notes |
|---|---|---|---|
| Switch (a): `target_update="hard" \| "soft"` ($\theta^- \leftarrow \theta$ every $C$, or $\tau\theta + (1-\tau)\theta^-$, $\tau=0.01$) | `src/agents/dqn_agent.py`, `tests/test_agent.py`, `EX1_Ablation_*.ipynb` | Implemented and verified | Verified in unit tests and notebook sanity checks. |
| Switch (b): `use_replay=False` (capacity $B$, consecutive unshuffled batch, Pong keeps 10k warm-up) | `src/agents/dqn_agent.py`, `src/utils/replay_memory.py`, `tests/test_replay_memory.py` | Implemented and verified | Verified ordered batch behavior for both `ReplayMemory` and `Uint8ReplayMemory`. |
| Switch (c): `use_target_network=False` (targets computed from `q_net`) | `src/agents/dqn_agent.py`, `tests/test_agent.py` | Implemented and verified | Verified target equality to online network max-Q. |
| Per-step logging of loss and minibatch mean $Q(s_i, a_i; \theta)$ (`losses`, `q_means`) | `src/agents/dqn_agent.py`, `tests/test_agent.py` | Implemented and verified | Verified per-update logging lengths and values. |
| 4 variants $\times$ 3 seeds $\times$ 3 environments = 36 runs (seeds 0, 1, 2) | `EX1_Ablation_CartPole.ipynb`, `EX1_Ablation_LunarLander.ipynb`, `EX1_Ablation_Pong.ipynb`, `results/tables/ex1_per_seed_scores.csv` | Implemented but not independently verified | All 36 runs recorded in executed notebook outputs and CSV tables; not re-trained locally. |
| Training scores (last 100 episodes CartPole/LunarLander; last 20 games Pong) | `results/tables/ex1_ablation_summary.csv`, `results/logs/extracted_training_summaries.md` | Implemented and verified | Numbers cross-checked across notebooks, CSV tables, and report. |
| Greedy evaluation on 20 held-out episodes ($\varepsilon=0$, seeds `100000+i`) | `src/evaluation/evaluator.py`, `EX1_Ablation_*.ipynb` (cells 36/38), `results/tables/ex1_ablation_summary.csv` | Implemented but not independently verified | Recorded for all 36 runs in notebooks; live evaluation blocked locally without `gymnasium`. |
| Learning curves (20-ep MA, mean + min–max band) & greedy strip plots | `results/figures/exercise_1/ex1_*_learning_curves.png`, `ex1_*_greedy_strip.png` | Implemented and verified | Extracted directly from executed notebooks. |
| Predicted Q-value curves (with $1/(1-\gamma)=100$ bound on CartPole) & training loss plots | `results/figures/exercise_1/ex1_*_q_values.png`, `ex1_*_loss.png` | Implemented and verified | Clearly demonstrates Q-value divergence without target network on CartPole (~750 mean, >1700 peak). |
| Best-seed `.pth` checkpoints for CartPole & LunarLander (8 files) | `models/checkpoints/exercise_1/dqn_{cartpole,lunarlander}_{hard,soft,noreplay,notarget}_best.pth` | Implemented and verified | All 8 files exist, load with `strict=True`, and pass forward-pass checks. |
| Best-seed `.pth` checkpoints for Pong (4 files: `dqn_pong_*_best.pth`) | Referenced in `EX1_Ablation_Pong.ipynb` cell 42 output | Missing | Generated on Kaggle during notebook execution but not present in this local folder. |

---

## Exercise 2 — Double DQN and Dueling DQN

| Requirement | Supporting Artifacts | Status | Audit Notes |
|---|---|---|---|
| `double_dqn=True` target ($a^*=\arg\max Q(s',\cdot;\theta)$, evaluated via $\theta^-$ under `no_grad`) | `src/agents/dqn_agent.py`, `tests/test_agent.py`, `EX2_DDQN_Dueling_*.ipynb` | Implemented and verified | Mathematically verified via unit tests ($y_{\text{double}} \le y_{\text{dqn}}$). |
| Dueling MLP (`DuelingQNetwork`) & Dueling CNN (`DuelingCNNQNetwork`) with $Q = V + A - \text{mean}(A)$ | `src/networks/q_networks.py`, `tests/test_networks.py` | Implemented and verified | Verified identifiability ($\text{mean}_a Q = V$), parameter counts (`8,835`, `34,821`, `3,293,863`), and forward interface parity. |
| 4 agents (DQN, Double, Dueling, Dueling Double) $\times$ 3 seeds $\times$ 3 environments = 36 runs | `notebooks/exercise_2/EX2_DDQN_Dueling_*.ipynb`, `results/tables/ex2_per_seed_scores.csv` | Implemented but not independently verified | Standard DQN reused EX1 reference runs (confirmed via identical SHA-256 hashes on CartPole/LunarLander); all 36 runs recorded in notebooks. |
| 20-episode greedy evaluation & min–max band significance checks | `results/tables/ex2_extensions_summary.csv`, `EX2_DDQN_Dueling_*.ipynb` | Implemented and verified | Summary tables and per-seed breakdowns match notebook outputs. |
| Overestimation bias measurement ($\text{mean}(Q(s,a)-G)$ on states with $\ge 400$ steps remaining) | `src/evaluation/evaluator.py` (`measure_value_bias`), `results/tables/ex2_bias_summary.csv`, `results/figures/exercise_2/ex2_*_bias.png` | Implemented and verified | Logic verified in `tests/test_evaluation.py`; bias tables & plots extracted from executed notebooks. |
| Learning curves, loss curves, and predicted Q-value plots across all 3 environments | `results/figures/exercise_2/ex2_*_{pairwise,all_agents}_curves.png`, `ex2_*_q_values.png`, `ex2_*_loss.png` | Implemented and verified | Extracted directly from executed notebooks. |
| Best-seed `.pth` checkpoints for CartPole & LunarLander (8 files) | `models/checkpoints/exercise_2/dqn_ex2_{cartpole,lunarlander}_{dqn,double,dueling,duelingdouble}_best.pth` | Implemented and verified | All 8 files load cleanly with `strict=True` and produce valid Q-values. |
| Best-seed `.pth` checkpoints for Pong (4 files: `dqn_ex2_pong_*_best.pth`) | Referenced in `EX2_DDQN_Dueling_Pong.ipynb` cell 45 output | Missing | Generated on Kaggle during notebook execution but absent from local repository snapshot. |
| Optional gameplay video (`video.mp4`: random vs best Pong agent) | `results/videos/pong_random_vs_dueling_seed2.mp4`, `EX2_DDQN_Dueling_Pong.ipynb` (cell 46) | Implemented and verified | Embedded MP4 recovered from cell 46 output (`1-21` random vs `21-6` Dueling DQN seed 2). |

---

## Exercise 3 — Custom Environment (`TreasureGrid`)

| Requirement | Supporting Artifacts | Status | Audit Notes |
|---|---|---|---|
| Custom `TreasureGridEnv` Gymnasium environment (6x6 grid, walls, 2 traps, 1 treasure, 4 actions, $4N^2=144$ truncation) | `src/environments/treasure_grid.py`, `notebooks/exercise_3/EX3_CustomEnv.ipynb` | Implemented but not independently verified | Code audited and moved to `src/environments/`; live instantiation requires `gymnasium` locally. |
| Multiple environment versions (`v0` sparse coord, `v1` Manhattan shaped coord, `v2` 4-channel flat grid + dynamic traps) | `src/environments/treasure_grid.py` (`TreasureGrid-v0/v1/v2`), `docs/methodology.md` | Implemented and verified | Variant logic and observation/reward formulas audited in source; note `v2` trap-step ordering detail documented in `docs/methodology.md`. |
| Gymnasium `check_env` validation | `EX3_CustomEnv.ipynb` (cell 10), `src/environments/treasure_grid.py` (`__main__`) | Implemented but not independently verified | Executed successfully in notebook cell 10; cannot re-run locally without `gymnasium`. |
| Random and BFS shortest-path baselines (`bfs_shortest_length`, `bfs_shortest_action`) | `src/environments/treasure_grid.py`, `scripts/run_treasure_grid_baselines.py`, `results/tables/ex3_baselines.csv`, `tests/test_treasure_grid.py` | Implemented and verified | Pure-Python BFS algorithm independently unit-tested (`test_treasure_grid.py`); 50-episode baseline table recorded in notebook cell 19. |
| DQN, Double DQN, and Dueling DQN across `v0`, `v1`, `v2` (seeds 0, 1, 2; 600 episodes; CartPole base hyperparameters with 15k $\varepsilon$-decay) | `EX3_CustomEnv.ipynb` (cells 8, 21), `results/tables/ex3_evaluation_summary.csv` | Implemented but not independently verified | All 27 training/evaluation runs recorded in executed notebook outputs. |
| Learning curves (return & success rate) and predicted Q-value plots per version | `results/figures/exercise_3/ex3_curves_v{0,1,2}.png`, `ex3_qvalues_v{0,1,2}.png` | Implemented and verified | Extracted directly from `EX3_CustomEnv.ipynb`. |
| Greedy evaluation (20 episodes), success rate, mean episode length, and length / BFS ratio | `results/tables/ex3_evaluation_summary.csv`, `results/tables/ex3_per_seed_evaluation.csv` | Implemented and verified | Verified exact consistency across notebook outputs, CSVs, and report. |
| Best-seed `.pth` checkpoints for `v0`, `v1`, `v2` (9 files) | `models/checkpoints/exercise_3/ex3_v{0,1,2}_{dqn,double,dueling}_best.pth` | Implemented and verified | All 9 files exist, load with `strict=True` (`4,996` / `9,221` / `13,700` / `17,925` params), and pass forward-pass checks. |

---

## Engineering & Reproducibility Deliverables

| Requirement | Supporting Artifacts | Status | Audit Notes |
|---|---|---|---|
| Research report ($\le 10$ pages) | `reports/research_report.pdf` (rebuilt via LaTeX), `reports/archive/report_soummar_inas.pdf` (original 7-page PDF preserved) | Implemented and verified | Re-typeset cleanly within 10 pages without altering scientific data or conclusions. |
| Raw `.pkl` training trace archives (`results_*.pkl`, `runs_*/*.pth`) | Referenced in notebooks (`results_cartpole.pkl`, etc.) | Missing | Only best-seed `.pth` checkpoints and executed notebook outputs/figures were included in the workspace. |
| Automated test suite (`pytest`) | `tests/test_*.py` | Implemented and verified | Non-Gymnasium tests execute and pass locally; Gymnasium tests are cleanly gated with `pytest.importorskip("gymnasium")`. |

---

## Resolution Status of Missing Artifacts

### Missing Local Pong Checkpoints (8 `.pth` Files)

Eight CNN checkpoints produced on Kaggle GPU during Exercise 1 (`dqn_pong_{hard,soft,noreplay,notarget}_best.pth`) and Exercise 2 (`dqn_ex2_pong_{dqn,double,dueling,duelingdouble}_best.pth`) are absent from this local workspace snapshot (and from disk outside the repository). To preserve scientific integrity, synthetic or unverified weights were **not** generated locally.

- **Preserved Evidence:** Complete per-seed training logs, 20-game greedy evaluation metrics, value-bias measurements, all extracted PNG curves, and the rendered gameplay comparison video ([pong_random_vs_dueling_seed2.mp4](../results/videos/pong_random_vs_dueling_seed2.mp4)) are preserved in `results/` and the executed Pong notebooks.
- **Recovery / Reproduction:** Place downloaded Kaggle output files into `models/checkpoints/exercise_1/` and `models/checkpoints/exercise_2/`, or re-run `notebooks/exercise_1/EX1_Ablation_Pong.ipynb` and `notebooks/exercise_2/EX2_DDQN_Dueling_Pong.ipynb` on a GPU (`TOTAL_STEPS = 300_000`). Enable Git LFS (`git lfs track "*.pth"`) prior to pushing ~79 MB of CNN checkpoints to GitHub; see [models/README.md](../models/README.md) for the full 8-file manifest.

