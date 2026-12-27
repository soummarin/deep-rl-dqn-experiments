# Deep Reinforcement Learning: DQN and Its Extensions

**A Comparative Study of Deep Q-Learning Algorithms and Custom Reinforcement Learning Environments.**

## Demo

![Pong played by a random agent and by the trained Dueling DQN agent](docs/demo/demo.gif)

Pong, random agent on the left and trained Dueling DQN (seed 2) on the right. The random agent loses 1-21, the trained agent wins 21-6. The middle of the game plays 8 times faster; the full video is in [results/videos](results/videos/).

---

## Table of Contents

1. [Overview & Motivation](#1-overview--motivation)
2. [Main Contributions](#2-main-contributions)
3. [Methodology & Mathematical Formulations](#3-methodology--mathematical-formulations)
4. [Environments & Network Architectures](#4-environments--network-architectures)
5. [Experimental Protocol & Hyperparameters](#5-experimental-protocol--hyperparameters)
6. [Experimental Results & Analysis](#6-experimental-results--analysis)
7. [Model Checkpoints](#7-model-checkpoints)
8. [Repository Structure](#8-repository-structure)
9. [Installation & Setup](#9-installation--setup)
10. [Usage & Checkpoint Loading](#10-usage--checkpoint-loading)
11. [Reproducibility, Limitations & Future Work](#11-reproducibility-limitations--future-work)
12. [References & Provenance](#12-references--provenance)

---

## 1. Overview & Motivation

Value-based Deep Reinforcement Learning (DRL) scales Q-learning to high-dimensional continuous and visual state spaces via neural function approximation, yet naive combinations of non-linear approximators, off-policy bootstrapping, and correlated trajectory samples suffer from severe divergence and maximization bias.

This repository implements and empirically evaluates **Deep Q-Networks (DQN)** and its primary algorithmic extensions—**Double DQN** and **Dueling DQN**—using PyTorch across four Gymnasium benchmarks spanning classic control (`CartPole-v1`), Box2D physics (`LunarLander-v3`), pixel-based Atari (`ALE/Pong-v5`), and a custom multi-variant grid-world (`TreasureGrid-v0/v1/v2`). Across **99 controlled training runs** (36 ablation runs, 36 extension runs with DQN reference reuse, and 27 custom-environment runs), every experiment enforces identical hyperparameter budgets, shared seeds (`0, 1, 2`), held-out greedy evaluation (`20` episodes, seeds `100,000–100,019`), and strict min–max seed-band significance checks.

---

## 2. Main Contributions

- **Controlled DQN Ablation Suite (36 runs):** Isolates experience replay, target networks, and hard vs. soft Polyak target updates across `CartPole-v1`, `LunarLander-v3`, and `ALE/Pong-v5`.
- **Double & Dueling DQN Evaluation + Overestimation Bias Measurement (36 runs):** Compares Standard DQN, Double DQN, Dueling DQN, and Dueling Double DQN in both MLP and Nature CNN configurations, directly measuring empirical estimation bias $\text{mean}(\max_a Q(s, a) - G_t)$ against Monte Carlo returns-to-go.
- **`TreasureGrid` Custom Gymnasium Benchmark (3 variants, 27 runs + baselines):** Implements a configurable $N \times N$ grid-world (`v0` sparse coordinate, `v1` Manhattan potential-shaped, `v2` flat 4-channel tensor with dynamic moving traps) alongside random and BFS optimal pathfinding baselines.
- **Modular Engineering & Reproducible Artifacts:** Consolidates notebook prototypes into a tested PyTorch codebase (`src/`), preserves all 38 experimental figures, extracted result tables (`results/tables/`), a gameplay demo video ([results/videos/pong_random_vs_dueling_seed2.mp4](results/videos/pong_random_vs_dueling_seed2.mp4)), 25 trained checkpoints (`models/checkpoints/`), and a typeset [Research Report](reports/research_report.pdf).

---

## 3. Methodology & Mathematical Formulations

For a discounted MDP $(\mathcal{S}, \mathcal{A}, P, R, \gamma)$ with $\gamma = 0.99$, the agent learns an action-value network $Q(s, a; \theta)$ under a linearly decaying $\varepsilon$-greedy behavioral policy:

$$\varepsilon_t = \varepsilon_{\text{start}} + \min\!\left(1, \frac{t}{\text{decay\_steps}}\right)(\varepsilon_{\text{end}} - \varepsilon_{\text{start}}).$$

Only true task terminations (`terminated = 1`) zero out bootstrapping; time-limit truncations continue bootstrapping from $s'$.

### Standard DQN, Experience Replay & Target Networks

Naive Q-learning violates the i.i.d. SGD assumption and chases moving TD targets. **Experience Replay** stores transitions $(s, a, r, s', \text{terminated})$ in a capacity-$100\,000$ buffer and samples uniform minibatches (`batch_size` $B=64$ for vector environments, $B=32$ for Pong). A separate **Target Network** $\theta^-$ computes semi-gradient targets:

$$y_i^{\text{DQN}} = r_i + \gamma (1 - \text{terminated}_i) \max_{a' \in \mathcal{A}} Q(s'_i, a'; \theta^-).$$

Two synchronization mechanisms are evaluated:
- **Hard update (reference):** $\theta^- \leftarrow \theta$ every $C$ gradient steps ($C \in \{100, 250, 1000\}$).
- **Soft (Polyak) update:** $\theta^- \leftarrow \tau\theta + (1 - \tau)\theta^-$ after every gradient step ($\tau = 0.01$).

Training minimizes MSE loss on vector tasks and Huber (`SmoothL1Loss`) with gradient norm clipping ($\le 10.0$) on `ALE/Pong-v5`.

### Double DQN

Because taking $\max_{a'} Q(s', a'; \theta^-)$ over noisy estimates induces positive maximization bias, **Double DQN** (van Hasselt et al., 2016) decouples action selection (online network $\theta$) from value evaluation (target network $\theta^-$):

$$y_i^{\text{DDQN}} = r_i + \gamma (1 - \text{terminated}_i)\, Q\!\left(s'_i, \arg\max_{a' \in \mathcal{A}} Q(s'_i, a'; \theta);\, \theta^-\right).$$

### Dueling DQN

**Dueling DQN** (Wang et al., 2016) factorizes the network after a shared trunk into a scalar state value $V(s; \theta)$ and action advantages $A(s, a; \theta)$, enforcing identifiability via mean-advantage subtraction:

$$Q(s, a; \theta) = V(s; \theta) + A(s, a; \theta) - \frac{1}{|\mathcal{A}|}\sum_{a' \in \mathcal{A}} A(s, a'; \theta).$$

Detailed derivations and bias-measurement formulas are provided in [docs/methodology.md](docs/methodology.md).

---

## 4. Environments & Network Architectures

| Environment | State Space | Actions | Network Architecture (Standard / Dueling) | Solved Criterion |
|---|---|---:|---|---|
| **`CartPole-v1`** | $\mathbb{R}^4$ (pos, vel, angle, ang. vel.) | `2` | MLP `4->64->64->2` (4,610) / Dueling MLP (8,835) | Avg return $\ge 475$ / 100 ep |
| **`LunarLander-v3`** | $\mathbb{R}^8$ (pose, vel, leg contacts) | `4` | MLP `8->128->128->4` (18,180) / Dueling MLP (34,821) | Avg return $\ge 200$ / 100 ep |
| **`ALE/Pong-v5`** | $\{0..255\}^{4\times 84\times 84}$ (`uint8` stack) | `6` | Nature CNN (1,687,206) / Dueling CNN (3,293,863) | Avg return $\ge 18$ / 20 games |
| **`TreasureGrid-v0/v1`** | $[0,1]^8$ (normalized coords) | `4` | MLP `8->64->64->4` (4,996) / Dueling MLP (9,221) | Near-BFS path length |
| **`TreasureGrid-v2`** | $\{0,1\}^{144}$ (flat $4\times 6\times 6$ grid) | `4` | MLP `144->64->64->4` (13,700) / Dueling MLP (17,925) | Near-BFS path length |

Atari preprocessing follows Mnih et al. (2015): `frameskip=1` base env wrapped with `AtariPreprocessing(noop_max=30, frame_skip=4, screen_size=84, grayscale_obs=True, scale_obs=False)` + `FrameStackObservation(4)`, `repeat_action_probability=0.0`, pre-allocated `uint8` replay storage (~56 KB/transition, `/ 255.0` inside network `forward()`), and `sign(r)` reward clipping during optimization while logging unclipped game scores. See [docs/architecture.md](docs/architecture.md) for full details.

---

## 5. Experimental Protocol & Hyperparameters

| Hyperparameter | `CartPole-v1` | `LunarLander-v3` | `ALE/Pong-v5` | `TreasureGrid` |
|---|---|---|---|---|
| Learning rate (Adam) / $\gamma$ | `5e-4` / `0.99` | `5e-4` / `0.99` | `1e-4` / `0.99` | `5e-4` / `0.99` |
| Buffer / Batch size | `100,000` / `64` | `100,000` / `64` | `100,000` (`uint8`) / `32` | `100,000` / `64` |
| `learn_every` / Warm-up | `1` / `64` | `4` / `64` | `1` / `10,000` | `1` / `64` |
| Hard target update $C$ | `100` | `250` | `1,000` | `100` |
| $\varepsilon$ decay (linear) | `1.0 -> 0.05` (10k) | `1.0 -> 0.05` (25k) | `1.0 -> 0.01` (300k) | `1.0 -> 0.05` (15k) |
| Loss / Grad clip | MSE / — | MSE / — | Huber / `10.0` | MSE / — |
| Budget | `300` episodes | `800` episodes | `300,000` steps | `600` episodes |

- **Training & Evaluation Seeds:** Training uses seeds `0, 1, 2` (`seed * 10_000 + episode`). Greedy evaluation ($\varepsilon = 0$) runs on 20 unseen episodes (`100_000 + i`).
- **Significance Rule:** Differences between a variant and the reference agent are treated as meaningful only when $|\bar{x}_{\text{var}} - \bar{x}_{\text{ref}}|$ exceeds the wider across-seed min–max range $\max(\text{band}_{\text{var}}, \text{band}_{\text{ref}})$.
- **Pong Budget Disclosure:** Each 300k-step Pong run required ~29 minutes on Kaggle GPU (`24` Pong runs total). Rather than 1,000,000 steps, every Pong variant used an identical `300,000`-step budget with $\varepsilon$ decayed over `300,000` steps; Pong metrics therefore reflect early-training dynamics rather than solved-level convergence.

---

## 6. Experimental Results & Analysis

All results are reported as **`mean [min, max]` across seeds 0, 1, 2** (full per-seed records in [results/tables/](results/tables/) and [docs/experimental_results.md](docs/experimental_results.md)).

### Exercise 1 — DQN Ablations (Greedy Evaluation Mean `[min, max]`)

| Variant | `CartPole-v1` (Train / Greedy) | `LunarLander-v3` (Train / Greedy) | `ALE/Pong-v5` 300k (Train / Greedy) |
|---|---|---|---|
| **DQN hard (reference)** | `270.4 [226.4, 306.6]` / `309.2 [155.8, 500.0]` | `233.6 [228.5, 240.3]` / `226.1 [196.1, 247.8]` | `-18.3 [-21.0, -13.1]` / `-18.3 [-21.0, -13.0]` |
| **DQN soft ($\tau=0.01$)** | **`374.4`** / `489.6 [469.0, 500.0]` | `224.3 [190.8, 247.6]` / `199.7 [184.2, 225.7]` | **`-8.8`** / **`-4.1 [-11.7, 1.4]`** |
| **No replay** | `282.2 [229.1, 312.7]` / `394.4 [340.3, 485.2]` | **`-112.0`** / **`-63.5 [-107.3, -15.4]`** | `-21.0 [-21.0, -20.9]` / `-21.0 [-21.0, -21.0]` |
| **No target network** | `322.5 [296.3, 337.0]` / `311.3 [199.0, 500.0]` | `238.2 [228.7, 252.7]` / `204.9 [183.9, 227.1]` | `-14.9 [-20.9, -11.2]` / `-13.1 [-21.0, -8.6]` |

- **Experience replay is essential:** Removing replay collapses `LunarLander-v3` (`-112.0` train, `-63.5` greedy), stalls `ALE/Pong-v5` at `-21.0`, and induces strong oscillatory instability on `CartPole-v1`.
- **Target networks prevent value explosion:** Without $\theta^-$, `CartPole-v1` minibatch $Q$ diverges to `~750` (peaking above `1,700`) against the theoretical upper bound $1/(1-\gamma) = 100$, while MSE loss increases by ~2 orders of magnitude.

<p align="center">
  <img src="results/figures/exercise_1/ex1_cartpole_learning_curves.png" alt="Exercise 1 CartPole Learning Curves" width="95%"/><br/>
  <em>Exercise 1 — CartPole-v1 ablation learning curves (20-episode moving average, mean and min–max band over 3 seeds).</em>
</p>

<p align="center">
  <img src="results/figures/exercise_1/ex1_cartpole_q_values.png" alt="Exercise 1 CartPole Q-values" width="48%"/>
  <img src="results/figures/exercise_1/ex1_lunarlander_learning_curves.png" alt="Exercise 1 LunarLander Learning Curves" width="48%"/><br/>
  <em>Left: CartPole predicted Q-value divergence without a target network against $1/(1-\gamma)=100$. Right: LunarLander-v3 ablation curves showing complete failure without experience replay.</em>
</p>

### Exercise 2 — Double DQN & Dueling DQN (Greedy Evaluation & Empirical Bias)

| Agent | `CartPole-v1` Greedy / Bias | `LunarLander-v3` Greedy / Bias | `ALE/Pong-v5` (300k) Greedy / Bias |
|---|---|---|---|
| **DQN** | `309.2` / `+28.92 [19.44, 35.24]` | `226.1` / `+8.33 [5.54, 13.04]` | `-18.3` / `+1.24 [1.22, 1.25]` |
| **Double DQN** | `290.2` / `+59.77 [36.37, 79.49]` | `241.2` / `+5.43 [-4.76, 10.71]` | `-16.3` / `+0.74 [0.48, 1.18]` |
| **Dueling DQN** | `500.0` / `+27.41 [22.00, 36.29]` | `232.3` / `+11.57 [-6.23, 29.30]` | `-0.6` / `+1.20 [0.68, 1.48]` |
| **Dueling Double DQN** | `369.5` / **`+12.52 [7.67, 15.89]`** | `225.6` / `+11.47 [5.06, 19.71]` | `-6.3` / **`+0.71 [0.45, 0.93]`** |

- **Dueling DQN** achieves the highest scores (`500.0` across all 3 CartPole seeds and `+12.3`/`+12.4` on Pong seed 2, winning `21–6` in the extracted evaluation video), though overlapping seed bands prevent statistical significance over 3 seeds (and dueling doubles head capacity).
- **Dueling Double DQN** achieves the only bias reductions clearing the min–max seed band on `CartPole-v1` (`+12.52`) and `ALE/Pong-v5` (`+0.71`), demonstrating that reduced value bias does not automatically yield higher policy returns.

<p align="center">
  <img src="results/figures/exercise_2/ex2_pong_all_agents_curves.png" alt="Exercise 2 Pong Learning Curves" width="48%"/>
  <img src="results/figures/exercise_2/ex2_cartpole_bias.png" alt="Exercise 2 CartPole Value Bias" width="48%"/><br/>
  <em>Left: Pong learning curves over 300k steps across all four extensions. Right: Greedy policy overestimation bias ($\hat{Q} - G$) on CartPole-v1.</em>
</p>

### Exercise 3 — `TreasureGrid` Custom Environment

| Version | Agent / Baseline | Greedy Return | Success Rate | Mean Length | Len / BFS |
|---|---|---:|---:|---:|---:|
| `v0` (sparse) | Random / BFS | `-0.859` / `+0.959` | `0.36` / `1.00` | `26.7` / `5.1` | `9.60` / `1.00` |
| `v0` (sparse) | DQN / **Double** / Dueling | `0.803` / **`0.956`** / `0.924` | `0.933` / **`1.000`** / `0.983` | `13.98` / **`5.38`** / `6.88` | `3.01` / **`1.16`** / `1.48` |
| `v1` (shaped) | DQN / **Double** / Dueling | `-1.360` / **`1.135`** / `0.957` | `0.000` / **`1.000`** / `0.933` | `144.0` / **`4.78`** / `14.12` | `30.97` / **`1.03`** / `3.04` |
| `v2` (grid + dynamic) | DQN / **Double** / Dueling | `-0.152` / **`0.112`** / `-0.304` | `0.633` / **`0.683`** / `0.650` | `40.62` / **`27.25`** / `33.02` | `8.74` / **`5.86`** / `7.10` |

On shaped-reward `TreasureGrid-v1`, vanilla DQN suffers severe Q-value overestimation (mean $Q > 10$) and collapses to **`0.00` success** across every seed, whereas **Double DQN** suppresses overestimation and achieves **`1.00` success at `1.03x` optimal BFS path length**.

<p align="center">
  <img src="results/figures/exercise_3/ex3_curves_v1.png" alt="TreasureGrid v1 Learning Curves" width="60%"/>
  <img src="results/figures/exercise_3/ex3_qvalues_v1.png" alt="TreasureGrid v1 Q-values" width="38%"/><br/>
  <em>TreasureGrid-v1: Vanilla DQN collapses under shaped-reward overestimation while Double DQN converges reliably to optimal BFS lengths.</em>
</p>

---

## 7. Model Checkpoints

- **25 verified `.pth` checkpoints** (CartPole, LunarLander, and TreasureGrid `v0–v2`) reside under `models/checkpoints/exercise_{1,2,3}/` (~1.16 MB total).
- **8 Pong `.pth` checkpoints** (`dqn_pong_*_best.pth`, `dqn_ex2_pong_*_best.pth`) were generated on Kaggle during the original GPU runs and are **not present in this local repository snapshot**; their outputs, tables, plots, and gameplay video remain preserved.
- See [models/README.md](models/README.md) and [models/checkpoint_inventory.csv](models/checkpoint_inventory.csv) for full per-checkpoint metadata, parameter counts, and SHA-256 digests.

---

## 8. Repository Structure

```text
deep-rl-dqn-experiments/
├── README.md
├── LICENSE
├── pyproject.toml
├── requirements.txt
├── .gitignore
├── src/
│   ├── agents/dqn_agent.py            # Unified DQNAgent (Ex. 1–3 switches)
│   ├── networks/q_networks.py         # Standard & Dueling MLP / Nature CNN
│   ├── environments/
│   │   ├── treasure_grid.py           # TreasureGridEnv (v0/v1/v2) + BFS oracle
│   │   └── atari_wrappers.py          # ALE/Pong-v5 preprocessing wrappers
│   ├── evaluation/evaluator.py        # Training loops, greedy eval & bias checks
│   └── utils/                         # Configs, replay buffers, plotting, seeds
├── notebooks/
│   ├── exercise_1/                    # EX1_Ablation_{CartPole,LunarLander,Pong}.ipynb
│   ├── exercise_2/                    # EX2_DDQN_Dueling_{CartPole,LunarLander,Pong}.ipynb
│   └── exercise_3/                    # EX3_CustomEnv.ipynb
├── models/
│   ├── README.md
│   ├── checkpoint_inventory.csv
│   └── checkpoints/exercise_{1,2,3}/  # 25 best-seed .pth checkpoints
├── results/
│   ├── figures/exercise_{1,2,3}/      # 38 extracted publication-ready PNGs
│   ├── tables/                        # Machine-readable CSV summaries
│   ├── logs/                          # Verbatim extracted training/eval logs
│   └── videos/                        # Pong evaluation comparison MP4
├── docs/
│   ├── methodology.md
│   ├── architecture.md
│   ├── experimental_results.md
│   ├── project_audit.md
│   └── changelog.md
├── reports/
│   ├── research_report.pdf            # Typeset technical report (<= 10 pages)
│   ├── research_report.tex
│   └── archive/report_soummar_inas.pdf
├── scripts/
│   ├── evaluate_checkpoints.py
│   ├── run_treasure_grid_baselines.py
│   └── verify_project.py
└── tests/                             # Pytest suite for core modules & integrity
```

---

## 9. Installation & Setup

Python **3.11–3.13** is recommended when installing `Box2D` / `gymnasium[box2d]` wheels.

### Core Dependencies (CPU)

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### GPU Support (CUDA)

Install a CUDA-enabled PyTorch wheel matching your driver prior to or alongside `requirements.txt` (see https://pytorch.org/get-started/locally/), e.g.:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu124
```

### Environment-Specific Notes

- **`CartPole-v1` & `TreasureGrid`:** Included in `gymnasium` (`classic-control` / base install).
- **`LunarLander-v3`:** Requires Box2D (`Box2D` prebuilt wheel or `gymnasium[box2d]` with SWIG and Python $\le 3.13$).
- **`ALE/Pong-v5`:** Requires `ale-py` and `opencv-python` (or `gymnasium[atari,accept-rom-license]`). Atari runs require a GPU and ~5.6 GB host RAM for the $100\,000$-transition `uint8` buffer.

---

## 10. Usage & Checkpoint Loading

### Running Verification & Baselines

```bash
# Run automated unit tests (Gymnasium rollout tests auto-skip if gymnasium is absent)
pytest -v

# Verify project integrity, checkpoint loading, and notebook outputs
python scripts/verify_project.py

# Evaluate saved checkpoints (requires gymnasium + Box2D for LunarLander)
python scripts/evaluate_checkpoints.py --episodes 20

# Run TreasureGrid random & BFS optimal baselines (requires gymnasium)
python scripts/run_treasure_grid_baselines.py --episodes 50
```

### Loading Any Saved Checkpoint in Python

```python
import torch
from src.agents import DQNAgent

agent = DQNAgent(state_dim=4, action_dim=2, hidden_dim=64, dueling=True)
agent.load_checkpoint("models/checkpoints/exercise_2/dqn_ex2_cartpole_dueling_best.pth")
agent.q_net.eval()
```

### Running Notebooks

Open any notebook under `notebooks/exercise_{1,2,3}/` in Jupyter (`jupyter lab`). Existing executed outputs, plots, and evaluation metrics are preserved in all 7 notebooks; set `QUICK_TEST = True` inside any notebook to run a fast smoke test before launching multi-seed training.

---

## 11. Reproducibility, Limitations & Future Work

### Reproducibility Checklist

- Deterministic per-seed initialization (`set_seed(seed)` sets Python, NumPy, and PyTorch PRNGs inside `DQNAgent.__init__`).
- Fixed training episode seeds (`seed * 10_000 + episode`) and strictly disjoint evaluation seeds (`100_000 + i`).
- Exact `ENV_CONFIGS` preserved in [src/utils/config.py](src/utils/config.py).

### Honest Limitations

1. **Three-Seed Statistical Power:** Only 3 seeds (`0, 1, 2`) were evaluated; high inter-seed variance (especially on Pong where seed 0 remains at `-21` for all Exercise 2 agents) keeps most return differences within min–max bands.
2. **Reduced Pong Budget:** Training for `300,000` steps rather than `1,000,000` means Pong agents do not reach the solved score (`18`), limiting Atari findings to early learning speed.
3. **Capacity Confound in Dueling Networks:** Dueling MLP/CNN heads contain roughly $2\times$ the parameters of standard heads, partially confounding architectural inductive bias with parameter capacity.
4. **Local Runtime Dependencies:** `gymnasium`, `Box2D`, and `ale-py` are not pre-installed in the local environment snapshot; live environment rollouts were executed earlier on Kaggle/Colab, while PyTorch networks, TD target math, BFS baselines, and all 25 checkpoints are verified locally.
5. **`TreasureGrid-v2` Step Ordering:** Traps move after the agent steps while treating the agent cell as occupied, slightly reducing contact lethality when a trap steps onto a free neighbor.

### Future Improvements

- Scale evaluation to 5–10 seeds with IQM / bootstrap confidence intervals (rliable).
- Extend `ALE/Pong-v5` runs to the full 1M–10M step regime and archive CNN `.pth` checkpoints via Git LFS.
- Parameter-matched Dueling ablations and Prioritized Experience Replay (PER) / Rainbow extensions.

---

## 12. References & Provenance

1. Mnih, V., Kavukcuoglu, K., Silver, D., et al. (2015). *Human-level control through deep reinforcement learning.* Nature, 518(7540), 529–533.
2. van Hasselt, H., Guez, A., & Silver, D. (2016). *Deep Reinforcement Learning with Double Q-learning.* AAAI.
3. Wang, Z., Schaul, T., Hessel, M., Hasselt, H., Lanctot, M., & Freitas, N. (2016). *Dueling Network Architectures for Deep Reinforcement Learning.* ICML.
4. Towers, M., et al. (2024). *Gymnasium: A Standard Interface for Reinforcement Learning Environments.*

**Academic Provenance:** Originally developed by Soummar Inas (November 2026) as part of the *Deep Reinforcement Learning* coursework (3ème Année SC IASD / AVDL, ESI-SBA, supervised by Pr. Abdelhamid Malki), subsequently refactored into a modular research and engineering codebase.
