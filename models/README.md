# Model Checkpoint Inventory

This directory holds the trained PyTorch `state_dict` checkpoints (`*.pth`) exported from the best seed (by 20-episode greedy evaluation return) of each experimental variant.

## Storage & Availability Summary

- **Total checkpoints defined across Experiments 1–3:** 33
- **Present locally (`models/checkpoints/`):** 25 checkpoints (~1.16 MB total; well within standard Git limits without requiring Git LFS)
- **Missing locally:** 8 `ALE/Pong-v5` checkpoints (4 from Exercise 1, 4 from Exercise 2). These models were trained and evaluated on Kaggle GPU (`300,000` steps per run; ~29 minutes per run), and their numerical results, learning curves, bias measurements, and gameplay video ([pong_random_vs_dueling_seed2.mp4](../results/videos/pong_random_vs_dueling_seed2.mp4)) are preserved in the executed notebooks and `results/`. Their binary `.pth` weight files were not downloaded into this local repository snapshot.

Full machine-readable metadata is available in [checkpoint_inventory.csv](checkpoint_inventory.csv).

## Missing Checkpoints (`ALE/Pong-v5`, 8 Files)

The following 8 checkpoints were produced during the original Kaggle GPU runs (`EX1_Ablation_Pong.ipynb` cell 42 and `EX2_DDQN_Dueling_Pong.ipynb` cell 45) but are **not present in this local repository**.

| Expected Filename | Target Path | Experiment | Variant / Agent | Architecture | Params | Est. Size | Best Seed | Recorded Greedy Mean |
|---|---|---|---|---|---:|---:|---:|---:|
| `dqn_pong_hard_best.pth` | `models/checkpoints/exercise_1/` | Exercise 1 | DQN (hard target, $C=1000$) | Nature CNN | 1,687,206 | ~6.75 MB | 1 | -13.0 |
| `dqn_pong_soft_best.pth` | `models/checkpoints/exercise_1/` | Exercise 1 | DQN (soft target, $\tau=0.01$) | Nature CNN | 1,687,206 | ~6.75 MB | 1 | 1.4 |
| `dqn_pong_noreplay_best.pth` | `models/checkpoints/exercise_1/` | Exercise 1 | DQN (no experience replay) | Nature CNN | 1,687,206 | ~6.75 MB | 0 | -21.0 |
| `dqn_pong_notarget_best.pth` | `models/checkpoints/exercise_1/` | Exercise 1 | DQN (no target network) | Nature CNN | 1,687,206 | ~6.75 MB | 2 | -8.6 |
| `dqn_ex2_pong_dqn_best.pth` | `models/checkpoints/exercise_2/` | Exercise 2 | Standard DQN | Nature CNN | 1,687,206 | ~6.75 MB | 1 | -13.1 |
| `dqn_ex2_pong_double_best.pth` | `models/checkpoints/exercise_2/` | Exercise 2 | Double DQN | Nature CNN | 1,687,206 | ~6.75 MB | 1 | -7.0 |
| `dqn_ex2_pong_dueling_best.pth` | `models/checkpoints/exercise_2/` | Exercise 2 | Dueling DQN | Dueling CNN | 3,293,863 | ~13.18 MB | 2 | 12.3 |
| `dqn_ex2_pong_duelingdouble_best.pth` | `models/checkpoints/exercise_2/` | Exercise 2 | Dueling Double DQN | Dueling CNN | 3,293,863 | ~13.18 MB | 2 | 1.4 |

### How to Resolve or Reproduce the Missing Pong Checkpoints

1. **Retrieve from the original Kaggle Notebooks (exact weights):** Download the `dqn_pong_*_best.pth` and `dqn_ex2_pong_*_best.pth` output files from the original Kaggle notebook outputs (`ex1-ablation-pong` and `ex2-ddqn-dueling-pong`) and place them in `models/checkpoints/exercise_1/` and `models/checkpoints/exercise_2/`, respectively.
2. **Reproduce via re-training (GPU required):** Re-run [EX1_Ablation_Pong.ipynb](../notebooks/exercise_1/EX1_Ablation_Pong.ipynb) and [EX2_DDQN_Dueling_Pong.ipynb](../notebooks/exercise_2/EX2_DDQN_Dueling_Pong.ipynb) on a CUDA GPU with `TOTAL_STEPS = 300_000` and `SEEDS = (0, 1, 2)` after installing `ale-py` and `opencv-python`. Note that all 8 files together occupy ~79.3 MB; **track `*.pth` with Git LFS before pushing them to GitHub** (see below).

## Present Checkpoints (25 Files)

### Exercise 1 — DQN Ablations (`models/checkpoints/exercise_1/`)

| Checkpoint | Environment | Variant | Architecture | Params | Size | Best Seed | Greedy Mean |
|---|---|---|---:|---:|---:|---:|---:|
| `dqn_cartpole_hard_best.pth` | `CartPole-v1` | DQN (hard target, $C=100$) | MLP `4->64->64->2` | 4,610 | 21.4 KB | 1 | 500.0 |
| `dqn_cartpole_soft_best.pth` | `CartPole-v1` | DQN (soft target, $\tau=0.01$) | MLP `4->64->64->2` | 4,610 | 21.4 KB | 0 | 500.0 |
| `dqn_cartpole_noreplay_best.pth` | `CartPole-v1` | DQN (no experience replay) | MLP `4->64->64->2` | 4,610 | 21.5 KB | 1 | 485.2 |
| `dqn_cartpole_notarget_best.pth` | `CartPole-v1` | DQN (no target network) | MLP `4->64->64->2` | 4,610 | 21.5 KB | 2 | 500.0 |
| `dqn_lunarlander_hard_best.pth` | `LunarLander-v3` | DQN (hard target, $C=250$) | MLP `8->128->128->4` | 18,180 | 75.7 KB | 2 | 247.8 |
| `dqn_lunarlander_soft_best.pth` | `LunarLander-v3` | DQN (soft target, $\tau=0.01$) | MLP `8->128->128->4` | 18,180 | 75.7 KB | 0 | 225.7 |
| `dqn_lunarlander_noreplay_best.pth` | `LunarLander-v3` | DQN (no experience replay) | MLP `8->128->128->4` | 18,180 | 75.8 KB | 0 | -15.4 |
| `dqn_lunarlander_notarget_best.pth` | `LunarLander-v3` | DQN (no target network) | MLP `8->128->128->4` | 18,180 | 75.8 KB | 2 | 227.1 |

### Exercise 2 — Double DQN & Dueling DQN (`models/checkpoints/exercise_2/`)

> Note: By SHA-256 verification, `dqn_ex2_cartpole_dqn_best.pth` is identical to `dqn_cartpole_hard_best.pth`, and `dqn_ex2_lunarlander_dqn_best.pth` is identical to `dqn_lunarlander_hard_best.pth`, because Exercise 2 reused the Exercise 1 reference DQN runs.

| Checkpoint | Environment | Agent | Architecture | Params | Size | Best Seed | Greedy Mean |
|---|---|---|---:|---:|---:|---:|---:|
| `dqn_ex2_cartpole_dqn_best.pth` | `CartPole-v1` | Standard DQN | MLP `4->64->64->2` | 4,610 | 21.4 KB | 1 | 500.0 |
| `dqn_ex2_cartpole_double_best.pth` | `CartPole-v1` | Double DQN | MLP `4->64->64->2` | 4,610 | 21.5 KB | 1 | 500.0 |
| `dqn_ex2_cartpole_dueling_best.pth` | `CartPole-v1` | Dueling DQN | Dueling MLP `4->64->V/A->2` | 8,835 | 39.5 KB | 0 | 500.0 |
| `dqn_ex2_cartpole_duelingdouble_best.pth` | `CartPole-v1` | Dueling Double DQN | Dueling MLP `4->64->V/A->2` | 8,835 | 39.6 KB | 0 | 500.0 |
| `dqn_ex2_lunarlander_dqn_best.pth` | `LunarLander-v3` | Standard DQN | MLP `8->128->128->4` | 18,180 | 75.7 KB | 2 | 247.8 |
| `dqn_ex2_lunarlander_double_best.pth` | `LunarLander-v3` | Double DQN | MLP `8->128->128->4` | 18,180 | 75.7 KB | 1 | 258.6 |
| `dqn_ex2_lunarlander_dueling_best.pth` | `LunarLander-v3` | Dueling DQN | Dueling MLP `8->128->V/A->4` | 34,821 | 143.4 KB | 2 | 244.7 |
| `dqn_ex2_lunarlander_duelingdouble_best.pth` | `LunarLander-v3` | Dueling Double DQN | Dueling MLP `8->128->V/A->4` | 34,821 | 143.5 KB | 0 | 242.1 |

### Exercise 3 — TreasureGrid Custom Environment (`models/checkpoints/exercise_3/`)

| Checkpoint | Environment | Agent | Architecture | Params | Size | Best Seed | Greedy Mean |
|---|---|---|---:|---:|---:|---:|---:|
| `ex3_v0_dqn_best.pth` | `TreasureGrid-v0` | Standard DQN | MLP `8->64->64->4` | 4,996 | 23.0 KB | 2 | 0.958 |
| `ex3_v0_double_best.pth` | `TreasureGrid-v0` | Double DQN | MLP `8->64->64->4` | 4,996 | 23.1 KB | 2 | 0.963 |
| `ex3_v0_dueling_best.pth` | `TreasureGrid-v0` | Dueling DQN | Dueling MLP `8->64->V/A->4` | 9,221 | 41.0 KB | 0 | 0.963 |
| `ex3_v1_dqn_best.pth` | `TreasureGrid-v1` | Standard DQN | MLP `8->64->64->4` | 4,996 | 23.0 KB | 0 | -1.340 |
| `ex3_v1_double_best.pth` | `TreasureGrid-v1` | Double DQN | MLP `8->64->64->4` | 4,996 | 23.1 KB | 1 | 1.136 |
| `ex3_v1_dueling_best.pth` | `TreasureGrid-v1` | Dueling DQN | Dueling MLP `8->64->V/A->4` | 9,221 | 41.0 KB | 0 | 1.136 |
| `ex3_v2_dqn_best.pth` | `TreasureGrid-v2` | Standard DQN | MLP `144->64->64->4` | 13,700 | 57.8 KB | 1 | 0.373 |
| `ex3_v2_double_best.pth` | `TreasureGrid-v2` | Double DQN | MLP `144->64->64->4` | 13,700 | 57.9 KB | 0 | 0.179 |
| `ex3_v2_dueling_best.pth` | `TreasureGrid-v2` | Dueling DQN | Dueling MLP `144->64->V/A->4` | 17,925 | 75.9 KB | 1 | 0.263 |

## Loading a Checkpoint in Python

```python
import torch
from src.networks import QNetwork, DuelingQNetwork

# Example 1: Standard MLP on CartPole-v1
net = QNetwork(state_dim=4, action_dim=2, hidden_dim=64)
net.load_state_dict(
    torch.load("models/checkpoints/exercise_1/dqn_cartpole_soft_best.pth", map_location="cpu", weights_only=True)
)
net.eval()

# Example 2: Dueling MLP on TreasureGrid-v1
dueling_net = DuelingQNetwork(state_dim=8, action_dim=4, hidden_dim=64)
dueling_net.load_state_dict(
    torch.load("models/checkpoints/exercise_3/ex3_v1_dueling_best.pth", map_location="cpu", weights_only=True)
)
dueling_net.eval()
```

## Git LFS Consideration

While the 25 existing MLP checkpoints total ~1.16 MB, the CNN Pong checkpoints (`1,687,206` parameters ≈ 6.75 MB each; `3,293,863` parameters ≈ 13.18 MB each) would add ~79 MB if all 8 were stored in Git history. If future commits add CNN checkpoints or raw `.pkl` training traces, configure Git LFS (`git lfs track "*.pth"`) prior to committing.
