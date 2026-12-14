# System Architecture & Codebase Design

This document describes the modular software architecture in `src/`, the neural network topologies, the replay buffer designs, and how the codebase maps onto the seven experimental notebooks and 25 saved `.pth` checkpoints.

---

## 1. Repository Module Map

```text
src/
├── agents/
│   └── dqn_agent.py          # Unified DQNAgent (hard/soft, replay toggle, target toggle, Double, Dueling)
├── networks/
│   └── q_networks.py         # QNetwork, DuelingQNetwork, NatureCNNQNetwork, DuelingCNNQNetwork
├── environments/
│   ├── treasure_grid.py      # Custom TreasureGridEnv (v0/v1/v2) + BFS shortest-path oracle
│   └── atari_wrappers.py     # Mnih et al. (2015) ALE/Pong-v5 preprocessing pipeline
├── evaluation/
│   └── evaluator.py          # Episodic/step training loops, greedy evaluation, bias measurement
└── utils/
    ├── config.py             # Canonical ENV_CONFIGS dataclass & linear epsilon schedule
    ├── replay_memory.py      # ReplayMemory (deque) & Uint8ReplayMemory (pre-allocated circular buffer)
    ├── plotting.py           # Mean/min-max learning curve, greedy strip, and bias scatter plots
    └── seed.py               # Reproducible seeding & CUDA/CPU device selection
```

### Design Principles

1. **Algorithmic Unity:** Instead of maintaining seven separate copies of `DQNAgent` and `ReplayMemory`, `src/agents/dqn_agent.py` unifies all experimental configurations behind explicit boolean/string flags (`target_update`, `use_replay`, `use_target_network`, `double_dqn`, `dueling`, `loss_type`, `grad_clip`).
2. **Exact `state_dict` Compatibility:** Layer attribute names (`fc1`, `fc2`, `out`, `body`, `v1`, `v2`, `a1`, `a2`, `conv1`, `conv2`, `conv3`) match the original notebook classes verbatim so every saved `.pth` checkpoint loads cleanly with `strict=True` and `weights_only=True`.
3. **Memory Efficiency for Pixels:** `Uint8ReplayMemory` stores stacked $4 \times 84 \times 84$ frames as `np.uint8` (~56 KB per transition, ~5.6 GB for $100\,000$ transitions) rather than `float32` (~226 KB per transition), casting to `float32` and normalizing by `/ 255.0` inside `NatureCNNQNetwork` and `DuelingCNNQNetwork`.

---

## 2. Network Architectures & Parameter Counts

### Vector Environments (MLP)

| Environment | Standard Architecture (`QNetwork`) | Standard Params | Dueling Architecture (`DuelingQNetwork`) | Dueling Params |
|---|---|---:|---|---:|
| `CartPole-v1` | `4 -> 64 -> 64 -> 2` (ReLU) | 4,610 | Shared `4 -> 64` (ReLU), $V$: `64 -> 64 -> 1`, $A$: `64 -> 64 -> 2` | 8,835 |
| `LunarLander-v3` | `8 -> 128 -> 128 -> 4` (ReLU) | 18,180 | Shared `8 -> 128` (ReLU), $V$: `128 -> 128 -> 1`, $A$: `128 -> 128 -> 4` | 34,821 |
| `TreasureGrid-v0 / v1` | `8 -> 64 -> 64 -> 4` (ReLU) | 4,996 | Shared `8 -> 64` (ReLU), $V$: `64 -> 64 -> 1`, $A$: `64 -> 64 -> 4` | 9,221 |
| `TreasureGrid-v2` | `144 -> 64 -> 64 -> 4` (ReLU) | 13,700 | Shared `144 -> 64` (ReLU), $V$: `64 -> 64 -> 1`, $A$: `64 -> 64 -> 4` | 17,925 |

### Pixel Environment (`ALE/Pong-v5`, Nature CNN)

Input tensor shape: `(B, 4, 84, 84)` `uint8` normalized internally to `[0.0, 1.0]`.

- **Shared Convolutional Trunk (both standard and dueling):**
  1. `Conv2d(4, 32, kernel_size=8, stride=4)` + ReLU $\rightarrow (32, 20, 20)$
  2. `Conv2d(32, 64, kernel_size=4, stride=2)` + ReLU $\rightarrow (64, 9, 9)$
  3. `Conv2d(64, 64, kernel_size=3, stride=1)` + ReLU $\rightarrow (64, 7, 7) = 3\,136$ flattened features
- **Standard Head (`NatureCNNQNetwork`):** `Linear(3136, 512)` + ReLU $\rightarrow$ `Linear(512, 6)` $\Rightarrow$ **1,687,206 parameters**.
- **Dueling Head (`DuelingCNNQNetwork`):**
  - Value stream $V(s)$: `Linear(3136, 512)` + ReLU $\rightarrow$ `Linear(512, 1)`
  - Advantage stream $A(s, a)$: `Linear(3136, 512)` + ReLU $\rightarrow$ `Linear(512, 6)`
  - Aggregation: $Q(s, a) = V(s) + A(s, a) - \frac{1}{6}\sum_{a'} A(s, a')$ $\Rightarrow$ **3,293,863 parameters** (~1.95$\times$ standard CNN).

---

## 3. Data Flow During Training & Evaluation

```text
Environment (Gymnasium)
   │  reset(seed=seed*10_000 + episode)
   ▼
state ──► DQNAgent.act(state, eps) ──► action
                                          │
   ┌──────────────────────────────────────┘
   ▼
env.step(action) ──► (next_state, reward, terminated, truncated, info)
   │  (Pong: train_reward = sign(reward), score += true reward)
   ▼
DQNAgent.step(state, action, train_reward, next_state, terminated)
   ├─► ReplayMemory / Uint8ReplayMemory.push(...)
   └─► if env_steps >= learning_starts and env_steps % learn_every == 0:
         batch = memory.sample(batch_size)
         targets = compute_targets(...)        # DQN / Double DQN / No-target
         loss = MSE or SmoothL1(Q(s, a), targets)
         optimizer.step() (+ optional grad_clip=10)
         update_target_network()               # hard every C, or Polyak tau=0.01
```

---

## 4. Environment & Hyperparameter Matrix

| Hyperparameter | `CartPole-v1` | `LunarLander-v3` | `ALE/Pong-v5` | `TreasureGrid-v0/v1/v2` |
|---|---|---|---|---|
| Network | MLP (`hidden_dim=64`) | MLP (`hidden_dim=128`) | Nature CNN (`512`) | MLP (`hidden_dim=64`) |
| Optimizer / `lr` | Adam / `5e-4` | Adam / `5e-4` | Adam / `1e-4` | Adam / `5e-4` |
| Discount $\gamma$ | `0.99` | `0.99` | `0.99` | `0.99` |
| Replay capacity | `100,000` | `100,000` | `100,000` (`uint8`) | `100,000` |
| Batch size $B$ | `64` | `64` | `32` | `64` |
| `learn_every` | `1` | `4` | `1` | `1` |
| Warm-up `learning_starts` | `64` | `64` | `10,000` | `64` |
| Hard target period $C$ | `100` | `250` | `1,000` | `100` |
| Soft target $\tau$ (Ex. 1) | `0.01` | `0.01` | `0.01` | — |
| $\varepsilon_{\text{start}} \to \varepsilon_{\text{end}}$ | `1.0 -> 0.05` | `1.0 -> 0.05` | `1.0 -> 0.01` | `1.0 -> 0.05` |
| $\varepsilon$ decay steps | `10,000` | `25,000` | `300,000` | `15,000` |
| Loss / Grad clip | MSE / None | MSE / None | Huber / `10.0` | MSE / None |
| Training budget | `300` episodes | `800` episodes | `300,000` steps | `600` episodes |
| Max episode length | `500` | `1,000` | 1 game (to 21 pts) | `144` ($4N^2$) |
| Solved criterion | $\ge 475$ | $\ge 200$ | $\ge 18$ | Optimal BFS length |
