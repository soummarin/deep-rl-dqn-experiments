# Methodology & Algorithmic Formulations

This document details the Markov Decision Process (MDP) settings, Q-learning algorithms, target update rules, network architectures, and evaluation methodology used across all experiments in this repository. Every equation matches the exact implementation in [src/agents/dqn_agent.py](../src/agents/dqn_agent.py), [src/networks/q_networks.py](../src/networks/q_networks.py), and [src/evaluation/evaluator.py](../src/evaluation/evaluator.py).

---

## 1. Deep Q-Network (DQN) Foundations

Consider a discounted episodic MDP $(\mathcal{S}, \mathcal{A}, P, R, \gamma)$ with discount factor $\gamma = 0.99$. A parameterized action-value network $Q(s, a; \theta)$ approximates the optimal action-value function $Q^*(s, a)$.

At environment step $t$, transitions $(s_t, a_t, r_t, s_{t+1}, d_t)$ are collected under an $\varepsilon$-greedy exploration policy:

$$
a_t = \begin{cases}
\text{Uniform}(\mathcal{A}) & \text{with probability } \varepsilon_t, \\
\arg\max_{a \in \mathcal{A}} Q(s_t, a; \theta) & \text{with probability } 1 - \varepsilon_t,
\end{cases}
$$

with a linear decay schedule over `decay_steps` environment steps:

$$
\varepsilon_t = \varepsilon_{\text{start}} + \min\!\left(1, \frac{t}{\text{decay\_steps}}\right)(\varepsilon_{\text{end}} - \varepsilon_{\text{start}}).
$$

### Terminal vs. Truncated Bootstrap Masking

In Gymnasium, an episode ends when `terminated or truncated`. Importantly, **only true task termination (`terminated = 1`) zeroes out future bootstrapping**; time-limit truncations (`truncated = 1`, `terminated = 0`) continue bootstrapping from $s'$:

$$
(1 - \text{terminated}_i) \in \{0, 1\}.
$$

### Standard DQN Target & Loss

Given a minibatch of $B$ transitions $(s_i, a_i, r_i, s'_i, \text{terminated}_i)$, standard DQN (Mnih et al., 2015) computes semi-gradient targets using a target network parameterized by $\theta^-$:

$$
y_i^{\text{DQN}} = r_i + \gamma (1 - \text{terminated}_i) \max_{a' \in \mathcal{A}} Q(s'_i, a'; \theta^-).
$$

The online network parameters $\theta$ are updated with Adam using:
- **MSE loss** on vector environments (`CartPole-v1`, `LunarLander-v3`, `TreasureGrid`):
  $$\mathcal{L}(\theta) = \frac{1}{B} \sum_{i=1}^B \left(Q(s_i, a_i; \theta) - y_i\right)^2$$
- **Huber (Smooth L1) loss** with global gradient norm clipping ($\|\nabla_\theta \mathcal{L}\|_2 \le 10.0$) on `ALE/Pong-v5`.

---

## 2. Exercise 1: Ablation Switches

Starting from the reference DQN agent, three orthogonal switches isolate each stabilizing component while holding hyperparameters and seeds `(0, 1, 2)` fixed:

1. **Target Network Update Mode (`target_update`)**:
   - **Hard update (reference):** Copy online weights every $C$ gradient steps:
     $$\theta^- \leftarrow \theta \quad \text{whenever } \text{updates} \bmod C = 0,$$
     with $C = 100$ (`CartPole-v1`), $250$ (`LunarLander-v3`), and $1\,000$ (`ALE/Pong-v5`).
   - **Soft (Polyak) update:** Update target weights smoothly after every gradient step ($\tau = 0.01$):
     $$\theta^- \leftarrow \tau \theta + (1 - \tau)\theta^-.$$

2. **Experience Replay (`use_replay=False`)**:
   - Reference uses uniform random sampling (`shuffle=True`) from capacity $100\,000$.
   - Ablation sets buffer capacity to `batch_size` ($B = 64$ for vector tasks, $B = 32$ for Pong) and sets `shuffle=False`, so each gradient step trains on the **$B$ most recent consecutive transitions in order**. On Pong, the $10\,000$-step warm-up (`learning_starts`) is retained.

3. **Target Network (`use_target_network=False`)**:
   - Removes $\theta^-$ from target computation and target updates, computing moving targets directly with the online network:
     $$y_i^{\text{no-target}} = r_i + \gamma (1 - \text{terminated}_i) \max_{a' \in \mathcal{A}} Q(s'_i, a'; \theta).$$

---

## 3. Exercise 2: Double DQN and Dueling DQN

### Double DQN Target (van Hasselt et al., 2016)

Standard Q-learning applies the $\max$ operator over noisy estimates, inducing positive maximization bias ($\mathbb{E}[\max_a \hat{Q}] \ge \max_a \mathbb{E}[\hat{Q}]$). Double DQN decouples action selection from action evaluation:

$$
a_i^* = \arg\max_{a' \in \mathcal{A}} Q(s'_i, a'; \theta),
$$

$$
y_i^{\text{DDQN}} = r_i + \gamma (1 - \text{terminated}_i) Q(s'_i, a_i^*; \theta^-).
$$

This requires one extra `torch.no_grad()` forward pass of `q_net` on $s'$, and guarantees $y_i^{\text{DDQN}} \le y_i^{\text{DQN}}$ pointwise whenever $Q(s', \cdot; \theta^-)$ is evaluated.

### Dueling Network Architecture (Wang et al., 2016)

Dueling Q-networks split representation after a shared feature extractor into a scalar state-value stream $V(s; \theta)$ and an action-advantage stream $A(s, a; \theta)$. Mean-advantage subtraction ensures identifiability of $V$ and $A$:

$$
Q(s, a; \theta) = V(s; \theta) + A(s, a; \theta) - \frac{1}{|\mathcal{A}|} \sum_{a' \in \mathcal{A}} A(s, a'; \theta).
$$

Notice that $\frac{1}{|\mathcal{A}|}\sum_a Q(s, a) = V(s)$ and $\arg\max_a Q(s, a) = \arg\max_a A(s, a)$.

### Value-Estimation Bias Protocol

To quantify overestimation empirically, each trained checkpoint runs $20$ greedy evaluation episodes ($\varepsilon = 0$, seeds $100\,000 + i$). At each visited step $t$, we compare the predicted greedy value $\hat{Q}_t = \max_a Q(s_t, a; \theta)$ against the realized discounted return-to-go:

$$
G_t = \sum_{k=0}^{T-1-t} \gamma^k r_{t+k}, \qquad \text{Bias} = \text{mean}(\hat{Q}_t - G_t).
$$

- On `CartPole-v1` and `LunarLander-v3`, truncated episodes omit future rewards beyond the cutoff $T$. We therefore evaluate only steps with at least $400$ remaining steps ($\gamma^{400} = 0.99^{400} \approx 0.018$), ensuring $G_t$ closely approximates the true infinite-horizon return; terminated episodes include all steps.
- On `ALE/Pong-v5`, rewards are clipped via $\text{sign}(r)$ during bias computation (`clip=True`) so $G_t$ lies on the same scale the network was trained to predict.

---

## 4. Exercise 3: `TreasureGrid` Environment Variants

`TreasureGrid` (`src/environments/treasure_grid.py`) is an $N \times N$ ($N=6$) discrete grid-world with four fixed interior wall cells, 2 traps, 1 treasure, 4 deterministic movement actions (`up`, `down`, `left`, `right`; hitting a wall or grid boundary leaves the agent in place), and horizon $4N^2 = 144$ steps.

| Version | Observation Space | Reward Function | Dynamics |
|---|---|---|---|
| `v0` (Reference) | Normalized 8-D coordinate vector $(a_r, a_c, t_r, t_c, x_{1r}, x_{1c}, x_{2r}, x_{2c}) / (N-1) \in [0,1]^8$ | $+1$ (treasure), $-1$ (trap), $-0.01$ per step, $-0.05$ extra on wall/border bump | Fixed treasure & traps; random reachable start cell |
| `v1` (Shaped) | Same 8-D vector as `v0` | Same terminal $\pm 1$, plus $0.05 (d_{\text{prev}} - d_{\text{new}}) - 0.01 - 0.05 \cdot \mathbb{I}_{\text{bump}}$ where $d$ is Manhattan distance to treasure | Same fixed layout as `v0` |
| `v2` (Grid + Dynamic) | Flattened $4 \times N \times N = 144$-D binary multi-channel tensor (channels: wall, agent, treasure, trap) | Same sparse reward as `v0` | Random treasure & trap placement per reset; each trap takes 1 random legal move (or stays) per step |

### Implementation Details & Baselines

- **Random baseline:** Uniformly samples `action_space` across 50 episodes (`seed = 1234 + i`).
- **BFS optimal baseline:** Computes the shortest trap-free, wall-free path via `bfs_shortest_action`; on `v2`, BFS replans at each step as traps move.
- **Note on `v2` step ordering (`treasure_grid.py` lines 212–220):** In `step()`, the agent moves first, then `_move_traps()` updates traps while treating `{self.agent, self.treasure, *self.walls}` as occupied. If the agent moves onto a trap cell, that trap could still randomly step onto an adjacent free cell before `hit_trap = self.agent in self.traps` is checked, slightly reducing trap lethality when traps are free to move away. This exact behavior was preserved for all `v2` training and evaluation runs and is documented here for transparency.
- **Note on `Len / BFS` ratio calculation:** In `EX3_CustomEnv.ipynb`, the baseline script (Cell 19) averages per-episode ratios $\frac{1}{K}\sum_i (L_i / \text{BFS}_i)$, whereas agent evaluation (Cell 27) computes the ratio of means $(\frac{1}{K}\sum_i L_i) / (\frac{1}{K}\sum_i \text{BFS}_{i,0})$.

---

## 5. Statistical Criterion Across Seeds

Every experiment trains 3 seeds (`0, 1, 2`) with identical architectures and hyperparameters. Following the project evaluation criterion, an observed performance difference $|\bar{x}_{\text{variant}} - \bar{x}_{\text{ref}}|$ is considered **meaningful (beyond seed noise)** only if it exceeds the wider of the two across-seed min–max ranges:

$$
|\bar{x}_{\text{variant}} - \bar{x}_{\text{ref}}| > \max\!\left(\max_s x_{\text{variant},s} - \min_s x_{\text{variant},s},\; \max_s x_{\text{ref},s} - \min_s x_{\text{ref},s}\right).
$$
