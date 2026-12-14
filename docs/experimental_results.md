# Experimental Results & Comparative Analysis

All values below are extracted directly from the executed notebooks and tabulated in `results/tables/`. Across all experiments, training used random seeds `0, 1, 2`, and greedy evaluation ($\varepsilon = 0$) ran on 20 held-out episodes (`seeds = 100_000 .. 100_019`). Reported intervals denote **`mean [min, max]` across the 3 seeds**.

---

## 1. Exercise 1: DQN Ablation Study (36 Runs)

### Summary Table ([ex1_ablation_summary.csv](../results/tables/ex1_ablation_summary.csv))

| Environment | Variant | Train Score (`mean [min, max]`) | Greedy Eval (`mean [min, max]`) | $\Delta$ Greedy vs. Ref | Exceeds Seed Band (Train / Greedy) |
|---|---|---:|---:|---:|:---:|
| **CartPole-v1** | DQN hard (ref.) | `270.4 [226.4, 306.6]` | `309.2 [155.8, 500.0]` | `0.0` | `- / -` |
| | DQN soft ($\tau=0.01$) | `374.4 [336.5, 413.2]` | `489.6 [469.0, 500.0]` | `+180.5` | **yes** / no |
| | No replay | `282.2 [229.1, 312.7]` | `394.4 [340.3, 485.2]` | `+85.3` | no / no |
| | No target network | `322.5 [296.3, 337.0]` | `311.3 [199.0, 500.0]` | `+2.2` | no / no |
| **LunarLander-v3** | DQN hard (ref.) | `233.6 [228.5, 240.3]` | `226.1 [196.1, 247.8]` | `0.0` | `- / -` |
| | DQN soft ($\tau=0.01$) | `224.3 [190.8, 247.6]` | `199.7 [184.2, 225.7]` | `-26.5` | no / no |
| | No replay | `-112.0 [-168.4, -63.4]` | `-63.5 [-107.3, -15.4]` | `-289.7` | **yes** / **yes** |
| | No target network | `238.2 [228.7, 252.7]` | `204.9 [183.9, 227.1]` | `-21.2` | no / no |
| **ALE/Pong-v5** *(300k)* | DQN hard (ref.) | `-18.3 [-21.0, -13.1]` | `-18.3 [-21.0, -13.0]` | `0.0` | `- / -` |
| | DQN soft ($\tau=0.01$) | `-8.8 [-10.8, -5.9]` | `-4.1 [-11.7, 1.4]` | `+14.2` | **yes** / **yes** |
| | No replay | `-21.0 [-21.0, -20.9]` | `-21.0 [-21.0, -21.0]` | `-2.7` | no / no |
| | No target network | `-14.9 [-20.9, -11.2]` | `-13.1 [-21.0, -8.6]` | `+5.2` | no / no |

### Key Findings

1. **Experience replay is the single most indispensable ingredient.** Removing replay causes complete failure on `LunarLander-v3` (`-112.0` train, `-63.5` greedy vs. `+226.1` reference, bands completely disjoint) and zero learning on `ALE/Pong-v5` (`-21.0` across all 3 seeds). On `CartPole-v1`, training with $B=64$ consecutive correlated transitions yields extreme oscillations and wide seed variance.
2. **Target networks stabilize Q-value estimates and TD losses.** Removing $\theta^-$ does not always collapse episode return within short budgets (`311.3` greedy on CartPole, `204.9` on LunarLander), but predicted Q-values diverge dramatically on `CartPole-v1`: minibatch mean $Q$ climbs to $\approx 750$ on average (exceeding $1\,700$ on one seed) against the theoretical return bound $1/(1-\gamma) = 100$, and MSE loss increases by roughly two orders of magnitude. On `LunarLander-v3`, mean predicted $Q$ also rises above the reference ($\approx 68$ vs. $\approx 55$).
3. **Soft ($\tau=0.01$) vs. hard updates:** Soft updates outperform hard updates beyond the min–max seed band during training on `CartPole-v1` (`374.4` vs. `270.4`) and on both training (`-8.8` vs. `-18.3`) and greedy evaluation (`-4.1` vs. `-18.3`) on 300k-step `ALE/Pong-v5`, while performing comparably on `LunarLander-v3` (`199.7` vs. `226.1`). Note that on `CartPole-v1` greedy scores, the soft vs. hard difference (`+180.5`) stays inside the wide reference seed band (`[155.8, 500.0]`), making CartPole's greedy difference suggestive rather than conclusive.
4. **Pong budget caveat:** Due to Kaggle runtime constraints (~29 minutes per 300k-step run across 24 Pong runs total), Pong used `300,000` environment steps rather than `1,000,000`. No Pong agent reaches the solved threshold (`+18`), so Pong results reflect early-training learning dynamics.

---

## 2. Exercise 2: Double DQN and Dueling DQN (36 Runs)

### Performance Summary ([ex2_extensions_summary.csv](../results/tables/ex2_extensions_summary.csv))

| Environment | Agent | Train Score (`mean [min, max]`) | Greedy Eval (`mean [min, max]`) | $\Delta$ Greedy vs. DQN | Exceeds Seed Band (Train / Greedy) |
|---|---|---:|---:|---:|:---:|
| **CartPole-v1** | DQN | `270.4 [226.4, 306.6]` | `309.2 [155.8, 500.0]` | `0.0` | `- / -` |
| | Double DQN | `282.0 [222.3, 320.3]` | `290.2 [171.3, 500.0]` | `-19.0` | no / no |
| | Dueling DQN | `295.1 [231.9, 344.9]` | `500.0 [500.0, 500.0]` | `+190.8` | no / no |
| | Dueling Double DQN | `315.2 [234.8, 355.5]` | `369.5 [172.6, 500.0]` | `+60.3` | no / no |
| **LunarLander-v3** | DQN | `233.6 [228.5, 240.3]` | `226.1 [196.1, 247.8]` | `0.0` | `- / -` |
| | Double DQN | `232.8 [221.2, 249.0]` | `241.2 [232.3, 258.6]` | `+15.1` | no / no |
| | Dueling DQN | `213.0 [184.6, 239.9]` | `232.3 [225.1, 244.7]` | `+6.2` | no / no |
| | Dueling Double DQN | `237.2 [226.3, 253.0]` | `225.6 [199.1, 242.1]` | `-0.6` | no / no |
| **ALE/Pong-v5** *(300k)* | DQN | `-18.3 [-21.0, -13.1]` | `-18.3 [-21.0, -13.0]` | `0.0` | `- / -` |
| | Double DQN | `-17.8 [-20.9, -11.6]` | `-16.3 [-21.0, -7.0]` | `+2.0` | no / no |
| | Dueling DQN | `-10.6 [-21.0, -4.6]` | `-0.6 [-21.0, 12.4]` | `+17.7` | no / no |
| | Dueling Double DQN | `-14.0 [-21.0, -10.3]` | `-6.3 [-21.0, 1.4]` | `+12.1` | no / no |

### Overestimation Bias Summary ([ex2_bias_summary.csv](../results/tables/ex2_bias_summary.csv))

| Environment | Agent | Mean $\hat{Q}$ | Mean Real $G$ | Bias $\hat{Q}-G$ (`mean [min, max]`) | Bias at $s_0$ | Exceeds Band vs. DQN |
|---|---|---:|---:|---:|---:|:---:|
| **CartPole-v1** | DQN | `100.60` | `71.68` | `+28.92 [19.44, 35.24]` | `+40.96` | `-` |
| | Double DQN | `128.50` | `68.73` | `+59.77 [36.37, 79.49]` | `+61.87` | no |
| | Dueling DQN | `126.28` | `98.87` | `+27.41 [22.00, 36.29]` | `+27.12` | no |
| | Dueling Double DQN | `89.14` | `76.62` | **`+12.52 [7.67, 15.89]`** | `+17.64` | **yes** |
| **LunarLander-v3** | DQN | `56.02` | `47.70` | `+8.33 [5.54, 13.04]` | `+23.76` | `-` |
| | Double DQN | `61.45` | `56.02` | `+5.43 [-4.76, 10.71]` | `+7.31` | no |
| | Dueling DQN | `60.25` | `48.68` | `+11.57 [-6.23, 29.30]` | `+9.50` | no |
| | Dueling Double DQN | `58.57` | `47.10` | `+11.47 [5.06, 19.71]` | `+9.87` | no |
| **ALE/Pong-v5** *(clipped)* | DQN | `-0.58` | `-1.82` | `+1.24 [1.22, 1.25]` | `+0.84` | `-` |
| | Double DQN | `-1.01` | `-1.75` | `+0.74 [0.48, 1.18]` | `+0.23` | no |
| | Dueling DQN | `+0.48` | `-0.72` | `+1.20 [0.68, 1.48]` | `+1.18` | no |
| | Dueling Double DQN | `-0.15` | `-0.85` | **`+0.71 [0.45, 0.93]`** | `+0.56` | **yes** |

### Key Findings

1. **Dueling DQN achieves the strongest nominal returns:** It hits `500.0` across all 3 CartPole seeds and produces the best Pong checkpoint (`seed 2`, greedy mean `+12.3`/`+12.4`, winning `21–6` against the built-in Atari opponent in the recorded demo video vs. `1–21` for a random agent). However, because the dueling architecture doubles the head parameter count (`4,610 -> 8,835` on CartPole, `1.69M -> 3.29M` on Pong) and seed bands overlap (`Pong seed 0` stays at `-21` for every agent), no return improvement clears the min–max significance bar with 3 seeds.
2. **Dueling Double DQN yields the lowest bias on CartPole and Pong:** It is the only agent whose bias reduction exceeds the seed band on `CartPole-v1` (`+12.52` vs. `+28.92`) and `ALE/Pong-v5` (`+0.71` vs. `+1.24`). However, lower estimation bias does not automatically yield higher returns (its CartPole greedy mean is `369.5` vs. `500.0` for Dueling DQN).
3. **Double DQN alone does not guarantee lower bias or higher return on standard benchmarks:** While Double DQN slightly reduces bias on LunarLander (`+5.43` vs. `+8.33`) and Pong (`+0.74` vs. `+1.24`), on CartPole its bias increases (`+59.77`) with lower greedy returns on seeds 0 and 2.

---

## 3. Exercise 3: `TreasureGrid` Custom Environment (27 Runs + Baselines)

### Baselines (50 Episodes, Seed `1234+i`; [ex3_baselines.csv](../results/tables/ex3_baselines.csv))

| Version | Policy | Mean Return | Success Rate | Mean Length | Len / BFS Ratio |
|---|---|---:|---:|---:|---:|
| `v0` (sparse) | Random | `-0.859` | `0.36` | `26.7` | `9.60` |
| `v0` (sparse) | BFS Optimal | `+0.959` | `1.00` | `5.1` | `1.00` |
| `v1` (shaped) | Random | `-0.743` | `0.42` | `25.9` | `6.64` |
| `v1` (shaped) | BFS Optimal | `+1.133` | `1.00` | `5.1` | `1.00` |
| `v2` (grid + dynamic) | Random | `-1.018` | `0.54` | `48.8` | `11.72` |
| `v2` (grid + dynamic) | BFS Replanning | `+0.955` | `1.00` | `5.5` | `1.10` |

### Agent Evaluation (20 Greedy Episodes, Mean BFS0 = `4.65`; [ex3_evaluation_summary.csv](../results/tables/ex3_evaluation_summary.csv))

| Version | Agent | Train Score (last 100) | Greedy Return | Success Rate | Mean Length | Len / BFS |
|---|---|---|---|---|---|---|
| `v0` | DQN | `0.083 [-0.723, 0.888]` | `0.803 [0.721, 0.958]` | `0.933 [0.900, 1.000]` | `13.983 [5.150, 18.750]` | `3.007 [1.108, 4.032]` |
| `v0` | Double DQN | `0.905 [0.857, 0.939]` | `0.956 [0.952, 0.963]` | **`1.000 [1.000, 1.000]`** | `5.383 [4.650, 5.750]` | `1.158 [1.000, 1.237]` |
| `v0` | Dueling DQN | `0.932 [0.926, 0.940]` | `0.924 [0.846, 0.963]` | `0.983 [0.950, 1.000]` | `6.883 [4.650, 11.350]` | `1.480 [1.000, 2.441]` |
| `v1` | DQN | `-1.368 [-1.583, -1.111]` | `-1.360 [-1.400, -1.340]` | **`0.000 [0.000, 0.000]`** | `144.000 [144.000, 144.000]` | `30.968 [30.968, 30.968]` |
| `v1` | Double DQN | `1.121 [1.114, 1.131]` | `1.135 [1.132, 1.136]` | **`1.000 [1.000, 1.000]`** | `4.783 [4.650, 5.050]` | **`1.029 [1.000, 1.086]`** |
| `v1` | Dueling DQN | `0.825 [0.264, 1.124]` | `0.957 [0.741, 1.136]` | `0.933 [0.850, 1.000]` | `14.117 [4.650, 25.250]` | `3.036 [1.000, 5.430]` |
| `v2` | DQN | `-0.386 [-0.462, -0.315]` | `-0.152 [-0.504, 0.373]` | `0.633 [0.500, 0.850]` | `40.617 [24.650, 57.150]` | `8.735 [5.301, 12.290]` |
| `v2` | Double DQN | `-0.135 [-0.200, -0.064]` | `0.112 [0.026, 0.179]` | `0.683 [0.650, 0.700]` | `27.250 [24.400, 31.800]` | `5.860 [5.247, 6.839]` |
| `v2` | Dueling DQN | `-0.380 [-0.576, -0.263]` | `-0.304 [-0.887, 0.263]` | `0.650 [0.600, 0.750]` | `33.017 [13.700, 44.650]` | `7.100 [2.946, 9.602]` |

### Key Findings

1. **`v1` provides the clearest failure case of vanilla DQN overestimation:** Under Manhattan reward shaping, plain DQN Q-values spike above `10` during mid-training (`ex3_qvalues_v1.png`), and every seed collapses to `0.00` greedy success (spinning until the 144-step truncation limit). Double DQN curbs overestimation completely and solves `v1` near-optimally (`1.00` success, `1.03x` BFS length).
2. **`v2` highlights non-stationarity challenges:** Random maps encoded as 144-D flat grids plus moving traps keep all agents in the `0.63–0.68` success range (substantially above the `0.54` 50-episode random baseline and with ~1.2–1.8$\times$ shorter episodes than random), with Double DQN leading on greedy return (`+0.112`) and episode length (`27.3` steps), though seed bands overlap.
