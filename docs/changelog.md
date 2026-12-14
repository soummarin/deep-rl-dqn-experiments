# Technical Changelog

All refactoring, engineering, documentation, and bug-fix changes introduced during repository professionalization are logged below. No original trained models or experimental outcomes were altered or overwritten.

## Architectural & Code Refactoring

1. **Modular Package Structure (`src/`):**
   - Extracted duplicated definitions of `set_seed`, `QNetwork`, `DuelingQNetwork`, `NatureCNNQNetwork`, `DuelingCNNQNetwork`, `ReplayMemory`, `Uint8ReplayMemory`, `DQNAgent`, `epsilon_at`, `train_episodic`, `train_steps`, `evaluate_greedy`, `measure_value_bias`, and plotting helpers from the seven notebooks into reusable, type-annotated modules under `src/`.
   - Preserved exact `nn.Module` parameter attribute names (`fc1`, `fc2`, `out`, `body`, `v1`, `v2`, `a1`, `a2`, `conv1`, `conv2`, `conv3`) so all 25 existing `.pth` checkpoints load cleanly with `strict=True` and `weights_only=True`.

2. **Custom Environment Fixes (`src/environments/treasure_grid.py`):**
   - Updated Gymnasium registration `entry_point` from `"treasure_grid:TreasureGridEnv"` to `"src.environments.treasure_grid:TreasureGridEnv"` and guarded registration against duplicate-import errors via `if _env_id not in gym.envs.registry:`.
   - Fixed a potential infinite loop in `TreasureGridEnv.__init__` when fewer than 2 free cells remain for `fixed_traps`, and added explicit validation for `n >= 2` and `version in {"v0", "v1", "v2"}` using `ValueError` instead of `assert`.
   - Preserved all RNG calls (`self._np_random = np.random.default_rng(seed)`), reward constants, observation scaling, and step transition semantics verbatim so checkpoint evaluation remains scientifically identical.

3. **Notebook Portability & Presentation (`notebooks/`):**
   - Replaced Kaggle-only hardcoded `EX1_DIR` lookup in `EX2_DDQN_Dueling_Pong.ipynb` (and fallback lookups in CartPole/LunarLander EX2 notebooks) with local-first resolution (`../../models/checkpoints/...`, `./runs_*`, then `/kaggle/input/...`).
   - Updated `EX3_CustomEnv.ipynb` imports to locate the repository root dynamically and import `src.environments.treasure_grid`.
   - Cleaned homework-oriented Markdown titles, prompts ("to complete with your results"), and inline broken `%pip` notes while keeping all executed training/evaluation cell outputs, charts, tables, and the embedded Pong evaluation video intact.

4. **Asset Extraction & Inventory (`results/`, `models/`, `reports/`):**
   - Extracted all 38 matplotlib PNG plots from the 7 executed notebooks into `results/figures/exercise_{1,2,3}/`.
   - Extracted the embedded Pong evaluation gameplay video (`video.mp4`, 645.8 KB) from `EX2_DDQN_Dueling_Pong.ipynb` Cell 46 into `results/videos/pong_random_vs_dueling_seed2.mp4`.
   - Generated machine-readable CSV result tables (`results/tables/*.csv`) verified against exact notebook output tables, plus `models/checkpoint_inventory.csv` and `models/README.md` cataloging all 25 local checkpoints and explicitly flagging the 8 Pong checkpoints absent locally.
   - Re-typeset the research report as `reports/research_report.pdf` (with LaTeX source `reports/research_report.tex`) while preserving the original submission PDF in `reports/archive/report_soummar_inas.pdf`.

5. **CLI Utilities & Automated Verification (`scripts/`, `tests/`):**
   - Added `scripts/evaluate_checkpoints.py`, `scripts/run_treasure_grid_baselines.py`, and `scripts/verify_project.py`.
   - Added unit and integrity tests under `tests/` covering networks, replay buffers, agent switches, BFS pathfinding, checkpoint loading, evaluation helpers, and notebook JSON/output integrity.
