# Deep Reinforcement Learning for ViZDoom Game Learning

This project implements a comprehensive Deep Reinforcement Learning (DRL) benchmark on the **ViZDoom** environment, training and evaluating multiple DRL agents with different architectures and learning algorithms to demonstrate game learning capabilities.

## Overview

This project tackles the **Game Learning** problem, where agents receive image observations from the ViZDoom environment and learn to perform actions (turn, move, shoot) to maximize cumulative reward. The implementation follows best practices in experimental validation:

- **Multiple agent architectures** with different state and action representations
- **Multi-seed training** (3+ seeds) with averaged results to reduce noise
- **Comprehensive evaluation metrics** including average episode reward, steps per episode, and training/test times
- **Hyperparameter tuning** via Optuna for each agent
- **Automated reporting** with learning curves, performance comparisons, and statistical analysis

## Key Features

### Implemented Agents (4+ Variants)

1. **PPO+CNN** – Standard CNN-based policy gradient agent
2. **RecurrentPPO+CNN+LSTM** – Recurrent network for temporal information
3. **PPO+CNN+Transformer** – Custom transformer-based architecture for attention-based state representation
4. **DQN+CNN** – Value-based deep Q-learning approach
5. **A2C+CNN** – Advantage Actor-Critic baseline (extensible)

All agents use:
- **CNN feature extraction** from pixel observations
- **Gymnasium compatibility** with ViZDoom wrapper
- **Stable-Baselines3** library for standardized implementations
- **Frame stacking** (default 4 frames) for temporal context
- **Frame skipping** (default 4 frames) for action repetition

### Architecture Diversity

Different state representations tested:
- **CNN-only**: Basic convolutional feature extraction
- **CNN+LSTM**: Recurrent state abstraction
- **CNN+Transformer**: Multi-head self-attention for long-range dependencies

### Environment & Scenario

- **Environment**: ViZDoom v1.2.4 (Gymnasium wrapper)
- **Scenario**: `VizdoomDefendCenter-v0` (default configurable)
- **Observation**: 84×84 grayscale stacked frames (HWC format)
- **Actions**: Discrete action space (move, strafe, turn, shoot)
- **Reward**: Dense per-frame reward based on agent health and kills

## Project Structure

```
vizdoom_learning/
├── src/
│   ├── main.py                 # CLI orchestrator: train, tune, evaluate, report, all
│   ├── agents.py               # Agent factory: builds SB3 models from config
│   ├── env.py                  # Environment factory with custom wrappers
│   ├── train.py                # Training loop with EvalCallback
│   ├── tune.py                 # Optuna hyperparameter search
│   ├── evaluate.py             # Post-training evaluation on held-out runs
│   ├── report.py               # Generate plots, tables, statistical summaries
│   ├── policies.py             # Custom policy: CNNTransformerExtractor
│   ├── experiment_selector.py  # Agentic experiment selection (experimental)
│   └── __init__.py
├── configs/
│   └── experiment.yaml         # Configuration: scenarios, agents, hyperparams, execution
├── results/                    # Generated outputs (created at runtime)
│   ├── models/                 # Trained model checkpoints per (agent, seed)
│   ├── logs/                   # Training logs, evaluations.npz, metadata
│   ├── eval/                   # Evaluation results (CSV, JSON)
│   ├── videos/                 # Recorded evaluation gameplay videos
│   ├── plots/                  # Generated figures (learning curves, comparisons)
│   ├── optuna/                 # Optuna trial databases
│   ├── execution_logs/         # Phase execution logs
│   └── execution_state/        # Checkpoint state for resumable runs
├── requirements.txt            # Python dependencies
├── _vizdoom.ini                # ViZDoom configuration
└── README.md                   # This file
```

## Installation

### Prerequisites

- Python 3.9+
- VIZDOOM requires a C++ compiler and SDL2 (macOS: `brew install sdl2`)

### Steps

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Verify ViZDoom installation**:
   ```bash
   python -c "import vizdoom; print(vizdoom.__version__)"
   ```

3. **Check configuration** (optional):
   - Edit `configs/experiment.yaml` to customize scenario, agents, and hyperparameters

## Usage

### Quick Start

Run the full pipeline (tune → train → evaluate → report):

```bash
python src/main.py all --config configs/experiment.yaml
```

### Individual Phases

#### 1. Hyperparameter Tuning (Optuna)
```bash
python src/main.py tune --config configs/experiment.yaml
```
- Runs 5 trials per agent (configurable via `optuna.n_trials`)
- Stores best hyperparameters in results/optuna/
- Can enable/disable per agent or globally

#### 2. Training
```bash
python src/main.py train --config configs/experiment.yaml
```
- Trains each active agent with N seeds (default 3)
- Saves checkpoints: `results/models/{agent}/seed_{seed}/`
- Logs learning curves: `results/logs/{agent}/seed_{seed}/evaluations.npz`
- Training time scales with total_timesteps (default 1M)

#### 3. Evaluation
```bash
python src/main.py evaluate --config configs/experiment.yaml
```
- Loads trained models (best or final variant) and runs deterministic evaluation
- Records gameplay videos (if enabled: `evaluation.record_video: true`)
- Saves per-seed metrics and aggregated statistics

#### 4. Reporting
```bash
python src/main.py report --config configs/experiment.yaml
```
- Generates learning curves with error bands (mean ± std across seeds)
- Creates performance comparison plots and summary tables
- Outputs recommendation report identifying best agent per metric

### Configuration

Edit `configs/experiment.yaml` to customize:

#### Core Settings
```yaml
scenario: "VizdoomDefendCenter-v0"  # Scenario name
img_size: 84                         # Input frame size
frame_stack: 4                       # Frames to stack (temporal context)
frame_skip: 4                        # Action repetition
n_seeds: 3                           # Seeds for averaging
total_timesteps: 1000000             # Training duration per agent
n_eval_episodes: 50                  # Episodes for evaluation
```

#### Active Agents
```yaml
active_agents: "all"                 # "all", null, or ["ppo_cnn", "dqn_cnn"]
```

#### Execution Control
```yaml
execution:
  max_parallel_agents: 3             # Parallel training processes
  fail_fast: false                   # Stop on first failure
  restart: false                     # Skip completed phases
```

#### Agent Definitions
```yaml
agents:
  ppo_cnn:
    algorithm: PPO
    policy: CnnPolicy
    learning_rate: 0.00025
    n_steps: 2048
    batch_size: 64
    n_epochs: 10
    gamma: 0.99
    gae_lambda: 0.95
    # ... more hyperparameters
  
  ppo_transformer:
    algorithm: PPO
    policy: CnnPolicy
    learning_rate: 0.0001
    # ... shared params
    transformer:
      num_heads: 4
      num_layers: 2
      features_dim: 512
```

#### Optuna Hyperparameter Search
```yaml
optuna:
  enabled: true
  n_trials: 5
  target_agents: "all"
  search_space:
    learning_rate: [0.00001, 0.001, "log"]
    gamma: [0.95, 0.999]
    n_steps: [256, 2048]
    ent_coef: [0.000001, 0.01, "log"]
```

## Evaluation Metrics

### Primary Metrics
- **Avg. Episode Reward**: Average cumulative reward per episode (higher is better)
- **Avg. Steps Per Episode**: Average episode length (task-dependent)
- **Training Time**: Total wall-clock time to convergence
- **Test Time**: Evaluation time on held-out episodes

### Secondary Metrics
- **Reward Std Dev**: Stability of learned policy
- **Learning Curve**: Training efficiency (reward vs. timesteps)
- **Best Return**: Peak reward achieved during evaluation
- **Win Rate**: % of episodes meeting success criteria (if applicable)

## Architecture Details

### CNN Feature Extraction
All agents use a 3-layer CNN for pixel-to-features:
- Conv2d(32, kernel=8, stride=4)
- Conv2d(64, kernel=4, stride=2)
- Conv2d(64, kernel=3, stride=1)
- Output: 512 features (before policy/value heads)

### Custom Transformer Extractor (`CNNTransformerExtractor`)
Located in `src/policies.py`:
- CNN features → Sequence of patches
- Multi-head self-attention (num_heads=4, num_layers=2)
- Flattened output to policy/value networks
- Enables longer-range temporal reasoning vs. LSTM

### Recurrent Agent (RecurrentPPO)
- CNN + LSTM (256 units)
- Stateful inference during rollouts
- Better for partially observable environments

## Results & Outputs

After running the full pipeline, check:

### Learning Curves
- `results/plots/learning_curves_mean_std.png` – Averaged across seeds with error bands
- `results/plots/learning_curves_all_seeds.png` – Individual seed trajectories

### Comparison Tables
- `results/eval/evaluation_summary.csv` – Per-seed metrics (reward, steps, times)
- `results/eval/aggregated_results.csv` – Mean ± std across seeds
- `results/plots/comparison_*.png` – Radar/bar charts of performance

### Recommendation Report
- `results/plots/recommendation_report.txt` – Best agent analysis per metric

### Videos (if enabled)
- `results/videos/{agent}/seed_{seed}/` – Gameplay recordings

## Reproducibility & Multi-Seed Training

All experiments use deterministic seeding:
- Training seeds: 0, 1, 2 (default)
- Evaluation seed: seed + 1000 (deterministic eval)
- Results are averaged across seeds to reduce variance
- Learning curves use mean ± std error bands

Example multi-seed results matrix:
```
           seed_0    seed_1    seed_2    mean      std
ppo_cnn    2456.3    2501.2    2389.4    2449.0    48.2
recurrent  2678.9    2645.1    2712.3    2678.8    26.6
transformer 2598.4   2634.2    2671.8    2634.8    29.4
```

## Hyperparameter Justification

### PPO (ppo_cnn)
- **Learning Rate**: 0.00025 – Conservative for stability
- **n_steps**: 2048 – Larger rollout for more stable policy gradient
- **ent_coef**: 0.005 – Moderate entropy to balance exploration/exploitation
- **gae_lambda**: 0.95 – Trades bias-variance for advantage estimation

### RecurrentPPO
- **Smaller n_steps** (512): LSTM processes sequences, needs finer-grained rollouts
- **Larger batch_size** (128): Compensates for smaller n_steps

### DQN (dqn_cnn)
- **Learning Rate**: 0.0001 – Slower updates for stability
- **Buffer Size**: 50000 – Replay buffer for off-policy learning
- **Exploration**: ε-greedy with decay (exploration_fraction=0.1)

### CNN+Transformer
- **Lower Learning Rate** (0.0001): Transformer is data-hungry initially
- **Transformer heads**: 4 – Balanced computational cost vs. expressiveness
- **Transformer layers**: 2 – Light attention (heavy stacking causes overfitting on small scenarios)

## Algorithms & References

- **PPO** (Proximal Policy Optimization): Schulman et al., 2017 – Stable, sample-efficient policy gradient
- **DQN** (Deep Q-Networks): Mnih et al., 2015 – Off-policy value learning
- **RecurrentPPO**: Hafner et al., 2017 – Memory for temporal dependencies
- **ViZDoom**: Wydmuch et al., 2019 – IEEE Transactions on Games

## Dependencies

Key libraries:
- `vizdoom` – Game environment
- `gymnasium` – Standard RL interface
- `stable-baselines3` – PPO, DQN, A2C implementations
- `sb3-contrib` – RecurrentPPO and advanced agents
- `torch` – Neural network backend
- `optuna` – Hyperparameter optimization
- `matplotlib`, `seaborn` – Visualization
- `transformers` – For future VLM-based agents

## Extending the Project

### Adding a New Agent
1. Define in `configs/experiment.yaml` under `agents:`
2. Implement in `src/agents.py` (agent factory)
3. Re-run: `python src/main.py all`

### Custom Policies
- Subclass `BaseFeaturesExtractor` from SB3
- Add to `src/policies.py`
- Reference in agent config via `features_extractor_class`

### Custom Scenarios
Change `scenario` in config:
```yaml
scenario: "VizdoomHealthGatheringSupreme-v0"
```
See ViZDoom docs for available scenarios.

## Troubleshooting

### ViZDoom Installation Issues
```bash
# macOS: Install SDL2
brew install sdl2
# Then reinstall vizdoom
pip install --force-reinstall vizdoom
```

### Out of Memory (OOM)
- Reduce `batch_size`, `n_steps`, or `frame_stack`
- Reduce `max_parallel_agents` in execution config
- Lower `total_timesteps` for quick tests

### Slow Training
- Increase `frame_skip` to skip more frames
- Reduce `n_eval_episodes` or `eval_freq`
- Use `max_parallel_agents > 1` for multi-processing

### Optuna Trial Failures
- Check `execution_logs/` for phase errors
- Reduce `optuna.total_timesteps` for faster trial evaluation
- Verify environment creation: `python -c "from src.env import make_env; env = make_env(...)"`

## Future Work

- [ ] VLM-based action selection (GPT-4V planning)
- [ ] Curriculum learning (progressive difficulty)
- [ ] Multi-task learning across ViZDoom scenarios
- [ ] Sim-to-real transfer (if applicable)
- [ ] Imitation learning pre-training
- [ ] Distributed training across multiple GPUs

## Acknowledgments

**References & Credits:**
- ViZDoom team (Wydmuch et al.)
- Stable-Baselines3 contributors
- Gymnasium team

## License

This project is provided for educational purposes. See individual library licenses for terms.

---

**Last Updated**: June 2026
