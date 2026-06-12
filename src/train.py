"""Training orchestration: train every (agent, seed) combination.
Implemented by me
"""

import json
import os
import time

from stable_baselines3.common.callbacks import EvalCallback
from tqdm import tqdm

from vizdoom_learning.src.agents import build_agent
from vizdoom_learning.src.env import make_env
from vizdoom_learning.src.experiment_selector import AgenticExperimentSelector


def _resolve_active_agents(cfg: dict) -> list[str]:
    """Return the subset of agents enabled for this run."""
    configured = cfg.get("active_agents")
    all_agents = list(cfg["agents"].keys())
    if configured in (None, "all", "*"):
        return all_agents
    if not isinstance(configured, list):
        raise ValueError("cfg.active_agents must be 'all', '*', null, or a list of agent names")
    invalid = [name for name in configured if name not in cfg["agents"]]
    if invalid:
        raise ValueError(
            f"Unknown agent(s) in cfg.active_agents: {invalid!r}. Valid agents: {all_agents!r}"
        )
    return configured


def train_one(agent_name: str, seed: int, cfg: dict) -> None:
    """Train a single (agent_name, seed) combination.

    Saves:
      - results/models/{agent}/seed_{seed}/final_model.zip
      - results/models/{agent}/seed_{seed}/best/   (best checkpoint)
      - results/logs/{agent}/seed_{seed}/evaluations.npz  (learning curve)
      - results/logs/{agent}/seed_{seed}/metadata.json
    """
    results_dir = cfg["results_dir"]

    monitor_dir = os.path.join(results_dir, "logs", agent_name, f"seed_{seed}", "monitor")
    log_dir = os.path.join(results_dir, "logs", agent_name, f"seed_{seed}")
    model_dir = os.path.join(results_dir, "models", agent_name, f"seed_{seed}")
    best_model_dir = os.path.join(model_dir, "best")

    os.makedirs(monitor_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(best_model_dir, exist_ok=True)

    # Training environment (with Monitor)
    train_env = make_env(
        scenario=cfg["scenario"],
        seed=seed,
        img_size=cfg["img_size"],
        frame_stack=cfg["frame_stack"],
        frame_skip=cfg["frame_skip"],
        log_path=monitor_dir,
    )

    # Separate eval environment (no Monitor, deterministic eval)
    eval_env = make_env(
        scenario=cfg["scenario"],
        seed=seed + 1000,
        img_size=cfg["img_size"],
        frame_stack=cfg["frame_stack"],
        frame_skip=cfg["frame_skip"],
        log_path=None,
    )

    model = build_agent(agent_name, train_env, cfg, seed)

    eval_callback = EvalCallback(
        eval_env=eval_env,
        eval_freq=cfg["eval_freq"],
        n_eval_episodes=5,
        log_path=log_dir,
        best_model_save_path=best_model_dir,
        deterministic=True,
        render=False,
        verbose=1,
    )

    start_time = time.time()
    model.learn(
        total_timesteps=cfg["total_timesteps"],
        callback=eval_callback,
        progress_bar=False,
    )
    elapsed = time.time() - start_time

    # Save final model
    model.save(os.path.join(model_dir, "final_model"))

    # Save metadata
    metadata = {
        "agent_name": agent_name,
        "seed": seed,
        "train_time_sec": elapsed,
        "total_timesteps": cfg["total_timesteps"],
    }
    with open(os.path.join(log_dir, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    train_env.close()
    eval_env.close()

    print(f"[train_one] {agent_name} seed={seed} done in {elapsed:.1f}s")


def _final_model_exists(results_dir: str, agent_name: str, seed: int) -> bool:
    """Check if final model artifact exists for an (agent, seed)."""
    model_path = os.path.join(
        results_dir, "models", agent_name, f"seed_{seed}", "final_model.zip"
    )
    return os.path.exists(model_path)


def train_all(cfg: dict, restart: bool = False) -> None:
    """Train all (agent, seed) combinations.

    When cfg["experiment_selector"]["enabled"] is true, ordering is chosen
    dynamically by the selector (LLM policy with deterministic fallback).
    """
    agent_names = _resolve_active_agents(cfg)
    n_seeds = cfg["n_seeds"]
    seeds = list(range(n_seeds))

    pending = []
    for agent_name in agent_names:
        for seed in seeds:
            if not restart and _final_model_exists(cfg["results_dir"], agent_name, seed):
                print(
                    f"[train_all] Skipping {agent_name} seed={seed} "
                    "(final_model already exists)"
                )
                continue
            pending.append((agent_name, seed))

    if not pending:
        print("[train_all] Nothing to train; all selected seeds already completed.")
        return

    selector = AgenticExperimentSelector(cfg, pending)
    history = []

    progress = tqdm(total=len(pending), desc="Training runs")
    while pending:
        agent_name, seed = selector.select_next(history, pending)
        print(f"\n=== Training {agent_name} seed={seed} ===")
        train_one(agent_name, seed, cfg)
        pending.remove((agent_name, seed))

        log_dir = os.path.join(cfg["results_dir"], "logs", agent_name, f"seed_{seed}")
        metadata_path = os.path.join(log_dir, "metadata.json")
        train_time_sec = 0.0
        if os.path.exists(metadata_path):
            with open(metadata_path) as f:
                metadata = json.load(f)
            train_time_sec = float(metadata.get("train_time_sec", 0.0))

        history.append(selector.build_history_record(agent_name, seed, train_time_sec))
        progress.update(1)
    progress.close()
