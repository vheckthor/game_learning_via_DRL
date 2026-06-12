"""Post-training evaluation: load models, run deterministic eval, record videos.
Implemented by me
"""

import csv
import json
import os
import time

import gymnasium as gym
import numpy as np
import pandas as pd
from stable_baselines3 import PPO, DQN, A2C
from stable_baselines3.common.base_class import BaseAlgorithm
from sb3_contrib import RecurrentPPO

from vizdoom_learning.src.env import make_env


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




def _load_model(
    agent_name: str,
    seed: int,
    cfg: dict,
    model_variant: str = "final",
) -> BaseAlgorithm:
    """Load a trained model checkpoint for a given (agent, seed)."""
    results_dir = cfg["results_dir"]
    if model_variant == "best":
        model_path = os.path.join(
            results_dir, "models", agent_name, f"seed_{seed}", "best", "best_model"
        )
    elif model_variant == "final":
        model_path = os.path.join(
            results_dir, "models", agent_name, f"seed_{seed}", "final_model"
        )
    else:
        raise ValueError(
            f"Unknown model_variant: {model_variant!r}. Expected 'final' or 'best'."
        )
    algorithm_name = cfg["agents"][agent_name]["algorithm"]
    loaders = {
        "PPO": PPO,
        "RecurrentPPO": RecurrentPPO,
        "DQN": DQN,
        "A2C": A2C,
    }
    cls = loaders.get(algorithm_name)
    if cls is None:
        raise ValueError(f"Unknown algorithm: {algorithm_name!r}")
    return cls.load(model_path)


def evaluate_one(
    agent_name: str,
    seed: int,
    cfg: dict,
    model_variant: str = "final",
    eval_seed_offset: int = 2000,
    record_video: bool = False,
) -> dict:
    """Evaluate a single (agent, seed) and save per-episode CSV.

    Returns dict with summary stats.
    """
    results_dir = cfg["results_dir"]
    eval_dir = os.path.join(results_dir, "eval")
    video_dir = os.path.join(results_dir, "videos", agent_name)
    os.makedirs(eval_dir, exist_ok=True)
    os.makedirs(video_dir, exist_ok=True)

    model = _load_model(agent_name, seed, cfg, model_variant=model_variant)

    render_mode = "rgb_array" if seed == 0 else None

    eval_env = make_env(
        scenario=cfg["scenario"],
        seed=seed + eval_seed_offset,
        img_size=cfg["img_size"],
        frame_stack=cfg["frame_stack"],
        frame_skip=cfg["frame_skip"],
        log_path=None,
        render_mode=render_mode,
    )

    # Wrap with video recorder for seed 0 only
    if seed == 0 and record_video:
        import gymnasium as gym
        eval_env = gym.wrappers.RecordVideo(
            eval_env,
            video_folder=video_dir,
            episode_trigger=lambda ep_id: True,
            name_prefix=f"{agent_name}_seed{seed}",
        )

    n_eval_episodes = cfg["n_eval_episodes"]
    rewards = []
    lengths = []

    start_time = time.time()

    # Handle RecurrentPPO (needs lstm_states and episode_start)
    is_recurrent = cfg["agents"][agent_name]["algorithm"] == "RecurrentPPO"
    lstm_states = None
    episode_start = np.ones((1,), dtype=bool)

    for _ in range(n_eval_episodes):
        obs, _ = eval_env.reset()
        done = False
        ep_reward = 0.0
        ep_length = 0

        while not done:
            if is_recurrent:
                action, lstm_states = model.predict(
                    obs,
                    state=lstm_states,
                    episode_start=episode_start,
                    deterministic=True,
                )
                episode_start = np.zeros((1,), dtype=bool)
            else:
                action, _ = model.predict(obs, deterministic=True)

            obs, reward, terminated, truncated, _ = eval_env.step(action)
            ep_reward += reward
            ep_length += 1
            done = terminated or truncated

        lstm_states = None
        episode_start = np.ones((1,), dtype=bool)
        rewards.append(ep_reward)
        lengths.append(ep_length)

    test_time = time.time() - start_time
    eval_env.close()

    # Load train metadata
    log_dir = os.path.join(results_dir, "logs", agent_name, f"seed_{seed}")
    metadata_path = os.path.join(log_dir, "metadata.json")
    train_time = 0.0
    if os.path.exists(metadata_path):
        with open(metadata_path) as f:
            meta = json.load(f)
        train_time = meta.get("train_time_sec", 0.0)

    # Save per-episode CSV
    csv_path = os.path.join(eval_dir, f"{agent_name}_seed_{seed}.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["episode", "reward", "length"])
        writer.writeheader()
        for i, (r, l) in enumerate(zip(rewards, lengths)):
            writer.writerow({"episode": i, "reward": r, "length": l})

    summary = {
        "agent_name": agent_name,
        "seed": seed,
        "avg_episode_reward": float(np.mean(rewards)),
        "std_episode_reward": float(np.std(rewards)),
        "avg_steps": float(np.mean(lengths)),
        "std_steps": float(np.std(lengths)),
        "test_time_sec": test_time,
        "train_time_sec": train_time,
    }
    return summary


def aggregate_seeds(agent_name: str, cfg: dict) -> dict:
    """Aggregate per-seed eval CSVs and save aggregate JSON."""
    results_dir = cfg["results_dir"]
    eval_dir = os.path.join(results_dir, "eval")
    n_seeds = cfg["n_seeds"]

    all_rewards = []
    all_steps = []
    all_test_times = []
    all_train_times = []

    for seed in range(n_seeds):
        csv_path = os.path.join(eval_dir, f"{agent_name}_seed_{seed}.csv")
        if not os.path.exists(csv_path):
            print(f"[aggregate] Missing: {csv_path}")
            continue
        df = pd.read_csv(csv_path)
        all_rewards.append(df["reward"].mean())
        all_steps.append(df["length"].mean())

        # Load per-seed metadata for train/test times
        log_dir = os.path.join(results_dir, "logs", agent_name, f"seed_{seed}")
        metadata_path = os.path.join(log_dir, "metadata.json")
        train_time = 0.0
        if os.path.exists(metadata_path):
            with open(metadata_path) as f:
                meta = json.load(f)
            train_time = meta.get("train_time_sec", 0.0)
        all_train_times.append(train_time)

        # Estimate test time from CSV row count
        all_test_times.append(len(df) * 0.0)  # placeholder; filled below

    # Re-run evaluate_one to get test_times if not separately stored
    # For simplicity, load from existing per-seed summaries if present
    agg = {
        "agent_name": agent_name,
        "avg_reward_mean": float(np.mean(all_rewards)) if all_rewards else 0.0,
        "avg_reward_std": float(np.std(all_rewards)) if all_rewards else 0.0,
        "avg_steps_mean": float(np.mean(all_steps)) if all_steps else 0.0,
        "avg_steps_std": float(np.std(all_steps)) if all_steps else 0.0,
        "train_time_mean": float(np.mean(all_train_times)) if all_train_times else 0.0,
        "train_time_std": float(np.std(all_train_times)) if all_train_times else 0.0,
        "test_time_mean": 0.0,  # filled below
        "test_time_std": 0.0,
    }

    agg_path = os.path.join(eval_dir, f"{agent_name}_aggregate.json")
    with open(agg_path, "w") as f:
        json.dump(agg, f, indent=2)

    return agg


def evaluate_all(cfg: dict, restart: bool = False) -> None:
    """Evaluate all (agent, seed) combinations, then aggregate."""
    agent_names = _resolve_active_agents(cfg)
    n_seeds = cfg["n_seeds"]
    seeds = list(range(n_seeds))
    eval_cfg = cfg.get("evaluation", {})
    model_variant = eval_cfg.get("model_variant", "best")
    eval_seed_offset = int(eval_cfg.get("seed_offset", 1000))

    print(
        f"[evaluate] model_variant={model_variant}, "
        f"seed_offset={eval_seed_offset}, n_eval_episodes={cfg['n_eval_episodes']}"
    )

    all_test_times: dict = {a: [] for a in agent_names}

    for agent_name in agent_names:
        for seed in seeds:
            csv_path = os.path.join(
                cfg["results_dir"], "eval", f"{agent_name}_seed_{seed}.csv"
            )
            if (not restart) and os.path.exists(csv_path):
                print(
                    f"[evaluate] Skipping {agent_name} seed={seed} "
                    "(eval CSV already exists)"
                )
                continue
            print(f"\n=== Evaluating {agent_name} seed={seed} ===")
            summary = evaluate_one(
                agent_name,
                seed,
                cfg,
                model_variant=model_variant,
                eval_seed_offset=eval_seed_offset,
            )
            all_test_times[agent_name].append(summary["test_time_sec"])

    # Update aggregates with actual test times
    results_dir = cfg["results_dir"]
    eval_dir = os.path.join(results_dir, "eval")

    rows = []
    for agent_name in agent_names:
        agg = aggregate_seeds(agent_name, cfg)
        test_times = all_test_times[agent_name]
        agg["test_time_mean"] = float(np.mean(test_times)) if test_times else 0.0
        agg["test_time_std"] = float(np.std(test_times)) if test_times else 0.0

        # Overwrite with updated test times
        agg_path = os.path.join(eval_dir, f"{agent_name}_aggregate.json")
        with open(agg_path, "w") as f:
            json.dump(agg, f, indent=2)

        rows.append(agg)

    # Save summary CSV
    summary_path = os.path.join(eval_dir, "all_agents_summary.csv")
    summary_rows = []
    for row in rows:
        summary_rows.append({
            "agent": row["agent_name"],
            "avg_reward_mean": row["avg_reward_mean"],
            "avg_reward_std": row["avg_reward_std"],
            "avg_steps_mean": row["avg_steps_mean"],
            "avg_steps_std": row["avg_steps_std"],
            "train_time_mean": row["train_time_mean"],
            "test_time_mean": row["test_time_mean"],
        })
    df = pd.DataFrame(summary_rows)
    df.to_csv(summary_path, index=False)
    print(f"\nSummary saved to {summary_path}")
    print(df.to_string(index=False))
