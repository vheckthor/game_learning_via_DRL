"""Optuna hyperparameter tuning integrated with train/evaluate pipeline.
Implemented by me and AI Assistant (Cursor IDE)
"""

from __future__ import annotations

import copy
import json
import os
from typing import Any, Dict

import optuna
import pandas as pd
import yaml
import numpy as np

from vizdoom_learning.src.evaluate import evaluate_one
from vizdoom_learning.src.train import train_one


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


def _resolve_optuna_cfg(cfg: dict) -> dict:
    optuna_cfg = (cfg.get("optuna") or {}).copy()
    results_dir = cfg["results_dir"]
    default_storage = f"sqlite:///{os.path.join(results_dir, 'optuna', 'study.db')}"
    agent_names = _resolve_active_agents(cfg)
    target_agents_raw = optuna_cfg.get("target_agents")
    target_agent = optuna_cfg.get("target_agent")
    if target_agents_raw is not None:
        if target_agents_raw == "all":
            target_agents = agent_names
        elif isinstance(target_agents_raw, list):
            target_agents = target_agents_raw
        else:
            raise ValueError(
                "optuna.target_agents must be 'all' or a list of agent names"
            )
    elif target_agent in (None, "all", "*"):
        target_agents = agent_names
    else:
        target_agents = [target_agent]

    invalid = [name for name in target_agents if name not in cfg["agents"]]
    if invalid:
        raise ValueError(
            f"Unknown agents in optuna target list: {invalid!r}. "
            f"Valid agents: {agent_names!r}"
        )

    return {
        "enabled": optuna_cfg.get("enabled", True),
        "n_trials": int(optuna_cfg.get("n_trials", 20)),
        "direction": optuna_cfg.get("direction", "maximize"),
        "study_name": optuna_cfg.get("study_name", "vizdoom_default_study"),
        "storage": optuna_cfg.get("storage") or default_storage,
        "target_agents": target_agents,
        "target_seed": int(optuna_cfg.get("target_seed", 0)),
        "total_timesteps": int(optuna_cfg.get("total_timesteps", max(cfg["total_timesteps"] // 2, 50_000))),
        "n_eval_episodes": int(optuna_cfg.get("n_eval_episodes", max(cfg["n_eval_episodes"] // 2, 5))),
        "search_space": optuna_cfg.get("search_space", {}),
    }


def _suggest_from_spec(trial: optuna.Trial, name: str, spec: Any, fallback_value: Any) -> Any:
    if isinstance(spec, list) and len(spec) == 3 and spec[2] == "log":
        low, high, _ = spec
        return trial.suggest_float(name, float(low), float(high), log=True)

    if isinstance(spec, list) and len(spec) == 2:
        low, high = spec
        if isinstance(low, int) and isinstance(high, int):
            return trial.suggest_int(name, low, high)
        return trial.suggest_float(name, float(low), float(high))

    if isinstance(spec, list) and len(spec) >= 2:
        return trial.suggest_categorical(name, spec)

    return fallback_value


def _score_trial_from_eval_callback(
    trial_cfg: dict,
    target_agent: str,
    target_seed: int,
) -> float:
    """Score one trial using EvalCallback outputs (best mean over eval points)."""
    log_dir = os.path.join(
        trial_cfg["results_dir"], "logs", target_agent, f"seed_{target_seed}"
    )
    eval_npz_path = os.path.join(log_dir, "evaluations.npz")

    if os.path.exists(eval_npz_path):
        data = np.load(eval_npz_path)
        results = data.get("results")
        if results is not None and results.size > 0:
            # SB3 layout: (n_eval_points, n_eval_episodes)
            eval_means = results.mean(axis=1)
            return float(np.max(eval_means))

    # Fallback if callback outputs are missing/corrupted.
    summary = evaluate_one(
        target_agent,
        target_seed,
        trial_cfg,
        model_variant="best",
        eval_seed_offset=1000,
    )
    return float(summary["avg_episode_reward"])


def _best_trial_path(optuna_dir: str, agent_name: str) -> str:
    return os.path.join(optuna_dir, f"best_trial_{agent_name}.json")


def _load_best_trial_payload(optuna_dir: str, agent_name: str) -> Dict[str, Any] | None:
    path = _best_trial_path(optuna_dir, agent_name)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def run_optuna_tuning(cfg: dict, restart: bool = False) -> Dict[str, Any]:
    """Run Optuna search and return best parameter mappings."""
    resolved = _resolve_optuna_cfg(cfg)
    if not resolved["enabled"]:
        return {
            "ran": False,
            "results": {},
            "target_agents": resolved["target_agents"],
        }

    target_seed = resolved["target_seed"]
    search_space = resolved["search_space"]
    target_agents = resolved["target_agents"]

    optuna_dir = os.path.join(cfg["results_dir"], "optuna")
    os.makedirs(optuna_dir, exist_ok=True)

    all_results: Dict[str, Dict[str, Any]] = {}

    for target_agent in target_agents:
        base_agent_cfg = cfg["agents"][target_agent]
        existing_best = _load_best_trial_payload(optuna_dir, target_agent)
        if existing_best is not None and not restart:
            best_params = dict(existing_best.get("best_params", {}))
            cfg["agents"][target_agent] = {**base_agent_cfg, **best_params}
            all_results[target_agent] = {
                "best_value": float(existing_best.get("best_value", 0.0)),
                "best_params": best_params,
                "study_name": existing_best.get(
                    "study_name", f"{resolved['study_name']}__{target_agent}"
                ),
                "skipped": True,
            }
            print(
                f"[optuna] Skipping {target_agent}; existing best trial found at "
                f"{_best_trial_path(optuna_dir, target_agent)}"
            )
            continue

        def objective(trial: optuna.Trial) -> float:
            trial_cfg = copy.deepcopy(cfg)
            trial_agent_cfg = trial_cfg["agents"][target_agent]

            sampled_params: Dict[str, Any] = {}
            for param_name, spec in search_space.items():
                sampled_value = _suggest_from_spec(
                    trial, param_name, spec, trial_agent_cfg.get(param_name)
                )
                trial_agent_cfg[param_name] = sampled_value
                sampled_params[param_name] = sampled_value

            trial_cfg["total_timesteps"] = resolved["total_timesteps"]
            trial_cfg["n_eval_episodes"] = resolved["n_eval_episodes"]
            trial_cfg["results_dir"] = os.path.join(
                optuna_dir, "trials", target_agent, f"trial_{trial.number}"
            )

            train_one(target_agent, target_seed, trial_cfg)
            reward = _score_trial_from_eval_callback(
                trial_cfg=trial_cfg,
                target_agent=target_agent,
                target_seed=target_seed,
            )

            trial.set_user_attr("avg_episode_reward", reward)
            trial.set_user_attr("params", sampled_params)
            trial.set_user_attr("score_source", "eval_callback_best_mean")
            return reward

        study_name = f"{resolved['study_name']}__{target_agent}"
        if restart:
            try:
                optuna.delete_study(study_name=study_name, storage=resolved["storage"])
            except KeyError:
                pass
        study = optuna.create_study(
            direction=resolved["direction"],
            study_name=study_name,
            storage=resolved["storage"],
            load_if_exists=True,
        )
        study.optimize(objective, n_trials=resolved["n_trials"])

        best_params = dict(study.best_params)
        best_value = float(study.best_value)
        cfg["agents"][target_agent] = {**base_agent_cfg, **best_params}

        best_trial_payload = {
            "study_name": study_name,
            "target_agent": target_agent,
            "target_seed": target_seed,
            "best_trial_number": study.best_trial.number,
            "best_value": best_value,
            "best_params": best_params,
        }
        with open(_best_trial_path(optuna_dir, target_agent), "w") as f:
            json.dump(best_trial_payload, f, indent=2)

        trials_df = study.trials_dataframe()
        if isinstance(trials_df, pd.DataFrame) and not trials_df.empty:
            trials_df.to_csv(os.path.join(optuna_dir, f"trials_{target_agent}.csv"), index=False)

        all_results[target_agent] = {
            "best_value": best_value,
            "best_params": best_params,
            "study_name": study_name,
        }

    with open(os.path.join(optuna_dir, "best_trials.json"), "w") as f:
        json.dump(all_results, f, indent=2)

    tuned_cfg_path = os.path.join(cfg["results_dir"], "config_tuned.yaml")
    with open(tuned_cfg_path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    # Backward-compatible keys for single-agent callers.
    single_target_agent = target_agents[0] if len(target_agents) == 1 else None
    single_result = all_results.get(single_target_agent, {}) if single_target_agent else {}
    return {
        "ran": True,
        "target_agents": target_agents,
        "results": all_results,
        "target_agent": single_target_agent,
        "best_params": single_result.get("best_params"),
        "best_value": single_result.get("best_value"),
    }
