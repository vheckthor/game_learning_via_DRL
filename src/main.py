"""CLI entry point for ViZDoom DRL benchmark.
Implemented by me
This file implements the end to end ppeline for finetuning, training, evalaution and reporting
Usage:
    python src/main.py [train|tune|evaluate|report|all] [--config configs/experiment.yaml]
"""

import argparse
import copy
import json
import os
import shutil
import subprocess
import sys
import time

import yaml


def load_config(config_path: str) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def ensure_result_dirs(cfg: dict) -> None:
    """Create all required results subdirectories."""
    results_dir = cfg["results_dir"]
    for subdir in [
        "models",
        "logs",
        "eval",
        "videos",
        "plots",
        "optuna",
        "execution_logs",
        "execution_state",
    ]:
        os.makedirs(os.path.join(results_dir, subdir), exist_ok=True)


def save_config_snapshot(cfg: dict, config_path: str, filename: str = "config_used.yaml") -> str:
    """Persist a copy of the config used for this run."""
    out_path = os.path.join(cfg["results_dir"], filename)
    payload = dict(cfg)
    payload["_metadata"] = {
        "source_config_path": config_path,
    }
    with open(out_path, "w") as f:
        yaml.safe_dump(payload, f, sort_keys=False)
    return out_path


def _resolve_active_agents(cfg: dict) -> list[str]:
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


def _resolve_execution_cfg(cfg: dict, cli_restart: bool) -> dict:
    ecfg = cfg.get("execution", {})
    max_parallel = int(ecfg.get("max_parallel_agents", 2))
    if max_parallel < 1:
        max_parallel = 1
    return {
        "max_parallel_agents": max_parallel,
        "fail_fast": bool(ecfg.get("fail_fast", False)),
        "restart": bool(ecfg.get("restart", False)) or cli_restart,
    }


def _state_path(cfg: dict, agent_name: str) -> str:
    return os.path.join(cfg["results_dir"], "execution_state", f"{agent_name}.json")


def _read_state(cfg: dict, agent_name: str) -> dict:
    path = _state_path(cfg, agent_name)
    if not os.path.exists(path):
        return {
            "agent_name": agent_name,
            "phase_status": {
                "tune": "pending",
                "train": "pending",
                "evaluate": "pending",
            },
            "last_successful_phase": None,
            "updated_at": None,
            "last_error": None,
        }
    with open(path) as f:
        return json.load(f)


def _write_state(cfg: dict, agent_name: str, state: dict) -> None:
    path = _state_path(cfg, agent_name)
    state["updated_at"] = time.time()
    with open(path, "w") as f:
        json.dump(state, f, indent=2)


def _set_phase_state(
    cfg: dict,
    agent_name: str,
    state: dict,
    phase: str,
    status: str,
    error: str | None = None,
) -> None:
    state["phase_status"][phase] = status
    if status == "completed":
        state["last_successful_phase"] = phase
        state["last_error"] = None
    elif status == "failed":
        state["last_error"] = error
    _write_state(cfg, agent_name, state)


def _final_model_exists(results_dir: str, agent_name: str, seed: int) -> bool:
    return os.path.exists(
        os.path.join(results_dir, "models", agent_name, f"seed_{seed}", "final_model.zip")
    )


def _all_seed_models_done(cfg: dict, agent_name: str) -> bool:
    return all(
        _final_model_exists(cfg["results_dir"], agent_name, seed)
        for seed in range(cfg["n_seeds"])
    )


def _all_eval_csv_done(cfg: dict, agent_name: str) -> bool:
    eval_dir = os.path.join(cfg["results_dir"], "eval")
    return all(
        os.path.exists(os.path.join(eval_dir, f"{agent_name}_seed_{seed}.csv"))
        for seed in range(cfg["n_seeds"])
    )


def _tune_done(cfg: dict, agent_name: str) -> bool:
    return os.path.exists(
        os.path.join(cfg["results_dir"], "optuna", f"best_trial_{agent_name}.json")
    )


def _cleanup_agent_artifacts(cfg: dict, agent_name: str) -> None:
    results_dir = cfg["results_dir"]
    dir_targets = [
        os.path.join(results_dir, "models", agent_name),
        os.path.join(results_dir, "logs", agent_name),
        os.path.join(results_dir, "videos", agent_name),
        os.path.join(results_dir, "optuna", "trials", agent_name),
    ]
    for path in dir_targets:
        if os.path.exists(path):
            shutil.rmtree(path)

    file_targets = [
        os.path.join(results_dir, "optuna", f"best_trial_{agent_name}.json"),
        os.path.join(results_dir, "optuna", f"trials_{agent_name}.csv"),
        os.path.join(results_dir, "execution_logs", f"{agent_name}.log"),
        _state_path(cfg, agent_name),
        os.path.join(results_dir, "eval", f"{agent_name}_aggregate.json"),
    ]
    for path in file_targets:
        if os.path.exists(path):
            os.remove(path)

    eval_dir = os.path.join(results_dir, "eval")
    if os.path.exists(eval_dir):
        for filename in os.listdir(eval_dir):
            if filename.startswith(f"{agent_name}_seed_") and filename.endswith(".csv"):
                os.remove(os.path.join(eval_dir, filename))


def _print_optuna_summary(tune_result: dict) -> None:
    if not tune_result.get("ran"):
        return
    results = tune_result.get("results") or {}
    if results:
        for agent, info in results.items():
            extra = " (cached)" if info.get("skipped") else ""
            print(
                f"[optuna] best for {agent}: "
                f"value={info['best_value']:.4f}, params={info['best_params']}{extra}"
            )
        return
    # Backward-compat fallback
    if tune_result.get("target_agent") is not None:
        print(
            f"[optuna] best for {tune_result['target_agent']}: "
            f"value={tune_result['best_value']:.4f}, params={tune_result['best_params']}"
        )


def _run_single_agent_pipeline(
    cfg: dict,
    config_path: str,
    agent_name: str,
    restart: bool,
) -> None:
    """Run tune -> train -> evaluate for one agent with resume semantics."""
    from vizdoom_learning.src.evaluate import evaluate_all
    from vizdoom_learning.src.train import train_all
    from vizdoom_learning.src.tune import run_optuna_tuning

    local_cfg = copy.deepcopy(cfg)
    local_cfg["active_agents"] = [agent_name]
    state = _read_state(local_cfg, agent_name)

    if restart:
        print(f"[worker] restart=True -> cleaning artifacts for {agent_name}")
        _cleanup_agent_artifacts(local_cfg, agent_name)
        state = _read_state(local_cfg, agent_name)

    # tune
    tune_is_done = state["phase_status"].get("tune") == "completed" or _tune_done(
        local_cfg, agent_name
    )
    if tune_is_done and not restart:
        _set_phase_state(local_cfg, agent_name, state, "tune", "completed")
        print(f"[worker] Skipping tune for {agent_name} (already completed).")
    else:
        _set_phase_state(local_cfg, agent_name, state, "tune", "running")
        try:
            tune_result = run_optuna_tuning(local_cfg, restart=restart)
            if tune_result.get("ran"):
                _print_optuna_summary(tune_result)
                save_config_snapshot(
                    local_cfg,
                    config_path,
                    filename=f"config_used_after_tuning_{agent_name}.yaml",
                )
            _set_phase_state(local_cfg, agent_name, state, "tune", "completed")
        except Exception as exc:
            _set_phase_state(local_cfg, agent_name, state, "tune", "failed", str(exc))
            raise

    # train
    train_is_done = state["phase_status"].get("train") == "completed" or _all_seed_models_done(
        local_cfg, agent_name
    )
    if train_is_done and not restart:
        _set_phase_state(local_cfg, agent_name, state, "train", "completed")
        print(f"[worker] Skipping train for {agent_name} (all seeds completed).")
    else:
        _set_phase_state(local_cfg, agent_name, state, "train", "running")
        try:
            train_all(local_cfg, restart=restart)
            _set_phase_state(local_cfg, agent_name, state, "train", "completed")
        except Exception as exc:
            _set_phase_state(local_cfg, agent_name, state, "train", "failed", str(exc))
            raise

    # evaluate
    eval_is_done = (
        state["phase_status"].get("evaluate") == "completed"
        or _all_eval_csv_done(local_cfg, agent_name)
    )
    if eval_is_done and not restart:
        _set_phase_state(local_cfg, agent_name, state, "evaluate", "completed")
        print(f"[worker] Skipping evaluate for {agent_name} (all eval CSVs completed).")
    else:
        _set_phase_state(local_cfg, agent_name, state, "evaluate", "running")
        try:
            evaluate_all(local_cfg, restart=restart)
            _set_phase_state(local_cfg, agent_name, state, "evaluate", "completed")
        except Exception as exc:
            _set_phase_state(local_cfg, agent_name, state, "evaluate", "failed", str(exc))
            raise

# To speed up the training process, we can run the training process in parallel, this spin up each agent in individual processes
# This is useful for multi-agent training where we want to train multiple agents at the same time, 
# the max_parallel_agents parameter controls the number of agents that can be trained in parallel to prevent the machine from crashing
# This helps to utilize the multi-core processing power of the machine, and also allows for more efficient use of time
def _run_all_in_parallel(
    cfg: dict,
    config_path: str,
    restart: bool,
    max_parallel_agents: int,
    fail_fast: bool,
) -> int:
    """Orchestrate all agents with bounded subprocess concurrency."""
    from vizdoom_learning.src.evaluate import evaluate_all
    from vizdoom_learning.src.report import report_all

    queue = _resolve_active_agents(cfg)
    if not queue:
        print("[all] No active agents selected.")
        return 0

    running: dict[str, dict] = {}
    completed: list[str] = []
    failed: list[str] = []

    print(
        f"[all] Starting queue for {len(queue)} agents "
        f"(max_parallel_agents={max_parallel_agents}, restart={restart}, fail_fast={fail_fast})"
    )

    while queue or running:
        while queue and len(running) < max_parallel_agents:
            agent = queue.pop(0)
            log_path = os.path.join(cfg["results_dir"], "execution_logs", f"{agent}.log")
            log_file = open(log_path, "w")
            cmd = [
                sys.executable,
                os.path.abspath(__file__),
                "all",
                "--config",
                config_path,
                "--agent",
                agent,
                "--worker",
            ]
            if restart:
                cmd.append("--restart")
            proc = subprocess.Popen(
                cmd,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                cwd=os.getcwd(),
            )
            running[agent] = {"proc": proc, "log_file": log_file, "log_path": log_path}
            print(f"[all] Launched {agent} (pid={proc.pid}) -> {log_path}")

        finished_agents = []
        for agent, info in running.items():
            ret = info["proc"].poll()
            if ret is None:
                continue
            info["log_file"].close()
            finished_agents.append(agent)
            if ret == 0:
                completed.append(agent)
                print(f"[all] Completed {agent}")
            else:
                failed.append(agent)
                print(f"[all] Failed {agent} (exit_code={ret}) -> {info['log_path']}")

        for agent in finished_agents:
            running.pop(agent, None)

        if failed and fail_fast:
            print("[all] fail_fast=True and a worker failed; terminating remaining workers.")
            for info in running.values():
                info["proc"].terminate()
                info["log_file"].close()
            running.clear()
            queue = []
            break

        if queue or running:
            time.sleep(1.0)

    print(f"[all] Summary: completed={completed}, failed={failed}")
    if completed:
        # Re-aggregate summary for completed agents only, then report.
        report_cfg = copy.deepcopy(cfg)
        report_cfg["active_agents"] = completed
        evaluate_all(report_cfg, restart=False)
        report_all(report_cfg)

    return 1 if failed else 0


def main():
    parser = argparse.ArgumentParser(description="ViZDoom DRL Benchmark")
    parser.add_argument(
        "command",
        choices=["train", "tune", "evaluate", "report", "all"],
        help="Which phase to run",
    )
    parser.add_argument(
        "--config",
        default="configs/experiment.yaml",
        help="Path to experiment config YAML",
    )
    parser.add_argument(
        "--agent",
        default=None,
        help="Optional single-agent override (must match a key in cfg['agents'])",
    )
    parser.add_argument(
        "--restart",
        action="store_true",
        help="Force restart selected agents from scratch (ignore resume artifacts)",
    )
    parser.add_argument(
        "--worker",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.agent is not None:
        cfg["active_agents"] = [args.agent]

    exec_cfg = _resolve_execution_cfg(cfg, cli_restart=args.restart)
    restart = exec_cfg["restart"]

    print(cfg)
    ensure_result_dirs(cfg)
    if not args.worker:
        snapshot_path = save_config_snapshot(cfg, args.config)
        print(f"Saved config snapshot to {snapshot_path}")

    if args.command == "train":
        from vizdoom_learning.src.tune import run_optuna_tuning
        from vizdoom_learning.src.train import train_all

        tune_result = run_optuna_tuning(cfg, restart=restart)
        if tune_result["ran"]:
            _print_optuna_summary(tune_result)
            save_config_snapshot(cfg, args.config, filename="config_used_after_tuning.yaml")
        train_all(cfg, restart=restart)

    elif args.command == "tune":
        from vizdoom_learning.src.tune import run_optuna_tuning

        tune_result = run_optuna_tuning(cfg, restart=restart)
        if tune_result["ran"]:
            _print_optuna_summary(tune_result)
            save_config_snapshot(cfg, args.config, filename="config_used_after_tuning.yaml")

    elif args.command == "evaluate":
        from vizdoom_learning.src.evaluate import evaluate_all
        evaluate_all(cfg, restart=restart)

    elif args.command == "report":
        from vizdoom_learning.src.report import report_all
        report_all(cfg)

    elif args.command == "all":
        if args.worker and args.agent is not None:
            _run_single_agent_pipeline(cfg, args.config, args.agent, restart=restart)
            return

        if args.agent is not None:
            # direct single-agent execution
            _run_single_agent_pipeline(cfg, args.config, args.agent, restart=restart)
            return

        exit_code = _run_all_in_parallel(
            cfg=cfg,
            config_path=args.config,
            restart=restart,
            max_parallel_agents=exec_cfg["max_parallel_agents"],
            fail_fast=exec_cfg["fail_fast"],
        )
        if exit_code != 0:
            raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
