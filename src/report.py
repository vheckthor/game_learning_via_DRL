"""Generate plots and summary tables from training/eval results.
Implemented by me
Augmented with Cursor IDE 
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


AGENT_DISPLAY = {
    "ppo_cnn": "PPO+CNN",
    "recurrent_ppo": "RecurrentPPO+CNN+LSTM",
    "ppo_transformer": "PPO+CNN+Transformer",
    "dqn_cnn": "DQN+CNN",
    "a2c_cnn": "A2C+CNN",
    "dqn_transformer": "DQN+CNN+Transformer",
    "a2c_transformer": "A2C+CNN+Transformer",
}

COLORS = {
    "ppo_cnn": "#4C72B0",
    "recurrent_ppo": "#DD8452",
    "ppo_transformer": "#55A868",
    "dqn_cnn": "#C44E52",
    "a2c_cnn": "#8172B3",
    "dqn_transformer": "#937860",
    "a2c_transformer": "#DA8BC3",
}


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


def plot_learning_curves(cfg: dict) -> None:
    """Plot learning curves for all agents (mean ± std across seeds)."""
    results_dir = cfg["results_dir"]
    plots_dir = os.path.join(results_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    total_timesteps = cfg["total_timesteps"]
    n_seeds = cfg["n_seeds"]
    agent_names = _resolve_active_agents(cfg)
    grid = np.linspace(0, total_timesteps, 50)

    fig, ax = plt.subplots(figsize=(10, 6))

    for agent_name in agent_names:
        seed_curves = []
        for seed in range(n_seeds):
            npz_path = os.path.join(
                results_dir, "logs", agent_name, f"seed_{seed}", "evaluations.npz"
            )
            if not os.path.exists(npz_path):
                print(f"[report] Missing evaluations.npz: {npz_path}")
                continue
            data = np.load(npz_path)
            timesteps = data["timesteps"]  # (N,)
            results = data["results"]      # (N, n_eval_ep)
            mean_rewards = results.mean(axis=1)  # (N,)
            # Interpolate to common grid
            interp = np.interp(grid, timesteps, mean_rewards)
            seed_curves.append(interp)

        if not seed_curves:
            continue

        seed_curves = np.array(seed_curves)  # (n_seeds, 50)
        mean_curve = seed_curves.mean(axis=0)
        std_curve = seed_curves.std(axis=0)

        label = AGENT_DISPLAY.get(agent_name, agent_name)
        color = COLORS.get(agent_name, None)

        ax.plot(grid, mean_curve, label=label, color=color, linewidth=2)
        ax.fill_between(
            grid,
            mean_curve - std_curve,
            mean_curve + std_curve,
            alpha=0.2,
            color=color,
        )

    ax.set_xlabel("Timesteps", fontsize=12)
    ax.set_ylabel("Mean Episode Reward", fontsize=12)
    ax.set_title("Learning Curves — ViZDoom Defend The Center", fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    out_path = os.path.join(plots_dir, "learning_curves.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[report] Saved: {out_path}")


def _load_summary(cfg: dict) -> pd.DataFrame:
    """Load all_agents_summary.csv."""
    summary_path = os.path.join(cfg["results_dir"], "eval", "all_agents_summary.csv")
    if not os.path.exists(summary_path):
        print(f"[report] Summary CSV missing: {summary_path}")
        return pd.DataFrame()
    df = pd.read_csv(summary_path)
    if df.empty:
        print(f"[report] Summary CSV is empty: {summary_path}")
        return pd.DataFrame()
    active = set(_resolve_active_agents(cfg))
    if "agent" in df.columns:
        df = df[df["agent"].isin(active)]
    return df


def plot_bar_comparisons(cfg: dict) -> None:
    """Plot bar charts for reward, steps, and time comparisons."""
    results_dir = cfg["results_dir"]
    plots_dir = os.path.join(results_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    df = _load_summary(cfg)
    if df.empty:
        print("[report] Skipping bar plots: no summary rows available.")
        return
    agent_names = df["agent"].tolist()
    labels = [AGENT_DISPLAY.get(a, a) for a in agent_names]
    colors = [COLORS.get(a, "#888888") for a in agent_names]
    x = np.arange(len(agent_names))

    # --- Reward comparison ---
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(
        x,
        df["avg_reward_mean"],
        yerr=df["avg_reward_std"],
        color=colors,
        capsize=5,
        width=0.5,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel("Avg Episode Reward", fontsize=12)
    ax.set_title("Reward Comparison", fontsize=13)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    out = os.path.join(plots_dir, "reward_comparison.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"[report] Saved: {out}")

    # --- Steps comparison ---
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(
        x,
        df["avg_steps_mean"],
        yerr=df["avg_steps_std"],
        color=colors,
        capsize=5,
        width=0.5,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel("Avg Episode Length (steps)", fontsize=12)
    ax.set_title("Episode Length Comparison", fontsize=13)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    out = os.path.join(plots_dir, "steps_comparison.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"[report] Saved: {out}")

    # --- Time comparison (train + test side by side) ---
    width = 0.35
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - width / 2, df["train_time_mean"], width=width, label="Train time (s)", color="#4878D0")
    ax.bar(x + width / 2, df["test_time_mean"], width=width, label="Test time (s)", color="#EE854A")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel("Time (seconds)", fontsize=12)
    ax.set_title("Train & Test Time Comparison", fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    out = os.path.join(plots_dir, "time_comparison.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"[report] Saved: {out}")


def save_summary_table(cfg: dict) -> None:
    """Print summary table and ensure CSV is saved."""
    df = _load_summary(cfg)
    if df.empty:
        print("[report] No summary rows available; skipping summary table.")
        return
    print("\n=== All Agents Summary ===")
    print(df.to_string(index=False))
    out = os.path.join(cfg["results_dir"], "eval", "all_agents_summary.csv")
    df.to_csv(out, index=False)
    print(f"\n[report] Summary CSV: {out}")


def report_all(cfg: dict) -> None:
    """Generate all visualisation outputs."""
    plot_learning_curves(cfg)
    plot_bar_comparisons(cfg)
    save_summary_table(cfg)
