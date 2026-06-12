"""Agentic experiment selector for choosing the next training run.
Implemented by me inspired by week 6 workshop on Agentic AI
Augmented with Cursor IDE 
Supports:
  - LLM policy via Hugging Face transformers (local/cached model weights)
  - Deterministic fallback policy when model is unavailable or invalid
"""

from __future__ import annotations

import json
import os
import random
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import pandas as pd
import torch

try:
    from transformers import AutoModelForCausalLM, AutoTokenizer
except Exception:
    AutoModelForCausalLM = None
    AutoTokenizer = None

Experiment = Tuple[str, int]  # (agent_name, seed)


def _experiment_id(agent_name: str, seed: int) -> str:
    return f"{agent_name}::seed_{seed}"


def _parse_experiment_id(exp_id: str) -> Optional[Experiment]:
    parts = exp_id.split("::seed_")
    if len(parts) != 2:
        return None
    agent_name, seed_str = parts
    try:
        return agent_name, int(seed_str)
    except ValueError:
        return None


def _safe_json_extract(raw_text: str) -> Dict:
    """Extract JSON from raw model output with loose fallbacks."""
    raw_text = raw_text.strip()
    try:
        return json.loads(raw_text)
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", raw_text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            return {}
    return {}


def _load_existing_eval_reward(results_dir: str, agent_name: str, seed: int) -> Optional[float]:
    """Return mean reward from existing eval CSV, if available."""
    eval_csv = os.path.join(results_dir, "eval", f"{agent_name}_seed_{seed}.csv")
    if not os.path.exists(eval_csv):
        return None
    try:
        df = pd.read_csv(eval_csv)
    except Exception:
        return None
    if "reward" not in df.columns or df.empty:
        return None
    return float(df["reward"].mean())


@dataclass
class SelectorConfig:
    enabled: bool = False
    backend: str = "transformers"
    model: str = "google/gemma-2-2b-it"
    max_new_tokens: int = 96
    temperature: float = 0.0
    max_history_items: int = 25
    random_seed: int = 42
    min_bootstrap_per_agent: int = 1


class AgenticExperimentSelector:
    def __init__(self, cfg: dict, experiments: Sequence[Experiment]):
        selector_cfg = (cfg.get("experiment_selector") or {}).copy()
        self.config = SelectorConfig(**{
            "enabled": selector_cfg.get("enabled", False),
            "backend": selector_cfg.get("backend", "transformers"),
            "model": selector_cfg.get("model", "google/gemma-2-2b-it"),
            "max_new_tokens": selector_cfg.get("max_new_tokens", 96),
            "temperature": selector_cfg.get("temperature", 0.0),
            "max_history_items": selector_cfg.get("max_history_items", 25),
            "random_seed": selector_cfg.get("random_seed", 42),
            "min_bootstrap_per_agent": selector_cfg.get("min_bootstrap_per_agent", 1),
        })
        self.cfg = cfg
        self.experiments = list(experiments)
        self.rng = random.Random(self.config.random_seed)
        self._tokenizer = None
        self._model = None
        self._device = None

    def select_next(self, history: List[dict], pending: List[Experiment]) -> Experiment:
        """Select next experiment from pending list."""
        bootstrap_choice = self._bootstrap_choice(history, pending)
        if bootstrap_choice is not None:
            return bootstrap_choice

        if not self.config.enabled:
            return self._fallback_choice(pending)

        if self.config.backend == "transformers":
            choice = self._transformers_choice(history, pending)
            if choice is not None:
                return choice

        return self._fallback_choice(pending)

    def build_history_record(self, agent_name: str, seed: int, train_time_sec: float) -> dict:
        reward = _load_existing_eval_reward(self.cfg["results_dir"], agent_name, seed)
        return {
            "experiment_id": _experiment_id(agent_name, seed),
            "agent_name": agent_name,
            "seed": seed,
            "algorithm": self.cfg["agents"][agent_name]["algorithm"],
            "policy": self.cfg["agents"][agent_name]["policy"],
            "train_time_sec": train_time_sec,
            "existing_eval_reward": reward,
        }

    def _bootstrap_choice(self, history: List[dict], pending: List[Experiment]) -> Optional[Experiment]:
        """Run at least N seeds per agent before policy-driven ordering."""
        min_runs = self.config.min_bootstrap_per_agent
        if min_runs <= 0:
            return None

        per_agent_runs: Dict[str, int] = {}
        for item in history:
            agent_name = item["agent_name"]
            per_agent_runs[agent_name] = per_agent_runs.get(agent_name, 0) + 1

        for agent_name, seed in pending:
            if per_agent_runs.get(agent_name, 0) < min_runs:
                return agent_name, seed
        return None

    def _fallback_choice(self, pending: List[Experiment]) -> Experiment:
        """Fallback: pick pending run with best historical reward, else random."""
        scored: List[Tuple[Experiment, float]] = []
        for exp in pending:
            agent_name, seed = exp
            reward = _load_existing_eval_reward(self.cfg["results_dir"], agent_name, seed)
            if reward is not None:
                scored.append((exp, reward))
        if scored:
            scored.sort(key=lambda x: x[1], reverse=True)
            return scored[0][0]
        return self.rng.choice(pending)

    def _ensure_transformer_loaded(self) -> bool:
        if self._model is not None and self._tokenizer is not None:
            return True
        if AutoModelForCausalLM is None or AutoTokenizer is None:
            return False
        try:
            self._tokenizer = AutoTokenizer.from_pretrained(self.config.model)
            self._model = AutoModelForCausalLM.from_pretrained(self.config.model)
        except Exception:
            return False
        if torch.cuda.is_available():
            self._device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            self._device = torch.device("mps")
        else:
            self._device = torch.device("cpu")
        self._model.to(self._device)
        self._model.eval()
        return True

    def _transformers_choice(self, history: List[dict], pending: List[Experiment]) -> Optional[Experiment]:
        if not self._ensure_transformer_loaded():
            return None
        history_tail = history[-self.config.max_history_items :]
        prompt = self._build_prompt(history_tail, pending)
        try:
            inputs = self._tokenizer(prompt, return_tensors="pt")
            inputs = {k: v.to(self._device) for k, v in inputs.items()}
            do_sample = self.config.temperature > 0.0
            generate_kwargs = {
                "max_new_tokens": self.config.max_new_tokens,
                "do_sample": do_sample,
            }
            if do_sample:
                generate_kwargs["temperature"] = self.config.temperature
            with torch.no_grad():
                outputs = self._model.generate(
                    **inputs,
                    **generate_kwargs,
                )
            new_tokens = outputs[0][inputs["input_ids"].shape[1] :]
            raw_text = self._tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        except Exception:
            return None

        parsed = _safe_json_extract(raw_text)
        exp_id = parsed.get("experiment_id")
        if not isinstance(exp_id, str):
            return None
        choice = _parse_experiment_id(exp_id)
        if choice is None:
            return None
        if choice not in pending:
            return None
        return choice

    def _build_prompt(self, history: List[dict], pending: List[Experiment]) -> str:
        pending_dict = {
            _experiment_id(agent_name, seed): {
                "agent_name": agent_name,
                "seed": seed,
                "algorithm": self.cfg["agents"][agent_name]["algorithm"],
                "policy": self.cfg["agents"][agent_name]["policy"],
                "hyperparameters": self.cfg["agents"][agent_name],
                "existing_eval_reward": _load_existing_eval_reward(
                    self.cfg["results_dir"], agent_name, seed
                ),
            }
            for agent_name, seed in pending
        }
        state = {
            "objective": "Choose next training run likely to maximize future reward.",
            "history": history,
            "pending_experiments": pending_dict,
        }
        return (
            "You are an experiment-selection policy.\n"
            "Given history and pending experiments, choose the single best next experiment.\n"
            "Prioritize configurations with stronger evidence of high reward.\n"
            "Output strict JSON only with this schema:\n"
            '{"experiment_id": "<agent_name::seed_n>"}\n\n'
            f"{json.dumps(state, indent=2)}"
        )
