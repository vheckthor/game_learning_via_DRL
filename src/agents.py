"""Agent factory: instantiate the correct SB3 model.
Implemented by me
"""

from stable_baselines3 import PPO, DQN, A2C
from stable_baselines3.common.base_class import BaseAlgorithm
from sb3_contrib import RecurrentPPO

from vizdoom_learning.src.policies import CNNTransformerExtractor


def _transformer_policy_kwargs(agent_cfg: dict) -> dict:
    """Build policy_kwargs for transformer-based agents."""
    tcfg = agent_cfg.get("transformer", {})
    return dict(
        features_extractor_class=CNNTransformerExtractor,
        features_extractor_kwargs=dict(
            features_dim=tcfg.get("features_dim", 512),
            num_heads=tcfg.get("num_heads", 4),
            num_layers=tcfg.get("num_layers", 2),
        ),
    )


def build_agent(
    agent_name: str,
    env,
    cfg: dict,
    seed: int,
) -> BaseAlgorithm:
    """Instantiate an SB3 agent from config.

    Supported agent names:
        ppo_cnn, recurrent_ppo, ppo_transformer,
        dqn_cnn, dqn_transformer,
        a2c_cnn, a2c_transformer
    """
    agent_cfg = cfg["agents"][agent_name]
    algorithm = agent_cfg["algorithm"]
    policy = agent_cfg["policy"]
    use_transformer = "transformer" in agent_cfg

    if algorithm == "PPO":
        policy_kwargs = _transformer_policy_kwargs(agent_cfg) if use_transformer else None
        return PPO(
            policy=policy,
            env=env,
            seed=seed,
            verbose=1,
            learning_rate=agent_cfg["learning_rate"],
            n_steps=agent_cfg["n_steps"],
            batch_size=agent_cfg["batch_size"],
            n_epochs=agent_cfg["n_epochs"],
            gamma=agent_cfg["gamma"],
            gae_lambda=agent_cfg["gae_lambda"],
            clip_range=agent_cfg["clip_range"],
            ent_coef=agent_cfg["ent_coef"],
            vf_coef=agent_cfg["vf_coef"],
            max_grad_norm=agent_cfg["max_grad_norm"],
            policy_kwargs=policy_kwargs,
        )


    elif algorithm == "RecurrentPPO":
        return RecurrentPPO(
            policy=policy,
            env=env,
            seed=seed,
            verbose=1,
            learning_rate=agent_cfg["learning_rate"],
            n_steps=agent_cfg["n_steps"],
            batch_size=agent_cfg["batch_size"],
            n_epochs=agent_cfg["n_epochs"],
            gamma=agent_cfg["gamma"],
            gae_lambda=agent_cfg["gae_lambda"],
            clip_range=agent_cfg["clip_range"],
            ent_coef=agent_cfg["ent_coef"],
            vf_coef=agent_cfg["vf_coef"],
            max_grad_norm=agent_cfg["max_grad_norm"],
        )

    elif algorithm == "DQN":
        policy_kwargs = _transformer_policy_kwargs(agent_cfg) if use_transformer else None
        return DQN(
            policy=policy,
            env=env,
            seed=seed,
            verbose=1,
            learning_rate=agent_cfg["learning_rate"],
            buffer_size=agent_cfg["buffer_size"],
            learning_starts=agent_cfg["learning_starts"],
            batch_size=agent_cfg["batch_size"],
            tau=agent_cfg["tau"],
            gamma=agent_cfg["gamma"],
            train_freq=agent_cfg["train_freq"],
            gradient_steps=agent_cfg["gradient_steps"],
            target_update_interval=agent_cfg["target_update_interval"],
            exploration_fraction=agent_cfg["exploration_fraction"],
            exploration_final_eps=agent_cfg["exploration_final_eps"],
            policy_kwargs=policy_kwargs,
        )

    elif algorithm == "A2C":
        policy_kwargs = _transformer_policy_kwargs(agent_cfg) if use_transformer else None
        return A2C(
            policy=policy,
            env=env,
            seed=seed,
            verbose=1,
            learning_rate=agent_cfg["learning_rate"],
            n_steps=agent_cfg["n_steps"],
            gamma=agent_cfg["gamma"],
            gae_lambda=agent_cfg["gae_lambda"],
            ent_coef=agent_cfg["ent_coef"],
            vf_coef=agent_cfg["vf_coef"],
            max_grad_norm=agent_cfg["max_grad_norm"],
            policy_kwargs=policy_kwargs,
        )

    else:
        raise ValueError(f"Unknown algorithm: {algorithm!r} for agent {agent_name!r}")
