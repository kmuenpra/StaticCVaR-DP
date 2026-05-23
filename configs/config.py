"""
Hyperparameters  for reproducible experiment defaults.
"""

from dataclasses import dataclass, field


def _default_alphas() -> list[float]:
    return [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]


@dataclass
class EnvConfig:
    env_name: str = "CliffWalkCVaR-v0"
    is_slippery: bool = True
    reset_prob: float = 1.0  # Reset agent to any safe cell with uniform prob. (used for q-learning)


@dataclass
class CommonExperimentConfig:
    seed: int = 1
    gamma: float = 0.9
    z_dim: int = 5001
    z_min: float = -110.0
    z_max: float = 110.0
    z_mapping: str = "floor"
    horizon: int | None = None
    num_simulations: int = 5000
    max_steps: int = 150
    alphas: list[float] = field(default_factory=_default_alphas)


@dataclass
class ValueIterationConfig:
    alpha: float = 0.8  # placeholder


@dataclass
class QLearningConfig:
    num_episodes: int = 50_000  # for q-learning training
    init_beta: float = 1.0
    learning_rate: float | None = None
    min_learning_rate: float = 1.0e-4
    lr_decay: float = 0.01
    epsilon_start: float = 1.0
    epsilon_end: float = 0.1
    epsilon_decay: float = 1.0e8


@dataclass
class ValueIterationRunConfig:
    env: EnvConfig = field(default_factory=EnvConfig)
    common: CommonExperimentConfig = field(default_factory=CommonExperimentConfig)
    algo: ValueIterationConfig = field(default_factory=ValueIterationConfig)


@dataclass
class QLearningRunConfig:
    env: EnvConfig = field(default_factory=EnvConfig)
    common: CommonExperimentConfig = field(default_factory=CommonExperimentConfig)
    algo: QLearningConfig = field(default_factory=QLearningConfig)


def default_vi_config() -> ValueIterationRunConfig:
    return ValueIterationRunConfig()


def default_q_config() -> QLearningRunConfig:
    return QLearningRunConfig()
