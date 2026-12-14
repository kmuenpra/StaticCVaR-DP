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
    grid_config: str | None = None  # GridEnv JSON path; if set, env_name becomes GridCVaR-v0


@dataclass
class CommonExperimentConfig:
    seed: int = 1
    gamma: float = 0.95  # 0.9 lets loitering on cheap cells (-1.5/(1-0.9) = -15) beat reaching the goal
    z_dim: int = 501  # paper App. D uses 5001 (pass --z-dim 5001 to reproduce); 501 keeps VI fast
    z_min: float = -110.0
    z_max: float = 110.0
    z_mapping: str = "floor"
    horizon: int | None = None
    num_simulations: int = 5000
    max_steps: int = 500  # step limit per rollout; rollouts stop at the goal
    alphas: list[float] = field(default_factory=_default_alphas)
    fig_dir: str | None = None  # if set, every figure is also saved here as PNG
    num_recorded_paths: int = 10  # sample episodes per alpha drawn on the grid figure
    trajectory_alphas: list[float] = field(default_factory=lambda: [0.0, 0.5, 0.9])  # subset of alphas


@dataclass
class ValueIterationConfig:
    alpha: float = 0.95  # default risk level for run_value_iteration.py (paper alpha = 0.05)
    tol: float = 1e-4  # stop when a sweep changes no Q-value by more than this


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
