from .cliffwalk import CliffWalkEnv
from gymnasium.envs import register

register(
    id='CliffWalkCVaR-v0',
    entry_point='environments.cliffwalk:CliffWalkEnv',
)
