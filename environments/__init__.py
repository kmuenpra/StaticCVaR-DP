from .cliffwalk import CliffWalkEnv
from .grid import GridConfig, GridEnv
from gymnasium.envs import register

register(
    id='CliffWalkCVaR-v0',
    entry_point='environments.cliffwalk:CliffWalkEnv',
)
register(
    id='GridCVaR-v0',
    entry_point='environments.grid:GridEnv',
)
