StaticCVaR-DP: Dynamic Programming implementation for solving Static CVaR problems
====================================================

This repository contains the CliffWalk experiments for the paper
`Reward Redistribution for CVaR MDPs using a Bellman Operator on L-infinity <https://arxiv.org/abs/2602.03778>`_.

The code implements tabular algorithms for **static CVaR** in an augmented MDP:

- infinite-horizon value iteration
- model-free tabular Q-learning
- outer optimization over the initial augmented budget ``z`` across risk levels ``alpha``

The experiments evaluate risk-sensitive behavior and return distributions in a stochastic CliffWalk environment.


Repository Layout
---------------------------

This codebase currently focuses on the CliffWalk setup used in the paper:

.. code-block:: text

   StaticCVaR-DP/
   ├── environments/
   │   └── cliffwalk.py              # Custom CliffWalk environment (CliffWalkCVaR-v0)
   ├── algos/
   │   ├── value_iteration.py        # Static CVaR value iteration (infinite horizon)
   │   └── q_learning.py             # Static CVaR tabular Q-learning
   ├── scripts/
   │   ├── run_value_iteration.py    # Main entry point for value-iteration experiments
   │   └── run_q_learning.py         # Main entry point for Q-learning experiments
   ├── common/
   │   ├── utils.py                  # Outer optimization, simulation, empirical CVaR metrics
   │   └── plotting.py               # Plotting utilities for alpha/z and empirical results
   └── configs/
       └── config.py                 # Default experiment and algorithm hyperparameters


Requirements
----------------------------

- Python: **3.10+**
- OS: Linux tested
- Python packages (from ``requirements.txt``):

  - ``numpy``
  - ``gymnasium``
  - ``matplotlib``

Setup
-----

From the repository root:

.. code-block:: bash

   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   pip install -e .


Run the Main Experiments
------------------------

1) Value Iteration (Static CVaR)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: bash

   python scripts/run_value_iteration.py

Useful overrides:

.. code-block:: bash

   python scripts/run_value_iteration.py \
     --seed 1 \
     --z-dim 5001 \
     --num-simulations 5000 \

2) Q-learning (Static CVaR)
~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: bash

   python scripts/run_q_learning.py

Useful overrides:

.. code-block:: bash

   python scripts/run_q_learning.py \
     --seed 1 \
     --num-episodes 100_000 \
     --learning-rate 0.1 \
     --epsilon-start 1.0 \
     --epsilon-end 0.1


3) Reference output from ``run_value_iteration.py`` (paper hyperparameters)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Command used (the paper's z-grid; the default ``--z-dim`` is 501 for speed):

.. code-block:: bash

   python scripts/run_value_iteration.py --z-dim 5001

Return distribution under risk-aware policies for various alpha levels. The red diamonds represent the empirical CVaR performance compared with the performance under a risk-neutral policy indicated by black circles:

.. image:: figures/cliffwalk_reference/vi_cvar_returns_and_performance.png
   :alt: Value-iteration default run: return distributions and empirical CVaR.
   :width: 80%
   :align: center

Discounted cliff entries under risk-aware policies for various alpha levels (alpha = 1.0 corresponds to risk-neutral behavior):

.. image:: figures/cliffwalk_reference/vi_cvar_discounted_falls.png
   :alt: Value-iteration default run: discounted cliff entries versus risk level.
   :width: 80%
   :align: center

The run also draws the grid world itself. The layout shows the start (S), the goal (G), the cliff cells and the reward collected when leaving each cell:

.. image:: figures/cliffwalk_reference/cliffwalk_layout.png
   :alt: CliffWalk layout with start, goal, cliff cells and per-cell rewards.
   :width: 45%
   :align: center

Sampled trajectories for a few risk levels (set with ``--trajectory-alphas``; default ``0.0 0.5 0.9`` in code convention, i.e. alpha = 1.0, 0.5, 0.1). Top row: greedy action at the optimal initial budget and eight sample episodes. Bottom row: mean number of visits per episode to each cell, counted until the goal is reached:

.. image:: figures/cliffwalk_reference/vi_grid_trajectories.png
   :alt: Value-iteration default run: sampled CliffWalk trajectories and state-visitation frequencies per risk level.
   :width: 100%
   :align: center

The greedy augmented policy depends on the budget ``z``, which is carried along the trajectory as ``z' = (z + r) / gamma``. For ``z <= 0`` the agent acts risk-neutrally. As ``z`` grows, the remaining rewards matter less, and beyond ``z = 10 / (1 - gamma) = 100`` they no longer affect the objective at all:

.. image:: figures/cliffwalk_reference/vi_grid_policy_vs_budget.png
   :alt: Value-iteration default run: greedy policy at several budgets z.
   :width: 100%
   :align: center

``run_q_learning.py`` will produce the same plots for the static CVaR Q-learning algorithm.

To also save every figure as a PNG (useful when running headless with ``MPLBACKEND=Agg``), pass a directory. Files are prefixed ``vi_`` or ``ql_``:

.. code-block:: bash

   python scripts/run_value_iteration.py --fig-dir figures/

4) Experimental Configuration
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Default hyperparameters are defined in ``configs/config.py``.


Citation
--------

If you use this code, please cite:

.. code-block:: bibtex

   @article{muni2026reward,
     title   = {Reward Redistribution for {CV}aR {MDP}s using a Bellman Operator on L-infinity},
     author  = {Muni, Aneri and Taboga, Vincent and Derman, Esther and Bacon, Pierre-Luc and Delage, Erick},
     conference = {Forty-third International Conference on Machine Learning (ICML)},
     year    = {2026}
   }


License
-------

See ``LICENSE``.