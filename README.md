# Path planning on grid maps

For our undergraduate project, we explored how different algorithms find a route between two points on a map with obstacles. We tried A* search, Q-learning and three swarm optimisation methods: artificial bee colony, grey wolf optimisation and particle swarm optimisation.

Start with [the demonstration notebook](demonstration.ipynb) to see how the planners work on a map. The [comparison notebooks](planner%20compare.ipynb) record experiments with different planners and map configurations.

## Where to find the code

- [Planners](Planners/) contains A* and the three swarm algorithms. The demonstration notebook defines its own version of A*.
- [qlearning](qlearning/) contains the Q-learning planner.
- [map_params](map_params/) contains the map configurations. The [map generator](https://github.com/dheena2k2/map_generator) is a Git submodule.

If you already cloned the repository, run `git submodule update --init --recursive` in its root before opening the notebooks.

These are the original project notebooks. Some cells retain runtime warnings, so treat the saved outputs as exploratory results.
