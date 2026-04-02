"""Death traces -- spatial memory of where agents have died.

When agents die, a death marker is placed at their position. Death counts
decay slowly over time, creating a persistent "danger map" that agents
can learn to sense and avoid.

All operations are jit-compatible (jnp only, no Python control flow).
"""

import jax.numpy as jnp


def init_death_grid(grid_size: int):
    """Initialize empty death count grid.

    Returns:
        death_count: (gs, gs) float32 -- number of recent deaths per cell.
    """
    return jnp.zeros((grid_size, grid_size), dtype=jnp.float32)


def record_deaths(death_grid, positions_x, positions_y, just_died, grid_size):
    """For agents that just died this step, increment their cell's death count.

    Args:
        death_grid: (gs, gs) float32 current death counts.
        positions_x: (N,) float32 agent x positions.
        positions_y: (N,) float32 agent y positions.
        just_died: (N,) bool -- True for agents that died this step.
        grid_size: int, world grid size.

    Returns:
        new_death_grid: (gs, gs) float32 updated death counts.
    """
    just_died_f = just_died.astype(jnp.float32)

    # Integer cell positions
    cx = jnp.clip(positions_x.astype(jnp.int32), 0, grid_size - 1)
    cy = jnp.clip(positions_y.astype(jnp.int32), 0, grid_size - 1)

    # Scatter-add 1.0 for each death at that cell
    added = jnp.zeros_like(death_grid)
    added = added.at[cy, cx].add(just_died_f)

    return death_grid + added


def decay_death_grid(death_grid, decay_rate=0.002):
    """Decay death counts slowly.

    death_grid -= decay_rate, clipped to 0.

    Args:
        death_grid: (gs, gs) float32.
        decay_rate: float, amount to subtract per step.

    Returns:
        new_death_grid: (gs, gs) float32.
    """
    return jnp.clip(death_grid - decay_rate, 0.0, None)
