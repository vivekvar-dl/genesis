"""World markers (niche construction).

Agents can "mark" cells in the world. Marks persist and decay over time.
Other agents can sense nearby marks through their observation system.

All operations are jit-compatible (jnp only, no Python control flow).
"""

import jax.numpy as jnp


def init_marker_grid(grid_size: int):
    """Initialize empty marker grid.

    Returns:
        marker_intensity: (gs, gs) float32 -- intensity of marks [0, 1]
        marker_age: (gs, gs) int32 -- steps since placed (0 = no mark)
    """
    marker_intensity = jnp.zeros((grid_size, grid_size), dtype=jnp.float32)
    marker_age = jnp.zeros((grid_size, grid_size), dtype=jnp.int32)
    return marker_intensity, marker_age


def place_markers(marker_intensity, marker_age, positions_x, positions_y,
                  mark_actions, alive, grid_size, mark_strength=0.5):
    """Agents with mark_action > 0.5 place a mark at their cell.

    Marks stack up to 1.0. Reset age to 0 when marked.

    Args:
        marker_intensity: (gs, gs) float32 current marker grid.
        marker_age: (gs, gs) int32 current age grid.
        positions_x: (N,) float32 agent x positions.
        positions_y: (N,) float32 agent y positions.
        mark_actions: (N,) float32 mark action values [0, 1].
        alive: (N,) bool mask.
        grid_size: int, world grid size.
        mark_strength: float, amount of mark intensity to add.

    Returns:
        (new_marker_intensity, new_marker_age)
    """
    # Only alive agents with mark_action > 0.5 place marks
    wants_mark = (mark_actions > 0.5) & alive
    wants_mark_f = wants_mark.astype(jnp.float32)

    # Integer cell positions
    cx = jnp.clip(positions_x.astype(jnp.int32), 0, grid_size - 1)
    cy = jnp.clip(positions_y.astype(jnp.int32), 0, grid_size - 1)

    # Scatter-add mark_strength to marked cells
    # Each marking agent contributes mark_strength to its cell
    mark_contrib = wants_mark_f * mark_strength
    added = jnp.zeros_like(marker_intensity)
    added = added.at[cy, cx].add(mark_contrib)

    new_intensity = jnp.clip(marker_intensity + added, 0.0, 1.0)

    # Reset age to 0 for newly marked cells (any cell that received a mark)
    was_marked = added > 0.0
    new_age = jnp.where(was_marked, 0, marker_age)

    return new_intensity, new_age


def decay_markers(marker_intensity, marker_age, max_marker_age=1000):
    """Age all markers by 1 step. Markers older than max_age fade to 0.

    Linear decay: intensity *= (1 - age/max_age)

    Args:
        marker_intensity: (gs, gs) float32.
        marker_age: (gs, gs) int32.
        max_marker_age: int, maximum age before mark fully decays.

    Returns:
        (new_marker_intensity, new_marker_age)
    """
    # Only age cells that have marks
    has_mark = marker_intensity > 0.001
    new_age = jnp.where(has_mark, marker_age + 1, marker_age)

    # Linear decay factor
    decay_factor = jnp.clip(1.0 - new_age.astype(jnp.float32) / max_marker_age, 0.0, 1.0)
    new_intensity = marker_intensity * decay_factor

    # Clear marks that have fully decayed
    still_alive = new_intensity > 0.001
    new_intensity = jnp.where(still_alive, new_intensity, 0.0)
    new_age = jnp.where(still_alive, new_age, 0)

    return new_intensity, new_age
