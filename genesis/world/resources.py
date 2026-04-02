"""Food regrowth and depletion logic.

All operations are pure JAX — no Python loops, fully jit-compatible.
"""

import jax
import jax.numpy as jnp

from genesis.config import WorldConfig


def update_food(
    food: jax.Array,
    terrain: jax.Array,
    config: WorldConfig,
    season_factor: jax.Array,
) -> jax.Array:
    """Logistic food regrowth modulated by terrain fertility and season.

    food_new = food + growth_rate * food * (1 - food) * fertility[terrain] * season_factor

    Args:
        food: (grid_size, grid_size) float32, current food densities.
        terrain: (grid_size, grid_size) int8, terrain type indices.
        config: WorldConfig with food_growth_rate, terrain_fertility.
        season_factor: scalar float32, seasonal multiplier.

    Returns:
        Updated food array, clipped to [0, 1].
    """
    fertility = jnp.array(config.terrain_fertility, dtype=jnp.float32)
    fert = fertility[terrain]  # per-cell fertility

    growth = config.food_growth_rate * food * (1.0 - food) * fert * season_factor
    new_food = food + growth

    # Ensure water tiles stay at 0.
    new_food = jnp.where(terrain == 3, 0.0, new_food)
    return jnp.clip(new_food, 0.0, 1.0)


def deplete_food(
    food: jax.Array,
    agent_positions_x: jax.Array,
    agent_positions_y: jax.Array,
    eat_actions: jax.Array,
    alive: jax.Array,
    config: WorldConfig,
) -> tuple[jax.Array, jax.Array]:
    """Agents consume food from the cell they occupy.

    Each agent that is alive and choosing to eat removes up to
    food_eat_amount from its cell.  If multiple agents eat from the
    same cell in one step, they each get whatever remains after
    sequential deduction (order: agent index).

    Args:
        food: (grid_size, grid_size) float32.
        agent_positions_x: (N,) float32 — x positions of agents.
        agent_positions_y: (N,) float32 — y positions of agents.
        eat_actions: (N,) float32 in [0,1] — 1 means eat.
        alive: (N,) bool — which agents are alive.
        config: WorldConfig with food_eat_amount and AgentConfig food_energy_gain.

    Returns:
        (new_food, energy_gained):
            new_food — (grid_size, grid_size) float32
            energy_gained — (N,) float32, energy each agent obtained.
    """
    n_agents = agent_positions_x.shape[0]
    gs = config.grid_size

    # Cell indices for each agent.
    cx = jnp.clip(agent_positions_x.astype(jnp.int32), 0, gs - 1)
    cy = jnp.clip(agent_positions_y.astype(jnp.int32), 0, gs - 1)

    # Whether each agent actually tries to eat.
    wants_eat = (eat_actions > 0.5) & alive  # (N,) bool

    # How much each agent wants to take.
    desired = jnp.where(wants_eat, config.food_eat_amount, 0.0)  # (N,)

    # Available food at each agent's cell.
    available = food[cy, cx]  # (N,)

    # Actual consumed = min(desired, available).
    # When multiple agents share a cell this gives each the full amount
    # (optimistic). For Phase 1 this is acceptable; a scan could be
    # added later for strict ordering.
    consumed = jnp.minimum(desired, available)  # (N,)

    # Subtract consumed food from the grid.
    # Use scatter-subtract. Multiple agents on same cell: additive depletion.
    flat_idx = cy * gs + cx
    depletion = jnp.zeros(gs * gs, dtype=jnp.float32)
    depletion = depletion.at[flat_idx].add(consumed)
    new_food = food - depletion.reshape(gs, gs)
    new_food = jnp.clip(new_food, 0.0, 1.0)

    energy_gained = consumed  # Caller scales by food_energy_gain if needed.
    return new_food, energy_gained
