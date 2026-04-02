"""Cooperative mechanics — features that reward grouping and punish isolation.

1. Rich food: high-value food patches that only yield energy when 2+ agents
   are within cooperation_radius of each other. Solo agents get nothing.
   This creates evolutionary pressure to stay near others.

2. Danger zones: mountain/desert regions deal extra damage to lone agents.
   Agents with 2+ neighbors within protection_radius take no danger damage.
   This rewards grouping up for safety.

Both mechanics make communication useful: if you can signal "food here" or
"danger here", groups that communicate outperform loners.
"""

import jax
import jax.numpy as jnp


def init_rich_food(terrain, key, config):
    """Initialize rich food patches on the map.

    Rich food spawns in forest tiles with probability rich_food_density.
    It's stored as a separate grid layer.

    Args:
        terrain: (gs, gs) int8
        key: JAX PRNG key
        config: WorldConfig

    Returns:
        rich_food: (gs, gs) float32, values in [0, 1]
    """
    gs = terrain.shape[0]
    # Rich food only in forest (terrain=1)
    is_forest = (terrain == 1).astype(jnp.float32)
    # Sparse patches — only 20% of forest cells
    mask = jax.random.uniform(key, (gs, gs)) < 0.20
    rich_food = jnp.where(mask, is_forest * 0.8, 0.0)
    return rich_food


def update_rich_food(rich_food, terrain, season_factor):
    """Regrow rich food. Slower than normal food."""
    is_forest = (terrain == 1).astype(jnp.float32)
    growth = 0.003 * rich_food * (1.0 - rich_food) * is_forest * season_factor
    new_rich = rich_food + growth
    return jnp.clip(new_rich, 0.0, 1.0)


def count_nearby_agents(positions_x, positions_y, alive, radius):
    """For each agent, count how many other alive agents are within radius.

    Returns (N,) int32 counts (excluding self).
    Uses O(N^2) pairwise distances — fine for N=1000.
    """
    n = positions_x.shape[0]
    # Pairwise distances
    dx = positions_x[:, None] - positions_x[None, :]  # (N, N)
    dy = positions_y[:, None] - positions_y[None, :]
    dist = jnp.sqrt(dx**2 + dy**2)

    # Mask: alive, within radius, not self
    mask = (dist < radius) & alive[None, :] & (jnp.eye(n) == 0)
    counts = jnp.sum(mask.astype(jnp.int32), axis=1)  # (N,)
    return counts


def harvest_rich_food(rich_food, positions_x, positions_y, eat_actions,
                      alive, nearby_counts, cooperation_threshold=2,
                      harvest_amount=0.06):
    """Agents harvest rich food only if they have enough nearby allies.

    Args:
        rich_food: (gs, gs) current rich food grid
        positions_x, positions_y: (N,) agent positions
        eat_actions: (N,) eat action values
        alive: (N,) bool
        nearby_counts: (N,) number of nearby agents
        cooperation_threshold: min neighbors needed to harvest
        harvest_amount: food taken per harvest

    Returns:
        (new_rich_food, energy_gained): updated grid and per-agent gains
    """
    gs = rich_food.shape[0]
    cx = jnp.clip(positions_x.astype(jnp.int32), 0, gs - 1)
    cy = jnp.clip(positions_y.astype(jnp.int32), 0, gs - 1)

    # Can harvest only if: alive, eating, enough neighbors, rich food present
    can_harvest = (alive
                   & (eat_actions > 0.5)
                   & (nearby_counts >= cooperation_threshold))

    available = rich_food[cy, cx]
    desired = jnp.where(can_harvest, harvest_amount, 0.0)
    consumed = jnp.minimum(desired, available)

    # Deplete rich food
    flat_idx = cy * gs + cx
    depletion = jnp.zeros(gs * gs, dtype=jnp.float32)
    depletion = depletion.at[flat_idx].add(consumed)
    new_rich_food = rich_food - depletion.reshape(gs, gs)
    new_rich_food = jnp.clip(new_rich_food, 0.0, 1.0)

    return new_rich_food, consumed


def apply_danger_zones(health, positions_x, positions_y, terrain, alive,
                       nearby_counts, protection_threshold=2,
                       danger_damage=0.008):
    """Lone agents in mountain/desert take extra health damage.

    Agents with >= protection_threshold neighbors are safe.
    This rewards staying in groups when traversing harsh terrain.

    Args:
        health: (N,) current health
        positions_x, positions_y: (N,) positions
        terrain: (gs, gs) int8
        alive: (N,) bool
        nearby_counts: (N,) nearby agent counts
        protection_threshold: neighbors needed for safety
        danger_damage: damage per step to unprotected agents

    Returns:
        new_health: (N,) updated health
    """
    gs = terrain.shape[0]
    cx = jnp.clip(positions_x.astype(jnp.int32), 0, gs - 1)
    cy = jnp.clip(positions_y.astype(jnp.int32), 0, gs - 1)
    agent_terrain = terrain[cy, cx]

    # Danger zones: mountain (2) and desert (4)
    in_danger = (agent_terrain == 2) | (agent_terrain == 4)

    # Unprotected: in danger zone AND not enough neighbors
    unprotected = in_danger & (nearby_counts < protection_threshold) & alive

    damage = jnp.where(unprotected, danger_damage, 0.0)
    new_health = jnp.clip(health - damage, 0.0, 1.0)

    return new_health
