"""Agent movement physics.

Continuous-position movement with terrain-dependent speed and energy cost.
Fully vectorised over the agent dimension — no vmap needed.
"""

import jax
import jax.numpy as jnp

from genesis.config import WorldConfig, AgentConfig


def move_agents(
    positions_x: jax.Array,
    positions_y: jax.Array,
    directions: jax.Array,
    move_force: jax.Array,
    turn_amount: jax.Array,
    terrain: jax.Array,
    alive: jax.Array,
    config_world: WorldConfig,
    config_agent: AgentConfig,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Apply turning and forward movement for all agents.

    Args:
        positions_x: (N,) float32 — current x positions.
        positions_y: (N,) float32 — current y positions.
        directions: (N,) float32 — facing angle in radians [0, 2*pi).
        move_force: (N,) float32 in [0, 1] — forward throttle.
        turn_amount: (N,) float32 in [-1, 1] — turn signal
                     (scaled by max_turn_rate).
        terrain: (grid_size, grid_size) int8 — terrain grid.
        alive: (N,) bool — which agents are alive.
        config_world: WorldConfig with terrain_speed, terrain_move_cost, grid_size.
        config_agent: AgentConfig with max_speed, max_turn_rate, base_move_cost.

    Returns:
        (new_x, new_y, new_dir, move_energy_cost):
            new_x, new_y — (N,) float32, clamped to grid bounds.
            new_dir — (N,) float32, wrapped to [0, 2*pi).
            move_energy_cost — (N,) float32, energy spent this step.
    """
    gs = config_world.grid_size

    # ── Turning ────────────────────────────────────────────────
    delta_dir = turn_amount * config_agent.max_turn_rate
    new_dir = jnp.mod(directions + delta_dir, 2.0 * jnp.pi)

    # ── Terrain-dependent speed ────────────────────────────────
    # Look up terrain type at each agent's current cell.
    cx = jnp.clip(positions_x.astype(jnp.int32), 0, gs - 1)
    cy = jnp.clip(positions_y.astype(jnp.int32), 0, gs - 1)
    agent_terrain = terrain[cy, cx]  # (N,) int8

    speed_table = jnp.array(config_world.terrain_speed, dtype=jnp.float32)
    terrain_speed = speed_table[agent_terrain]  # (N,)

    # ── Forward movement ───────────────────────────────────────
    speed = move_force * config_agent.max_speed * terrain_speed  # (N,)
    dx = speed * jnp.cos(new_dir)
    dy = speed * jnp.sin(new_dir)

    new_x = positions_x + dx
    new_y = positions_y + dy

    # Clamp to grid bounds [0, grid_size - 1].
    new_x = jnp.clip(new_x, 0.0, jnp.float32(gs - 1))
    new_y = jnp.clip(new_y, 0.0, jnp.float32(gs - 1))

    # Dead agents don't move.
    new_x = jnp.where(alive, new_x, positions_x)
    new_y = jnp.where(alive, new_y, positions_y)
    new_dir = jnp.where(alive, new_dir, directions)

    # ── Energy cost ────────────────────────────────────────────
    cost_table = jnp.array(config_world.terrain_move_cost, dtype=jnp.float32)
    terrain_cost = cost_table[agent_terrain]  # (N,)

    move_energy_cost = config_agent.base_move_cost * speed * terrain_cost
    move_energy_cost = jnp.where(alive, move_energy_cost, 0.0)

    return new_x, new_y, new_dir, move_energy_cost
