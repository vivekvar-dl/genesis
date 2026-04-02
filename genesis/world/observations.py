"""Observation computation for all agents.

Each agent observes the world through 8 angular sectors relative to its
facing direction.  Per sector we encode:
    - nearest food distance (normalized)
    - nearest water distance (normalized)
    - nearest other-agent distance (normalized)
    - average terrain type (one-hot compressed to single float)
    - food density in sector
    - nearest marker distance (normalized)
    - marker density in sector
    - nearest death trace distance (normalized)
    - death density in sector

Plus internal state, environment state, and communication placeholder.

Total obs_size = num_sectors * features_per_sector
                 + internal_dims + comm_input_dims + env_dims
"""

import jax
import jax.numpy as jnp
from functools import partial

from genesis.config import AgentConfig, WorldConfig


def _single_agent_obs(
    idx: jax.Array,
    positions_x: jax.Array,
    positions_y: jax.Array,
    directions: jax.Array,
    alive: jax.Array,
    food: jax.Array,
    water: jax.Array,
    terrain: jax.Array,
    marker_intensity: jax.Array,
    death_grid: jax.Array,
    time_of_day: jax.Array,
    temperature: jax.Array,
    light_level: jax.Array,
    agent_energy: jax.Array,
    agent_hydration: jax.Array,
    agent_health: jax.Array,
    agent_age: jax.Array,
    body_vision_range: jax.Array,
    comm_signals: jax.Array,
    vision_range: int,
    num_sectors: int,
    features_per_sector: int,
    internal_dims: int,
    comm_input_dims: int,
    env_dims: int,
    max_age: int,
    max_speed: float,
    grid_size: int,
) -> jax.Array:
    """Compute the observation vector for a single agent.

    This function is designed to be vmap-ed over the agent index.
    """
    ax = positions_x[idx]
    ay = positions_y[idx]
    a_dir = directions[idx]
    is_alive = alive[idx]

    vr = vision_range
    inv_vr = 1.0 / jnp.float32(vr)

    # Evolvable body vision: scale distances so larger vision_range
    # means distances appear smaller (agent "sees further").
    default_vr = jnp.float32(vr)
    agent_vr = body_vision_range[idx]
    vision_scale = default_vr / jnp.clip(agent_vr, 1.0, 100.0)

    # ── Sector boundaries ──────────────────────────────────────
    sector_width = 2.0 * jnp.pi / num_sectors
    # sector i covers angle [i*sector_width, (i+1)*sector_width) relative
    # to facing direction.

    # ── Local food / water / terrain patch ─────────────────────
    # Extract a (2*vr+1) x (2*vr+1) patch around the agent.
    patch_size = 2 * vr + 1

    # Integer center cell.
    cx = jnp.clip(ax.astype(jnp.int32), 0, grid_size - 1)
    cy = jnp.clip(ay.astype(jnp.int32), 0, grid_size - 1)

    # Build coordinate arrays for the patch.
    offsets = jnp.arange(-vr, vr + 1)  # (patch_size,)
    patch_y = jnp.clip(cy + offsets, 0, grid_size - 1)  # (patch_size,)
    patch_x = jnp.clip(cx + offsets, 0, grid_size - 1)  # (patch_size,)

    # 2D grid of patch coordinates.
    py_grid, px_grid = jnp.meshgrid(patch_y, patch_x, indexing="ij")  # (ps, ps)

    # Relative positions (float) from agent.
    rel_x = px_grid.astype(jnp.float32) - ax  # (ps, ps)
    rel_y = py_grid.astype(jnp.float32) - ay

    dist_grid = jnp.sqrt(rel_x ** 2 + rel_y ** 2)  # (ps, ps)
    in_range = dist_grid <= vr  # bool (ps, ps)

    # Angle of each patch cell relative to agent's facing direction.
    angle_grid = jnp.mod(jnp.arctan2(rel_y, rel_x) - a_dir, 2.0 * jnp.pi)  # [0, 2pi)

    # Sector index for each cell.
    sector_grid = (angle_grid / sector_width).astype(jnp.int32)
    sector_grid = jnp.clip(sector_grid, 0, num_sectors - 1)

    # Fetch food / water / terrain / markers / death for the patch.
    food_patch = food[py_grid, px_grid]      # (ps, ps)
    water_patch = water[py_grid, px_grid]    # (ps, ps)
    terrain_patch = terrain[py_grid, px_grid]  # (ps, ps) int8
    marker_patch = marker_intensity[py_grid, px_grid]  # (ps, ps) float32
    death_patch = death_grid[py_grid, px_grid]  # (ps, ps) float32

    # ── Per-sector features (food, water, terrain, markers, death) ──
    def _sector_features(sector_idx):
        mask = (sector_grid == sector_idx) & in_range  # (ps, ps) bool
        mask_f = mask.astype(jnp.float32)
        count = jnp.sum(mask_f) + 1e-6

        # Nearest food: min distance among cells with food > 0.
        has_food = mask & (food_patch > 0.01)
        food_dist = jnp.where(has_food, dist_grid, jnp.float32(vr + 1))
        nearest_food = jnp.min(food_dist) * inv_vr * vision_scale
        nearest_food = jnp.clip(nearest_food, 0.0, 1.0)

        # Nearest water.
        has_water = mask & (water_patch > 0.5)
        water_dist = jnp.where(has_water, dist_grid, jnp.float32(vr + 1))
        nearest_water = jnp.min(water_dist) * inv_vr * vision_scale
        nearest_water = jnp.clip(nearest_water, 0.0, 1.0)

        # Average terrain type (as float, normalized).
        avg_terrain = jnp.sum(terrain_patch.astype(jnp.float32) * mask_f) / count / 4.0

        # Food density in sector.
        food_density = jnp.sum(food_patch * mask_f) / count

        # Nearest marker.
        has_marker = mask & (marker_patch > 0.01)
        marker_dist = jnp.where(has_marker, dist_grid, jnp.float32(vr + 1))
        nearest_marker = jnp.min(marker_dist) * inv_vr * vision_scale
        nearest_marker = jnp.clip(nearest_marker, 0.0, 1.0)

        # Marker density in sector.
        marker_density = jnp.sum(marker_patch * mask_f) / count

        # Nearest death trace.
        has_death = mask & (death_patch > 0.01)
        death_dist = jnp.where(has_death, dist_grid, jnp.float32(vr + 1))
        nearest_death = jnp.min(death_dist) * inv_vr * vision_scale
        nearest_death = jnp.clip(nearest_death, 0.0, 1.0)

        # Death density in sector.
        death_density = jnp.sum(death_patch * mask_f) / count

        return jnp.array([nearest_food, nearest_water, avg_terrain, food_density,
                          nearest_marker, marker_density, nearest_death, death_density])

    # Vectorise over sectors.
    sector_feats = jax.vmap(_sector_features)(jnp.arange(num_sectors))  # (S, 8)

    # ── Per-sector nearest agent distance ──────────────────────
    n_agents = positions_x.shape[0]
    other_dx = positions_x - ax  # (N,)
    other_dy = positions_y - ay
    other_dist = jnp.sqrt(other_dx ** 2 + other_dy ** 2)
    other_angle = jnp.mod(jnp.arctan2(other_dy, other_dx) - a_dir, 2.0 * jnp.pi)
    other_sector = jnp.clip((other_angle / sector_width).astype(jnp.int32), 0, num_sectors - 1)
    other_in_range = (other_dist <= vr) & alive & (jnp.arange(n_agents) != idx)

    def _nearest_agent_in_sector(sector_idx):
        in_sec = (other_sector == sector_idx) & other_in_range
        d = jnp.where(in_sec, other_dist, jnp.float32(vr + 1))
        return jnp.min(d) * inv_vr

    agent_dists = jax.vmap(_nearest_agent_in_sector)(jnp.arange(num_sectors))  # (S,)
    agent_dists = jnp.clip(agent_dists * vision_scale, 0.0, 1.0)

    # Combine sector features: (S, 9) = [food_dist, water_dist, agent_dist, terrain,
    #   food_density, marker_dist, marker_density, death_dist, death_density]
    sector_obs = jnp.concatenate(
        [sector_feats[:, :2], agent_dists[:, None], sector_feats[:, 2:]], axis=1
    )  # (S, 9)
    sector_obs_flat = sector_obs.reshape(-1)  # (S * features_per_sector,)

    # ── Internal state ─────────────────────────────────────────
    internal = jnp.array([
        agent_energy[idx],
        agent_hydration[idx],
        agent_health[idx],
        jnp.float32(agent_age[idx]) / max_age,
        1.0,  # speed_norm placeholder (current speed / max_speed)
    ])

    # ── Environment ────────────────────────────────────────────
    env = jnp.array([time_of_day, temperature, light_level])

    # ── Communication ───────────────────────────────────────────
    comm = comm_signals[idx]

    # ── Concatenate ────────────────────────────────────────────
    obs = jnp.concatenate([sector_obs_flat, internal, comm, env])

    # Dead agents get zero obs.
    obs = jnp.where(is_alive, obs, 0.0)
    return obs


def compute_observations(
    positions_x: jax.Array,
    positions_y: jax.Array,
    directions: jax.Array,
    alive: jax.Array,
    food: jax.Array,
    water: jax.Array,
    terrain: jax.Array,
    marker_intensity: jax.Array,
    death_grid: jax.Array,
    env_state: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    agent_energy: jax.Array,
    agent_hydration: jax.Array,
    agent_health: jax.Array,
    agent_age: jax.Array,
    body_vision_range: jax.Array,
    comm_signals: jax.Array,
    config_agent: AgentConfig,
    config_world: WorldConfig,
) -> jax.Array:
    """Compute observation vectors for all agents.

    Args:
        positions_x: (N,) float32.
        positions_y: (N,) float32.
        directions: (N,) float32 facing angle in radians.
        alive: (N,) bool.
        food: (grid_size, grid_size) float32.
        water: (grid_size, grid_size) float32.
        terrain: (grid_size, grid_size) int8.
        marker_intensity: (grid_size, grid_size) float32.
        death_grid: (grid_size, grid_size) float32.
        env_state: (time_of_day, light_level, season_factor, temperature)
                   -- four float32 scalars.
        agent_energy: (N,) float32.
        agent_hydration: (N,) float32.
        agent_health: (N,) float32.
        agent_age: (N,) int32.
        body_vision_range: (N,) float32 -- per-agent vision range.
        comm_signals: (N, comm_input_dims) float32 -- received communication.
        config_agent: AgentConfig.
        config_world: WorldConfig.

    Returns:
        obs: (N, obs_size) float32.
    """
    time_of_day, light_level, _season, temperature = env_state
    n_agents = positions_x.shape[0]

    _obs_fn = partial(
        _single_agent_obs,
        positions_x=positions_x,
        positions_y=positions_y,
        directions=directions,
        alive=alive,
        food=food,
        water=water,
        terrain=terrain,
        marker_intensity=marker_intensity,
        death_grid=death_grid,
        time_of_day=time_of_day,
        temperature=temperature,
        light_level=light_level,
        agent_energy=agent_energy,
        agent_hydration=agent_hydration,
        agent_health=agent_health,
        agent_age=agent_age,
        body_vision_range=body_vision_range,
        comm_signals=comm_signals,
        vision_range=config_agent.vision_range,
        num_sectors=config_agent.num_sectors,
        features_per_sector=config_agent.features_per_sector,
        internal_dims=config_agent.internal_dims,
        comm_input_dims=config_agent.comm_input_dims,
        env_dims=config_agent.env_dims,
        max_age=config_agent.max_age,
        max_speed=config_agent.max_speed,
        grid_size=config_world.grid_size,
    )

    obs = jax.vmap(_obs_fn)(jnp.arange(n_agents, dtype=jnp.int32))
    return obs
