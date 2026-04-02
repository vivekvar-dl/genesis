"""Expanded observation computation for v3 agents.

Per sector (11 features):
    0: nearest_food_dist
    1: nearest_water_dist
    2: nearest_agent_dist
    3: terrain_avg
    4: food_density
    5: nearest_marker_dist
    6: nearest_death_dist
    7: nearest_predator_dist   (NEW)
    8: nearest_object_dist     (NEW)
    9: nearest_shelter_dist    (NEW)
    10: signal_strength        (NEW)

Plus:
    internal (5): energy, hydration, health, temperature, age_norm
    inventory (3): slot_value / 12.0 per slot
    communication (32): 4 received signals x 8 channels
    environment (4): time_of_day, season_factor, weather_severity, light_level
    memory_read (32): from working memory

Total = 8*11 + 5 + 3 + 32 + 4 + 32 = 164

All functions are jit-compatible.
"""

import jax
import jax.numpy as jnp
from functools import partial


def _single_agent_obs(
    idx,
    positions_x, positions_y, directions, alive,
    food, water, terrain,
    marker_intensity, death_grid, object_grid, shelter_grid,
    pred_x, pred_y,
    time_of_day, light_level, season_factor, base_temperature,
    storm_active, drought_active,
    agent_energy, agent_hydration, agent_health, agent_age,
    body_vision_range, agent_inventory,
    comm_signals, memory_read_vec,
    emitted_signals,
    vision_range, num_sectors, features_per_sector,
    grid_size, max_age, num_item_types,
):
    """Compute observation for a single agent. Designed for vmap over idx."""

    ax = positions_x[idx]
    ay = positions_y[idx]
    a_dir = directions[idx]
    is_alive = alive[idx]

    vr = vision_range
    inv_vr = 1.0 / jnp.float32(vr)

    agent_vr = body_vision_range[idx]
    vision_scale = jnp.float32(vr) / jnp.clip(agent_vr, 1.0, 100.0)

    sector_width = 2.0 * jnp.pi / num_sectors

    # --- Local patch ---
    patch_size = 2 * vr + 1
    cx = jnp.clip(ax.astype(jnp.int32), 0, grid_size - 1)
    cy = jnp.clip(ay.astype(jnp.int32), 0, grid_size - 1)

    offsets = jnp.arange(-vr, vr + 1)
    patch_y = jnp.clip(cy + offsets, 0, grid_size - 1)
    patch_x = jnp.clip(cx + offsets, 0, grid_size - 1)
    py_grid, px_grid = jnp.meshgrid(patch_y, patch_x, indexing="ij")

    rel_x = px_grid.astype(jnp.float32) - ax
    rel_y = py_grid.astype(jnp.float32) - ay
    dist_grid = jnp.sqrt(rel_x ** 2 + rel_y ** 2)
    in_range = dist_grid <= vr
    angle_grid = jnp.mod(jnp.arctan2(rel_y, rel_x) - a_dir, 2.0 * jnp.pi)
    sector_grid = jnp.clip((angle_grid / sector_width).astype(jnp.int32), 0, num_sectors - 1)

    food_patch = food[py_grid, px_grid]
    water_patch = water[py_grid, px_grid]
    terrain_patch = terrain[py_grid, px_grid]
    marker_patch = marker_intensity[py_grid, px_grid]
    death_patch = death_grid[py_grid, px_grid]
    object_patch = object_grid[py_grid, px_grid]
    shelter_patch = shelter_grid[py_grid, px_grid]

    # --- Per-sector grid features ---
    def _sector_grid_features(sector_idx):
        mask = (sector_grid == sector_idx) & in_range
        mask_f = mask.astype(jnp.float32)
        count = jnp.sum(mask_f) + 1e-6

        # Nearest food
        has_food = mask & (food_patch > 0.01)
        food_dist = jnp.where(has_food, dist_grid, jnp.float32(vr + 1))
        nearest_food = jnp.clip(jnp.min(food_dist) * inv_vr * vision_scale, 0.0, 1.0)

        # Nearest water
        has_water = mask & (water_patch > 0.5)
        water_dist = jnp.where(has_water, dist_grid, jnp.float32(vr + 1))
        nearest_water = jnp.clip(jnp.min(water_dist) * inv_vr * vision_scale, 0.0, 1.0)

        # Terrain avg
        avg_terrain = jnp.sum(terrain_patch.astype(jnp.float32) * mask_f) / count / 5.0

        # Food density
        food_density = jnp.sum(food_patch * mask_f) / count

        # Nearest marker
        has_marker = mask & (marker_patch > 0.01)
        marker_dist = jnp.where(has_marker, dist_grid, jnp.float32(vr + 1))
        nearest_marker = jnp.clip(jnp.min(marker_dist) * inv_vr * vision_scale, 0.0, 1.0)

        # Nearest death trace
        has_death = mask & (death_patch > 0.01)
        death_dist = jnp.where(has_death, dist_grid, jnp.float32(vr + 1))
        nearest_death = jnp.clip(jnp.min(death_dist) * inv_vr * vision_scale, 0.0, 1.0)

        # Nearest object on ground
        has_object = mask & (object_patch > 0)
        obj_dist = jnp.where(has_object, dist_grid, jnp.float32(vr + 1))
        nearest_object = jnp.clip(jnp.min(obj_dist) * inv_vr * vision_scale, 0.0, 1.0)

        # Nearest shelter
        has_shelter = mask & (shelter_patch > 0.01)
        shelter_dist = jnp.where(has_shelter, dist_grid, jnp.float32(vr + 1))
        nearest_shelter = jnp.clip(jnp.min(shelter_dist) * inv_vr * vision_scale, 0.0, 1.0)

        return jnp.array([nearest_food, nearest_water, avg_terrain, food_density,
                          nearest_marker, nearest_death, nearest_object, nearest_shelter])

    grid_feats = jax.vmap(_sector_grid_features)(jnp.arange(num_sectors))  # (S, 8)

    # --- Per-sector nearest agent ---
    n_agents = positions_x.shape[0]
    other_dx = positions_x - ax
    other_dy = positions_y - ay
    other_dist = jnp.sqrt(other_dx ** 2 + other_dy ** 2)
    other_angle = jnp.mod(jnp.arctan2(other_dy, other_dx) - a_dir, 2.0 * jnp.pi)
    other_sector = jnp.clip((other_angle / sector_width).astype(jnp.int32), 0, num_sectors - 1)
    other_in_range = (other_dist <= vr) & alive & (jnp.arange(n_agents) != idx)

    def _nearest_agent(sector_idx):
        in_sec = (other_sector == sector_idx) & other_in_range
        d = jnp.where(in_sec, other_dist, jnp.float32(vr + 1))
        return jnp.clip(jnp.min(d) * inv_vr * vision_scale, 0.0, 1.0)

    agent_dists = jax.vmap(_nearest_agent)(jnp.arange(num_sectors))  # (S,)

    # --- Per-sector nearest predator ---
    pred_dx = pred_x - ax
    pred_dy = pred_y - ay
    pred_dist = jnp.sqrt(pred_dx ** 2 + pred_dy ** 2)
    pred_angle = jnp.mod(jnp.arctan2(pred_dy, pred_dx) - a_dir, 2.0 * jnp.pi)
    pred_sector = jnp.clip((pred_angle / sector_width).astype(jnp.int32), 0, num_sectors - 1)
    pred_in_range = pred_dist <= vr

    def _nearest_predator(sector_idx):
        in_sec = (pred_sector == sector_idx) & pred_in_range
        d = jnp.where(in_sec, pred_dist, jnp.float32(vr + 1))
        return jnp.clip(jnp.min(d) * inv_vr * vision_scale, 0.0, 1.0)

    pred_dists = jax.vmap(_nearest_predator)(jnp.arange(num_sectors))  # (S,)

    # --- Per-sector signal strength ---
    # Total emitted signal power from other agents in each sector
    signal_power = jnp.sum(emitted_signals ** 2, axis=1)  # (N,) per-agent signal magnitude
    def _signal_strength(sector_idx):
        in_sec = (other_sector == sector_idx) & other_in_range
        return jnp.sum(jnp.where(in_sec, signal_power, 0.0))

    sig_strengths = jax.vmap(_signal_strength)(jnp.arange(num_sectors))  # (S,)
    # Normalize
    sig_strengths = jnp.clip(sig_strengths / (jnp.max(sig_strengths) + 1e-6), 0.0, 1.0)

    # --- Assemble sector features (S, 11) ---
    # [food, water, agent, terrain, food_density, marker, death, predator, object, shelter, signal]
    sector_obs = jnp.concatenate([
        grid_feats[:, :2],           # food, water (2)
        agent_dists[:, None],        # agent (1)
        grid_feats[:, 2:],           # terrain, food_density, marker, death, object, shelter (6)
        pred_dists[:, None],         # predator (1)
        sig_strengths[:, None],      # signal (1)
    ], axis=1)  # (S, 11)
    sector_flat = sector_obs.reshape(-1)  # (88,)

    # --- Internal state (5) ---
    internal = jnp.array([
        agent_energy[idx],
        agent_hydration[idx],
        agent_health[idx],
        base_temperature,
        jnp.float32(agent_age[idx]) / max_age,
    ])

    # --- Inventory (3) ---
    inv_obs = agent_inventory[idx].astype(jnp.float32) / jnp.float32(num_item_types)

    # --- Communication (32) ---
    comm = comm_signals[idx]

    # --- Environment (4) ---
    weather_severity = storm_active.astype(jnp.float32) + drought_active.astype(jnp.float32)
    env = jnp.array([time_of_day, season_factor, weather_severity, light_level])

    # --- Memory read (32) ---
    mem_read = memory_read_vec[idx]

    # --- Concatenate ---
    obs = jnp.concatenate([sector_flat, internal, inv_obs, comm, env, mem_read])

    # Dead agents get zero obs
    obs = jnp.where(is_alive, obs, 0.0)
    return obs


def compute_observations(
    positions_x, positions_y, directions, alive,
    food, water, terrain,
    marker_intensity, death_grid, object_grid, shelter_grid,
    pred_x, pred_y,
    env_state,
    storm_active, drought_active,
    agent_energy, agent_hydration, agent_health, agent_age,
    body_vision_range, agent_inventory,
    comm_signals, memory_read_vec,
    emitted_signals,
    config,
):
    """Compute observation vectors for all agents.

    Args:
        positions_x, positions_y: (N,) float32.
        directions: (N,) float32.
        alive: (N,) bool.
        food, water: (gs, gs) float32.
        terrain: (gs, gs) int8.
        marker_intensity: (gs, gs) float32.
        death_grid: (gs, gs) float32.
        object_grid: (gs, gs) int8.
        shelter_grid: (gs, gs) float32.
        pred_x, pred_y: (P,) float32 predator positions.
        env_state: (time_of_day, light_level, season_factor, base_temperature).
        storm_active, drought_active: bool scalars.
        agent_energy, hydration, health: (N,) float32.
        agent_age: (N,) int32.
        body_vision_range: (N,) float32.
        agent_inventory: (N, 3) int8.
        comm_signals: (N, 32) float32 received signals.
        memory_read_vec: (N, 32) float32 memory read vectors.
        emitted_signals: (N, 8) float32.
        config: V3Config.

    Returns:
        obs: (N, obs_size) float32.
    """
    time_of_day, light_level, season_factor, base_temperature = env_state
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
        object_grid=object_grid,
        shelter_grid=shelter_grid,
        pred_x=pred_x,
        pred_y=pred_y,
        time_of_day=time_of_day,
        light_level=light_level,
        season_factor=season_factor,
        base_temperature=base_temperature,
        storm_active=storm_active,
        drought_active=drought_active,
        agent_energy=agent_energy,
        agent_hydration=agent_hydration,
        agent_health=agent_health,
        agent_age=agent_age,
        body_vision_range=body_vision_range,
        agent_inventory=agent_inventory,
        comm_signals=comm_signals,
        memory_read_vec=memory_read_vec,
        emitted_signals=emitted_signals,
        vision_range=config.vision_range,
        num_sectors=config.num_sectors,
        features_per_sector=config.features_per_sector,
        grid_size=config.grid_size,
        max_age=config.max_age,
        num_item_types=config.num_item_types,
    )

    obs = jax.vmap(_obs_fn)(jnp.arange(n_agents, dtype=jnp.int32))
    return obs
