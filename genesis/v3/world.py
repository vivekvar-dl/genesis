"""World initialization: terrain, food, water, shelters, markers, death traces.

Terrain types for v3 include cave (type 5) in addition to v2 types.
Uses Perlin noise via the `noise` library for terrain generation.

All JAX-side functions are jit-compatible.
"""

import noise
import numpy as np
import jax
import jax.numpy as jnp


# --- Terrain type IDs ---
PLAINS = 0
FOREST = 1
MOUNTAIN = 2
WATER = 3
DESERT = 4
CAVE = 5


def init_terrain(key, config):
    """Generate terrain grid with 6 biomes using Perlin noise.

    Args:
        key: JAX PRNG key (for random offset).
        config: V3Config.

    Returns:
        terrain: (gs, gs) int8 with values in {0..5}.
    """
    gs = config.grid_size
    octaves = config.terrain_octaves
    seed = config.terrain_seed

    scale_elev = gs / 6.0
    scale_moist = gs / 4.0

    elevation = np.zeros((gs, gs), dtype=np.float32)
    moisture = np.zeros((gs, gs), dtype=np.float32)

    for y in range(gs):
        for x in range(gs):
            elevation[y, x] = noise.pnoise2(
                x / scale_elev, y / scale_elev,
                octaves=octaves, base=seed,
            )
            moisture[y, x] = noise.pnoise2(
                x / scale_moist + 500.0, y / scale_moist + 500.0,
                octaves=octaves, base=seed + 7,
            )

    # Normalize to [0, 1]
    elevation = (elevation - elevation.min()) / (elevation.max() - elevation.min() + 1e-8)
    moisture = (moisture - moisture.min()) / (moisture.max() - moisture.min() + 1e-8)

    # Classify terrain
    terrain = np.full((gs, gs), PLAINS, dtype=np.int8)
    terrain[elevation < 0.25] = WATER
    terrain[(elevation >= 0.25) & (elevation < 0.50)] = PLAINS
    terrain[(elevation >= 0.50) & (elevation < 0.70)] = FOREST
    terrain[elevation >= 0.70] = MOUNTAIN

    # Desert: mid-elevation + dry
    desert_mask = (elevation >= 0.25) & (elevation < 0.60) & (moisture < 0.30)
    terrain[desert_mask] = DESERT

    # Cave: high elevation + high moisture (rare biome)
    cave_mask = (elevation >= 0.70) & (moisture > 0.70)
    terrain[cave_mask] = CAVE

    return jnp.array(terrain, dtype=jnp.int8)


def init_food(key, terrain, config):
    """Initialize food density based on terrain fertility.

    Args:
        key: JAX PRNG key.
        terrain: (gs, gs) int8.
        config: V3Config.

    Returns:
        food: (gs, gs) float32 in [0, 1].
    """
    fertility = jnp.array(config.terrain_fertility, dtype=jnp.float32)
    base = fertility[terrain]

    uniform = jax.random.uniform(key, shape=terrain.shape, dtype=jnp.float32)
    food = base * config.food_initial_density * uniform

    # No food on water
    food = jnp.where(terrain == WATER, 0.0, food)
    return jnp.clip(food, 0.0, 1.0)


def init_water(terrain):
    """Initialize water grid. Water cells + neighbors have water=1.0.

    Args:
        terrain: (gs, gs) int8.

    Returns:
        water: (gs, gs) float32.
    """
    is_water = (terrain == WATER).astype(jnp.float32)

    # Dilate by 1 cell using shifts
    padded = jnp.pad(is_water, 1, mode="constant", constant_values=0.0)
    gs = is_water.shape[0]
    water = jnp.zeros_like(is_water)
    for dy in range(-1, 2):
        for dx in range(-1, 2):
            water = jnp.maximum(water, padded[1 + dy: gs + 1 + dy, 1 + dx: gs + 1 + dx])

    return water


def init_rich_food(terrain, key, config):
    """Initialize rich food patches (cooperative harvesting).

    Args:
        terrain: (gs, gs) int8.
        key: JAX PRNG key.
        config: V3Config.

    Returns:
        rich_food: (gs, gs) float32.
    """
    gs = terrain.shape[0]
    is_forest = (terrain == FOREST).astype(jnp.float32)
    mask = jax.random.uniform(key, (gs, gs)) < config.rich_food_density
    return jnp.where(mask, is_forest * 0.8, 0.0)


def init_shelter_grid(grid_size):
    """Initialize empty shelter grid.

    Shelters are placed by agents using shelter_kit items.

    Returns:
        shelter_grid: (gs, gs) float32, 0 = no shelter.
    """
    return jnp.zeros((grid_size, grid_size), dtype=jnp.float32)


def init_marker_grid(grid_size):
    """Initialize empty marker grids.

    Returns:
        (marker_intensity, marker_age): both (gs, gs).
    """
    intensity = jnp.zeros((grid_size, grid_size), dtype=jnp.float32)
    age = jnp.zeros((grid_size, grid_size), dtype=jnp.int32)
    return intensity, age


def init_death_grid(grid_size):
    """Initialize empty death count grid.

    Returns:
        death_grid: (gs, gs) float32.
    """
    return jnp.zeros((grid_size, grid_size), dtype=jnp.float32)


# --- Food regrowth and depletion ---

def update_food(food, terrain, config, season_factor):
    """Logistic food regrowth modulated by terrain and season.

    Args:
        food: (gs, gs) float32.
        terrain: (gs, gs) int8.
        config: V3Config.
        season_factor: float32 scalar.

    Returns:
        new_food: (gs, gs) float32.
    """
    fertility = jnp.array(config.terrain_fertility, dtype=jnp.float32)
    fert = fertility[terrain]
    growth = config.food_growth_rate * food * (1.0 - food) * fert * season_factor
    new_food = food + growth
    new_food = jnp.where(terrain == WATER, 0.0, new_food)
    return jnp.clip(new_food, 0.0, 1.0)


def deplete_food(food, agent_x, agent_y, eat_actions, alive, config):
    """Agents consume food from the cell they stand on.

    Args:
        food: (gs, gs) float32.
        agent_x, agent_y: (N,) float32.
        eat_actions: (N,) float32.
        alive: (N,) bool.
        config: V3Config.

    Returns:
        (new_food, energy_gained): (gs,gs) and (N,).
    """
    gs = config.grid_size
    cx = jnp.clip(agent_x.astype(jnp.int32), 0, gs - 1)
    cy = jnp.clip(agent_y.astype(jnp.int32), 0, gs - 1)

    wants_eat = (eat_actions > 0.5) & alive
    desired = jnp.where(wants_eat, config.food_eat_amount, 0.0)
    available = food[cy, cx]
    consumed = jnp.minimum(desired, available)

    flat_idx = cy * gs + cx
    depletion = jnp.zeros(gs * gs, dtype=jnp.float32)
    depletion = depletion.at[flat_idx].add(consumed)
    new_food = food - depletion.reshape(gs, gs)
    new_food = jnp.clip(new_food, 0.0, 1.0)

    return new_food, consumed


def update_rich_food(rich_food, terrain, season_factor):
    """Regrow rich food (slower than normal food)."""
    is_forest = (terrain == FOREST).astype(jnp.float32)
    growth = 0.003 * rich_food * (1.0 - rich_food) * is_forest * season_factor
    return jnp.clip(rich_food + growth, 0.0, 1.0)


# --- Markers and death traces ---

def place_markers(marker_intensity, marker_age, pos_x, pos_y,
                  mark_actions, alive, grid_size, mark_strength=0.5):
    """Place markers at agent positions."""
    wants_mark = (mark_actions > 0.5) & alive
    mark_contrib = wants_mark.astype(jnp.float32) * mark_strength

    cx = jnp.clip(pos_x.astype(jnp.int32), 0, grid_size - 1)
    cy = jnp.clip(pos_y.astype(jnp.int32), 0, grid_size - 1)

    added = jnp.zeros_like(marker_intensity)
    added = added.at[cy, cx].add(mark_contrib)

    new_intensity = jnp.clip(marker_intensity + added, 0.0, 1.0)
    was_marked = added > 0.0
    new_age = jnp.where(was_marked, 0, marker_age)

    return new_intensity, new_age


def decay_markers(marker_intensity, marker_age, max_marker_age=1000):
    """Decay marker intensity over time."""
    has_mark = marker_intensity > 0.001
    new_age = jnp.where(has_mark, marker_age + 1, marker_age)
    decay = jnp.clip(1.0 - new_age.astype(jnp.float32) / max_marker_age, 0.0, 1.0)
    new_intensity = marker_intensity * decay
    still = new_intensity > 0.001
    new_intensity = jnp.where(still, new_intensity, 0.0)
    new_age = jnp.where(still, new_age, 0)
    return new_intensity, new_age


def record_deaths(death_grid, pos_x, pos_y, just_died, grid_size):
    """Increment death counter at cells where agents died."""
    just_died_f = just_died.astype(jnp.float32)
    cx = jnp.clip(pos_x.astype(jnp.int32), 0, grid_size - 1)
    cy = jnp.clip(pos_y.astype(jnp.int32), 0, grid_size - 1)
    added = jnp.zeros_like(death_grid)
    added = added.at[cy, cx].add(just_died_f)
    return death_grid + added


def decay_death_grid(death_grid, decay_rate=0.002):
    """Slowly decay death trace intensity."""
    return jnp.clip(death_grid - decay_rate, 0.0, None)


# --- Environment ---

def compute_environment(step, config):
    """Derive time of day, light, season factor, and base temperature.

    Args:
        step: int32 scalar.
        config: V3Config.

    Returns:
        (time_of_day, light_level, season_factor, base_temperature, weather_severity)
        All float32 scalars.
    """
    step_f = jnp.float32(step)

    time_of_day = jnp.mod(step_f, config.day_length) / config.day_length
    light_level = 0.5 + 0.5 * jnp.cos(2.0 * jnp.pi * (time_of_day - 0.5))

    year_progress = jnp.mod(step_f, config.year_length) / config.year_length
    mults = jnp.array(config.season_food_multipliers, dtype=jnp.float32)
    season_pos = year_progress * 4.0
    season_idx = jnp.int32(jnp.floor(season_pos)) % 4
    frac = season_pos - jnp.floor(season_pos)
    next_idx = (season_idx + 1) % 4
    season_factor = mults[season_idx] * (1.0 - frac) + mults[next_idx] * frac

    day_temp = 0.5 + 0.3 * jnp.cos(2.0 * jnp.pi * (time_of_day - 0.5))
    season_temp_offset = 0.2 * jnp.cos(2.0 * jnp.pi * year_progress)
    base_temperature = jnp.clip(day_temp + season_temp_offset, 0.0, 1.0)

    return time_of_day, light_level, season_factor, base_temperature


# --- Cooperative mechanics ---

def count_nearby_agents(positions_x, positions_y, alive, radius):
    """Count alive agents within radius of each agent (excluding self).

    Returns (N,) int32 counts.
    """
    dx = positions_x[:, None] - positions_x[None, :]
    dy = positions_y[:, None] - positions_y[None, :]
    dist = jnp.sqrt(dx ** 2 + dy ** 2)
    n = positions_x.shape[0]
    mask = (dist < radius) & alive[None, :] & (jnp.eye(n) == 0)
    return jnp.sum(mask.astype(jnp.int32), axis=1)


def harvest_rich_food(rich_food, pos_x, pos_y, eat_actions, alive,
                      nearby_counts, cooperation_threshold=2,
                      harvest_amount=0.06):
    """Cooperative harvesting: need 2+ neighbors to harvest rich food."""
    gs = rich_food.shape[0]
    cx = jnp.clip(pos_x.astype(jnp.int32), 0, gs - 1)
    cy = jnp.clip(pos_y.astype(jnp.int32), 0, gs - 1)

    can_harvest = alive & (eat_actions > 0.5) & (nearby_counts >= cooperation_threshold)
    available = rich_food[cy, cx]
    consumed = jnp.where(can_harvest, jnp.minimum(harvest_amount, available), 0.0)

    flat_idx = cy * gs + cx
    depletion = jnp.zeros(gs * gs, dtype=jnp.float32)
    depletion = depletion.at[flat_idx].add(consumed)
    new_rich = rich_food - depletion.reshape(gs, gs)
    new_rich = jnp.clip(new_rich, 0.0, 1.0)

    return new_rich, consumed
