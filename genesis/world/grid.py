"""Terrain, food, and water grid initialization.

Generates the static terrain map using Perlin noise (CPU-side),
then converts to JAX arrays. Food and water grids are derived
from terrain properties.
"""

import noise
import numpy as np
import jax
import jax.numpy as jnp

from genesis.config import WorldConfig


# ── Terrain types ──────────────────────────────────────────────
PLAINS = 0
FOREST = 1
MOUNTAIN = 2
WATER = 3
DESERT = 4


def init_terrain(key: jax.Array, config: WorldConfig) -> jax.Array:
    """Generate a terrain grid using Perlin noise.

    Args:
        key: JAX PRNG key (used for random offsets).
        config: WorldConfig with grid_size, terrain_octaves, terrain_seed.

    Returns:
        Terrain array of shape (grid_size, grid_size), dtype int8.
        Values in {0=plains, 1=forest, 2=mountain, 3=water, 4=desert}.
    """
    gs = config.grid_size
    octaves = config.terrain_octaves
    seed = config.terrain_seed

    # Generate two Perlin noise fields on CPU: elevation + moisture.
    # The moisture field drives desert vs. non-desert at mid-elevations.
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

    # Normalize to [0, 1].
    elevation = (elevation - elevation.min()) / (elevation.max() - elevation.min() + 1e-8)
    moisture = (moisture - moisture.min()) / (moisture.max() - moisture.min() + 1e-8)

    # Classify terrain.
    terrain = np.full((gs, gs), PLAINS, dtype=np.int8)
    terrain[elevation < 0.25] = WATER
    terrain[(elevation >= 0.25) & (elevation < 0.50)] = PLAINS
    terrain[(elevation >= 0.50) & (elevation < 0.70)] = FOREST
    terrain[elevation >= 0.70] = MOUNTAIN

    # Desert: mid-elevation + dry areas.
    desert_mask = (elevation >= 0.25) & (elevation < 0.60) & (moisture < 0.30)
    terrain[desert_mask] = DESERT

    return jnp.array(terrain, dtype=jnp.int8)


def init_food(key: jax.Array, terrain: jax.Array, config: WorldConfig) -> jax.Array:
    """Initialize food density based on terrain fertility.

    Args:
        key: JAX PRNG key (for random initial variation).
        terrain: int8 terrain grid (grid_size, grid_size).
        config: WorldConfig with terrain_fertility, food_initial_density.

    Returns:
        Food array (grid_size, grid_size) float32, values in [0, 1].
    """
    fertility = jnp.array(config.terrain_fertility, dtype=jnp.float32)
    base = fertility[terrain]  # (gs, gs), broadcast via terrain indices

    # Random initial variation.
    uniform = jax.random.uniform(key, shape=terrain.shape, dtype=jnp.float32)
    food = base * config.food_initial_density * uniform

    # No food on water.
    food = jnp.where(terrain == WATER, 0.0, food)
    return jnp.clip(food, 0.0, 1.0)


def init_water(terrain: jax.Array, config: WorldConfig) -> jax.Array:
    """Initialize water availability grid.

    Water cells and their direct neighbors have water=1.0, else 0.0.

    Args:
        terrain: int8 terrain grid (grid_size, grid_size).
        config: WorldConfig (grid_size used implicitly via terrain shape).

    Returns:
        Water array (grid_size, grid_size) float32.
    """
    is_water = (terrain == WATER).astype(jnp.float32)

    # Dilate by 1 cell in each cardinal + diagonal direction using a 3x3 max-pool.
    # Pad, then take sliding-window max via manual shifts.
    padded = jnp.pad(is_water, 1, mode="constant", constant_values=0.0)
    water = jnp.zeros_like(is_water)
    for dy in range(-1, 2):
        for dx in range(-1, 2):
            gs = is_water.shape[0]
            water = jnp.maximum(water, padded[1 + dy: gs + 1 + dy, 1 + dx: gs + 1 + dx])

    return water
