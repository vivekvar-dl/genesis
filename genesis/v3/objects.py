"""Object system: types, spawning, respawning, inventory, crafting.

Type space (int8):
    0  = empty
    1  = stick      (forest)
    2  = stone      (mountain, plains)
    3  = berry      (forest)
    4  = herb       (plains)
    5  = flint      (mountain, cave)
    6  = fiber      (plains, forest)
    7  = axe        (crafted: stick + stone)
    8  = shelter_kit(crafted: stick + fiber)
    9  = torch      (crafted: flint + stick)
    10 = sharp_stone(crafted: stone + stone)
    11 = medicine   (crafted: herb + berry)

All functions are jit-compatible.
"""

import jax
import jax.numpy as jnp

# --- Raw object type IDs ---
NONE = 0
STICK = 1
STONE = 2
BERRY = 3
HERB = 4
FLINT = 5
FIBER = 6

# --- Crafted item type IDs ---
AXE = 7
SHELTER_KIT = 8
TORCH = 9
SHARP_STONE = 10
MEDICINE = 11

NUM_TYPES = 12  # 0-11

# --- Terrain type IDs (matching world.py) ---
PLAINS = 0
FOREST = 1
MOUNTAIN = 2
WATER = 3
DESERT = 4
CAVE = 5

# --- Crafting recipe table ---
# RECIPE_TABLE[a, b] = crafted type, or 0 if no recipe.
# Only raw objects (1-6) can be inputs.
_recipe = jnp.zeros((NUM_TYPES, NUM_TYPES), dtype=jnp.int8)
_recipe = _recipe.at[STICK, STONE].set(AXE)
_recipe = _recipe.at[STONE, STICK].set(AXE)
_recipe = _recipe.at[STICK, FIBER].set(SHELTER_KIT)
_recipe = _recipe.at[FIBER, STICK].set(SHELTER_KIT)
_recipe = _recipe.at[FLINT, STICK].set(TORCH)
_recipe = _recipe.at[STICK, FLINT].set(TORCH)
_recipe = _recipe.at[STONE, STONE].set(SHARP_STONE)
_recipe = _recipe.at[HERB, BERRY].set(MEDICINE)
_recipe = _recipe.at[BERRY, HERB].set(MEDICINE)
RECIPE_TABLE = _recipe  # (12, 12) int8 constant


# --- Eligible terrain for each object type ---
# For each raw object type (1-6), which terrain types can spawn it.
# Encoded as (6, 6) bool: ELIGIBLE_TERRAIN[obj_type-1, terrain_type]
_elig = jnp.zeros((7, 6), dtype=jnp.bool_)  # obj 0-6, terrain 0-5
_elig = _elig.at[STICK, FOREST].set(True)
_elig = _elig.at[STONE, MOUNTAIN].set(True)
_elig = _elig.at[STONE, PLAINS].set(True)
_elig = _elig.at[BERRY, FOREST].set(True)
_elig = _elig.at[HERB, PLAINS].set(True)
_elig = _elig.at[FLINT, MOUNTAIN].set(True)
_elig = _elig.at[FLINT, CAVE].set(True)
_elig = _elig.at[FIBER, PLAINS].set(True)
_elig = _elig.at[FIBER, FOREST].set(True)
ELIGIBLE_TERRAIN = _elig  # (7, 6) bool


def init_objects(terrain, key, spawn_rate=0.05):
    """Scatter objects on the map based on terrain type.

    For each cell, check which objects are eligible on that terrain,
    then with probability spawn_rate place one (chosen uniformly).

    Args:
        terrain: (gs, gs) int8 terrain grid.
        key: JAX PRNG key.
        spawn_rate: fraction of eligible cells that get an object.

    Returns:
        object_grid: (gs, gs) int8, 0 = no object.
    """
    gs = terrain.shape[0]
    k1, k2, k3 = jax.random.split(key, 3)

    # For each cell, determine which object types are eligible.
    # terrain: (gs, gs) int8 -> index into ELIGIBLE_TERRAIN columns
    # eligible: (gs, gs, 7) bool
    terrain_flat = terrain.reshape(-1)  # (gs*gs,)
    eligible = ELIGIBLE_TERRAIN[:, terrain_flat].T  # (gs*gs, 7)

    # Count eligible types per cell (exclude type 0 = none)
    eligible = eligible.at[:, 0].set(False)
    n_eligible = jnp.sum(eligible.astype(jnp.int32), axis=1)  # (gs*gs,)
    has_eligible = n_eligible > 0

    # Random spawn mask
    spawn_mask = jax.random.uniform(k1, (gs * gs,)) < spawn_rate
    spawn_mask = spawn_mask & has_eligible

    # For cells that spawn, pick a random eligible type.
    # Generate a random index into [1, 6] and check eligibility.
    rand_type = jax.random.randint(k2, (gs * gs,), 1, 7)  # [1, 6]
    is_valid = eligible[jnp.arange(gs * gs), rand_type]

    # If random choice isn't eligible, try each type sequentially.
    # Simpler: just use the random type, reroll if invalid by picking first eligible.
    # For jit-compat, use a cumsum trick to find first eligible type.
    # Actually simplest: assign the random type, mask out invalid ones.
    # Agents that got an invalid random type get type 0 (no object).
    # This slightly reduces density but keeps it jit-friendly.
    assigned = jnp.where(spawn_mask & is_valid, rand_type, 0).astype(jnp.int8)

    # For invalid draws, try a second random draw
    k4 = jax.random.split(k3, 1)[0]
    rand_type2 = jax.random.randint(k4, (gs * gs,), 1, 7)
    is_valid2 = eligible[jnp.arange(gs * gs), rand_type2]
    assigned = jnp.where(
        (assigned == 0) & spawn_mask & is_valid2,
        rand_type2.astype(jnp.int8),
        assigned,
    )

    # Mark poison berries: 50% of berry cells are poison.
    # We encode this in a separate grid (init_poison_map), not here.

    return assigned.reshape(gs, gs)


def init_poison_map(object_grid, key):
    """Create a map of which berry cells are poisonous.

    50% of cells that have berries are marked as poison. Agents don't
    know which until they eat and observe effects.

    Args:
        object_grid: (gs, gs) int8.
        key: JAX PRNG key.

    Returns:
        poison_map: (gs, gs) bool, True = poisonous berry here.
    """
    gs = object_grid.shape[0]
    is_berry = object_grid == BERRY
    coin = jax.random.uniform(key, (gs, gs)) < 0.5
    return is_berry & coin


def respawn_objects(object_grid, terrain, key, respawn_rate=0.001):
    """Slowly respawn objects on empty eligible cells.

    Args:
        object_grid: (gs, gs) int8 current objects.
        terrain: (gs, gs) int8 terrain grid.
        key: JAX PRNG key.
        respawn_rate: probability of spawning per empty eligible cell.

    Returns:
        new_object_grid: (gs, gs) int8.
    """
    gs = object_grid.shape[0]
    k1, k2 = jax.random.split(key)

    empty = object_grid == 0
    terrain_flat = terrain.reshape(-1)
    eligible = ELIGIBLE_TERRAIN[:, terrain_flat].T  # (gs*gs, 7)
    eligible = eligible.at[:, 0].set(False)
    has_eligible = jnp.any(eligible, axis=1)

    can_spawn = empty.reshape(-1) & has_eligible
    spawn_mask = jax.random.uniform(k1, (gs * gs,)) < respawn_rate
    spawn_mask = spawn_mask & can_spawn

    rand_type = jax.random.randint(k2, (gs * gs,), 1, 7).astype(jnp.int8)
    is_valid = eligible[jnp.arange(gs * gs), rand_type]

    new_obj = jnp.where(spawn_mask & is_valid, rand_type, 0).astype(jnp.int8)
    new_grid = jnp.where(spawn_mask.reshape(gs, gs) & is_valid.reshape(gs, gs),
                         new_obj.reshape(gs, gs), object_grid)
    return new_grid


def try_craft(inventory, agent_idx):
    """Try to craft from slot 0 + slot 1 for a single agent.

    If a valid recipe exists, slot 0 gets the result, slot 1 is emptied.

    Args:
        inventory: (N, 3) int8.
        agent_idx: int scalar.

    Returns:
        (new_inventory, crafted_type): updated inventory and result type (0 if failed).
    """
    slot0 = inventory[agent_idx, 0]
    slot1 = inventory[agent_idx, 1]
    result = RECIPE_TABLE[slot0, slot1]

    has_recipe = result > 0
    new_inv = inventory.at[agent_idx, 0].set(
        jnp.where(has_recipe, result, slot0)
    )
    new_inv = new_inv.at[agent_idx, 1].set(
        jnp.where(has_recipe, jnp.int8(0), slot1)
    )
    return new_inv, result


def try_craft_batched(inventory, craft_actions, alive):
    """Attempt crafting for all agents where craft_action > 0.5.

    Args:
        inventory: (N, 3) int8.
        craft_actions: (N,) float32.
        alive: (N,) bool.

    Returns:
        new_inventory: (N, 3) int8.
    """
    wants_craft = (craft_actions > 0.5) & alive

    slot0 = inventory[:, 0]
    slot1 = inventory[:, 1]
    result = RECIPE_TABLE[slot0, slot1]

    has_recipe = (result > 0) & wants_craft
    new_slot0 = jnp.where(has_recipe, result, slot0).astype(jnp.int8)
    new_slot1 = jnp.where(has_recipe, jnp.int8(0), slot1).astype(jnp.int8)

    new_inv = inventory.at[:, 0].set(new_slot0)
    new_inv = new_inv.at[:, 1].set(new_slot1)
    return new_inv
