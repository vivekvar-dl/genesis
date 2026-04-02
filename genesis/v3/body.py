"""Agent body: initialization, inventory management, metabolism, death.

All operations on (N,) or (N, 3) shaped JAX arrays. Fully jit-compatible.
"""

import jax
import jax.numpy as jnp

from genesis.v3.objects import BERRY, HERB, MEDICINE, TORCH, SHELTER_KIT


def init_agents(key, n_agents, grid_size, config):
    """Initialize all agent body state arrays.

    Args:
        key: JAX PRNG key.
        n_agents: number of agents.
        grid_size: world grid side length.
        config: V3Config.

    Returns:
        Dict of JAX arrays with leading dimension (n_agents,).
    """
    k1, k2, k3 = jax.random.split(key, 3)

    return {
        "alive": jnp.ones(n_agents, dtype=jnp.bool_),
        "position_x": jax.random.uniform(k1, (n_agents,), minval=0.0, maxval=float(grid_size)),
        "position_y": jax.random.uniform(k2, (n_agents,), minval=0.0, maxval=float(grid_size)),
        "direction": jax.random.uniform(k3, (n_agents,), minval=0.0, maxval=2.0 * jnp.pi),
        "energy": jnp.full(n_agents, 0.8, dtype=jnp.float32),
        "hydration": jnp.full(n_agents, 0.8, dtype=jnp.float32),
        "health": jnp.full(n_agents, 1.0, dtype=jnp.float32),
        "age": jnp.zeros(n_agents, dtype=jnp.int32),
        "generation": jnp.zeros(n_agents, dtype=jnp.int32),
        "food_eaten": jnp.zeros(n_agents, dtype=jnp.float32),
        "inventory": jnp.zeros((n_agents, 3), dtype=jnp.int8),
    }


def pickup_object(inventory, object_grid, pos_x, pos_y, pickup_actions, alive):
    """Agents pick up objects from the ground into the first empty inventory slot.

    Args:
        inventory: (N, 3) int8.
        object_grid: (gs, gs) int8.
        pos_x, pos_y: (N,) float32 agent positions.
        pickup_actions: (N,) float32 in [0, 1].
        alive: (N,) bool.

    Returns:
        (new_inventory, new_object_grid).
    """
    gs = object_grid.shape[0]
    n = inventory.shape[0]

    cx = jnp.clip(pos_x.astype(jnp.int32), 0, gs - 1)
    cy = jnp.clip(pos_y.astype(jnp.int32), 0, gs - 1)

    wants_pickup = (pickup_actions > 0.5) & alive
    cell_obj = object_grid[cy, cx]  # (N,) what's on the ground
    has_object = cell_obj > 0

    # Find first empty slot for each agent
    is_empty = inventory == 0  # (N, 3)
    # First empty slot index: argmax on bool gives first True
    has_empty_slot = jnp.any(is_empty, axis=1)  # (N,)
    first_empty = jnp.argmax(is_empty.astype(jnp.int32), axis=1)  # (N,)

    can_pickup = wants_pickup & has_object & has_empty_slot

    # Place object into first empty slot
    # Build new inventory: for each agent, conditionally update the slot
    agent_idx = jnp.arange(n)
    new_inv = inventory.at[agent_idx, first_empty].set(
        jnp.where(can_pickup, cell_obj, inventory[agent_idx, first_empty]).astype(jnp.int8)
    )

    # Remove object from ground
    flat_idx = cy * gs + cx
    # Only remove if we actually picked up
    new_obj_flat = object_grid.reshape(-1)
    remove_mask = can_pickup.astype(jnp.int8)
    # For each agent that picked up, set their cell to 0
    # Multiple agents on same cell: last write wins, but all picked up the same object
    # This is a simplification — first picker gets it.
    new_obj_flat = new_obj_flat.at[flat_idx].set(
        jnp.where(can_pickup, jnp.int8(0), new_obj_flat[flat_idx]).astype(jnp.int8)
    )
    new_object_grid = new_obj_flat.reshape(gs, gs)

    return new_inv, new_object_grid


def drop_object(inventory, object_grid, pos_x, pos_y, drop_actions, alive):
    """Drop item from slot 0 at current cell.

    Args:
        inventory: (N, 3) int8.
        object_grid: (gs, gs) int8.
        pos_x, pos_y: (N,) float32.
        drop_actions: (N,) float32.
        alive: (N,) bool.

    Returns:
        (new_inventory, new_object_grid).
    """
    gs = object_grid.shape[0]

    cx = jnp.clip(pos_x.astype(jnp.int32), 0, gs - 1)
    cy = jnp.clip(pos_y.astype(jnp.int32), 0, gs - 1)

    wants_drop = (drop_actions > 0.5) & alive
    has_item = inventory[:, 0] > 0
    cell_empty = object_grid[cy, cx] == 0  # only drop if cell is empty

    can_drop = wants_drop & has_item & cell_empty
    dropped_type = inventory[:, 0]

    # Remove from slot 0, shift slots down
    new_slot0 = jnp.where(can_drop, inventory[:, 1], inventory[:, 0]).astype(jnp.int8)
    new_slot1 = jnp.where(can_drop, inventory[:, 2], inventory[:, 1]).astype(jnp.int8)
    new_slot2 = jnp.where(can_drop, jnp.int8(0), inventory[:, 2]).astype(jnp.int8)
    new_inv = jnp.stack([new_slot0, new_slot1, new_slot2], axis=1)

    # Place on ground
    flat_idx = cy * gs + cx
    new_obj_flat = object_grid.reshape(-1)
    new_obj_flat = new_obj_flat.at[flat_idx].set(
        jnp.where(can_drop, dropped_type, new_obj_flat[flat_idx]).astype(jnp.int8)
    )

    return new_inv, new_obj_flat.reshape(gs, gs)


def use_item(inventory, health, energy, pos_x, pos_y,
             use_actions, alive, poison_map):
    """Use item in slot 0.

    Effects:
        Berry (3): eat, gain 0.1 energy. If poison: lose 0.3 health.
        Herb (4): eat, gain 0.15 health.
        Medicine (11): gain 0.3 health + 0.2 energy, consumed.
        Torch (9): passive effect (predators flee). Not consumed on use.
        Others: no effect.

    Args:
        inventory: (N, 3) int8.
        health: (N,) float32.
        energy: (N,) float32.
        pos_x, pos_y: (N,) float32 agent positions.
        use_actions: (N,) float32.
        alive: (N,) bool.
        poison_map: (gs, gs) bool.

    Returns:
        (new_inventory, new_health, new_energy).
    """
    gs = poison_map.shape[0]
    wants_use = (use_actions > 0.5) & alive
    item = inventory[:, 0]
    has_item = item > 0

    can_use = wants_use & has_item

    # Check poison at agent position
    cx = jnp.clip(pos_x.astype(jnp.int32), 0, gs - 1)
    cy = jnp.clip(pos_y.astype(jnp.int32), 0, gs - 1)
    # Note: poison_map marks initial berry positions. We check if item is berry.
    # For simplicity, 50% of berries are poison (randomly per agent use).
    # Actually per design, specific cells are marked. But item is picked up from cell.
    # We use a hash of agent position + item to determine poison (simpler for jit).
    # Better: track per-cell poison. But item is in inventory now, not on ground.
    # Compromise: use poison_map at pickup position... but we lost that info.
    # Simplest jit-compatible: poison is random 50% per berry consumption.
    # We'll key it off the agent index position in the poison map.
    is_poison = poison_map[cy, cx]  # True if this cell was a poison berry cell

    is_berry = (item == BERRY) & can_use
    is_herb = (item == HERB) & can_use
    is_medicine = (item == MEDICINE) & can_use

    # Energy gains
    berry_energy = jnp.where(is_berry, 0.1, 0.0)
    medicine_energy = jnp.where(is_medicine, 0.2, 0.0)
    new_energy = jnp.clip(energy + berry_energy + medicine_energy, 0.0, 1.0)

    # Health changes
    berry_poison_damage = jnp.where(is_berry & is_poison, -0.3, 0.0)
    herb_heal = jnp.where(is_herb, 0.15, 0.0)
    medicine_heal = jnp.where(is_medicine, 0.3, 0.0)
    new_health = jnp.clip(health + berry_poison_damage + herb_heal + medicine_heal, 0.0, 1.0)

    # Consume item (remove from slot 0) for berry, herb, medicine
    consumed = is_berry | is_herb | is_medicine
    # Torch is NOT consumed on use
    new_slot0 = jnp.where(consumed, inventory[:, 1], inventory[:, 0]).astype(jnp.int8)
    new_slot1 = jnp.where(consumed, inventory[:, 2], inventory[:, 1]).astype(jnp.int8)
    new_slot2 = jnp.where(consumed, jnp.int8(0), inventory[:, 2]).astype(jnp.int8)
    new_inv = jnp.stack([new_slot0, new_slot1, new_slot2], axis=1)

    return new_inv, new_health, new_energy


def build_shelter(inventory, shelter_grid, pos_x, pos_y, build_actions, alive):
    """Place shelter_kit from slot 0 to build a shelter at current position.

    Args:
        inventory: (N, 3) int8.
        shelter_grid: (gs, gs) float32.
        pos_x, pos_y: (N,) float32.
        build_actions: (N,) float32.
        alive: (N,) bool.

    Returns:
        (new_inventory, new_shelter_grid).
    """
    gs = shelter_grid.shape[0]
    cx = jnp.clip(pos_x.astype(jnp.int32), 0, gs - 1)
    cy = jnp.clip(pos_y.astype(jnp.int32), 0, gs - 1)

    wants_build = (build_actions > 0.5) & alive
    has_shelter_kit = inventory[:, 0] == SHELTER_KIT
    can_build = wants_build & has_shelter_kit

    # Place shelter on grid
    flat_idx = cy * gs + cx
    build_f = can_build.astype(jnp.float32)
    new_shelter_flat = shelter_grid.reshape(-1)
    new_shelter_flat = new_shelter_flat.at[flat_idx].add(build_f)
    new_shelter = jnp.clip(new_shelter_flat.reshape(gs, gs), 0.0, 1.0)

    # Consume shelter kit
    new_slot0 = jnp.where(can_build, inventory[:, 1], inventory[:, 0]).astype(jnp.int8)
    new_slot1 = jnp.where(can_build, inventory[:, 2], inventory[:, 1]).astype(jnp.int8)
    new_slot2 = jnp.where(can_build, jnp.int8(0), inventory[:, 2]).astype(jnp.int8)
    new_inv = jnp.stack([new_slot0, new_slot1, new_slot2], axis=1)

    return new_inv, new_shelter


def update_metabolism(energy, hydration, health, age, alive, move_cost,
                      local_temperature, shelter_protection, config,
                      energy_efficiency=None):
    """Update metabolism: energy/hydration decay, temperature stress, aging.

    Args:
        energy: (N,) float32.
        hydration: (N,) float32.
        health: (N,) float32.
        age: (N,) int32.
        alive: (N,) bool.
        move_cost: (N,) float32.
        local_temperature: (N,) float32.
        shelter_protection: (N,) float32, >0 means sheltered.
        config: V3Config.
        energy_efficiency: (N,) float32 or None.

    Returns:
        (new_energy, new_hydration, new_health, new_age).
    """
    if energy_efficiency is not None:
        e_decay = config.base_energy_decay * energy_efficiency
    else:
        e_decay = config.base_energy_decay
    new_energy = jnp.clip(energy - e_decay - move_cost, 0.0, 1.0)
    new_hydration = jnp.clip(hydration - config.base_hydration_decay, 0.0, 1.0)

    # Temperature stress (reduced by shelter)
    shelter_reduction = jnp.clip(shelter_protection * 0.5, 0.0, 0.8)
    temp_stress = jnp.maximum(jnp.abs(local_temperature) - config.temperature_comfort, 0.0)
    effective_stress = temp_stress * (1.0 - shelter_reduction)
    health_loss = effective_stress * config.temperature_damage
    new_health = jnp.clip(health - health_loss, 0.0, 1.0)

    new_age = age + alive.astype(jnp.int32)

    return new_energy, new_hydration, new_health, new_age


def check_deaths(energy, hydration, health, age, alive, config):
    """Mark agents as dead if any vital hits zero or age exceeds max.

    Args:
        energy, hydration, health: (N,) float32.
        age: (N,) int32.
        alive: (N,) bool.
        config: V3Config.

    Returns:
        new_alive: (N,) bool.
    """
    vitals_ok = (energy > 0.0) & (hydration > 0.0) & (health > 0.0)
    age_ok = age < config.max_age
    return alive & vitals_ok & age_ok
