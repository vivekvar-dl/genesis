"""Agent body state and metabolism.

All operations on (N,) shaped JAX arrays. Every function here is
jax.jit-compatible -- no Python control flow over array values.
"""

import jax
import jax.numpy as jnp


def init_agents(key, n_agents, grid_size, config):
    """Initialize all agent body state arrays.

    Args:
        key: JAX PRNG key.
        n_agents: number of agents to allocate.
        grid_size: world grid side length (positions in [0, grid_size)).
        config: SimConfig (or at least config.agent accessible).

    Returns:
        Dict of JAX arrays, each with leading dimension (n_agents,).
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
    }


def update_metabolism(energy, hydration, health, age, alive, move_cost,
                      local_temperature, config, energy_efficiency=None):
    """Update energy, hydration, health decay and increment age.

    Args:
        energy: (N,) current energy levels.
        hydration: (N,) current hydration levels.
        health: (N,) current health levels.
        age: (N,) current age in steps.
        alive: (N,) bool mask.
        move_cost: (N,) per-agent movement cost this step.
        local_temperature: (N,) temperature at each agent's position, in [-1, 1].
        config: AgentConfig with decay/damage params.
        energy_efficiency: (N,) float32 or None -- per-agent multiplier on
            base_energy_decay. Lower = more efficient. Default 1.0 if None.

    Returns:
        Tuple (new_energy, new_hydration, new_health, new_age).
    """
    # Energy decays by base rate (scaled by efficiency) plus movement cost
    if energy_efficiency is not None:
        energy_decay = config.base_energy_decay * energy_efficiency
    else:
        energy_decay = config.base_energy_decay
    new_energy = energy - energy_decay - move_cost
    new_energy = jnp.clip(new_energy, 0.0, 1.0)

    # Hydration decays at a fixed rate
    new_hydration = hydration - config.base_hydration_decay
    new_hydration = jnp.clip(new_hydration, 0.0, 1.0)

    # Temperature stress: damage health when |temp| exceeds comfort zone
    temp_stress = jnp.maximum(jnp.abs(local_temperature) - config.temperature_comfort, 0.0)
    health_loss = temp_stress * config.temperature_damage
    new_health = health - health_loss
    new_health = jnp.clip(new_health, 0.0, 1.0)

    # Age increments for living agents only
    new_age = age + alive.astype(jnp.int32)

    return new_energy, new_hydration, new_health, new_age


def check_deaths(energy, hydration, health, age, alive, config):
    """Mark agents as dead if any vital hits zero or age exceeds max.

    Args:
        energy: (N,) float32.
        hydration: (N,) float32.
        health: (N,) float32.
        age: (N,) int32.
        alive: (N,) bool.
        config: AgentConfig with max_age.

    Returns:
        new_alive: (N,) bool, updated alive mask.
    """
    # An agent dies if energy, hydration, or health drops to zero
    vitals_ok = (energy > 0.0) & (hydration > 0.0) & (health > 0.0)
    # Or if it exceeds maximum age
    age_ok = age < config.max_age
    # Must have been alive before and still meet all conditions
    new_alive = alive & vitals_ok & age_ok
    return new_alive
