"""Weather events: storms, droughts, seasonal effects.

Weather state is tracked as two counters in the simulation state:
    storm_timer:   int32 scalar, >0 means storm is active (counts down)
    drought_timer: int32 scalar, >0 means drought is active (counts down)

All functions are jit-compatible.
"""

import jax
import jax.numpy as jnp


def init_weather():
    """Initialize weather state.

    Returns:
        Dict with storm_timer and drought_timer (both int32 scalars, 0).
    """
    return {
        "storm_timer": jnp.int32(0),
        "drought_timer": jnp.int32(0),
    }


def update_weather(storm_timer, drought_timer, key, config):
    """Advance weather by one step. May trigger new events.

    Args:
        storm_timer: int32 scalar, current storm countdown.
        drought_timer: int32 scalar, current drought countdown.
        key: JAX PRNG key.
        config: V3Config.

    Returns:
        (new_storm_timer, new_drought_timer, storm_active, drought_active)
    """
    k1, k2 = jax.random.split(key)

    # Decrement active timers
    new_storm = jnp.maximum(storm_timer - 1, 0)
    new_drought = jnp.maximum(drought_timer - 1, 0)

    # Possibly trigger new events (only if no event active)
    roll_storm = jax.random.uniform(k1, ()) < config.storm_probability
    start_storm = roll_storm & (new_storm == 0)
    new_storm = jnp.where(start_storm, config.storm_duration, new_storm)

    roll_drought = jax.random.uniform(k2, ()) < config.drought_probability
    start_drought = roll_drought & (new_drought == 0)
    new_drought = jnp.where(start_drought, config.drought_duration, new_drought)

    storm_active = new_storm > 0
    drought_active = new_drought > 0

    return new_storm, new_drought, storm_active, drought_active


def apply_storm_effects(health, energy, alive, move_force, storm_active):
    """Storms deal light damage and halve movement.

    Args:
        health: (N,) float32.
        energy: (N,) float32.
        alive: (N,) bool.
        move_force: (N,) float32, agents' intended movement force.
        storm_active: bool scalar.

    Returns:
        (new_health, new_move_force)
    """
    storm_f = storm_active.astype(jnp.float32)
    alive_f = alive.astype(jnp.float32)

    # Small health damage during storm
    health_loss = 0.002 * storm_f * alive_f
    new_health = jnp.clip(health - health_loss, 0.0, 1.0)

    # Movement penalty: halved during storm
    move_scale = 1.0 - 0.5 * storm_f
    new_move_force = move_force * move_scale

    return new_health, new_move_force


def apply_drought_effects(food, terrain, drought_active):
    """Droughts reduce food regrowth (food decays faster).

    Args:
        food: (gs, gs) float32.
        terrain: (gs, gs) int8.
        drought_active: bool scalar.

    Returns:
        new_food: (gs, gs) float32.
    """
    drought_f = drought_active.astype(jnp.float32)
    # During drought, food decays slightly
    decay = 0.005 * drought_f
    new_food = jnp.clip(food - decay, 0.0, 1.0)
    # Water terrain stays at 0
    new_food = jnp.where(terrain == 3, 0.0, new_food)
    return new_food
