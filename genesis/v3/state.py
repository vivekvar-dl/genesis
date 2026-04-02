"""Full v3 simulation state initialization.

State is a flat dict of JAX arrays — a valid JAX pytree for jit.
"""

import jax
import jax.numpy as jnp

from genesis.v3.config import V3Config
from genesis.v3.world import (
    init_terrain, init_food, init_water, init_rich_food,
    init_shelter_grid, init_marker_grid, init_death_grid,
)
from genesis.v3.objects import init_objects, init_poison_map
from genesis.v3.predators import init_predators
from genesis.v3.body import init_agents
from genesis.v3.brain import init_brain_weights, init_hidden
from genesis.v3.weather import init_weather


def init_state(config: V3Config) -> dict:
    """Build the full initial v3 simulation state.

    Args:
        config: V3Config.

    Returns:
        Flat dict of JAX arrays.
    """
    key = jax.random.PRNGKey(config.seed)
    keys = jax.random.split(key, 10)

    n = config.max_agents
    gs = config.grid_size

    # --- World ---
    terrain = init_terrain(keys[0], config)
    food = init_food(keys[1], terrain, config)
    water = init_water(terrain)
    rich_food = init_rich_food(terrain, keys[2], config)
    object_grid = init_objects(terrain, keys[3], config.object_spawn_rate)
    poison_map = init_poison_map(object_grid, keys[4])
    shelter_grid = init_shelter_grid(gs)
    marker_intensity, marker_age = init_marker_grid(gs)
    death_grid = init_death_grid(gs)

    # --- Predators ---
    pred_state = init_predators(config.num_predators, gs, keys[5])

    # --- Agents ---
    agents = init_agents(keys[6], n, gs, config)

    # --- Brains ---
    brain_weights = init_brain_weights(keys[7], n, config)
    hidden_state = init_hidden(n, config)

    # --- Weather ---
    weather = init_weather()

    # --- Assemble ---
    state = {
        # World grids
        "terrain": terrain,
        "food": food,
        "water": water,
        "rich_food": rich_food,
        "object_grid": object_grid,
        "poison_map": poison_map,
        "shelter_grid": shelter_grid,
        "marker_intensity": marker_intensity,
        "marker_age": marker_age,
        "death_grid": death_grid,

        # Predators
        "pred_x": pred_state["pred_x"],
        "pred_y": pred_state["pred_y"],
        "pred_dir": pred_state["pred_dir"],
        "pred_home_x": pred_state["pred_home_x"],
        "pred_home_y": pred_state["pred_home_y"],

        # Agent body
        "alive": agents["alive"],
        "position_x": agents["position_x"],
        "position_y": agents["position_y"],
        "direction": agents["direction"],
        "energy": agents["energy"],
        "hydration": agents["hydration"],
        "health": agents["health"],
        "age": agents["age"],
        "generation": agents["generation"],
        "food_eaten": agents["food_eaten"],
        "inventory": agents["inventory"],

        # Evolvable body parameters
        "body_vision_range": jnp.full(n, 10.0, dtype=jnp.float32),
        "body_speed_mult": jnp.full(n, 1.0, dtype=jnp.float32),
        "body_energy_efficiency": jnp.full(n, 1.0, dtype=jnp.float32),
        "body_signal_range": jnp.full(n, 30.0, dtype=jnp.float32),

        # Brain hidden state
        "gru_hidden": hidden_state["gru_hidden"],
        "memory": hidden_state["memory"],

        # Evolution
        "mutation_sigma": jnp.full(n, config.mutation_sigma, dtype=jnp.float32),

        # Communication
        "emitted_signals": jnp.zeros((n, config.num_signal_channels), dtype=jnp.float32),

        # Weather
        "storm_timer": weather["storm_timer"],
        "drought_timer": weather["drought_timer"],

        # Scalars
        "step": jnp.int32(0),
        "rng": keys[9],
    }

    # Brain weights: merge with 'brain/' prefix
    for wname, warr in brain_weights.items():
        state[f"brain/{wname}"] = warr

    return state


def get_brain_weights(state: dict) -> dict:
    """Extract brain weight arrays from the flat state dict."""
    prefix = "brain/"
    return {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
