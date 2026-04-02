"""Complete simulation state as a flat dict of JAX arrays.

The state is a single Python dict whose values are all JAX arrays.
This makes it a valid JAX pytree so it can be passed into and out of
jax.jit-compiled functions without any custom registration.
"""

import jax
import jax.numpy as jnp

from genesis.config import SimConfig
from genesis.world.grid import init_terrain, init_food, init_water
from genesis.world.cooperation import init_rich_food
from genesis.world.environment import compute_environment
from genesis.world.markers import init_marker_grid
from genesis.world.death_traces import init_death_grid
from genesis.agent.body import init_agents
from genesis.agent.brain import init_brain_weights, init_hidden


def init_state(config: SimConfig) -> dict:
    """Build the full initial simulation state.

    Returns a flat dict containing:
      - World grids: terrain, food, water
      - Agent body arrays: alive, position_x/y, direction, energy, ...
      - Brain weights: W_iz, b_iz, ... W_out, b_out  (all with leading dim N)
      - Brain hidden state: hidden (N, hidden_size)
      - Scalars: step (int32), rng (PRNGKey)
    """
    key = jax.random.PRNGKey(config.seed)
    k1, k2, k3, k4, k5 = jax.random.split(key, 5)

    wc = config.world
    ac = config.agent
    bc = config.brain
    n = ac.max_agents
    gs = wc.grid_size

    # ── World ──────────────────────────────────────────────────
    terrain = init_terrain(k1, wc)
    food = init_food(k2, terrain, wc)
    water = init_water(terrain, wc)
    marker_intensity, marker_age = init_marker_grid(gs)
    death_grid = init_death_grid(gs)

    # ── Agents ─────────────────────────────────────────────────
    agents = init_agents(k3, n, gs, config)

    # ── Brains ─────────────────────────────────────────────────
    brain_weights = init_brain_weights(k4, n, ac.obs_size, bc.hidden_size, ac.action_size)
    hidden = init_hidden(n, bc.hidden_size)

    # ── Assemble state dict ────────────────────────────────────
    state = {
        # World
        "terrain": terrain,
        "food": food,
        "water": water,
        "rich_food": init_rich_food(terrain, k5, wc),
        "marker_intensity": marker_intensity,
        "marker_age": marker_age,
        "death_grid": death_grid,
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
        # Evolvable body parameters
        "body_vision_range": jnp.full(n, 10.0, dtype=jnp.float32),
        "body_speed_mult": jnp.full(n, 1.0, dtype=jnp.float32),
        "body_energy_efficiency": jnp.full(n, 1.0, dtype=jnp.float32),
        "body_signal_range": jnp.full(n, 30.0, dtype=jnp.float32),
        # Brain hidden state
        "hidden": hidden,
        # Evolution
        "mutation_sigma": jnp.full(n, config.evolution.mutation_sigma, dtype=jnp.float32),
        # Communication
        "emitted_signals": jnp.zeros((n, 8), dtype=jnp.float32),
        # Scalar
        "step": jnp.int32(0),
        "rng": k4,
    }

    # Brain weights — merge into state dict with 'brain/' prefix
    for wname, warr in brain_weights.items():
        state[f"brain/{wname}"] = warr

    return state


def get_brain_weights(state: dict) -> dict:
    """Extract brain weight arrays from the flat state dict."""
    prefix = "brain/"
    return {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
