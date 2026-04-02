"""Core simulation step — the jit-compiled inner loop.

One call to `simulation_step` advances the world by one tick:
  1. Compute environment (day/night, season, temperature)
  2. Receive signals from previous step (communication)
  3. Compute observations for every agent (incl. received signals)
  4. Run brains (batched GRU forward)
  5. Interpret actions + extract emitted signals for next step
  6. Move agents (physics)
  7. Agents eat / drink
  8. Update metabolism (energy/hydration/health decay)
  9. Check deaths
  10. Regrow food
  11. Evolve: fill dead slots with offspring of fit parents
"""

import jax
import jax.numpy as jnp

from genesis.config import SimConfig
from genesis.world.environment import compute_environment
from genesis.world.observations import compute_observations
from genesis.world.physics import move_agents
from genesis.world.resources import update_food, deplete_food
from genesis.world.markers import place_markers, decay_markers
from genesis.world.death_traces import record_deaths, decay_death_grid
from genesis.agent.brain import batched_forward
from genesis.agent.actions import interpret_actions
from genesis.agent.body import update_metabolism, check_deaths
from genesis.evolution.population import evolve_population
from genesis.simulation.state import get_brain_weights
from genesis.communication.signals import compute_received_signals
from genesis.world.cooperation import (
    count_nearby_agents, harvest_rich_food, update_rich_food,
    apply_danger_zones,
)


def simulation_step(state: dict, config: SimConfig) -> dict:
    """Advance the simulation by one step.

    Args:
        state: flat dict of JAX arrays (the full simulation state).
        config: SimConfig (treated as static by jit).

    Returns:
        Updated state dict.
    """
    wc = config.world
    ac = config.agent
    step = state["step"]

    # Split RNG for this step
    rng, rng_step = jax.random.split(state["rng"])

    # ── 1. Environment ─────────────────────────────────────────
    time_of_day, light_level, season_factor, base_temp = compute_environment(step, wc)
    env_state = (time_of_day, light_level, season_factor, base_temp)

    # ── 2. Communication: receive signals from previous step ───
    # Use mean body_signal_range as effective range (per-agent range
    # requires N^2 asymmetric distances which is too costly; mean is
    # a reasonable approximation that still lets the parameter evolve).
    avg_signal_range = jnp.mean(
        jnp.where(state["alive"], state["body_signal_range"], 30.0)
    )
    received_signals = compute_received_signals(
        state["position_x"], state["position_y"],
        state["alive"], state["emitted_signals"],
        signal_range=avg_signal_range, max_heard=4,
    )

    # ── 3. Observations ────────────────────────────────────────
    obs = compute_observations(
        state["position_x"], state["position_y"], state["direction"],
        state["alive"], state["food"], state["water"], state["terrain"],
        state["marker_intensity"], state["death_grid"],
        env_state,
        state["energy"], state["hydration"], state["health"], state["age"],
        state["body_vision_range"],
        received_signals,
        ac, wc,
    )

    # ── 4. Brain forward pass ──────────────────────────────────
    brain_w = get_brain_weights(state)
    new_hidden, raw_actions = batched_forward(brain_w, state["hidden"], obs)

    # Zero hidden state for dead agents
    alive_mask = state["alive"].astype(jnp.float32)
    new_hidden = new_hidden * alive_mask[:, None]

    # ── 5. Interpret actions ───────────────────────────────────
    actions = interpret_actions(raw_actions, state["alive"])

    # ── 5b. Store emitted signals for next step ────────────────
    new_emitted_signals = actions["signal"]  # (N, 8)

    # ── 6. Physics (movement) ──────────────────────────────────
    # Apply body_speed_mult: scale move_force by per-agent speed multiplier
    scaled_move_force = actions["move_force"] * state["body_speed_mult"]
    new_x, new_y, new_dir, move_cost = move_agents(
        state["position_x"], state["position_y"], state["direction"],
        scaled_move_force, actions["turn"],
        state["terrain"], state["alive"],
        wc, ac,
    )

    # ── 7. Eating ──────────────────────────────────────────────
    new_food, energy_gained = deplete_food(
        state["food"], new_x, new_y, actions["eat"], state["alive"], wc,
    )
    new_energy = state["energy"] + energy_gained * ac.food_energy_gain
    new_food_eaten = state["food_eaten"] + energy_gained

    # ── 7b. Cooperative harvesting (rich food) ──────────────────
    nearby_counts = count_nearby_agents(new_x, new_y, state["alive"], radius=10.0)
    new_rich_food, rich_energy = harvest_rich_food(
        state["rich_food"], new_x, new_y, actions["eat"],
        state["alive"], nearby_counts,
    )
    new_energy = new_energy + rich_energy * ac.food_energy_gain * 3.0  # 3x reward for coop

    # ── 7c. Drinking ───────────────────────────────────────────
    cx = jnp.clip(new_x.astype(jnp.int32), 0, wc.grid_size - 1)
    cy = jnp.clip(new_y.astype(jnp.int32), 0, wc.grid_size - 1)
    water_available = state["water"][cy, cx]
    wants_drink = (actions["drink"] > 0.5) & state["alive"]
    hydration_gained = jnp.where(wants_drink, water_available * ac.water_hydration_gain, 0.0)
    new_hydration = state["hydration"] + hydration_gained

    # ── 8. Metabolism ──────────────────────────────────────────
    local_temp = jnp.full_like(state["energy"], base_temp)

    new_energy, new_hydration, new_health, new_age = update_metabolism(
        new_energy, new_hydration, state["health"], state["age"],
        state["alive"], move_cost, local_temp, ac,
        energy_efficiency=state["body_energy_efficiency"],
    )

    # ── 8b. Danger zones (lone agents take damage) ─────────────
    new_health = apply_danger_zones(
        new_health, new_x, new_y, state["terrain"],
        state["alive"], nearby_counts,
    )

    # ── 8c. Marker placement (costs energy to prevent spam) ─────
    mark_energy_cost = actions["mark"] * 0.002 * state["alive"].astype(jnp.float32)
    new_energy = new_energy - mark_energy_cost
    new_energy = jnp.clip(new_energy, 0.0, 1.0)

    new_marker_intensity, new_marker_age = place_markers(
        state["marker_intensity"], state["marker_age"],
        new_x, new_y, actions["mark"], state["alive"],
        grid_size=wc.grid_size, mark_strength=0.5,
    )

    # ── 9. Deaths ──────────────────────────────────────────────
    was_alive = state["alive"]
    new_alive = check_deaths(new_energy, new_hydration, new_health, new_age, was_alive, ac)

    # ── 9b. Death traces ───────────────────────────────────────
    just_died = was_alive & ~new_alive
    new_death_grid = record_deaths(
        state["death_grid"], new_x, new_y, just_died,
        grid_size=wc.grid_size,
    )

    # ── 10. Food regrowth ──────────────────────────────────────
    new_food = update_food(new_food, state["terrain"], wc, season_factor)
    new_rich_food = update_rich_food(new_rich_food, state["terrain"], season_factor)

    # ── 10b. Decay markers and death traces ────────────────────
    new_marker_intensity, new_marker_age = decay_markers(
        new_marker_intensity, new_marker_age, max_marker_age=1000,
    )
    new_death_grid = decay_death_grid(new_death_grid, decay_rate=0.002)

    # ── Assemble new state ─────────────────────────────────────
    new_state = dict(state)  # shallow copy — brain weights and terrain are unchanged
    new_state.update({
        "food": new_food,
        "rich_food": new_rich_food,
        "marker_intensity": new_marker_intensity,
        "marker_age": new_marker_age,
        "death_grid": new_death_grid,
        "alive": new_alive,
        "position_x": new_x,
        "position_y": new_y,
        "direction": new_dir,
        "energy": new_energy,
        "hydration": new_hydration,
        "health": new_health,
        "age": new_age,
        "food_eaten": new_food_eaten,
        "hidden": new_hidden,
        "emitted_signals": new_emitted_signals,
        "step": step + 1,
        "rng": rng,
    })

    # ── 11. Evolution: fill dead slots ─────────────────────────
    new_state = evolve_population(new_state, config)

    return new_state
