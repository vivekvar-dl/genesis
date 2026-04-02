"""Core v3 simulation step — the jit-compiled inner loop.

Step order:
    1.  Environment (day/night, season, temperature)
    2.  Weather update (storms, droughts)
    3.  Receive signals from previous step
    4.  Memory read (from previous step's memory)
    5.  Compute observations (predators, objects, shelters, etc.)
    6.  Brain forward (perception + social attention + GRU + memory write)
    7.  Interpret actions
    8.  Movement physics
    9.  Apply storm effects on movement/health
    10. Pick up / drop / craft / use items / build shelters
    11. Eat food from ground + drink water
    12. Cooperative harvesting (rich food)
    13. Predator update (move predators, deal damage)
    14. Metabolism + temperature + danger zones
    15. Check deaths + record death traces
    16. Place markers
    17. Food regrowth + object respawn + drought effects
    18. Decay markers + death traces
    19. Evolution (fill dead slots)

All operations are jit-compatible.
"""

import jax
import jax.numpy as jnp

from genesis.v3.config import V3Config
from genesis.v3.world import (
    compute_environment, update_food, deplete_food,
    update_rich_food, harvest_rich_food, count_nearby_agents,
    place_markers, decay_markers, record_deaths, decay_death_grid,
)
from genesis.v3.weather import update_weather, apply_storm_effects, apply_drought_effects
from genesis.v3.observations import compute_observations
from genesis.v3.brain import batched_forward
from genesis.v3.actions import interpret_actions
from genesis.v3.body import (
    pickup_object, drop_object, use_item, build_shelter,
    update_metabolism, check_deaths,
)
from genesis.v3.objects import try_craft_batched, respawn_objects, TORCH
from genesis.v3.predators import update_predators
from genesis.v3.evolution import evolve_population
from genesis.v3.state import get_brain_weights


def _compute_received_signals(positions_x, positions_y, alive,
                              emitted_signals, signal_range, max_heard):
    """Compute received signals for each agent from nearby emitters.

    Same algorithm as v2: N-vs-N distance, top-k by attenuation.

    Args:
        positions_x, positions_y: (N,) float32.
        alive: (N,) bool.
        emitted_signals: (N, 8) float32.
        signal_range: float.
        max_heard: int.

    Returns:
        received: (N, max_heard * 8) float32.
    """
    n = positions_x.shape[0]
    n_ch = emitted_signals.shape[1]

    dx = positions_x[:, None] - positions_x[None, :]
    dy = positions_y[:, None] - positions_y[None, :]
    dist2 = dx * dx + dy * dy
    dist = jnp.sqrt(dist2)

    range2 = signal_range * signal_range
    attenuation = 1.0 / (1.0 + dist2 / range2)

    self_mask = jnp.eye(n, dtype=jnp.bool_)
    in_range = dist <= signal_range
    valid = in_range & alive[None, :] & (~self_mask)
    attenuation = jnp.where(valid, attenuation, 0.0)

    neg_att = -attenuation

    def _receive(receiver_idx):
        row = neg_att[receiver_idx]
        order = jnp.argsort(row)
        top_idx = order[:max_heard]
        top_att = attenuation[receiver_idx, top_idx]
        top_sig = emitted_signals[top_idx]
        attenuated = top_sig * top_att[:, None]
        slot_valid = (top_att > 0.0).astype(jnp.float32)
        attenuated = attenuated * slot_valid[:, None]
        return attenuated.reshape(-1)

    return jax.vmap(_receive)(jnp.arange(n, dtype=jnp.int32))


def _move_agents(pos_x, pos_y, directions, move_force, turn_amount,
                 terrain, alive, config):
    """Movement physics with terrain-dependent speed.

    Args:
        pos_x, pos_y: (N,) float32.
        directions: (N,) float32.
        move_force: (N,) float32 in [0, 1].
        turn_amount: (N,) float32 in [-1, 1].
        terrain: (gs, gs) int8.
        alive: (N,) bool.
        config: V3Config.

    Returns:
        (new_x, new_y, new_dir, move_energy_cost).
    """
    gs = config.grid_size

    delta_dir = turn_amount * config.max_turn_rate
    new_dir = jnp.mod(directions + delta_dir, 2.0 * jnp.pi)

    cx = jnp.clip(pos_x.astype(jnp.int32), 0, gs - 1)
    cy = jnp.clip(pos_y.astype(jnp.int32), 0, gs - 1)
    agent_terrain = terrain[cy, cx]

    speed_table = jnp.array(config.terrain_speed, dtype=jnp.float32)
    terrain_speed = speed_table[agent_terrain]

    speed = move_force * config.max_speed * terrain_speed
    dx = speed * jnp.cos(new_dir)
    dy = speed * jnp.sin(new_dir)

    new_x = jnp.clip(pos_x + dx, 0.0, jnp.float32(gs - 1))
    new_y = jnp.clip(pos_y + dy, 0.0, jnp.float32(gs - 1))

    new_x = jnp.where(alive, new_x, pos_x)
    new_y = jnp.where(alive, new_y, pos_y)
    new_dir = jnp.where(alive, new_dir, directions)

    cost_table = jnp.array(config.terrain_move_cost, dtype=jnp.float32)
    terrain_cost = cost_table[agent_terrain]
    move_cost = config.base_move_cost * speed * terrain_cost
    move_cost = jnp.where(alive, move_cost, 0.0)

    return new_x, new_y, new_dir, move_cost


def _apply_danger_zones(health, pos_x, pos_y, terrain, alive,
                        nearby_counts, config):
    """Lone agents in mountain/desert take extra damage."""
    gs = config.grid_size
    cx = jnp.clip(pos_x.astype(jnp.int32), 0, gs - 1)
    cy = jnp.clip(pos_y.astype(jnp.int32), 0, gs - 1)
    agent_terrain = terrain[cy, cx]

    in_danger = (agent_terrain == 2) | (agent_terrain == 4)  # mountain or desert
    unprotected = in_danger & (nearby_counts < config.protection_threshold) & alive
    damage = jnp.where(unprotected, config.danger_damage, 0.0)
    return jnp.clip(health - damage, 0.0, 1.0)


def simulation_step(state: dict, config: V3Config) -> dict:
    """Advance the v3 simulation by one step.

    Args:
        state: flat dict of JAX arrays.
        config: V3Config (static for jit).

    Returns:
        Updated state dict.
    """
    step = state["step"]
    rng, rng_step = jax.random.split(state["rng"])
    k_weather, k_sig, k_brain, k_pred, k_obj, k_misc = jax.random.split(rng_step, 6)

    n = config.max_agents
    gs = config.grid_size

    # ===== 1. Environment =====
    time_of_day, light_level, season_factor, base_temperature = compute_environment(step, config)
    env_state = (time_of_day, light_level, season_factor, base_temperature)

    # ===== 2. Weather =====
    new_storm_timer, new_drought_timer, storm_active, drought_active = update_weather(
        state["storm_timer"], state["drought_timer"], k_weather, config,
    )

    # ===== 3. Receive signals =====
    avg_signal_range = jnp.mean(
        jnp.where(state["alive"], state["body_signal_range"], 30.0)
    )
    received_signals = _compute_received_signals(
        state["position_x"], state["position_y"],
        state["alive"], state["emitted_signals"],
        signal_range=avg_signal_range, max_heard=config.max_heard,
    )

    # ===== 4. Memory read (for observation input) =====
    # Read from working memory using a simple average (actual attention-read
    # happens inside the brain, but we need a placeholder for obs).
    # Use mean of memory slots as the obs-level memory read.
    memory_read_vec = jnp.mean(state["memory"], axis=1)  # (N, 32)

    # ===== 5. Observations =====
    obs = compute_observations(
        state["position_x"], state["position_y"], state["direction"],
        state["alive"],
        state["food"], state["water"], state["terrain"],
        state["marker_intensity"], state["death_grid"],
        state["object_grid"], state["shelter_grid"],
        state["pred_x"], state["pred_y"],
        env_state,
        storm_active, drought_active,
        state["energy"], state["hydration"], state["health"], state["age"],
        state["body_vision_range"], state["inventory"],
        received_signals, memory_read_vec,
        state["emitted_signals"],
        config,
    )

    # ===== 6. Brain forward =====
    brain_w = get_brain_weights(state)
    new_gru_hidden, new_memory, raw_actions = batched_forward(
        brain_w, state["gru_hidden"], state["memory"],
        obs, received_signals, config,
    )

    # Zero hidden for dead agents
    alive_f = state["alive"].astype(jnp.float32)
    new_gru_hidden = new_gru_hidden * alive_f[:, None]
    new_memory = new_memory * alive_f[:, None, None]

    # ===== 7. Interpret actions =====
    actions = interpret_actions(raw_actions, state["alive"])

    new_emitted_signals = actions["signal"]  # (N, 8)

    # ===== 8. Movement =====
    scaled_move = actions["move_force"] * state["body_speed_mult"]

    # ===== 9. Storm effects (before movement) =====
    new_health_storm, scaled_move = apply_storm_effects(
        state["health"], state["energy"], state["alive"],
        scaled_move, storm_active,
    )

    new_x, new_y, new_dir, move_cost = _move_agents(
        state["position_x"], state["position_y"], state["direction"],
        scaled_move, actions["turn"],
        state["terrain"], state["alive"], config,
    )

    # ===== 10. Object interactions =====
    inventory = state["inventory"]
    object_grid = state["object_grid"]

    # Pick up
    inventory, object_grid = pickup_object(
        inventory, object_grid, new_x, new_y,
        actions["pick_up"], state["alive"],
    )

    # Drop
    inventory, object_grid = drop_object(
        inventory, object_grid, new_x, new_y,
        actions["drop"], state["alive"],
    )

    # Craft
    inventory = try_craft_batched(inventory, actions["craft"], state["alive"])

    # Use item
    inventory, new_health_use, new_energy_use = use_item(
        inventory, new_health_storm, state["energy"],
        new_x, new_y, actions["use_item"], state["alive"],
        state["poison_map"],
    )

    # Build shelter
    inventory, new_shelter = build_shelter(
        inventory, state["shelter_grid"], new_x, new_y,
        actions["build"], state["alive"],
    )

    # ===== 11. Eat from ground + drink =====
    new_food, energy_gained = deplete_food(
        state["food"], new_x, new_y, actions["eat"], state["alive"], config,
    )
    new_energy = new_energy_use + energy_gained * config.food_energy_gain
    new_food_eaten = state["food_eaten"] + energy_gained

    # Drinking
    cx = jnp.clip(new_x.astype(jnp.int32), 0, gs - 1)
    cy = jnp.clip(new_y.astype(jnp.int32), 0, gs - 1)
    water_available = state["water"][cy, cx]
    wants_drink = (actions["drink"] > 0.5) & state["alive"]
    hydration_gained = jnp.where(wants_drink, water_available * config.water_hydration_gain, 0.0)
    new_hydration = state["hydration"] + hydration_gained

    # ===== 12. Cooperative harvesting =====
    nearby_counts = count_nearby_agents(
        new_x, new_y, state["alive"], config.cooperation_radius,
    )
    new_rich_food, rich_energy = harvest_rich_food(
        state["rich_food"], new_x, new_y, actions["eat"],
        state["alive"], nearby_counts,
    )
    new_energy = new_energy + rich_energy * config.food_energy_gain * 3.0

    # ===== 13. Predator update =====
    new_pred_x, new_pred_y, new_pred_dir, pred_damage = update_predators(
        state["pred_x"], state["pred_y"], state["pred_dir"],
        state["pred_home_x"], state["pred_home_y"],
        new_x, new_y, state["alive"], inventory,
        k_pred, config,
    )
    new_health_pred = jnp.clip(new_health_use - pred_damage, 0.0, 1.0)

    # ===== 14. Metabolism =====
    # Shelter protection at agent positions
    shelter_at_pos = new_shelter[cy, cx]

    local_temp = jnp.full(n, base_temperature, dtype=jnp.float32)

    new_energy, new_hydration, new_health_met, new_age = update_metabolism(
        new_energy, new_hydration, new_health_pred, state["age"],
        state["alive"], move_cost, local_temp, shelter_at_pos, config,
        energy_efficiency=state["body_energy_efficiency"],
    )

    # Danger zones
    new_health_dz = _apply_danger_zones(
        new_health_met, new_x, new_y, state["terrain"],
        state["alive"], nearby_counts, config,
    )

    # Marker placement (costs energy)
    mark_cost = actions["mark"] * 0.002 * state["alive"].astype(jnp.float32)
    new_energy = jnp.clip(new_energy - mark_cost, 0.0, 1.0)

    new_marker_int, new_marker_age = place_markers(
        state["marker_intensity"], state["marker_age"],
        new_x, new_y, actions["mark"], state["alive"],
        grid_size=gs,
    )

    # ===== 15. Deaths =====
    was_alive = state["alive"]
    new_alive = check_deaths(new_energy, new_hydration, new_health_dz, new_age,
                             was_alive, config)

    just_died = was_alive & ~new_alive
    new_death_grid = record_deaths(state["death_grid"], new_x, new_y, just_died, gs)

    # ===== 17. Food regrowth + object respawn + drought =====
    new_food = update_food(new_food, state["terrain"], config, season_factor)
    new_rich_food = update_rich_food(new_rich_food, state["terrain"], season_factor)

    # Drought effect on food
    new_food = apply_drought_effects(new_food, state["terrain"], drought_active)

    # Object respawn
    object_grid = respawn_objects(object_grid, state["terrain"], k_obj, config.object_respawn_rate)

    # ===== 18. Decay =====
    new_marker_int, new_marker_age = decay_markers(new_marker_int, new_marker_age)
    new_death_grid = decay_death_grid(new_death_grid)

    # ===== Assemble new state =====
    new_state = dict(state)
    new_state.update({
        "food": new_food,
        "rich_food": new_rich_food,
        "object_grid": object_grid,
        "shelter_grid": new_shelter,
        "marker_intensity": new_marker_int,
        "marker_age": new_marker_age,
        "death_grid": new_death_grid,

        "pred_x": new_pred_x,
        "pred_y": new_pred_y,
        "pred_dir": new_pred_dir,

        "alive": new_alive,
        "position_x": new_x,
        "position_y": new_y,
        "direction": new_dir,
        "energy": new_energy,
        "hydration": new_hydration,
        "health": new_health_dz,
        "age": new_age,
        "food_eaten": new_food_eaten,
        "inventory": inventory,

        "gru_hidden": new_gru_hidden,
        "memory": new_memory,

        "emitted_signals": new_emitted_signals,

        "storm_timer": new_storm_timer,
        "drought_timer": new_drought_timer,

        "step": step + 1,
        "rng": rng,
    })

    # ===== 19. Evolution =====
    new_state = evolve_population(new_state, config)

    return new_state
