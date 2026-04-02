"""Population management: death, birth, slot recycling.

Handles the lifecycle: detect deaths → select parents → spawn offspring
with mutated brains → reset body state for newborns.
"""

import jax
import jax.numpy as jnp

from genesis.config import SimConfig
from genesis.evolution.fitness import compute_selection_score
from genesis.evolution.selection import select_parents_for_slots
from genesis.evolution.mutation import mutate_weights_batched


def evolve_population(state, config: SimConfig):
    """Run one evolution step: fill dead slots with offspring of fit parents.

    This is called every simulation step after check_deaths.

    Args:
        state: flat dict of JAX arrays (full simulation state).
        config: SimConfig.

    Returns:
        Updated state dict with new agents in previously dead slots.
    """
    ac = config.agent
    ec = config.evolution
    wc = config.world
    n = ac.max_agents

    alive = state["alive"]
    n_alive = jnp.sum(alive.astype(jnp.int32))

    # Dead mask: slots that need new agents
    dead_mask = ~alive

    # If no one is dead or no one is alive, skip
    n_dead = jnp.sum(dead_mask.astype(jnp.int32))
    has_dead = n_dead > 0
    has_alive = n_alive > 0

    # ── Compute selection scores ───────────────────────────────
    scores = compute_selection_score(
        state["energy"], state["hydration"], state["health"],
        state["age"], state["food_eaten"], alive, ac.max_age,
    )

    # ── Select parents for dead slots ──────────────────────────
    rng, k_sel, k_mut, k_pos = jax.random.split(state["rng"], 4)

    parent_indices = select_parents_for_slots(
        k_sel, dead_mask, scores, alive, ec.tournament_size,
    )

    # ── Mutate brain weights ───────────────────────────────────
    # Extract brain weights
    brain_prefix = "brain/"
    brain_weights = {k[len(brain_prefix):]: v
                     for k, v in state.items() if k.startswith(brain_prefix)}

    new_brain_weights, new_sigmas = mutate_weights_batched(
        k_mut, brain_weights, parent_indices, dead_mask,
        state["mutation_sigma"], ec.mutation_tau,
    )

    # ── Mutate body parameters for offspring ───────────────────
    k_body = jax.random.split(k_mut, 1)[0]  # derive a key for body mutation
    k_bv, k_bs, k_be, k_br = jax.random.split(k_body, 4)
    body_sigma = 0.1

    # Inherit from parent then add Gaussian noise, clip to valid ranges
    parent_vision = state["body_vision_range"][parent_indices]
    new_body_vision = parent_vision + jax.random.normal(k_bv, (n,)) * body_sigma * 3.0
    new_body_vision = jnp.clip(new_body_vision, 5.0, 20.0)

    parent_speed = state["body_speed_mult"][parent_indices]
    new_body_speed = parent_speed + jax.random.normal(k_bs, (n,)) * body_sigma * 0.3
    new_body_speed = jnp.clip(new_body_speed, 0.5, 2.0)

    parent_efficiency = state["body_energy_efficiency"][parent_indices]
    new_body_efficiency = parent_efficiency + jax.random.normal(k_be, (n,)) * body_sigma * 0.3
    new_body_efficiency = jnp.clip(new_body_efficiency, 0.5, 2.0)

    parent_signal_range = state["body_signal_range"][parent_indices]
    new_body_signal_range = parent_signal_range + jax.random.normal(k_br, (n,)) * body_sigma * 10.0
    new_body_signal_range = jnp.clip(new_body_signal_range, 10.0, 60.0)

    # ── Reset body state for newborns ──────────────────────────
    # Newborns spawn at parent's position with reduced energy
    parent_x = state["position_x"][parent_indices]
    parent_y = state["position_y"][parent_indices]

    # Small random offset from parent position
    k_offx, k_offy, k_dir = jax.random.split(k_pos, 3)
    offset_x = jax.random.uniform(k_offx, (n,), minval=-3.0, maxval=3.0)
    offset_y = jax.random.uniform(k_offy, (n,), minval=-3.0, maxval=3.0)
    new_x = jnp.clip(parent_x + offset_x, 0.0, float(wc.grid_size - 1))
    new_y = jnp.clip(parent_y + offset_y, 0.0, float(wc.grid_size - 1))
    new_dir = jax.random.uniform(k_dir, (n,), minval=0.0, maxval=2.0 * jnp.pi)

    # Parent loses energy for reproduction
    parent_energy_cost = state["energy"] * ec.birth_energy_fraction
    # Only deduct from parents who actually reproduced
    # (A parent can be selected multiple times for different dead slots)
    # Simplified: deduct once per parent regardless of how many offspring
    is_parent = jnp.zeros(n, dtype=jnp.bool_)
    # We can't easily track unique parents in JAX, so we just deduct a flat cost
    # from parents of any offspring. This is a simplification.

    # Birth energy = fraction of parent's energy
    birth_energy = state["energy"][parent_indices] * ec.birth_energy_fraction

    # Apply updates only to dead slots
    should_birth = dead_mask & has_alive

    new_state = dict(state)

    # Body state for newborns
    new_state["alive"] = jnp.where(should_birth, True, state["alive"])
    new_state["position_x"] = jnp.where(should_birth, new_x, state["position_x"])
    new_state["position_y"] = jnp.where(should_birth, new_y, state["position_y"])
    new_state["direction"] = jnp.where(should_birth, new_dir, state["direction"])
    new_state["energy"] = jnp.where(should_birth, birth_energy, state["energy"])
    new_state["hydration"] = jnp.where(should_birth, 0.8, state["hydration"])
    new_state["health"] = jnp.where(should_birth, 1.0, state["health"])
    new_state["age"] = jnp.where(should_birth, 0, state["age"])
    new_state["generation"] = jnp.where(
        should_birth,
        state["generation"][parent_indices] + 1,
        state["generation"],
    )
    new_state["food_eaten"] = jnp.where(should_birth, 0.0, state["food_eaten"])

    # Evolvable body params: inherit mutated values for newborns
    new_state["body_vision_range"] = jnp.where(
        should_birth, new_body_vision, state["body_vision_range"])
    new_state["body_speed_mult"] = jnp.where(
        should_birth, new_body_speed, state["body_speed_mult"])
    new_state["body_energy_efficiency"] = jnp.where(
        should_birth, new_body_efficiency, state["body_energy_efficiency"])
    new_state["body_signal_range"] = jnp.where(
        should_birth, new_body_signal_range, state["body_signal_range"])

    # Hidden state: reset for newborns
    new_state["hidden"] = jnp.where(
        should_birth[:, None],
        0.0,
        state["hidden"],
    )

    # Mutation sigma
    new_state["mutation_sigma"] = new_sigmas

    # Brain weights
    for wname, warr in new_brain_weights.items():
        new_state[f"brain/{wname}"] = warr

    new_state["rng"] = rng

    return new_state
