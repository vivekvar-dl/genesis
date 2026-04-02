"""Evolution for v3: tournament selection, mutation, offspring spawning.

Same logic as v2 but adapted for:
    - New brain weight structure (module-prefixed keys)
    - Inventory reset for newborns
    - Working memory reset for newborns

All functions are jit-compatible.
"""

import jax
import jax.numpy as jnp


def compute_selection_score(energy, hydration, health, age, food_eaten,
                            alive, max_age):
    """Compute selection score for parent selection. Higher = better.

    Dead agents get -inf so they are never selected as parents.

    Args:
        energy, hydration, health: (N,) float32.
        age: (N,) int32.
        food_eaten: (N,) float32.
        alive: (N,) bool.
        max_age: int.

    Returns:
        scores: (N,) float32.
    """
    age_norm = age.astype(jnp.float32) / max_age
    food_max = jnp.maximum(jnp.max(food_eaten), 1e-6)
    food_norm = food_eaten / food_max

    score = 0.3 * age_norm + 0.2 * energy + 0.3 * food_norm + 0.2 * health
    return jnp.where(alive, score, -jnp.inf)


def tournament_select(key, scores, alive, tournament_size=7):
    """Select one parent via tournament selection.

    Args:
        key: JAX PRNG key.
        scores: (N,) float32.
        alive: (N,) bool.
        tournament_size: int.

    Returns:
        winner_idx: int32 scalar.
    """
    n = scores.shape[0]
    candidates = jax.random.randint(key, (tournament_size,), 0, n)
    candidate_scores = scores[candidates]
    best = jnp.argmax(candidate_scores)
    return candidates[best]


def select_parents_for_slots(key, dead_mask, scores, alive, tournament_size=7):
    """Select a parent for each dead slot.

    Args:
        key: JAX PRNG key.
        dead_mask: (N,) bool.
        scores: (N,) float32.
        alive: (N,) bool.
        tournament_size: int.

    Returns:
        parent_indices: (N,) int32.
    """
    n = scores.shape[0]
    keys = jax.random.split(key, n)

    def _sel(k):
        return tournament_select(k, scores, alive, tournament_size)

    return jax.vmap(_sel)(keys)


def mutate_weights_batched(key, all_weights, parent_indices, dead_mask,
                           sigmas, tau):
    """Mutate brain weights for all dead slots.

    For each dead slot: copy parent weights + Gaussian noise.
    Sigma self-adapts.

    Args:
        key: JAX PRNG key.
        all_weights: dict of (N, ...) weight arrays.
        parent_indices: (N,) int32.
        dead_mask: (N,) bool.
        sigmas: (N,) float32.
        tau: float32.

    Returns:
        (new_weights, new_sigmas).
    """
    n = dead_mask.shape[0]
    k_sigma, k_weights = jax.random.split(key)

    parent_sigmas = sigmas[parent_indices]
    sigma_noise = jax.random.normal(k_sigma, (n,))
    evolved_sigma = parent_sigmas * jnp.exp(tau * sigma_noise)
    evolved_sigma = jnp.clip(evolved_sigma, 0.001, 0.5)
    new_sigmas = jnp.where(dead_mask, evolved_sigma, sigmas)

    new_weights = {}
    weight_keys = jax.random.split(k_weights, len(all_weights))

    for i, (name, w) in enumerate(all_weights.items()):
        parent_w = w[parent_indices]
        noise = jax.random.normal(weight_keys[i], w.shape) * new_sigmas.reshape(
            (-1,) + (1,) * (w.ndim - 1)
        )
        offspring_w = parent_w + noise
        new_w = jnp.where(
            dead_mask.reshape((-1,) + (1,) * (w.ndim - 1)),
            offspring_w,
            w,
        )
        new_weights[name] = new_w

    return new_weights, new_sigmas


def evolve_population(state, config):
    """Fill dead agent slots with offspring of fit parents.

    Args:
        state: flat dict of JAX arrays (full v3 simulation state).
        config: V3Config.

    Returns:
        Updated state dict with newborns in dead slots.
    """
    n = config.max_agents
    gs = config.grid_size

    alive = state["alive"]
    n_alive = jnp.sum(alive.astype(jnp.int32))
    dead_mask = ~alive
    has_alive = n_alive > 0

    # Selection scores
    scores = compute_selection_score(
        state["energy"], state["hydration"], state["health"],
        state["age"], state["food_eaten"], alive, config.max_age,
    )

    rng, k_sel, k_mut, k_pos = jax.random.split(state["rng"], 4)

    parent_indices = select_parents_for_slots(
        k_sel, dead_mask, scores, alive, config.tournament_size,
    )

    # Mutate brain weights
    brain_prefix = "brain/"
    brain_weights = {k[len(brain_prefix):]: v
                     for k, v in state.items() if k.startswith(brain_prefix)}

    new_brain_weights, new_sigmas = mutate_weights_batched(
        k_mut, brain_weights, parent_indices, dead_mask,
        state["mutation_sigma"], config.mutation_tau,
    )

    # Mutate body parameters
    k_body = jax.random.split(k_mut, 1)[0]
    k_bv, k_bs, k_be, k_br = jax.random.split(k_body, 4)
    body_sigma = 0.1

    new_body_vision = jnp.clip(
        state["body_vision_range"][parent_indices] + jax.random.normal(k_bv, (n,)) * body_sigma * 3.0,
        5.0, 20.0,
    )
    new_body_speed = jnp.clip(
        state["body_speed_mult"][parent_indices] + jax.random.normal(k_bs, (n,)) * body_sigma * 0.3,
        0.5, 2.0,
    )
    new_body_eff = jnp.clip(
        state["body_energy_efficiency"][parent_indices] + jax.random.normal(k_be, (n,)) * body_sigma * 0.3,
        0.5, 2.0,
    )
    new_body_sr = jnp.clip(
        state["body_signal_range"][parent_indices] + jax.random.normal(k_br, (n,)) * body_sigma * 10.0,
        10.0, 60.0,
    )

    # Spawn positions
    k_offx, k_offy, k_dir = jax.random.split(k_pos, 3)
    parent_x = state["position_x"][parent_indices]
    parent_y = state["position_y"][parent_indices]
    new_x = jnp.clip(parent_x + jax.random.uniform(k_offx, (n,), minval=-3.0, maxval=3.0),
                      0.0, float(gs - 1))
    new_y = jnp.clip(parent_y + jax.random.uniform(k_offy, (n,), minval=-3.0, maxval=3.0),
                      0.0, float(gs - 1))
    new_dir = jax.random.uniform(k_dir, (n,), minval=0.0, maxval=2.0 * jnp.pi)

    birth_energy = state["energy"][parent_indices] * config.birth_energy_fraction

    should_birth = dead_mask & has_alive

    new_state = dict(state)

    # Body state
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

    # Reset inventory for newborns
    new_state["inventory"] = jnp.where(
        should_birth[:, None],
        jnp.int8(0),
        state["inventory"],
    )

    # Body parameters
    new_state["body_vision_range"] = jnp.where(should_birth, new_body_vision, state["body_vision_range"])
    new_state["body_speed_mult"] = jnp.where(should_birth, new_body_speed, state["body_speed_mult"])
    new_state["body_energy_efficiency"] = jnp.where(should_birth, new_body_eff, state["body_energy_efficiency"])
    new_state["body_signal_range"] = jnp.where(should_birth, new_body_sr, state["body_signal_range"])

    # Reset GRU hidden + working memory for newborns
    new_state["gru_hidden"] = jnp.where(
        should_birth[:, None], 0.0, state["gru_hidden"],
    )
    new_state["memory"] = jnp.where(
        should_birth[:, None, None], 0.0, state["memory"],
    )

    new_state["mutation_sigma"] = new_sigmas

    # Brain weights
    for wname, warr in new_brain_weights.items():
        new_state[f"brain/{wname}"] = warr

    new_state["rng"] = rng

    return new_state
