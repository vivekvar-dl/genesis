"""Weight mutation for offspring brains.

Gaussian perturbation with self-adaptive mutation rates (sigma per agent).
"""

import jax
import jax.numpy as jnp


def mutate_weights(key, parent_weights, parent_sigma, tau):
    """Create offspring weights by mutating parent weights.

    For each weight tensor:
        offspring_w = parent_w + N(0, sigma)

    Sigma itself evolves:
        new_sigma = sigma * exp(tau * N(0, 1))

    Args:
        key: JAX PRNG key.
        parent_weights: dict of weight arrays, each (hidden, ...) — single agent.
        parent_sigma: float32 scalar, parent's mutation rate.
        tau: float32, self-adaptation rate.

    Returns:
        (offspring_weights, new_sigma): mutated weights dict and new sigma.
    """
    # Evolve sigma
    k_sigma, k_rest = jax.random.split(key)
    new_sigma = parent_sigma * jnp.exp(tau * jax.random.normal(k_sigma, ()))
    new_sigma = jnp.clip(new_sigma, 0.001, 0.5)  # prevent degenerate sigma

    # Mutate each weight tensor
    offspring = {}
    keys = jax.random.split(k_rest, len(parent_weights))
    for i, (name, w) in enumerate(parent_weights.items()):
        noise = jax.random.normal(keys[i], w.shape) * new_sigma
        offspring[name] = w + noise

    return offspring, new_sigma


def mutate_weights_batched(key, all_weights, parent_indices, dead_mask,
                           sigmas, tau):
    """Mutate weights for all dead slots in one batched operation.

    For each dead slot i:
        1. Copy weights from parent_indices[i]
        2. Add Gaussian noise scaled by sigma
        3. Evolve sigma

    For alive slots, weights and sigma are unchanged.

    Args:
        key: JAX PRNG key.
        all_weights: dict of (N, ...) weight arrays for ALL agents.
        parent_indices: (N,) int32 — parent index for each slot.
        dead_mask: (N,) bool — True for slots that need new brains.
        sigmas: (N,) float32 — per-agent mutation rates.
        tau: float32 — self-adaptation rate.

    Returns:
        (new_weights, new_sigmas): updated weight dict and sigma array.
    """
    n = dead_mask.shape[0]
    dead_f = dead_mask.astype(jnp.float32)

    # Evolve sigma for dead slots
    k_sigma, k_weights = jax.random.split(key)
    parent_sigmas = sigmas[parent_indices]  # (N,)
    sigma_noise = jax.random.normal(k_sigma, (n,))
    evolved_sigma = parent_sigmas * jnp.exp(tau * sigma_noise)
    evolved_sigma = jnp.clip(evolved_sigma, 0.001, 0.5)
    new_sigmas = jnp.where(dead_mask, evolved_sigma, sigmas)

    # Mutate weights for dead slots
    new_weights = {}
    weight_keys = jax.random.split(k_weights, len(all_weights))

    for i, (name, w) in enumerate(all_weights.items()):
        # Gather parent weights for all slots
        parent_w = w[parent_indices]  # (N, ...)

        # Generate noise
        noise = jax.random.normal(weight_keys[i], w.shape) * new_sigmas.reshape(
            (-1,) + (1,) * (w.ndim - 1)
        )

        # Offspring = parent + noise (for dead slots), unchanged (for alive slots)
        offspring_w = parent_w + noise
        new_w = jnp.where(
            dead_mask.reshape((-1,) + (1,) * (w.ndim - 1)),
            offspring_w,
            w,
        )
        new_weights[name] = new_w

    return new_weights, new_sigmas
