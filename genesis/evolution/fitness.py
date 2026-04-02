"""Fitness / selection score computation.

Fitness is implicit — determined by survival. The selection score is used
only when choosing which living parents get to reproduce into dead slots.
"""

import jax.numpy as jnp


def compute_selection_score(energy, hydration, health, age, food_eaten, alive, max_age):
    """Compute selection score for all agents.

    Higher is better. Dead agents get -inf so they are never selected.

    Score = 0.3 * (age/max_age) + 0.2 * energy + 0.3 * food_eaten_norm + 0.2 * health

    Args:
        energy: (N,) float32
        hydration: (N,) float32
        health: (N,) float32
        age: (N,) int32
        food_eaten: (N,) float32
        alive: (N,) bool
        max_age: int

    Returns:
        scores: (N,) float32, -inf for dead agents.
    """
    age_norm = age.astype(jnp.float32) / max_age
    # Normalize food_eaten relative to population max (avoid div by zero)
    food_max = jnp.maximum(jnp.max(food_eaten), 1e-6)
    food_norm = food_eaten / food_max

    score = (0.3 * age_norm
             + 0.2 * energy
             + 0.3 * food_norm
             + 0.2 * health)

    # Dead agents get -inf
    score = jnp.where(alive, score, -jnp.inf)
    return score
