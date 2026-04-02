"""Tournament selection for choosing parents.

Fully JAX-compatible — no Python loops, works inside jit.
"""

import jax
import jax.numpy as jnp


def tournament_select(key, scores, alive, tournament_size=7):
    """Select one parent index via tournament selection.

    Samples `tournament_size` random alive agents and returns the one
    with the highest selection score.

    Args:
        key: JAX PRNG key.
        scores: (N,) float32, selection scores (-inf for dead).
        alive: (N,) bool.
        tournament_size: number of candidates per tournament.

    Returns:
        winner_idx: int32 scalar, index of the selected parent.
    """
    n = scores.shape[0]
    # Sample random indices
    candidates = jax.random.randint(key, (tournament_size,), 0, n)
    # Get their scores (dead agents have -inf, will never win)
    candidate_scores = scores[candidates]
    # Pick the best
    best = jnp.argmax(candidate_scores)
    return candidates[best]


def select_parents_for_slots(key, dead_mask, scores, alive, tournament_size=7):
    """For each dead slot, select a parent via tournament selection.

    Args:
        key: JAX PRNG key.
        dead_mask: (N,) bool — True for dead agent slots that need filling.
        scores: (N,) float32, selection scores.
        alive: (N,) bool.
        tournament_size: int.

    Returns:
        parent_indices: (N,) int32 — for each slot, the parent index.
            Only meaningful where dead_mask is True.
    """
    n = scores.shape[0]
    keys = jax.random.split(key, n)

    def _select_one(k):
        return tournament_select(k, scores, alive, tournament_size)

    parent_indices = jax.vmap(_select_one)(keys)
    return parent_indices
