"""Signal emission and reception for inter-agent communication.

Each agent emits an 8-channel signal vector via its action outputs.
Nearby agents receive the top-4 loudest (closest) signals, attenuated
by distance.  The result is a (N, 32) array that plugs directly into
the observation vector.

All operations are jit-compatible (jnp / vmap only, no Python loops).
"""

import jax
import jax.numpy as jnp
from functools import partial


def compute_received_signals(
    positions_x: jax.Array,
    positions_y: jax.Array,
    alive: jax.Array,
    emitted_signals: jax.Array,
    signal_range: float = 30.0,
    max_heard: int = 4,
) -> jax.Array:
    """For each agent, find the top-4 loudest signals from nearby agents.

    Uses direct N-vs-N distance computation masked by alive.  For 1000
    agents the ~1M distance ops are trivial on GPU.

    Args:
        positions_x: (N,) agent x positions.
        positions_y: (N,) agent y positions.
        alive: (N,) bool — only alive agents emit.
        emitted_signals: (N, 8) signal values emitted by each agent.
        signal_range: max range for hearing signals (default 30).
        max_heard: number of loudest signals to keep (default 4).

    Returns:
        received: (N, max_heard * 8) = (N, 32) — top-4 received signals
            sorted by distance (nearest first), zero-padded when fewer
            than 4 neighbours are within range.
    """
    n_agents = positions_x.shape[0]
    n_channels = emitted_signals.shape[1]  # 8

    # Pairwise distances — (N, N) via broadcasting.
    dx = positions_x[:, None] - positions_x[None, :]  # (N, N)
    dy = positions_y[:, None] - positions_y[None, :]  # (N, N)
    dist2 = dx * dx + dy * dy  # (N, N)
    dist = jnp.sqrt(dist2)

    # Attenuation: 1 / (1 + dist^2 / range^2).  Higher = louder/closer.
    range2 = signal_range * signal_range
    attenuation = 1.0 / (1.0 + dist2 / range2)  # (N, N)

    # Masks — (N, N) bool
    self_mask = jnp.eye(n_agents, dtype=jnp.bool_)            # True on diagonal
    emitter_alive = alive[None, :]                              # (1, N) broadcast
    in_range = dist <= signal_range                             # (N, N)
    valid = in_range & emitter_alive & (~self_mask)             # (N, N)

    # Zero attenuation for invalid pairs so they sort to the bottom.
    attenuation = jnp.where(valid, attenuation, 0.0)

    # For each receiver, pick the top-max_heard emitters by attenuation.
    # Negate so argsort gives descending order (highest attenuation first).
    neg_att = -attenuation  # (N, N)

    def _receive_for_one(receiver_idx):
        row = neg_att[receiver_idx]           # (N,)
        order = jnp.argsort(row)              # ascending neg → descending att
        top_idx = order[:max_heard]           # (max_heard,)

        # Gather the attenuation and signals for the top emitters.
        top_att = attenuation[receiver_idx, top_idx]       # (max_heard,)
        top_sig = emitted_signals[top_idx]                  # (max_heard, 8)

        # Attenuate the signals.
        attenuated = top_sig * top_att[:, None]             # (max_heard, 8)

        # Zero out slots that weren't actually valid.
        slot_valid = (top_att > 0.0).astype(jnp.float32)   # (max_heard,)
        attenuated = attenuated * slot_valid[:, None]

        return attenuated.reshape(-1)  # (max_heard * 8,)

    received = jax.vmap(_receive_for_one)(jnp.arange(n_agents, dtype=jnp.int32))
    return received  # (N, 32)
