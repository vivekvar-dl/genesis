"""Interpret raw neural-network action outputs into named effects.

22 actions:
    [0]  move_force     sigmoid [0, 1]
    [1]  turn           tanh    [-1, 1]
    [2]  eat            sigmoid [0, 1]
    [3]  drink          sigmoid [0, 1]
    [4]  pick_up        sigmoid [0, 1]
    [5]  drop           sigmoid [0, 1]
    [6]  use_item       sigmoid [0, 1]
    [7]  craft          sigmoid [0, 1]
    [8]  build          sigmoid [0, 1]
    [9]  attack         sigmoid [0, 1]
    [10] share          sigmoid [0, 1]
    [11] mark           sigmoid [0, 1]
    [12] mate_signal    sigmoid [0, 1]
    [13-20] signal[8]   tanh    [-1, 1]
    [21] memory_write   sigmoid [0, 1]

All operations on (N,) or (N, C) JAX arrays, fully jit-compatible.
"""

import jax.numpy as jnp


def interpret_actions(raw_actions, alive):
    """Parse (N, 22) raw actions into named arrays. Dead agents get zeros.

    Args:
        raw_actions: (N, 22) float32, activations already applied.
        alive: (N,) bool.

    Returns:
        Dict of named action arrays.
    """
    mask = alive.astype(jnp.float32)

    return {
        "move_force":    raw_actions[:, 0] * mask,
        "turn":          raw_actions[:, 1] * mask,
        "eat":           raw_actions[:, 2] * mask,
        "drink":         raw_actions[:, 3] * mask,
        "pick_up":       raw_actions[:, 4] * mask,
        "drop":          raw_actions[:, 5] * mask,
        "use_item":      raw_actions[:, 6] * mask,
        "craft":         raw_actions[:, 7] * mask,
        "build":         raw_actions[:, 8] * mask,
        "attack":        raw_actions[:, 9] * mask,
        "share":         raw_actions[:, 10] * mask,
        "mark":          raw_actions[:, 11] * mask,
        "mate_signal":   raw_actions[:, 12] * mask,
        "signal":        raw_actions[:, 13:21] * mask[:, None],
        "memory_write":  raw_actions[:, 21] * mask,
    }
