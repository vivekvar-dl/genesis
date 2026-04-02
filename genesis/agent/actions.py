"""Interpret raw neural-network action outputs into named world effects.

All operations are on (N,) or (N, C) JAX arrays and are jit-compatible.
"""

import jax.numpy as jnp


def interpret_actions(raw_actions, alive):
    """Parse the (N, 16) raw action tensor into named action arrays.

    Dead agents (alive == False) have all actions zeroed out so they
    exert no influence on the world.

    Args:
        raw_actions: (N, 16) float32 array from batched_forward.
            Columns already have activations applied:
                [0]   move_force  : [0, 1]
                [1]   turn        : [-1, 1]
                [2]   eat         : [0, 1]
                [3]   drink       : [0, 1]
                [4]   attack      : [0, 1]
                [5]   mate_signal : [0, 1]
                [6]   share_food  : [0, 1]
                [7]   mark        : [0, 1]
                [8-15] signal     : [-1, 1]  (8 channels)
        alive: (N,) bool mask.

    Returns:
        Dict of named action arrays:
            move_force  : (N,) [0, 1]
            turn        : (N,) [-1, 1]
            eat         : (N,) [0, 1]
            drink       : (N,) [0, 1]
            attack      : (N,) [0, 1]
            mate_signal : (N,) [0, 1]
            share_food  : (N,) [0, 1]
            mark        : (N,) [0, 1]
            signal      : (N, 8) [-1, 1]
    """
    # Mask: (N,) float for easy broadcasting; dead agents produce zeros
    mask = alive.astype(jnp.float32)

    return {
        "move_force":  raw_actions[:, 0] * mask,
        "turn":        raw_actions[:, 1] * mask,
        "eat":         raw_actions[:, 2] * mask,
        "drink":       raw_actions[:, 3] * mask,
        "attack":      raw_actions[:, 4] * mask,
        "mate_signal": raw_actions[:, 5] * mask,
        "share_food":  raw_actions[:, 6] * mask,
        "mark":        raw_actions[:, 7] * mask,
        "signal":      raw_actions[:, 8:] * mask[:, None],
    }
