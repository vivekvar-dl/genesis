"""GRU neural network brain for Genesis agents.

Each agent carries its own weight matrices. All weights are stored as
stacked tensors with shape (N, ...) so the forward pass can be vmapped
across the population in a single kernel launch.

GRU equations (per agent, per step):
    z = sigmoid(W_iz @ obs + b_iz + W_hz @ hidden + b_hz)
    r = sigmoid(W_ir @ obs + b_ir + W_hr @ hidden + b_hr)
    n = tanh(W_in @ obs + b_in + r * (W_hn @ hidden + b_hn))
    new_hidden = (1 - z) * n + z * hidden
    output = W_out @ new_hidden + b_out
"""

import jax
import jax.numpy as jnp


# ---------------------------------------------------------------------------
# Initialization
# ---------------------------------------------------------------------------

def _kaiming_uniform(key, shape):
    """Kaiming (He) uniform initialization.

    std = sqrt(2 / fan_in), then scale for uniform: limit = sqrt(3) * std.
    fan_in is shape[-1] (the input dimension of the weight matrix).
    """
    fan_in = shape[-1]
    std = jnp.sqrt(2.0 / fan_in)
    limit = jnp.sqrt(3.0) * std
    return jax.random.uniform(key, shape, minval=-limit, maxval=limit)


def init_brain_weights(key, n_agents, obs_size, hidden_size, action_size):
    """Initialize brain weights for all agents.

    Every returned array has leading dimension n_agents so that the
    population can be processed with a single vmap call.

    Weight naming convention:
        W_{i,h}{z,r,n}  -- input/hidden weights for update/reset/candidate gates
        b_{i,h}{z,r,n}  -- corresponding biases
        W_out, b_out     -- output linear layer

    Args:
        key: JAX PRNG key.
        n_agents: population size.
        obs_size: observation vector length (default 80).
        hidden_size: GRU hidden dimension (default 128).
        action_size: number of action outputs (default 15).

    Returns:
        Dict[str, jnp.ndarray] with all weight tensors.
    """
    keys = jax.random.split(key, 14)
    ki = iter(keys)

    weights = {}

    # --- GRU gate weights (3 gates: z=update, r=reset, n=candidate) ---
    for gate in ("z", "r", "n"):
        # Input weights: (N, hidden_size, obs_size)
        weights[f"W_i{gate}"] = _kaiming_uniform(
            next(ki), (n_agents, hidden_size, obs_size)
        )
        # Hidden weights: (N, hidden_size, hidden_size)
        weights[f"W_h{gate}"] = _kaiming_uniform(
            next(ki), (n_agents, hidden_size, hidden_size)
        )
        # Biases: (N, hidden_size) -- zeros by default
        weights[f"b_i{gate}"] = jnp.zeros((n_agents, hidden_size), dtype=jnp.float32)
        weights[f"b_h{gate}"] = jnp.zeros((n_agents, hidden_size), dtype=jnp.float32)

    # GRU best-practice: initialize update-gate hidden bias to +1 so that
    # at the start the network defaults to remembering (z close to 1).
    weights["b_hz"] = jnp.ones((n_agents, hidden_size), dtype=jnp.float32)

    # --- Output linear layer ---
    weights["W_out"] = _kaiming_uniform(
        next(ki), (n_agents, action_size, hidden_size)
    )
    weights["b_out"] = jnp.zeros((n_agents, action_size), dtype=jnp.float32)

    return weights


def init_hidden(n_agents, hidden_size):
    """Initialize hidden states to zeros.

    Args:
        n_agents: population size.
        hidden_size: GRU hidden dimension.

    Returns:
        (n_agents, hidden_size) float32 array of zeros.
    """
    return jnp.zeros((n_agents, hidden_size), dtype=jnp.float32)


# ---------------------------------------------------------------------------
# Forward pass (single agent)
# ---------------------------------------------------------------------------

def forward(weights, hidden, obs):
    """Single-agent GRU forward pass.

    Args:
        weights: dict of weight matrices (no batch dimension).
            Keys: W_iz, b_iz, W_hz, b_hz, W_ir, b_ir, W_hr, b_hr,
                  W_in, b_in, W_hn, b_hn, W_out, b_out
        hidden: (hidden_size,) previous hidden state.
        obs: (obs_size,) observation vector.

    Returns:
        (new_hidden, actions):
            new_hidden -- (hidden_size,)
            actions    -- (action_size,) with per-channel activations applied:
                [0]   move_force  : sigmoid [0, 1]
                [1]   turn        : tanh    [-1, 1]
                [2]   eat         : sigmoid [0, 1]
                [3]   drink       : sigmoid [0, 1]
                [4]   attack      : sigmoid [0, 1]
                [5]   mate_signal : sigmoid [0, 1]
                [6]   share_food  : sigmoid [0, 1]
                [7]   mark        : sigmoid [0, 1]
                [8-15] signal     : tanh    [-1, 1]
    """
    # Update gate
    z = jax.nn.sigmoid(
        weights["W_iz"] @ obs + weights["b_iz"]
        + weights["W_hz"] @ hidden + weights["b_hz"]
    )
    # Reset gate
    r = jax.nn.sigmoid(
        weights["W_ir"] @ obs + weights["b_ir"]
        + weights["W_hr"] @ hidden + weights["b_hr"]
    )
    # Candidate hidden state
    n = jnp.tanh(
        weights["W_in"] @ obs + weights["b_in"]
        + r * (weights["W_hn"] @ hidden + weights["b_hn"])
    )
    # New hidden state
    new_hidden = (1.0 - z) * n + z * hidden

    # Output projection
    raw = weights["W_out"] @ new_hidden + weights["b_out"]

    # Apply per-channel activations
    actions = jnp.concatenate([
        jax.nn.sigmoid(raw[0:1]),   # move_force
        jnp.tanh(raw[1:2]),         # turn
        jax.nn.sigmoid(raw[2:3]),   # eat
        jax.nn.sigmoid(raw[3:4]),   # drink
        jax.nn.sigmoid(raw[4:5]),   # attack
        jax.nn.sigmoid(raw[5:6]),   # mate_signal
        jax.nn.sigmoid(raw[6:7]),   # share_food
        jax.nn.sigmoid(raw[7:8]),   # mark
        jnp.tanh(raw[8:]),          # signal channels (8)
    ])

    return new_hidden, actions


# ---------------------------------------------------------------------------
# Batched forward pass
# ---------------------------------------------------------------------------

def batched_forward(weights, hidden, obs):
    """Batched GRU forward for all agents via jax.vmap.

    Args:
        weights: dict with (N, ...) weight arrays.
        hidden: (N, hidden_size).
        obs: (N, obs_size).

    Returns:
        (new_hidden, actions):
            new_hidden -- (N, hidden_size)
            actions    -- (N, action_size)
    """
    return jax.vmap(forward)(weights, hidden, obs)
