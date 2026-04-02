"""Hybrid brain: perception encoder + social attention + GRU + working memory.

Architecture per agent:
    Observation (obs_size) ->
        1. Perception Encoder: 2-layer MLP -> perception (64)
        2. Social Attention: attend to 4 received signals -> social_context (32)
        3. Memory Read: attend to 4 memory slots -> memory_read (32)
        4. Core GRU: concat(perception, social_context, memory_read) -> hidden (128)
        5. Action Head: Linear(hidden + memory_read) -> actions (22)
        6. Memory Write: gated write to one memory slot

All weights stored as (N, ...) stacked tensors for vmap.
All functions are jit-compatible.
"""

import jax
import jax.numpy as jnp


def _kaiming_uniform(key, shape):
    """Kaiming (He) uniform initialization."""
    fan_in = shape[-1]
    std = jnp.sqrt(2.0 / fan_in)
    limit = jnp.sqrt(3.0) * std
    return jax.random.uniform(key, shape, minval=-limit, maxval=limit)


def init_brain_weights(key, n_agents, config):
    """Initialize all brain module weights for the population.

    Returns dict of (N, ...) weight arrays with keys prefixed by module:
        enc/  -- perception encoder
        soc/  -- social attention
        mem/  -- memory read/write
        gru/  -- GRU gates
        act/  -- action head

    Args:
        key: JAX PRNG key.
        n_agents: int, population size.
        config: V3Config.

    Returns:
        Dict[str, jnp.ndarray].
    """
    obs = config.obs_size
    pd = config.perception_dim   # 64
    sd = config.social_dim       # 32
    md = config.memory_dim       # 32
    ms = config.memory_slots     # 4
    hs = config.hidden_size      # 128
    act_size = config.action_size  # 22
    sc = config.num_signal_channels  # 8

    keys = jax.random.split(key, 30)
    ki = iter(keys)

    w = {}

    # --- Perception Encoder (2-layer MLP) ---
    # Linear(obs_size, 64) -> ReLU -> Linear(64, 64) -> ReLU
    w["enc/W1"] = _kaiming_uniform(next(ki), (n_agents, pd, obs))
    w["enc/b1"] = jnp.zeros((n_agents, pd), dtype=jnp.float32)
    w["enc/W2"] = _kaiming_uniform(next(ki), (n_agents, pd, pd))
    w["enc/b2"] = jnp.zeros((n_agents, pd), dtype=jnp.float32)

    # --- Social Attention ---
    # Query: Linear(64, 32)
    w["soc/Wq"] = _kaiming_uniform(next(ki), (n_agents, sd, pd))
    w["soc/bq"] = jnp.zeros((n_agents, sd), dtype=jnp.float32)
    # Key: Linear(8, 32) -- per signal
    w["soc/Wk"] = _kaiming_uniform(next(ki), (n_agents, sd, sc))
    w["soc/bk"] = jnp.zeros((n_agents, sd), dtype=jnp.float32)

    # --- Memory Read ---
    # Query: Linear(64, 32)
    w["mem/Wq_read"] = _kaiming_uniform(next(ki), (n_agents, md, pd))
    w["mem/bq_read"] = jnp.zeros((n_agents, md), dtype=jnp.float32)

    # --- Core GRU ---
    # Input size = perception(64) + social(32) + memory_read(32) = 128
    gru_in = pd + sd + md
    for gate in ("z", "r", "n"):
        w[f"gru/W_i{gate}"] = _kaiming_uniform(next(ki), (n_agents, hs, gru_in))
        w[f"gru/W_h{gate}"] = _kaiming_uniform(next(ki), (n_agents, hs, hs))
        w[f"gru/b_i{gate}"] = jnp.zeros((n_agents, hs), dtype=jnp.float32)
        w[f"gru/b_h{gate}"] = jnp.zeros((n_agents, hs), dtype=jnp.float32)
    # Update gate bias +1 to default to remembering
    w["gru/b_hz"] = jnp.ones((n_agents, hs), dtype=jnp.float32)

    # --- Action Head ---
    # Input = hidden(128) + memory_read(32) = 160
    act_in = hs + md
    w["act/W"] = _kaiming_uniform(next(ki), (n_agents, act_size, act_in))
    w["act/b"] = jnp.zeros((n_agents, act_size), dtype=jnp.float32)

    # --- Memory Write ---
    # Write value: Linear(128, 32)
    w["mem/W_write_val"] = _kaiming_uniform(next(ki), (n_agents, md, hs))
    w["mem/b_write_val"] = jnp.zeros((n_agents, md), dtype=jnp.float32)
    # Write address query: Linear(128, 32)
    w["mem/W_write_addr"] = _kaiming_uniform(next(ki), (n_agents, md, hs))
    w["mem/b_write_addr"] = jnp.zeros((n_agents, md), dtype=jnp.float32)

    return w


def init_hidden(n_agents, config):
    """Initialize GRU hidden state and working memory.

    Args:
        n_agents: int.
        config: V3Config.

    Returns:
        Dict with:
            gru_hidden: (N, hidden_size) float32.
            memory: (N, memory_slots, memory_dim) float32.
    """
    return {
        "gru_hidden": jnp.zeros((n_agents, config.hidden_size), dtype=jnp.float32),
        "memory": jnp.zeros(
            (n_agents, config.memory_slots, config.memory_dim), dtype=jnp.float32
        ),
    }


def forward(weights, gru_hidden, memory, obs, received_signals, config):
    """Single-agent forward pass through all brain modules.

    Args:
        weights: dict of weight matrices (no batch dim).
        gru_hidden: (hidden_size,) GRU hidden state.
        memory: (memory_slots, memory_dim) working memory.
        obs: (obs_size,) observation vector.
        received_signals: (max_heard * num_signal_channels,) = (32,).
        config: V3Config (static).

    Returns:
        (new_gru_hidden, new_memory, actions):
            new_gru_hidden: (hidden_size,)
            new_memory: (memory_slots, memory_dim)
            actions: (action_size,)
    """
    sc = config.num_signal_channels  # 8
    mh = config.max_heard            # 4
    ms = config.memory_slots         # 4
    md = config.memory_dim           # 32
    sd = config.social_dim           # 32

    # ===== 1. Perception Encoder =====
    h1 = jax.nn.relu(weights["enc/W1"] @ obs + weights["enc/b1"])
    perception = jax.nn.relu(weights["enc/W2"] @ h1 + weights["enc/b2"])  # (64,)

    # ===== 2. Social Attention =====
    # Query from perception
    query_soc = weights["soc/Wq"] @ perception + weights["soc/bq"]  # (32,)

    # Keys from each of 4 received signals
    signals = received_signals.reshape(mh, sc)  # (4, 8)
    # Keys: (4, 32) = signals (4, 8) @ Wk.T (8, 32)
    keys_soc = signals @ weights["soc/Wk"].T + weights["soc/bk"]  # (4, 32)

    # Attention: softmax(Q @ K.T / sqrt(d))
    attn_logits = keys_soc @ query_soc / jnp.sqrt(jnp.float32(sd))  # (4,)
    attn_weights = jax.nn.softmax(attn_logits)  # (4,)

    # Values = signals themselves, padded/projected to 32 dim
    # Use raw signals as values, tiled to match social_dim
    # signals is (4, 8), we tile to (4, 32) by repeating 4x
    values_soc = jnp.tile(signals, (1, sd // sc))  # (4, 32)
    social_context = attn_weights @ values_soc  # (32,)

    # ===== 3. Memory Read =====
    query_mem = weights["mem/Wq_read"] @ perception + weights["mem/bq_read"]  # (32,)
    # memory: (4, 32)
    mem_logits = memory @ query_mem / jnp.sqrt(jnp.float32(md))  # (4,)
    mem_weights = jax.nn.softmax(mem_logits)  # (4,)
    memory_read = mem_weights @ memory  # (32,)

    # ===== 4. Core GRU =====
    gru_input = jnp.concatenate([perception, social_context, memory_read])  # (128,)

    z = jax.nn.sigmoid(
        weights["gru/W_iz"] @ gru_input + weights["gru/b_iz"]
        + weights["gru/W_hz"] @ gru_hidden + weights["gru/b_hz"]
    )
    r = jax.nn.sigmoid(
        weights["gru/W_ir"] @ gru_input + weights["gru/b_ir"]
        + weights["gru/W_hr"] @ gru_hidden + weights["gru/b_hr"]
    )
    n = jnp.tanh(
        weights["gru/W_in"] @ gru_input + weights["gru/b_in"]
        + r * (weights["gru/W_hn"] @ gru_hidden + weights["gru/b_hn"])
    )
    new_gru_hidden = (1.0 - z) * n + z * gru_hidden

    # ===== 5. Action Head =====
    act_input = jnp.concatenate([new_gru_hidden, memory_read])  # (160,)
    raw = weights["act/W"] @ act_input + weights["act/b"]  # (22,)

    # Per-action activations:
    #  [0]    move_force  : sigmoid
    #  [1]    turn        : tanh
    #  [2-11] sigmoid     : eat, drink, pickup, drop, use, craft, build, attack, share, mark
    #  [12]   mate_signal : sigmoid
    #  [13-20] signal[8]  : tanh
    #  [21]   memory_write_gate : sigmoid
    actions = jnp.concatenate([
        jax.nn.sigmoid(raw[0:1]),    # move_force
        jnp.tanh(raw[1:2]),          # turn
        jax.nn.sigmoid(raw[2:12]),   # eat, drink, pickup, drop, use, craft, build, attack, share, mark
        jax.nn.sigmoid(raw[12:13]),  # mate_signal
        jnp.tanh(raw[13:21]),        # signal channels
        jax.nn.sigmoid(raw[21:22]),  # memory_write_gate
    ])

    # ===== 6. Memory Write =====
    write_val = jnp.tanh(
        weights["mem/W_write_val"] @ new_gru_hidden + weights["mem/b_write_val"]
    )  # (32,)

    write_addr_query = weights["mem/W_write_addr"] @ new_gru_hidden + weights["mem/b_write_addr"]  # (32,)
    addr_logits = memory @ write_addr_query / jnp.sqrt(jnp.float32(md))  # (4,)
    addr_weights = jax.nn.softmax(addr_logits)  # (4,)

    write_gate = actions[21]  # scalar in [0, 1]

    # Gated write: new_memory[i] = gate * addr_w[i] * write_val + (1 - gate * addr_w[i]) * memory[i]
    gate_per_slot = write_gate * addr_weights  # (4,)
    new_memory = gate_per_slot[:, None] * write_val[None, :] + (1.0 - gate_per_slot[:, None]) * memory

    return new_gru_hidden, new_memory, actions


def batched_forward(weights, gru_hidden, memory, obs, received_signals, config):
    """Batched forward pass for all agents via jax.vmap.

    Args:
        weights: dict with (N, ...) weight arrays.
        gru_hidden: (N, hidden_size).
        memory: (N, memory_slots, memory_dim).
        obs: (N, obs_size).
        received_signals: (N, 32).
        config: V3Config (static, not vmapped).

    Returns:
        (new_gru_hidden, new_memory, actions):
            new_gru_hidden: (N, hidden_size)
            new_memory: (N, memory_slots, memory_dim)
            actions: (N, action_size)
    """
    _forward = lambda w, gh, m, o, rs: forward(w, gh, m, o, rs, config)
    return jax.vmap(_forward)(weights, gru_hidden, memory, obs, received_signals)
