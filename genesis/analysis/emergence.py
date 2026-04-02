"""Emergence detection metrics.

Measures whether agents are developing structured communication,
cooperation, and specialization — the key signals that something
interesting is happening beyond basic survival.
"""

import jax.numpy as jnp
import numpy as np


def signal_entropy(emitted_signals, alive):
    """Measure how structured the population's signals are.

    Low entropy = agents are emitting similar/predictable signals (structure).
    High entropy = noise, random signals.

    Computes per-channel entropy of the signal distribution across the
    alive population, then averages.

    Args:
        emitted_signals: (N, 8) float32, signals emitted this step.
        alive: (N,) bool.

    Returns:
        avg_entropy: float, average entropy across 8 channels.
    """
    signals = np.asarray(emitted_signals)
    alive_mask = np.asarray(alive).astype(bool)
    signals = signals[alive_mask]

    if len(signals) < 2:
        return 0.0

    n_bins = 20
    entropies = []
    for ch in range(signals.shape[1]):
        vals = signals[:, ch]
        hist, _ = np.histogram(vals, bins=n_bins, range=(-1.0, 1.0), density=True)
        hist = hist / (hist.sum() + 1e-10)
        hist = hist[hist > 0]
        entropy = -np.sum(hist * np.log2(hist + 1e-10))
        entropies.append(entropy)

    return float(np.mean(entropies))


def signal_magnitude(emitted_signals, alive):
    """Average L2 norm of emitted signals for alive agents.

    Tracks whether agents are actively signaling or staying quiet.
    """
    signals = np.asarray(emitted_signals)
    alive_mask = np.asarray(alive).astype(bool)
    signals = signals[alive_mask]

    if len(signals) == 0:
        return 0.0

    norms = np.linalg.norm(signals, axis=1)
    return float(np.mean(norms))


def signal_state_correlation(emitted_signals, energy, hydration, health,
                              positions_x, positions_y, food, alive, grid_size):
    """Mutual information proxy: correlation between signals and agent state.

    If signals carry information about the agent's state (hungry, near food,
    etc.), this correlation will be high. Random signals = low correlation.

    Computes R^2 between signal channels and state variables.

    Args:
        emitted_signals: (N, 8)
        energy, hydration, health: (N,) agent vitals
        positions_x, positions_y: (N,) positions
        food: (grid_size, grid_size) food grid
        alive: (N,) bool
        grid_size: int

    Returns:
        avg_r2: float, average R^2 across signal-state pairs.
    """
    signals = np.asarray(emitted_signals)
    alive_mask = np.asarray(alive).astype(bool)
    signals = signals[alive_mask]

    if len(signals) < 10:
        return 0.0

    e = np.asarray(energy)[alive_mask]
    h = np.asarray(hydration)[alive_mask]
    hp = np.asarray(health)[alive_mask]

    # Food at agent positions
    px = np.clip(np.asarray(positions_x)[alive_mask].astype(int), 0, grid_size - 1)
    py = np.clip(np.asarray(positions_y)[alive_mask].astype(int), 0, grid_size - 1)
    food_np = np.asarray(food)
    local_food = food_np[py, px]

    state_vars = np.stack([e, h, hp, local_food], axis=1)  # (M, 4)

    # Compute R^2 between each signal channel and each state variable
    r2_values = []
    for si in range(signals.shape[1]):
        for sj in range(state_vars.shape[1]):
            x = signals[:, si]
            y = state_vars[:, sj]
            corr = np.corrcoef(x, y)[0, 1]
            if np.isnan(corr):
                corr = 0.0
            r2_values.append(corr ** 2)

    return float(np.mean(r2_values))


def behavioral_diversity(positions_x, positions_y, energy, food_eaten,
                          emitted_signals, alive):
    """Measure behavioral diversity in the population.

    Computes a behavior descriptor for each agent and measures the
    average pairwise distance. High diversity = agents behave differently.
    Low diversity = population converged to one strategy.

    Behavior descriptor: [normalized_x, normalized_y, energy, food_eaten_norm,
                          signal_magnitude]

    Returns:
        diversity: float, average pairwise L2 distance in behavior space.
    """
    alive_mask = np.asarray(alive).astype(bool)
    n = int(np.sum(alive_mask))
    if n < 2:
        return 0.0

    px = np.asarray(positions_x)[alive_mask]
    py = np.asarray(positions_y)[alive_mask]
    e = np.asarray(energy)[alive_mask]
    fe = np.asarray(food_eaten)[alive_mask]
    sigs = np.asarray(emitted_signals)[alive_mask]
    sig_mag = np.linalg.norm(sigs, axis=1)

    # Normalize everything to [0, 1]
    def norm(x):
        r = x.max() - x.min()
        if r < 1e-8:
            return np.zeros_like(x)
        return (x - x.min()) / r

    desc = np.stack([norm(px), norm(py), norm(e), norm(fe), norm(sig_mag)], axis=1)

    # Sample pairwise distances (full N^2 is too expensive for large N)
    max_pairs = min(5000, n * (n - 1) // 2)
    rng = np.random.default_rng(42)
    idx_a = rng.integers(0, n, size=max_pairs)
    idx_b = rng.integers(0, n, size=max_pairs)
    diffs = desc[idx_a] - desc[idx_b]
    dists = np.linalg.norm(diffs, axis=1)

    return float(np.mean(dists))


def spatial_clustering(positions_x, positions_y, alive, grid_size, n_bins=16):
    """Measure how clustered agents are spatially.

    Returns a clustering score: ratio of actual clustering to uniform.
    Score > 1 means agents are clustered. Score = 1 means uniform.

    Uses chi-squared statistic of agent density histogram.
    """
    alive_mask = np.asarray(alive).astype(bool)
    px = np.asarray(positions_x)[alive_mask]
    py = np.asarray(positions_y)[alive_mask]
    n = len(px)

    if n < 2:
        return 1.0

    hist, _, _ = np.histogram2d(px, py, bins=n_bins, range=[[0, grid_size], [0, grid_size]])
    expected = n / (n_bins * n_bins)
    if expected < 0.01:
        return 1.0

    chi2 = np.sum((hist - expected) ** 2 / expected)
    # Normalize by degrees of freedom
    dof = n_bins * n_bins - 1
    return float(chi2 / dof)


def compute_all_metrics(state, config):
    """Compute all emergence metrics from the current state.

    Returns a dict of metric name -> float value.
    """
    gs = config.world.grid_size
    alive = state["alive"]

    return {
        "signal_entropy": signal_entropy(state["emitted_signals"], alive),
        "signal_magnitude": signal_magnitude(state["emitted_signals"], alive),
        "signal_state_r2": signal_state_correlation(
            state["emitted_signals"], state["energy"], state["hydration"],
            state["health"], state["position_x"], state["position_y"],
            state["food"], alive, gs,
        ),
        "behavioral_diversity": behavioral_diversity(
            state["position_x"], state["position_y"], state["energy"],
            state["food_eaten"], state["emitted_signals"], alive,
        ),
        "spatial_clustering": spatial_clustering(
            state["position_x"], state["position_y"], alive, gs,
        ),
    }
