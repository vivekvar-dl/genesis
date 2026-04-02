"""Spatial hashing for fast neighbor queries.

Divides the world into coarse cells and maintains a fixed-size list
of agent indices per cell. Fully JAX / jit-compatible.
"""

import jax
import jax.numpy as jnp

MAX_PER_CELL = 32  # max agents tracked per spatial cell


def build_spatial_hash(
    positions_x: jax.Array,
    positions_y: jax.Array,
    alive: jax.Array,
    grid_size: int,
    cell_size: int = 16,
) -> tuple[jax.Array, jax.Array]:
    """Build a spatial hash from agent positions.

    Args:
        positions_x: (N,) float32.
        positions_y: (N,) float32.
        alive: (N,) bool.
        grid_size: World grid side length.
        cell_size: Side length of each spatial cell (default 16).

    Returns:
        cell_agents: (n_cells_y, n_cells_x, MAX_PER_CELL) int32
                     Agent indices stored per cell. Unused slots = -1.
        cell_counts: (n_cells_y, n_cells_x) int32
                     Number of agents in each cell.
    """
    n_cells = (grid_size + cell_size - 1) // cell_size
    n_agents = positions_x.shape[0]

    # Cell indices for each agent.
    cx = jnp.clip((positions_x / cell_size).astype(jnp.int32), 0, n_cells - 1)
    cy = jnp.clip((positions_y / cell_size).astype(jnp.int32), 0, n_cells - 1)

    # Flat cell index.
    flat_cell = cy * n_cells + cx  # (N,)

    # We use a scatter approach: for each cell, find agents belonging to it.
    # First count how many agents per cell.
    cell_counts_flat = jnp.zeros(n_cells * n_cells, dtype=jnp.int32)
    valid = alive  # only count alive agents
    # Add 1 for each alive agent at its cell.
    cell_counts_flat = cell_counts_flat.at[flat_cell].add(valid.astype(jnp.int32))

    cell_counts = cell_counts_flat.reshape(n_cells, n_cells)

    # Build cell_agents using a scan over agents.
    # For each agent, atomically claim a slot in its cell.
    # We'll use a sequential scan (lax.scan) which is jit-friendly.
    init_agents = jnp.full((n_cells * n_cells, MAX_PER_CELL), -1, dtype=jnp.int32)
    init_counts = jnp.zeros(n_cells * n_cells, dtype=jnp.int32)

    def _insert_agent(carry, agent_idx):
        agents_flat, counts_flat = carry
        cell = flat_cell[agent_idx]
        is_alive = alive[agent_idx]
        slot = counts_flat[cell]
        can_insert = is_alive & (slot < MAX_PER_CELL)
        agents_flat = jnp.where(
            can_insert,
            agents_flat.at[cell, slot].set(agent_idx),
            agents_flat,
        )
        counts_flat = jnp.where(
            can_insert,
            counts_flat.at[cell].add(1),
            counts_flat,
        )
        return (agents_flat, counts_flat), None

    (cell_agents_flat, _), _ = jax.lax.scan(
        _insert_agent,
        (init_agents, init_counts),
        jnp.arange(n_agents, dtype=jnp.int32),
    )

    cell_agents = cell_agents_flat.reshape(n_cells, n_cells, MAX_PER_CELL)
    return cell_agents, cell_counts


def query_neighbors(
    agent_idx: jax.Array,
    positions_x: jax.Array,
    positions_y: jax.Array,
    cell_agents: jax.Array,
    cell_counts: jax.Array,
    cell_size: int,
    radius: float,
    max_neighbors: int = 32,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Find agents within *radius* of a given agent.

    Checks the 3x3 block of spatial cells around the query agent.

    Args:
        agent_idx: scalar int32 — index of the query agent.
        positions_x: (N,) float32.
        positions_y: (N,) float32.
        cell_agents: (n_cells_y, n_cells_x, MAX_PER_CELL) int32.
        cell_counts: (n_cells_y, n_cells_x) int32.
        cell_size: int, spatial cell side length.
        radius: float, search radius.
        max_neighbors: int, maximum neighbors to return.

    Returns:
        neighbor_ids: (max_neighbors,) int32, -1 for empty slots.
        neighbor_dists: (max_neighbors,) float32, large value for empty.
        n_neighbors: scalar int32.
    """
    n_cells = cell_counts.shape[0]
    ax = positions_x[agent_idx]
    ay = positions_y[agent_idx]

    ccx = jnp.clip((ax / cell_size).astype(jnp.int32), 0, n_cells - 1)
    ccy = jnp.clip((ay / cell_size).astype(jnp.int32), 0, n_cells - 1)

    # Gather candidate agent ids from 3x3 neighborhood of cells.
    # Offsets: -1, 0, +1 in each dimension → 9 cells.
    offsets = jnp.array([-1, 0, 1], dtype=jnp.int32)
    # Build all 9 (dy, dx) pairs.
    oy = jnp.repeat(offsets, 3)  # [-1,-1,-1, 0,0,0, 1,1,1]
    ox = jnp.tile(offsets, 3)    # [-1,0,1, -1,0,1, -1,0,1]

    ny = jnp.clip(ccy + oy, 0, n_cells - 1)  # (9,)
    nx = jnp.clip(ccx + ox, 0, n_cells - 1)  # (9,)

    # Gather agents from these 9 cells → (9, MAX_PER_CELL).
    candidates = cell_agents[ny, nx, :]  # (9, MAX_PER_CELL)
    candidates = candidates.reshape(-1)  # (9 * MAX_PER_CELL,)

    # Compute distances.
    valid = candidates >= 0
    # Use safe indexing (clamp negatives to 0, filter later).
    safe_idx = jnp.clip(candidates, 0, positions_x.shape[0] - 1)
    dx = positions_x[safe_idx] - ax
    dy = positions_y[safe_idx] - ay
    dist = jnp.sqrt(dx * dx + dy * dy)

    # Mask out invalid, self, and out-of-radius.
    is_self = (candidates == agent_idx)
    mask = valid & (~is_self) & (dist <= radius)
    dist = jnp.where(mask, dist, 1e9)

    # Sort by distance and take top-k.
    order = jnp.argsort(dist)
    sorted_ids = candidates[order][:max_neighbors]
    sorted_dists = dist[order][:max_neighbors]

    neighbor_ids = jnp.where(sorted_dists < 1e8, sorted_ids, -1)
    neighbor_dists = sorted_dists
    n_neighbors = jnp.sum(sorted_dists < 1e8).astype(jnp.int32)

    return neighbor_ids, neighbor_dists, n_neighbors
