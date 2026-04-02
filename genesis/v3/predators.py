"""NPC predator behavior.

Predators are simpler than agents: they have positions, directions, and
home patrol centers. They chase nearby agents, flee from groups and fire.

All functions are jit-compatible (jnp, vmap, no Python control flow).
"""

import jax
import jax.numpy as jnp

from genesis.v3.objects import TORCH


def init_predators(n_predators, grid_size, key):
    """Initialize predator state arrays.

    Args:
        n_predators: number of predators.
        grid_size: world grid side length.
        key: JAX PRNG key.

    Returns:
        Dict of predator state arrays:
            pred_x, pred_y: (P,) float32 positions.
            pred_dir: (P,) float32 facing directions.
            pred_home_x, pred_home_y: (P,) float32 patrol center positions.
    """
    k1, k2, k3 = jax.random.split(key, 3)
    pos_x = jax.random.uniform(k1, (n_predators,), minval=10.0, maxval=float(grid_size - 10))
    pos_y = jax.random.uniform(k2, (n_predators,), minval=10.0, maxval=float(grid_size - 10))
    dirs = jax.random.uniform(k3, (n_predators,), minval=0.0, maxval=2.0 * jnp.pi)

    return {
        "pred_x": pos_x,
        "pred_y": pos_y,
        "pred_dir": dirs,
        "pred_home_x": pos_x.copy(),
        "pred_home_y": pos_y.copy(),
    }


def update_predators(pred_x, pred_y, pred_dir, pred_home_x, pred_home_y,
                     agent_x, agent_y, agent_alive, agent_inventory,
                     key, config):
    """Move predators and compute damage to agents.

    Behavior per predator:
        1. Check for agents within chase_range.
        2. If any: check flee conditions (group size, torch).
        3. If flee: move away from group center.
        4. If chase: move toward nearest agent at predator_speed.
        5. If no agents: random walk near home (patrol).

    Damage: agents within 2.0 of a predator take predator_damage.

    Args:
        pred_x, pred_y: (P,) predator positions.
        pred_dir: (P,) predator facing directions.
        pred_home_x, pred_home_y: (P,) patrol home positions.
        agent_x, agent_y: (N,) agent positions.
        agent_alive: (N,) bool.
        agent_inventory: (N, 3) int8.
        key: JAX PRNG key.
        config: V3Config.

    Returns:
        (new_pred_x, new_pred_y, new_pred_dir, damage_to_agents)
        damage_to_agents: (N,) float32.
    """
    p = pred_x.shape[0]
    n = agent_x.shape[0]
    gs = config.grid_size

    k1, k2 = jax.random.split(key)

    # --- Distances from each predator to each agent ---
    # (P, N)
    dx_pa = agent_x[None, :] - pred_x[:, None]  # (P, N)
    dy_pa = agent_y[None, :] - pred_y[:, None]
    dist_pa = jnp.sqrt(dx_pa ** 2 + dy_pa ** 2 + 1e-6)  # (P, N)

    # Mask: alive agents only
    alive_mask = agent_alive[None, :]  # (1, N)

    # --- Per predator: count agents in range ---
    in_range = (dist_pa < config.predator_chase_range) & alive_mask  # (P, N)
    n_in_range = jnp.sum(in_range.astype(jnp.int32), axis=1)  # (P,)

    # --- Check if any agent in range has a torch ---
    has_torch = jnp.any(agent_inventory == TORCH, axis=1)  # (N,)
    torch_in_range = jnp.any(in_range & has_torch[None, :], axis=1)  # (P,)

    # --- Flee condition: group too large or fire ---
    should_flee = ((n_in_range >= config.predator_fear_group_size) | torch_in_range) & (n_in_range > 0)

    # --- Find nearest agent per predator ---
    masked_dist = jnp.where(in_range, dist_pa, jnp.float32(1e6))  # (P, N)
    nearest_idx = jnp.argmin(masked_dist, axis=1)  # (P,)
    nearest_x = agent_x[nearest_idx]  # (P,)
    nearest_y = agent_y[nearest_idx]

    # --- Movement vectors ---
    # Chase: toward nearest agent
    chase_dx = nearest_x - pred_x
    chase_dy = nearest_y - pred_y
    chase_dist = jnp.sqrt(chase_dx ** 2 + chase_dy ** 2 + 1e-6)
    chase_ux = chase_dx / chase_dist
    chase_uy = chase_dy / chase_dist

    # Flee: away from group center of agents in range
    # Weighted center of agents in range
    in_range_f = in_range.astype(jnp.float32)  # (P, N)
    total_in_range = jnp.sum(in_range_f, axis=1, keepdims=True) + 1e-6  # (P, 1)
    group_cx = jnp.sum(in_range_f * agent_x[None, :], axis=1) / total_in_range.squeeze()
    group_cy = jnp.sum(in_range_f * agent_y[None, :], axis=1) / total_in_range.squeeze()
    flee_dx = pred_x - group_cx
    flee_dy = pred_y - group_cy
    flee_dist = jnp.sqrt(flee_dx ** 2 + flee_dy ** 2 + 1e-6)
    flee_ux = flee_dx / flee_dist
    flee_uy = flee_dy / flee_dist

    # Patrol: random walk toward home + random jitter
    home_dx = pred_home_x - pred_x
    home_dy = pred_home_y - pred_y
    home_dist = jnp.sqrt(home_dx ** 2 + home_dy ** 2 + 1e-6)
    # Bias toward home proportional to distance from home
    home_pull = jnp.clip(home_dist / config.predator_patrol_radius, 0.0, 1.0)
    rand_angles = jax.random.uniform(k1, (p,), minval=-0.5, maxval=0.5)
    new_patrol_dir = pred_dir + rand_angles
    patrol_ux = jnp.cos(new_patrol_dir) * (1.0 - home_pull) + (home_dx / home_dist) * home_pull
    patrol_uy = jnp.sin(new_patrol_dir) * (1.0 - home_pull) + (home_dy / home_dist) * home_pull

    # --- Select movement mode ---
    has_target = n_in_range > 0
    speed = config.predator_speed

    # Flee speed = speed, chase speed = speed, patrol speed = 0.5
    mx = jnp.where(should_flee, flee_ux * speed,
         jnp.where(has_target, chase_ux * speed,
                    patrol_ux * 0.5))
    my = jnp.where(should_flee, flee_uy * speed,
         jnp.where(has_target, chase_uy * speed,
                    patrol_uy * 0.5))

    new_px = jnp.clip(pred_x + mx, 0.0, jnp.float32(gs - 1))
    new_py = jnp.clip(pred_y + my, 0.0, jnp.float32(gs - 1))
    new_pdir = jnp.arctan2(my, mx)

    # --- Compute damage to agents ---
    # Distance from each agent to each predator after movement
    dx_ap = new_px[None, :] - agent_x[:, None]  # (N, P)
    dy_ap = new_py[None, :] - agent_y[:, None]
    dist_ap = jnp.sqrt(dx_ap ** 2 + dy_ap ** 2 + 1e-6)  # (N, P)

    # Agent takes damage if any predator is within attack range (2.0)
    under_attack = jnp.any(dist_ap < 2.0, axis=1)  # (N,)
    damage = jnp.where(under_attack & agent_alive, config.predator_damage, 0.0)

    return new_px, new_py, new_pdir, damage
