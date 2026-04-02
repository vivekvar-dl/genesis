#!/usr/bin/env python3
"""Genesis Phase 2 — run simulation with evolution."""

import sys
import time
sys.path.insert(0, "/home/azureuser/genesis")

import jax
import jax.numpy as jnp

from genesis.config import SimConfig
from genesis.simulation.state import init_state
from genesis.simulation.loop import simulation_step


def main():
    config = SimConfig()
    n = config.agent.max_agents
    print(f"Genesis — {n} agents, {config.world.grid_size}x{config.world.grid_size} grid, evolution ON")
    print(f"Obs: {config.agent.obs_size}, Actions: {config.agent.action_size}, Hidden: {config.brain.hidden_size}")
    print()

    # ── Initialize ─────────────────────────────────────────────
    print("Initializing...", flush=True)
    t0 = time.time()
    state = init_state(config)
    print(f"  Init: {time.time()-t0:.1f}s")

    # ── JIT compile ────────────────────────────────────────────
    print("JIT compiling (with evolution)...", flush=True)
    t0 = time.time()
    jit_step = jax.jit(simulation_step, static_argnums=(1,))
    state = jit_step(state, config)
    jax.block_until_ready(state["step"])
    print(f"  JIT: {time.time()-t0:.1f}s")
    print()

    # ── Run ────────────────────────────────────────────────────
    total_steps = 10000
    log_every = 500
    header = (f"{'Step':>6} | {'Alive':>5} | {'Energy':>6} | {'Hydra':>6} | "
              f"{'Health':>6} | {'AvgAge':>6} | {'MaxAge':>6} | {'MaxGen':>6} | "
              f"{'AvgGen':>6} | {'Steps/s':>7}")
    print(header)
    print("-" * len(header))

    t_start = time.time()
    t_last = t_start

    for i in range(total_steps):
        state = jit_step(state, config)

        if (i + 1) % log_every == 0:
            jax.block_until_ready(state["step"])
            t_now = time.time()
            sps = log_every / (t_now - t_last)
            t_last = t_now

            alive = state["alive"]
            n_alive = int(jnp.sum(alive))
            alive_f = alive.astype(jnp.float32)

            if n_alive > 0:
                avg_e = float(jnp.sum(state["energy"] * alive_f) / n_alive)
                avg_h = float(jnp.sum(state["hydration"] * alive_f) / n_alive)
                avg_hp = float(jnp.sum(state["health"] * alive_f) / n_alive)
                avg_age = float(jnp.sum(state["age"].astype(jnp.float32) * alive_f) / n_alive)
                max_age = int(jnp.max(jnp.where(alive, state["age"], 0)))
                avg_gen = float(jnp.sum(state["generation"].astype(jnp.float32) * alive_f) / n_alive)
                max_gen = int(jnp.max(jnp.where(alive, state["generation"], 0)))
            else:
                avg_e = avg_h = avg_hp = avg_age = avg_gen = 0.0
                max_age = max_gen = 0

            step_num = int(state["step"])
            print(f"{step_num:>6} | {n_alive:>5} | {avg_e:>6.3f} | {avg_h:>6.3f} | "
                  f"{avg_hp:>6.3f} | {avg_age:>6.0f} | {max_age:>6} | {max_gen:>6} | "
                  f"{avg_gen:>6.1f} | {sps:>7.0f}")

            if n_alive == 0:
                print("\nExtinction!")
                break

    total_time = time.time() - t_start
    steps_done = int(state["step"]) - 1
    print(f"\n{steps_done} steps in {total_time:.1f}s ({steps_done/total_time:.0f} avg steps/s)")


if __name__ == "__main__":
    main()
