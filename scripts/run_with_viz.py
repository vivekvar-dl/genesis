#!/usr/bin/env python3
"""Run simulation for N steps, save visualization frames every K steps.

Runs 10000 steps of the Genesis simulation with evolution enabled.
Every 500 steps:
  - Saves a dashboard frame to viz_output/frame_XXXXX.png
  - Saves a zoom view centered on the densest agent cluster to viz_output/zoom_XXXXX.png
Collects metrics_history so the dashboard evolution curves build up over time.
"""

import os
import sys
import time

sys.path.insert(0, "/home/azureuser/genesis")

import jax
import jax.numpy as jnp
import numpy as np

from genesis.config import SimConfig
from genesis.simulation.state import init_state
from genesis.simulation.loop import simulation_step
from genesis.visualization.renderer import render_dashboard, render_zoom


# ── Configuration ─────────────────────────────────────────────────
TOTAL_STEPS = 10000
VIZ_INTERVAL = 500
LOG_INTERVAL = 500
OUTPUT_DIR = "/home/azureuser/genesis/viz_output"
ZOOM_RADIUS = 50


def find_densest_cluster(state, config, search_radius=30):
    """Find the (x, y) center of the densest agent cluster.

    Bins alive agents into a coarse grid and returns the center of the
    bin with the most agents.
    """
    alive = np.asarray(state['alive']).astype(bool)
    px = np.asarray(state['position_x'])[alive]
    py = np.asarray(state['position_y'])[alive]

    if len(px) == 0:
        gs = config.world.grid_size
        return gs // 2, gs // 2

    gs = config.world.grid_size
    bin_size = max(search_radius, 1)
    n_bins = max(gs // bin_size, 1)

    hist, xedges, yedges = np.histogram2d(
        px, py, bins=n_bins, range=[[0, gs], [0, gs]]
    )

    # Find the bin with max count
    peak = np.unravel_index(np.argmax(hist), hist.shape)
    cx = (xedges[peak[0]] + xedges[peak[0] + 1]) / 2.0
    cy = (yedges[peak[1]] + yedges[peak[1] + 1]) / 2.0

    return float(cx), float(cy)


def collect_metrics(state):
    """Extract scalar metrics from the current state."""
    alive = np.asarray(state['alive']).astype(bool)
    n_alive = int(np.sum(alive))
    alive_f = alive.astype(np.float32)

    if n_alive > 0:
        energy = np.asarray(state['energy'])
        hydration = np.asarray(state['hydration'])
        health = np.asarray(state['health'])
        age = np.asarray(state['age']).astype(np.float32)
        generation = np.asarray(state['generation']).astype(np.float32)

        avg_energy = float(np.sum(energy * alive_f) / n_alive)
        avg_hydration = float(np.sum(hydration * alive_f) / n_alive)
        avg_health = float(np.sum(health * alive_f) / n_alive)
        avg_age = float(np.sum(age * alive_f) / n_alive)
        avg_gen = float(np.sum(generation * alive_f) / n_alive)
    else:
        avg_energy = avg_hydration = avg_health = avg_age = avg_gen = 0.0

    return {
        'step': int(np.asarray(state['step'])),
        'alive': n_alive,
        'avg_energy': avg_energy,
        'avg_hydration': avg_hydration,
        'avg_health': avg_health,
        'avg_age': avg_age,
        'avg_gen': avg_gen,
    }


def main():
    config = SimConfig()
    n = config.agent.max_agents
    gs = config.world.grid_size

    print(f"Genesis + Visualization")
    print(f"  {n} agents, {gs}x{gs} grid, evolution ON")
    print(f"  {TOTAL_STEPS} steps, viz every {VIZ_INTERVAL} steps")
    print(f"  Output: {OUTPUT_DIR}/")
    print()

    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ── Initialize ────────────────────────────────────────────────
    print("Initializing...", flush=True)
    t0 = time.time()
    state = init_state(config)
    print(f"  Init: {time.time()-t0:.1f}s")

    # ── JIT compile ───────────────────────────────────────────────
    print("JIT compiling (with evolution)...", flush=True)
    t0 = time.time()
    jit_step = jax.jit(simulation_step, static_argnums=(1,))
    state = jit_step(state, config)
    jax.block_until_ready(state["step"])
    print(f"  JIT: {time.time()-t0:.1f}s")
    print()

    # ── Collect initial metrics ───────────────────────────────────
    metrics_history = []
    metrics_history.append(collect_metrics(state))

    # ── Print header ──────────────────────────────────────────────
    header = (f"{'Step':>6} | {'Alive':>5} | {'Energy':>6} | {'Hydra':>6} | "
              f"{'Health':>6} | {'AvgAge':>6} | {'MaxGen':>6} | "
              f"{'AvgGen':>6} | {'Steps/s':>7} | {'Viz':>3}")
    print(header)
    print("-" * len(header))

    # ── Run loop ──────────────────────────────────────────────────
    t_start = time.time()
    t_last = t_start
    frames_saved = []

    for i in range(TOTAL_STEPS):
        state = jit_step(state, config)

        step_num = i + 2  # step 1 was the JIT warmup, so actual step = i + 2

        if (i + 1) % LOG_INTERVAL == 0:
            jax.block_until_ready(state["step"])
            t_now = time.time()
            sps = LOG_INTERVAL / (t_now - t_last)
            t_last = t_now

            # Collect metrics
            m = collect_metrics(state)
            metrics_history.append(m)

            actual_step = m['step']

            # Compute extra stats for console
            alive_mask = np.asarray(state['alive']).astype(bool)
            max_gen = int(np.max(np.where(alive_mask,
                                          np.asarray(state['generation']), 0))) if m['alive'] > 0 else 0

            viz_flag = ''

            # Save visualization if this is a viz interval
            if (i + 1) % VIZ_INTERVAL == 0:
                frame_path = os.path.join(OUTPUT_DIR, f"frame_{actual_step:05d}.png")
                render_dashboard(state, config, frame_path,
                                 metrics_history=metrics_history, step=actual_step)

                # Find densest cluster and save zoom
                cx, cy = find_densest_cluster(state, config)
                zoom_path = os.path.join(OUTPUT_DIR, f"zoom_{actual_step:05d}.png")
                render_zoom(state, config, zoom_path,
                            center_x=cx, center_y=cy, radius=ZOOM_RADIUS,
                            step=actual_step)

                frames_saved.append((frame_path, zoom_path))
                viz_flag = ' *'

            print(f"{actual_step:>6} | {m['alive']:>5} | {m['avg_energy']:>6.3f} | "
                  f"{m['avg_hydration']:>6.3f} | {m['avg_health']:>6.3f} | "
                  f"{m['avg_age']:>6.0f} | {max_gen:>6} | "
                  f"{m['avg_gen']:>6.1f} | {sps:>7.0f} |{viz_flag}")

            if m['alive'] == 0:
                print("\nExtinction!")
                break

    total_time = time.time() - t_start
    actual_steps = int(np.asarray(state['step']))

    # ── Summary ───────────────────────────────────────────────────
    print()
    print("=" * 60)
    print(f"Simulation complete: {actual_steps} steps in {total_time:.1f}s "
          f"({actual_steps/total_time:.0f} avg steps/s)")
    print()
    print(f"Visualization frames saved to: {OUTPUT_DIR}/")
    print(f"  Dashboard frames: {len(frames_saved)}")
    print(f"  Zoom frames:      {len(frames_saved)}")
    if frames_saved:
        print()
        print("  Dashboard files:")
        for frame_path, _ in frames_saved:
            print(f"    {frame_path}")
        print("  Zoom files:")
        for _, zoom_path in frames_saved:
            print(f"    {zoom_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
