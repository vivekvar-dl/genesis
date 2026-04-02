#!/usr/bin/env python3
"""Genesis Long Run — 500K steps, fully documented.

Saves:
  - metrics.csv:         all stats every 1000 steps
  - emergence.csv:       emergence metrics every 5000 steps
  - viz_output/:         dashboard + zoom PNGs every 10000 steps
  - checkpoints/:        full simulation state every 50000 steps
  - run_log.txt:         human-readable log of the run
  - summary.txt:         final summary report
"""

import os
import sys
import time
import csv
import json
import datetime

sys.path.insert(0, "/home/azureuser/genesis")

import jax
import jax.numpy as jnp
import numpy as np

from genesis.config import SimConfig
from genesis.simulation.state import init_state, get_brain_weights
from genesis.simulation.loop import simulation_step
from genesis.visualization.renderer import render_dashboard, render_zoom
from genesis.analysis.emergence import compute_all_metrics

# ── Configuration ──────────────────────────────────────────────
TOTAL_STEPS = 5_000_000
METRICS_INTERVAL = 1_000
EMERGENCE_INTERVAL = 5_000
VIZ_INTERVAL = 10_000
CHECKPOINT_INTERVAL = 50_000
CONSOLE_INTERVAL = 5_000

RUN_DIR = "/home/azureuser/genesis/runs"
RUN_NAME = datetime.datetime.now().strftime("run_%Y%m%d_%H%M%S")
OUTPUT_DIR = os.path.join(RUN_DIR, RUN_NAME)
VIZ_DIR = os.path.join(OUTPUT_DIR, "viz")
CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, "checkpoints")


def log(msg, log_file=None):
    ts = datetime.datetime.now().strftime("%H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    if log_file:
        log_file.write(line + "\n")
        log_file.flush()


def collect_metrics(state):
    alive = np.asarray(state["alive"]).astype(bool)
    n_alive = int(np.sum(alive))
    af = alive.astype(np.float32)

    if n_alive == 0:
        return {"step": int(np.asarray(state["step"])), "alive": 0,
                "avg_energy": 0, "avg_hydration": 0, "avg_health": 0,
                "avg_age": 0, "max_age": 0, "avg_gen": 0, "max_gen": 0,
                "avg_food_eaten": 0, "avg_mutation_sigma": 0,
                "marker_cells": 0, "death_traces": 0,
                "avg_body_speed": 0, "avg_body_vision": 0,
                "avg_body_efficiency": 0, "avg_body_signal_range": 0}

    energy = np.asarray(state["energy"])
    hydration = np.asarray(state["hydration"])
    health = np.asarray(state["health"])
    age = np.asarray(state["age"]).astype(np.float32)
    gen = np.asarray(state["generation"]).astype(np.float32)
    food_eaten = np.asarray(state["food_eaten"])
    sigma = np.asarray(state["mutation_sigma"])

    return {
        "step": int(np.asarray(state["step"])),
        "alive": n_alive,
        "avg_energy": float(np.sum(energy * af) / n_alive),
        "avg_hydration": float(np.sum(hydration * af) / n_alive),
        "avg_health": float(np.sum(health * af) / n_alive),
        "avg_age": float(np.sum(age * af) / n_alive),
        "max_age": int(np.max(np.where(alive, np.asarray(state["age"]), 0))),
        "avg_gen": float(np.sum(gen * af) / n_alive),
        "max_gen": int(np.max(np.where(alive, np.asarray(state["generation"]), 0))),
        "avg_food_eaten": float(np.sum(food_eaten * af) / n_alive),
        "avg_mutation_sigma": float(np.sum(sigma * af) / n_alive),
        "marker_cells": int(np.sum(np.asarray(state["marker_intensity"]) > 0.01)),
        "death_traces": float(np.sum(np.asarray(state["death_grid"]))),
        "avg_body_speed": float(np.sum(np.asarray(state["body_speed_mult"]) * af) / n_alive),
        "avg_body_vision": float(np.sum(np.asarray(state["body_vision_range"]) * af) / n_alive),
        "avg_body_efficiency": float(np.sum(np.asarray(state["body_energy_efficiency"]) * af) / n_alive),
        "avg_body_signal_range": float(np.sum(np.asarray(state["body_signal_range"]) * af) / n_alive),
    }


def find_densest_cluster(state, config):
    alive = np.asarray(state["alive"]).astype(bool)
    px = np.asarray(state["position_x"])[alive]
    py = np.asarray(state["position_y"])[alive]
    if len(px) == 0:
        gs = config.world.grid_size
        return gs // 2, gs // 2
    gs = config.world.grid_size
    hist, xe, ye = np.histogram2d(px, py, bins=16, range=[[0, gs], [0, gs]])
    peak = np.unravel_index(np.argmax(hist), hist.shape)
    return float((xe[peak[0]] + xe[peak[0]+1]) / 2), float((ye[peak[1]] + ye[peak[1]+1]) / 2)


def save_checkpoint(state, path):
    """Save full state as numpy arrays."""
    os.makedirs(path, exist_ok=True)
    for k, v in state.items():
        arr = np.asarray(v)
        np.save(os.path.join(path, f"{k.replace('/', '__')}.npy"), arr)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(VIZ_DIR, exist_ok=True)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    log_file = open(os.path.join(OUTPUT_DIR, "run_log.txt"), "w")
    config = SimConfig()

    # Save config
    config_dict = {
        "world": {k: v for k, v in config.world.__dict__.items()},
        "agent": {k: v for k, v in config.agent.__dict__.items()},
        "brain": {k: v for k, v in config.brain.__dict__.items()},
        "evolution": {k: v for k, v in config.evolution.__dict__.items()},
        "seed": config.seed,
        "total_steps": TOTAL_STEPS,
    }
    with open(os.path.join(OUTPUT_DIR, "config.json"), "w") as f:
        json.dump(config_dict, f, indent=2, default=str)

    log(f"Genesis Long Run: {RUN_NAME}", log_file)
    log(f"  {config.agent.max_agents} agents, {config.world.grid_size}x{config.world.grid_size} grid", log_file)
    log(f"  {TOTAL_STEPS} steps planned", log_file)
    log(f"  Output: {OUTPUT_DIR}", log_file)
    log("", log_file)

    # ── Initialize ────────────────────────────────────────────
    log("Initializing...", log_file)
    t0 = time.time()
    state = init_state(config)
    log(f"  Init: {time.time()-t0:.1f}s", log_file)

    # ── JIT compile ───────────────────────────────────────────
    log("JIT compiling...", log_file)
    t0 = time.time()
    jit_step = jax.jit(simulation_step, static_argnums=(1,))
    state = jit_step(state, config)
    jax.block_until_ready(state["step"])
    log(f"  JIT: {time.time()-t0:.1f}s", log_file)
    log("", log_file)

    # ── CSV files ─────────────────────────────────────────────
    metrics_path = os.path.join(OUTPUT_DIR, "metrics.csv")
    emergence_path = os.path.join(OUTPUT_DIR, "emergence.csv")

    metrics_fields = ["step", "alive", "avg_energy", "avg_hydration", "avg_health",
                      "avg_age", "max_age", "avg_gen", "max_gen",
                      "avg_food_eaten", "avg_mutation_sigma",
                      "marker_cells", "death_traces",
                      "avg_body_speed", "avg_body_vision",
                      "avg_body_efficiency", "avg_body_signal_range"]
    emergence_fields = ["step", "signal_entropy", "signal_magnitude",
                        "signal_state_r2", "behavioral_diversity", "spatial_clustering"]

    metrics_csv = open(metrics_path, "w", newline="")
    metrics_writer = csv.DictWriter(metrics_csv, fieldnames=metrics_fields)
    metrics_writer.writeheader()

    emergence_csv = open(emergence_path, "w", newline="")
    emergence_writer = csv.DictWriter(emergence_csv, fieldnames=emergence_fields)
    emergence_writer.writeheader()

    # ── Run ───────────────────────────────────────────────────
    metrics_history = []  # for dashboard plots
    t_start = time.time()
    t_last = t_start

    header = (f"{'Step':>7} | {'Alive':>5} | {'Energy':>6} | {'Hydra':>6} | "
              f"{'Health':>6} | {'AvgAge':>6} | {'MaxGen':>6} | "
              f"{'AvgGen':>6} | {'Steps/s':>7} | {'Event'}")
    log(header, log_file)
    log("-" * len(header), log_file)

    for i in range(TOTAL_STEPS):
        state = jit_step(state, config)
        step_idx = i + 1

        # ── Metrics (every 1K) ─────────────────────────────
        if step_idx % METRICS_INTERVAL == 0:
            jax.block_until_ready(state["step"])
            m = collect_metrics(state)
            metrics_writer.writerow(m)
            metrics_csv.flush()
            metrics_history.append(m)

        # ── Emergence (every 5K) ───────────────────────────
        if step_idx % EMERGENCE_INTERVAL == 0:
            jax.block_until_ready(state["step"])
            em = compute_all_metrics(state, config)
            em["step"] = int(np.asarray(state["step"]))
            emergence_writer.writerow(em)
            emergence_csv.flush()

        # ── Console log (every 5K) ─────────────────────────
        if step_idx % CONSOLE_INTERVAL == 0:
            jax.block_until_ready(state["step"])
            t_now = time.time()
            sps = CONSOLE_INTERVAL / (t_now - t_last)
            t_last = t_now

            m = collect_metrics(state)
            events = []

            # ── Visualization (every 10K) ──────────────────
            if step_idx % VIZ_INTERVAL == 0:
                actual_step = m["step"]
                frame_path = os.path.join(VIZ_DIR, f"frame_{actual_step:06d}.png")
                render_dashboard(state, config, frame_path,
                                 metrics_history=metrics_history, step=actual_step)
                cx, cy = find_densest_cluster(state, config)
                zoom_path = os.path.join(VIZ_DIR, f"zoom_{actual_step:06d}.png")
                render_zoom(state, config, zoom_path, center_x=cx, center_y=cy,
                            radius=50, step=actual_step)
                events.append("VIZ")

            # ── Checkpoint (every 50K) ─────────────────────
            if step_idx % CHECKPOINT_INTERVAL == 0:
                actual_step = m["step"]
                ckpt_path = os.path.join(CHECKPOINT_DIR, f"step_{actual_step:06d}")
                save_checkpoint(state, ckpt_path)
                events.append("CKPT")

            event_str = " ".join(events) if events else ""
            line = (f"{m['step']:>7} | {m['alive']:>5} | {m['avg_energy']:>6.3f} | "
                    f"{m['avg_hydration']:>6.3f} | {m['avg_health']:>6.3f} | "
                    f"{m['avg_age']:>6.0f} | {m['max_gen']:>6} | "
                    f"{m['avg_gen']:>6.1f} | {sps:>7.0f} | {event_str}")
            log(line, log_file)

            if m["alive"] == 0:
                log("EXTINCTION!", log_file)
                break

    total_time = time.time() - t_start
    final_step = int(np.asarray(state["step"]))

    # ── Final visualization ───────────────────────────────────
    frame_path = os.path.join(VIZ_DIR, f"frame_FINAL.png")
    render_dashboard(state, config, frame_path,
                     metrics_history=metrics_history, step=final_step)

    # ── Final checkpoint ──────────────────────────────────────
    ckpt_path = os.path.join(CHECKPOINT_DIR, "FINAL")
    save_checkpoint(state, ckpt_path)

    # ── Summary report ────────────────────────────────────────
    final_m = collect_metrics(state)
    final_em = compute_all_metrics(state, config)

    summary = f"""
================================================================================
                        GENESIS LONG RUN — SUMMARY
================================================================================

Run:            {RUN_NAME}
Duration:       {total_time:.0f}s ({total_time/3600:.1f} hours)
Total steps:    {final_step}
Avg speed:      {final_step/total_time:.0f} steps/s

── POPULATION ──────────────────────────────────────────────────────────────────
Alive:          {final_m['alive']}
Max generation: {final_m['max_gen']}
Avg generation: {final_m['avg_gen']:.1f}
Avg age:        {final_m['avg_age']:.0f} steps
Max age:        {final_m['max_age']} steps
Avg energy:     {final_m['avg_energy']:.3f}
Avg hydration:  {final_m['avg_hydration']:.3f}
Avg health:     {final_m['avg_health']:.3f}
Avg food eaten: {final_m['avg_food_eaten']:.2f}
Avg mut sigma:  {final_m['avg_mutation_sigma']:.4f}

── EMERGENCE METRICS ───────────────────────────────────────────────────────────
Signal entropy:       {final_em['signal_entropy']:.3f}
Signal magnitude:     {final_em['signal_magnitude']:.3f}
Signal-state R²:      {final_em['signal_state_r2']:.4f}
Behavioral diversity: {final_em['behavioral_diversity']:.3f}
Spatial clustering:   {final_em['spatial_clustering']:.1f}

── OUTPUT FILES ────────────────────────────────────────────────────────────────
Config:         {os.path.join(OUTPUT_DIR, 'config.json')}
Metrics CSV:    {metrics_path} ({final_step // METRICS_INTERVAL} rows)
Emergence CSV:  {emergence_path} ({final_step // EMERGENCE_INTERVAL} rows)
Viz frames:     {VIZ_DIR}/ ({final_step // VIZ_INTERVAL} dashboards + zooms)
Checkpoints:    {CHECKPOINT_DIR}/ ({final_step // CHECKPOINT_INTERVAL} + FINAL)
Run log:        {os.path.join(OUTPUT_DIR, 'run_log.txt')}

================================================================================
"""
    print(summary)
    with open(os.path.join(OUTPUT_DIR, "summary.txt"), "w") as f:
        f.write(summary)
    log("Summary saved.", log_file)

    metrics_csv.close()
    emergence_csv.close()
    log_file.close()


if __name__ == "__main__":
    main()
