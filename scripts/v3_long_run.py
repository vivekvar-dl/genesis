#!/usr/bin/env python3
"""Genesis v3 Long Run — Full world with objects, predators, hybrid brain."""

import os, sys, time, csv, json, datetime
import numpy as np
sys.path.insert(0, "/home/azureuser/genesis")

import jax
import jax.numpy as jnp

from genesis.v3.config import V3Config
from genesis.v3.state import init_state
from genesis.v3.loop import simulation_step

TOTAL_STEPS = 5_000_000
METRICS_INTERVAL = 1_000
VIZ_INTERVAL = 25_000
CHECKPOINT_INTERVAL = 100_000
CONSOLE_INTERVAL = 10_000

RUN_DIR = "/home/azureuser/genesis/runs"
RUN_NAME = "v3_" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
OUTPUT_DIR = os.path.join(RUN_DIR, RUN_NAME)
CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, "checkpoints")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

log_file = open(os.path.join(OUTPUT_DIR, "run_log.txt"), "w", buffering=1)


def log(msg):
    ts = datetime.datetime.now().strftime("%H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    log_file.write(line + "\n")


def collect_metrics(state, config):
    alive = np.asarray(state["alive"]).astype(bool)
    n = int(np.sum(alive))
    af = alive.astype(np.float32)
    if n == 0:
        return {"step": int(np.asarray(state["step"])), "alive": 0}

    energy = np.asarray(state["energy"])
    hydration = np.asarray(state["hydration"])
    health = np.asarray(state["health"])
    age = np.asarray(state["age"]).astype(np.float32)
    gen = np.asarray(state["generation"]).astype(np.float32)
    inv = np.asarray(state["inventory"])
    signals = np.asarray(state["emitted_signals"])

    # Items held
    items_held = int(np.sum(inv[alive] > 0))
    # Unique item types held
    unique_items = int(len(np.unique(inv[alive][inv[alive] > 0])))
    # Signal entropy (quick estimate)
    sig_alive = signals[alive]
    sig_std = float(np.mean(np.std(sig_alive, axis=0)))

    return {
        "step": int(np.asarray(state["step"])),
        "alive": n,
        "avg_energy": float(np.sum(energy * af) / n),
        "avg_hydration": float(np.sum(hydration * af) / n),
        "avg_health": float(np.sum(health * af) / n),
        "avg_age": float(np.sum(age * af) / n),
        "max_age": int(np.max(np.where(alive, np.asarray(state["age"]), 0))),
        "avg_gen": float(np.sum(gen * af) / n),
        "max_gen": int(np.max(np.where(alive, np.asarray(state["generation"]), 0))),
        "items_held": items_held,
        "unique_item_types": unique_items,
        "signal_variability": sig_std,
    }


def save_checkpoint(state, path):
    os.makedirs(path, exist_ok=True)
    for k, v in state.items():
        np.save(os.path.join(path, f"{k.replace('/', '__')}.npy"), np.asarray(v))


config = V3Config()

with open(os.path.join(OUTPUT_DIR, "config.json"), "w") as f:
    json.dump({k: v for k, v in config.__dict__.items()}, f, indent=2, default=str)

log(f"Genesis v3 Long Run: {RUN_NAME}")
log(f"  {config.max_agents} agents, {config.grid_size}x{config.grid_size}")
log(f"  Brain: perception(64) + attention(32) + memory(4x32) + GRU(128)")
log(f"  World: {config.num_predators} predators, objects, crafting, weather")
log(f"  {TOTAL_STEPS} steps planned")
log(f"  Output: {OUTPUT_DIR}")
log("")

log("Initializing...")
t0 = time.time()
state = init_state(config)
log(f"  Init: {time.time()-t0:.1f}s")

log("JIT compiling...")
t0 = time.time()
jit_step = jax.jit(simulation_step, static_argnums=(1,))
state = jit_step(state, config)
jax.block_until_ready(state["step"])
log(f"  JIT: {time.time()-t0:.1f}s")
log("")

# CSV
metrics_path = os.path.join(OUTPUT_DIR, "metrics.csv")
fields = ["step", "alive", "avg_energy", "avg_hydration", "avg_health",
          "avg_age", "max_age", "avg_gen", "max_gen",
          "items_held", "unique_item_types", "signal_variability"]
csv_file = open(metrics_path, "w", newline="", buffering=1)
writer = csv.DictWriter(csv_file, fieldnames=fields)
writer.writeheader()

header = (f"{'Step':>8} | {'Alive':>5} | {'Energy':>6} | {'Hydra':>6} | "
          f"{'Health':>6} | {'Age':>5} | {'Gen':>5} | "
          f"{'Items':>5} | {'SigVar':>6} | {'Sps':>6} | {'Event'}")
log(header)
log("-" * len(header))

t_start = time.time()
t_last = t_start

for i in range(TOTAL_STEPS):
    state = jit_step(state, config)

    if (i + 1) % METRICS_INTERVAL == 0:
        jax.block_until_ready(state["step"])
        m = collect_metrics(state, config)
        writer.writerow(m)

    if (i + 1) % CONSOLE_INTERVAL == 0:
        jax.block_until_ready(state["step"])
        t_now = time.time()
        sps = CONSOLE_INTERVAL / (t_now - t_last)
        t_last = t_now

        m = collect_metrics(state, config)
        events = []

        if (i + 1) % CHECKPOINT_INTERVAL == 0:
            ckpt_path = os.path.join(CHECKPOINT_DIR, f"step_{m['step']:07d}")
            save_checkpoint(state, ckpt_path)
            events.append("CKPT")

        event_str = " ".join(events)
        log(f"{m['step']:>8} | {m['alive']:>5} | {m['avg_energy']:>6.3f} | "
            f"{m['avg_hydration']:>6.3f} | {m['avg_health']:>6.3f} | "
            f"{m['avg_age']:>5.0f} | {m['avg_gen']:>5.1f} | "
            f"{m['items_held']:>5} | {m['signal_variability']:>6.3f} | "
            f"{sps:>6.0f} | {event_str}")

        if m['alive'] == 0:
            log("EXTINCTION!")
            break

total_time = time.time() - t_start
final_step = int(np.asarray(state["step"]))

# Final checkpoint
save_checkpoint(state, os.path.join(CHECKPOINT_DIR, "FINAL"))

final_m = collect_metrics(state, config)

summary = f"""
{'='*70}
GENESIS v3 LONG RUN — SUMMARY
{'='*70}

Run:            {RUN_NAME}
Duration:       {total_time:.0f}s ({total_time/3600:.1f} hours)
Steps:          {final_step}
Speed:          {final_step/total_time:.0f} steps/s

POPULATION:
  Alive:        {final_m.get('alive', 0)}
  Max gen:      {final_m.get('max_gen', 0)}
  Avg gen:      {final_m.get('avg_gen', 0):.0f}
  Avg age:      {final_m.get('avg_age', 0):.0f}
  Energy:       {final_m.get('avg_energy', 0):.3f}
  Hydration:    {final_m.get('avg_hydration', 0):.3f}
  Items held:   {final_m.get('items_held', 0)}
  Unique types: {final_m.get('unique_item_types', 0)}
  Signal var:   {final_m.get('signal_variability', 0):.3f}

OUTPUT:
  Metrics:      {metrics_path}
  Checkpoints:  {CHECKPOINT_DIR}/
  Log:          {os.path.join(OUTPUT_DIR, 'run_log.txt')}
{'='*70}
"""
log(summary)
csv_file.close()
log_file.close()
print(summary)
