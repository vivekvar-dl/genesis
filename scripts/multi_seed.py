#!/usr/bin/env python3
"""Run 3 independent seeds for 2M steps each and compare final metrics."""

import sys, os, time, json
import numpy as np
sys.path.insert(0, "/home/azureuser/genesis")

import jax
import jax.numpy as jnp

from genesis.config import SimConfig, WorldConfig, EvolutionConfig
from genesis.simulation.state import init_state
from genesis.simulation.loop import simulation_step
from genesis.analysis.emergence import compute_all_metrics

SEEDS = [137, 256, 7919]
STEPS = 2_000_000
OUTPUT_DIR = "/home/azureuser/genesis/paper_results/multi_seed"
os.makedirs(OUTPUT_DIR, exist_ok=True)

all_results = {}

for seed in SEEDS:
    print(f"\n{'='*60}")
    print(f"  SEED {seed} — {STEPS} steps")
    print(f"{'='*60}")

    config = SimConfig(seed=seed)
    state = init_state(config)

    jit_step = jax.jit(simulation_step, static_argnums=(1,))
    state = jit_step(state, config)
    jax.block_until_ready(state['step'])

    t0 = time.time()
    for i in range(STEPS):
        state = jit_step(state, config)
        if (i + 1) % 500000 == 0:
            jax.block_until_ready(state['step'])
            alive = np.asarray(state['alive']).astype(bool)
            af = alive.astype(np.float32)
            n = int(np.sum(alive))
            avg_gen = float(np.sum(np.asarray(state['generation']).astype(np.float32) * af) / n)
            print(f"  Step {i+1}: alive={n}, gen={avg_gen:.0f}, "
                  f"energy={float(np.sum(np.asarray(state['energy'])*af)/n):.3f}, "
                  f"{(i+1)/(time.time()-t0):.0f} steps/s")

    jax.block_until_ready(state['step'])
    dt = time.time() - t0

    # Collect metrics
    alive = np.asarray(state['alive']).astype(bool)
    af = alive.astype(np.float32)
    n = int(np.sum(alive))

    em = compute_all_metrics(state, config)

    result = {
        'seed': seed,
        'steps': STEPS,
        'time_s': dt,
        'alive': n,
        'avg_gen': float(np.sum(np.asarray(state['generation']).astype(np.float32) * af) / n),
        'max_gen': int(np.max(np.where(alive, np.asarray(state['generation']), 0))),
        'avg_age': float(np.sum(np.asarray(state['age']).astype(np.float32) * af) / n),
        'avg_energy': float(np.sum(np.asarray(state['energy']) * af) / n),
        'avg_hydration': float(np.sum(np.asarray(state['hydration']) * af) / n),
        'signal_entropy': em['signal_entropy'],
        'signal_magnitude': em['signal_magnitude'],
        'signal_state_r2': em['signal_state_r2'],
        'spatial_clustering': em['spatial_clustering'],
        'avg_speed': float(np.sum(np.asarray(state['body_speed_mult']) * af) / n),
        'avg_vision': float(np.sum(np.asarray(state['body_vision_range']) * af) / n),
        'avg_efficiency': float(np.sum(np.asarray(state['body_energy_efficiency']) * af) / n),
        'avg_signal_range': float(np.sum(np.asarray(state['body_signal_range']) * af) / n),
    }
    all_results[seed] = result

    print(f"\n  SEED {seed} DONE: gen={result['avg_gen']:.0f}, "
          f"entropy={result['signal_entropy']:.3f}, "
          f"clustering={result['spatial_clustering']:.1f}")

# ── Compare all seeds ──────────────────────────────────────────
print(f"\n{'='*70}")
print(f"  MULTI-SEED COMPARISON")
print(f"{'='*70}")
print(f"{'Metric':<20} ", end="")
for s in SEEDS:
    print(f"{'Seed '+str(s):>12}", end="")
print(f"{'Mean±Std':>15}")
print("-" * 70)

for key in ['avg_gen', 'avg_age', 'avg_energy', 'avg_hydration',
            'signal_entropy', 'signal_magnitude', 'signal_state_r2',
            'spatial_clustering', 'avg_speed', 'avg_vision', 'avg_efficiency']:
    vals = [all_results[s][key] for s in SEEDS]
    print(f"{key:<20} ", end="")
    for v in vals:
        print(f"{v:>12.3f}", end="")
    print(f"  {np.mean(vals):>6.3f}±{np.std(vals):.3f}")

with open(os.path.join(OUTPUT_DIR, 'multi_seed_results.json'), 'w') as f:
    json.dump(all_results, f, indent=2)
print(f"\nSaved to {OUTPUT_DIR}/multi_seed_results.json")
