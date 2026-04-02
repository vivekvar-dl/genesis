# Genesis — Artificial Life Simulation

## What this is
Artificial life simulation where blank GRU/hybrid neural network agents evolve from scratch in a virtual world. No pre-training, no reward functions, no human-designed behavior. Pure survival pressure + evolution.

## Project structure
```
genesis/
├── genesis/           # v2 simulation (proven results)
│   ├── config.py      # All hyperparameters
│   ├── world/         # Grid, terrain, resources, physics, observations, cooperation, markers, death traces
│   ├── agent/         # Body (metabolism), brain (GRU), actions
│   ├── evolution/     # Fitness, selection, mutation, population management
│   ├── communication/ # 8-channel signal system with spatial attenuation
│   ├── simulation/    # State init, jit-compiled step loop
│   ├── analysis/      # Emergence detection metrics
│   ├── visualization/ # Matplotlib/Pillow renderers
│   └── logging/       # Checkpointing
├── genesis/v3/        # v3 simulation (rich world + hybrid brain)
│   ├── config.py      # v3 hyperparameters
│   ├── world.py       # Terrain, food, water, markers, death traces, environment
│   ├── objects.py     # 12-type item system, crafting recipes
│   ├── predators.py   # NPC predator packs (chase/flee/patrol)
│   ├── weather.py     # Storms, droughts
│   ├── brain.py       # Hybrid: perception encoder + social attention + GRU + working memory
│   ├── body.py        # Inventory, pickup/drop/craft/use
│   ├── observations.py # 164-dim observations
│   ├── evolution.py   # Tournament selection + body param evolution
│   ├── loop.py        # 19-step simulation loop
│   └── state.py       # Full state initialization
├── scripts/           # Entry points
│   ├── run_simulation.py
│   ├── run_with_viz.py
│   ├── long_run.py
│   ├── v3_long_run.py
│   ├── paper_experiments.py
│   ├── multi_seed.py
│   └── render_video.py
├── runs/              # Experiment data (gitignored — large files)
├── paper_results/     # Statistical test results
└── video_output/      # Rendered videos (gitignored)
```

## Tech stack
- **JAX** for GPU-accelerated simulation (jax.jit + jax.vmap)
- **Python 3.12**, venv at `~/genesis_env/`
- Single NVIDIA H100 (80-100GB VRAM)
- ~650-1000 simulation steps/second depending on version

## Key commands
```bash
# Activate environment
source ~/genesis_env/bin/activate

# Run v2 simulation with evolution + visualization
cd ~/genesis && python scripts/run_with_viz.py

# Run v2 long experiment (5M steps, fully documented)
python scripts/long_run.py

# Run v3 rich world experiment
python scripts/v3_long_run.py

# Run paper experiments (ablation tests, stats)
python scripts/paper_experiments.py

# Run multi-seed replication
python scripts/multi_seed.py

# Render timelapse video from checkpoints
python scripts/render_video.py
```

## Key findings (v2, statistically verified)
- Signal ablation: -61% lifespan when communication silenced
- Signal-state R²=0.034, permutation p=0.000 (signals carry real info)
- Channel 5↔energy (r=0.24), Channel 7↔hydration (r=0.28)
- Fixed+variable signal protocol (4 locked + 4 variable channels)
- Body co-evolution: speed +84%, vision -27%, efficiency -27% (all p≈0)
- Replicated across 3 independent seeds
- Spatial clustering 14.5x above uniform

## Architecture notes
- All simulation state is a flat dict of JAX arrays (valid pytree)
- Brain weights stored as (N, ...) stacked tensors, vmapped for batched inference
- Evolution uses tournament selection + Gaussian mutation with self-adaptive sigma
- Config objects passed as `static_argnums` to `jax.jit`
- v3 brain: perception MLP (64d) → social attention (32d) → GRU (128d) → working memory (4×32d)

## Don't
- Don't modify run data in `runs/` — those are experiment records
- Don't change v2 code when working on v3 — they're independent
- Don't use Python loops over agents inside jitted functions — use jnp/vmap
- Don't add RL reward functions — the whole point is evolution-only
