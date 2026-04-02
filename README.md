# Genesis — Artificial Life Simulation

Drop 1000 blank neural networks into a virtual world. No instructions. No training data. No reward function. Just: survive or die.

Watch evolution happen.

https://github.com/user-attachments/assets/placeholder

## What happens

**806 generations later:**
- They evolved structured communication (signal entropy dropped 50%)
- Silencing their signals → **61% die faster** (p < 0.001)
- They evolved a fixed+variable signal protocol — same structure as [sperm whale communication](https://www.nature.com/articles/s41467-024-47221-8) (Nature, 2024)
- Bodies co-evolved: speed +84%, vision -27%, efficiency -27%
- Tight colonies form near resources (14.5x clustering above uniform)
- All findings replicate across 3 independent seeds

**No human programmed any of this.** Pure survival pressure on blank neural nets.

## Architecture

### v2 — Classic World (proven results)
- 512×512 grid with Perlin noise terrain, food, water, seasons
- 1000 agents with **GRU brains** (~82K params each)
- 8-channel communication with spatial attenuation
- Evolvable body parameters (speed, vision, efficiency, signal range)
- World markers (niche construction) + death traces
- Tournament selection + self-adaptive Gaussian mutation

### v3 — Rich World (experimental)
- Everything in v2 plus:
- **Hybrid brain**: Perception encoder → Social attention → GRU → Working memory
- Objects: sticks, stones, berries, herbs, flint, fiber
- Crafting: axe, shelter, torch, sharp stone, medicine
- 30 NPC predator packs that chase agents
- Weather: storms, droughts
- 9,228 generations evolved in 2.2 hours

## Quick start

```bash
# Clone
git clone https://github.com/vivekvar-dl/genesis.git
cd genesis

# Setup (requires NVIDIA GPU with CUDA 12+)
python3 -m venv genesis_env
source genesis_env/bin/activate
pip install "jax[cuda12]" equinox optax orbax-checkpoint chex matplotlib scipy scikit-learn noise

# Run v2 simulation with visualization
python scripts/run_with_viz.py

# Run v3 rich world
python scripts/v3_long_run.py

# Run paper experiments (ablation tests)
python scripts/paper_experiments.py
```

## Key results

| Experiment | Result | Stat |
|---|---|---|
| Signal ablation | -61% lifespan | Causal, p < 0.001 |
| Signal-state R² | 0.034 | Permutation p = 0.000 |
| Ch5 ↔ energy | r = 0.24 | Significant |
| Ch7 ↔ hydration | r = 0.28 | Significant |
| Evolved vs random | 3.5x lifespan | Massive |
| Body speed | +84% from default | p ≈ 0 |
| Body vision | -27% from default | p ≈ 0 |
| Multi-seed replication | 3/3 converge | Robust |

## How it works

```
1. Initialize 1000 agents with random GRU weights
2. Each step:
   a. Agents observe their surroundings (sector-based vision)
   b. GRU brain processes observations → outputs actions
   c. Agents move, eat, drink, signal, mark environment
   d. Metabolism: energy/hydration decay, temperature stress
   e. Deaths: vitals hit zero → agent dies
   f. Evolution: dead slots filled by mutated offspring of fittest survivors
3. Repeat for millions of steps
4. Observe what emerges
```

No gradient descent. No loss function. No reward shaping. The same algorithm that created every living thing on Earth: survive → reproduce → mutate → repeat.

## Performance

| Config | Agents | Steps/s | GPU VRAM |
|---|---|---|---|
| v2 (GRU only) | 1,000 | ~1,000 | ~5 GB |
| v2 (full features) | 1,000 | ~630 | ~8 GB |
| v3 (hybrid brain) | 1,000 | ~630 | ~12 GB |

Built on JAX with `jax.jit` + `jax.vmap`. Runs on a single NVIDIA H100.

## Citation

If you use this work, please cite:

```
@software{genesis2026,
  author = {Vivek Varikuti},
  title = {Genesis: Artificial Life Simulation with Evolved Neural Agents},
  year = {2026},
  url = {https://github.com/vivekvar-dl/genesis}
}
```

## License

MIT
