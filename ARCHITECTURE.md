# Genesis: Artificial Life Simulation -- Architecture and Implementation Plan

## Table of Contents

1. [Project Structure](#1-project-structure)
2. [World Engine](#2-world-engine)
3. [Agent Body](#3-agent-body)
4. [Agent Brain (GRU)](#4-agent-brain)
5. [Evolution Engine](#5-evolution-engine)
6. [Communication System](#6-communication-system)
7. [Logging and Observation](#7-logging-and-observation)
8. [TRIBE v2 Integration](#8-tribe-v2-integration)
9. [Implementation Phases](#9-implementation-phases)
10. [Risks and Decisions](#10-risks-and-decisions)

---

## 0. Hardware Profile (Verified)

| Resource | Value |
|----------|-------|
| GPU | NVIDIA H100 NVL |
| VRAM | 100 GB (95,830 MiB) |
| HBM Bandwidth | ~3,350 GB/s |
| System RAM | 314 GB |
| CPU Cores | 40 |
| Disk | 435 GB free on `/home/azureuser/` |
| CUDA | 12.8 (driver 570.211.01) |
| Python | 3.12.3 |
| JAX | NOT INSTALLED (must install `jax[cuda12]`) |
| PyTorch | 2.7.0+cu128 (installed, used for TRIBE v2 integration only) |
| TRIBE v2 | NOT INSTALLED (path `~/tribev2/` does not exist yet) |

**Key constraint**: The workload is memory-bandwidth-bound, not compute-bound. Each agent has unique weights, so the GRU forward pass is a batched matrix-vector multiply (one per agent), not a shared-weight batched operation. H100 HBM3 bandwidth is the bottleneck.

---

## 1. Project Structure

```
/home/azureuser/genesis/
|
|-- pyproject.toml                # Package config, dependencies
|-- README.md                     # Project overview, quickstart
|-- Makefile                      # Common commands (run, test, profile, visualize)
|
|-- genesis/                      # Main package
|   |-- __init__.py
|   |-- config.py                 # All hyperparameters, dataclass-based configuration
|   |-- types.py                  # Shared type aliases and named tuples
|   |
|   |-- world/                    # World engine
|   |   |-- __init__.py
|   |   |-- grid.py               # Grid state, resource layers, terrain
|   |   |-- resources.py          # Resource dynamics (regrowth, depletion, scarcity)
|   |   |-- environment.py        # Day/night, temperature, seasons
|   |   |-- physics.py            # Movement, collision, position updates
|   |   |-- observations.py       # Compute agent observations from world state
|   |   |-- spatial.py            # Spatial hashing, neighbor queries
|   |
|   |-- agent/                    # Agent body + brain
|   |   |-- __init__.py
|   |   |-- body.py               # Body state (energy, hydration, health), metabolism
|   |   |-- brain.py              # GRU neural network definition
|   |   |-- senses.py             # Sensory processing (sector encoding, signal reception)
|   |   |-- actions.py            # Action interpretation and world effect mapping
|   |
|   |-- evolution/                # Evolutionary engine
|   |   |-- __init__.py
|   |   |-- fitness.py            # Fitness computation
|   |   |-- selection.py          # Tournament selection, elitism
|   |   |-- mutation.py           # Weight perturbation, structural mutation
|   |   |-- crossover.py          # Optional crossover operators
|   |   |-- population.py         # Birth, death, replacement, generation management
|   |   |-- strategies.py         # ES strategies (OpenAI-ES, CMA-ES wrappers)
|   |
|   |-- communication/            # Signal system
|   |   |-- __init__.py
|   |   |-- signals.py            # Signal emission, propagation, attenuation
|   |   |-- reception.py          # Signal gathering for each agent
|   |
|   |-- simulation/               # Top-level simulation loop
|   |   |-- __init__.py
|   |   |-- loop.py               # Main simulation step (jit-compiled)
|   |   |-- state.py              # Complete simulation state (pytree)
|   |   |-- runner.py             # Epoch/generation runner
|   |
|   |-- analysis/                 # Observation and analysis
|   |   |-- __init__.py
|   |   |-- metrics.py            # Per-step, per-generation metrics
|   |   |-- emergence.py          # Emergence detection (communication, cooperation)
|   |   |-- activations.py        # Extract GRU activations for TRIBE analysis
|   |   |-- tribe_bridge.py       # Interface to TRIBE v2 pipeline
|   |
|   |-- logging/                  # Logging infrastructure
|   |   |-- __init__.py
|   |   |-- checkpoint.py         # Save/resume full simulation state
|   |   |-- tensorboard.py        # TensorBoard logging
|   |   |-- wandb_logger.py       # Weights & Biases logging (optional)
|   |
|   |-- visualization/            # Rendering
|       |-- __init__.py
|       |-- renderer.py           # Real-time world rendering (pygame or matplotlib)
|       |-- replay.py             # Post-hoc replay from checkpoints
|       |-- plots.py              # Static analysis plots
|
|-- scripts/                      # Entry points
|   |-- run_simulation.py         # Main entry point
|   |-- run_analysis.py           # Post-hoc analysis
|   |-- run_tribe_analysis.py     # TRIBE v2 brain comparison
|   |-- profile_step.py           # Performance profiling
|   |-- visualize.py              # Launch visualization
|
|-- tests/                        # Unit and integration tests
|   |-- test_world.py
|   |-- test_agent.py
|   |-- test_evolution.py
|   |-- test_communication.py
|   |-- test_simulation_step.py
|   |-- test_checkpoint.py
|
|-- configs/                      # YAML config presets
|   |-- default.yaml
|   |-- small_fast.yaml           # 1,000 agents, quick iteration
|   |-- medium.yaml               # 5,000 agents
|   |-- full.yaml                 # 10,000 agents
|   |-- debug.yaml                # 100 agents, verbose logging
|
|-- notebooks/                    # Analysis notebooks
|   |-- 01_world_visualization.ipynb
|   |-- 02_evolution_curves.ipynb
|   |-- 03_communication_analysis.ipynb
|   |-- 04_tribe_comparison.ipynb
```

**Design principles:**
- Every module operates on JAX arrays. No Python loops over agents.
- The entire simulation state is a single JAX pytree (nested NamedTuples or dataclasses). This enables `jax.jit` compilation of the full step function.
- World state and agent state are strictly separated. The simulation loop composes them.
- Configuration is a single frozen dataclass, propagated everywhere. No globals.

---

## 2. World Engine

### 2.1 Grid Representation

**Grid size**: 512 x 512 cells (262,144 cells). This provides ~26 cells per agent at 10,000 agents (density ~3.8%), which allows meaningful spatial dynamics without overcrowding. Configurable up to 1024x1024.

**Grid state** is a collection of 2D JAX arrays, each `(512, 512)`:

| Layer | dtype | Description |
|-------|-------|-------------|
| `food` | float32 | Food quantity per cell [0.0, 1.0] |
| `water` | float32 | Water availability [0.0, 1.0] |
| `terrain` | int8 | Terrain type (0=plains, 1=forest, 2=mountain, 3=water_body, 4=desert) |
| `elevation` | float32 | Height [0.0, 1.0], affects temperature and movement cost |
| `temperature` | float32 | Current temperature [-1.0, 1.0], derived from elevation + time + season |
| `light` | float32 | Light level [0.0, 1.0], from day/night cycle, affects visibility |
| `signal_field` | float32 x4 | Acoustic signal amplitude per channel (4 channels), decays spatially |
| `occupancy` | int32 | Agent ID occupying this cell, or -1 if empty |

**Total grid VRAM**: 512 x 512 x (4+4+1+4+4+4+16+4) bytes = 512 x 512 x 41 = ~10.7 MB. Negligible.

**Terrain generation**: At world initialization, generate terrain using Perlin noise (2-3 octaves). Water bodies form in low-elevation areas. Forests in mid-elevation. Mountains at high elevation. Desert in rain-shadow areas. This is a one-time CPU computation at startup, transferred to GPU.

### 2.2 Resource Mechanics

**Food**:
- Regrows logistically: `food[t+1] = food[t] + growth_rate * food[t] * (1 - food[t]) * terrain_fertility[terrain_type]`
- `growth_rate` = 0.005 per step (slow). Terrain fertility: plains=1.0, forest=1.5, mountain=0.3, desert=0.1, water=0.0.
- When an agent eats, `food` is reduced by `eat_amount * eat_action_value` (max 0.05 per step).
- Seasonal modulation: food growth rate multiplied by `season_factor` (spring=1.5, summer=1.0, autumn=0.7, winter=0.3).
- This creates natural scarcity dynamics: overgrazing depletes food, forcing migration. Seasonal cycles create resource waves.

**Water**:
- Water sources are fixed at initialization (cells where `terrain == water_body` and neighboring cells).
- Water level is constant at sources, decays with distance. Not consumed (always available near sources).
- Agents must travel to water sources periodically. This creates natural movement patterns and gathering points.

**Scarcity events**: Every N steps (configurable, default 5000), a random rectangular region has its food multiplied by 0.1 (drought/blight). This tests population resilience and promotes migration.

### 2.3 Day/Night Cycle and Seasons

**Day/night**: A global clock `time_of_day` cycles from 0.0 to 1.0 over `day_length` steps (default: 200 steps = one full day).
- `light_level = 0.5 + 0.5 * cos(2*pi*time_of_day)` -- peaks at noon (t=0.0), dark at midnight (t=0.5).
- Light affects agent visibility range: `effective_range = base_range * (0.3 + 0.7 * light_level)`.
- Temperature varies with time: `temp_daily = 0.3 * cos(2*pi*time_of_day)` (warm at noon, cold at night).

**Seasons**: A slower cycle over `year_length` steps (default: 4000 steps = 20 days per year).
- `season_factor` varies sinusoidally, affecting food growth and base temperature.
- This creates long-term evolutionary pressure: agents must handle seasonal food scarcity.

**Temperature**: Per-cell temperature = `base_temp + elevation_effect + daily_variation + seasonal_variation`.
- Agents lose health slowly in extreme temperatures, creating pressure to find temperate zones.

### 2.4 Physics

**Movement**: Continuous position `(x, y)` stored as float32, with a facing `direction` in radians [0, 2*pi).
- Movement: `new_x = x + speed * cos(direction) * move_force`; analogous for y.
- `speed` is modulated by terrain: plains=1.0, forest=0.7, mountain=0.4, water=0.2, desert=0.8.
- Energy cost of movement: `energy_cost = base_move_cost * move_force * terrain_cost_factor`.
- Position is clamped to world bounds (toroidal wrapping is an alternative, configurable).

**Collision**: Occupancy grid prevents two agents from occupying the same cell. If an agent moves into an occupied cell, the move is rejected (agent stays put). This is handled via atomic compare-and-swap on the occupancy grid, or by processing movements in random order.

**Implementation note**: In JAX, collision resolution is tricky because operations must be deterministic and parallel. The approach: (1) compute proposed new positions for all agents, (2) for conflicts (multiple agents want same cell), use agent index as tiebreaker (lowest index wins), (3) rejected agents keep their old position. This is implementable with `jax.ops.segment_min` on the proposed cell indices.

### 2.5 GPU Parallelism Strategy

The entire world step is a single `jax.jit`-compiled function:

```
@jax.jit
def world_step(world_state, agent_state, actions, rng_key) -> (world_state, agent_state, observations):
    # 1. Update environment (day/night, temperature) - element-wise on grid
    # 2. Regrow resources - element-wise on grid
    # 3. Process agent actions (movement, eating, drinking, attacking) - vmap over agents
    # 4. Resolve collisions - parallel conflict resolution
    # 5. Update occupancy grid - scatter operation
    # 6. Propagate signals - convolution on signal_field
    # 7. Compute observations for each agent - vmap over agents
    return new_world_state, new_agent_state, observations
```

**Key JAX patterns used**:
- `jax.vmap` over the agent dimension for all per-agent operations (observation, action execution).
- Element-wise `jnp.where` for conditional updates (terrain-dependent logic).
- `jax.lax.conv` or manual stencil for signal propagation (2D convolution with decay kernel).
- `jax.random.split` for deterministic stochastic operations (food regrowth randomness).

---

## 3. Agent Body

### 3.1 Body State

Each agent's body is a struct of arrays (SoA layout for GPU efficiency):

| Field | dtype | Shape | Range | Description |
|-------|-------|-------|-------|-------------|
| `alive` | bool | (N,) | {0,1} | Whether agent is alive |
| `position_x` | float32 | (N,) | [0, 512) | X position in world |
| `position_y` | float32 | (N,) | [0, 512) | Y position in world |
| `direction` | float32 | (N,) | [0, 2*pi) | Facing direction in radians |
| `energy` | float32 | (N,) | [0, 1] | Energy level; 0 = death |
| `hydration` | float32 | (N,) | [0, 1] | Hydration level; 0 = death |
| `health` | float32 | (N,) | [0, 1] | Health; 0 = death |
| `age` | int32 | (N,) | [0, max_age] | Steps alive |
| `generation` | int32 | (N,) | [0, inf) | Which generation this agent belongs to |
| `parent_id` | int32 | (N,) | [0, N) | Index of parent (for lineage tracking) |
| `food_eaten` | float32 | (N,) | [0, inf) | Cumulative food consumed (fitness metric) |
| `children_born` | int32 | (N,) | [0, inf) | Number of offspring produced |

**N** = maximum population capacity (e.g., 10,000). Dead agents have `alive=False` and their slots are recycled for new births.

### 3.2 Metabolism and Decay

Per step, for each alive agent:
- `energy -= base_energy_decay` (0.001 per step). Moving costs additional energy proportional to movement force.
- `hydration -= base_hydration_decay` (0.0005 per step). Hydration decays slower than energy.
- Temperature stress: if `|local_temperature| > comfort_threshold` (0.6), `health -= temperature_damage * (|temp| - threshold)`.
- Eating: if agent executes eat action and food is present at its cell, `energy += food_gained * eat_action * food_available`. Cell food decreases.
- Drinking: if agent is adjacent to water source and executes drink action, `hydration += water_gained * drink_action`.

### 3.3 Sensory System (Input Tensor)

The observation vector for each agent has **80 dimensions**, organized as:

**Sector Vision (40 dims)**: 8 directional sectors (front, front-right, right, back-right, back, back-left, left, front-left), each 45 degrees wide, extending `vision_range` cells (default: 10). Per sector, 5 features:

| Feature | Description | Encoding |
|---------|-------------|----------|
| `nearest_food_dist` | Distance to nearest food source in sector, normalized by vision_range | [0,1], 1 if none |
| `nearest_water_dist` | Distance to nearest water source in sector | [0,1], 1 if none |
| `nearest_agent_dist` | Distance to nearest other agent in sector | [0,1], 1 if none |
| `signal_strength` | Total signal amplitude from agents in sector | [-1, 1] |
| `terrain_avg` | Average terrain traversability in sector | [0, 1] |

This is computed via spatial queries against the world grid, vectorized over all agents with `jax.vmap`. The sector encoding provides directional awareness without requiring expensive ray-casting per cell.

**Internal State (5 dims)**: `[energy, hydration, health, age/max_age, speed/max_speed]`, all normalized to [0, 1].

**Communication Input (32 dims)**: The 4 loudest signals received by this agent (sorted by amplitude), each 8-dimensional. If fewer than 4 signals are heard, remaining slots are zero-filled. See Section 6 for signal details.

**Environment (3 dims)**: `[time_of_day, local_temperature, light_level]`, all normalized to [-1, 1] or [0, 1].

**Total input tensor shape per agent**: `(80,)`.
**Total input tensor shape for all agents**: `(N, 80)`.

### 3.4 Action Space (Output Tensor)

The GRU outputs **15 continuous values**, each passed through an appropriate activation:

| Index | Action | Activation | Range | Effect |
|-------|--------|-----------|-------|--------|
| 0 | `move_force` | sigmoid | [0, 1] | Forward movement intensity |
| 1 | `turn` | tanh | [-1, 1] | Turn left (-1) or right (+1), scaled by max_turn_rate (pi/4 per step) |
| 2 | `eat` | sigmoid | [0, 1] | Eating intensity (0 = don't eat) |
| 3 | `drink` | sigmoid | [0, 1] | Drinking intensity |
| 4 | `attack` | sigmoid | [0, 1] | Attack the nearest agent in front sector (damages their health) |
| 5 | `mate_signal` | sigmoid | [0, 1] | Willingness to reproduce (both parents must signal >0.5) |
| 6 | `share_food` | sigmoid | [0, 1] | Transfer energy to nearest agent |
| 7-14 | `signal[0:8]` | tanh | [-1, 1] | 8-channel acoustic signal emitted by this agent |

**Total output tensor shape per agent**: `(15,)`.
**Total output tensor shape for all agents**: `(N, 15)`.

### 3.5 Death Conditions

An agent dies (set `alive=False`) when ANY of these hold:
1. `energy <= 0` (starvation)
2. `hydration <= 0` (dehydration)
3. `health <= 0` (damage/exposure)
4. `age >= max_age` (default: 10,000 steps = 50 days in-sim)

Dead agent slots are immediately available for offspring from the evolution engine.

---

## 4. Agent Brain (GRU)

### 4.1 Architecture

Each agent has its own unique GRU neural network with the following structure:

```
Input (80) --> GRU Cell (hidden=128) --> Linear (128 -> 15) --> activations --> Actions (15)
                    |
              hidden state (128) persists across steps
```

Detailed GRU Cell computation per step:
```
z = sigmoid(W_iz @ input + b_iz + W_hz @ hidden + b_hz)     # update gate
r = sigmoid(W_ir @ input + b_ir + W_hr @ hidden + b_hr)     # reset gate
n = tanh(W_in @ input + b_in + r * (W_hn @ hidden + b_hn))  # candidate
new_hidden = (1 - z) * n + z * hidden                        # interpolate
output = W_out @ new_hidden + b_out                           # linear readout
```

### 4.2 Parameter Specification

| Component | Shape | Params |
|-----------|-------|--------|
| W_iz (input->update) | (128, 80) | 10,240 |
| W_hz (hidden->update) | (128, 128) | 16,384 |
| b_iz, b_hz (update biases) | (128,) x 2 | 256 |
| W_ir (input->reset) | (128, 80) | 10,240 |
| W_hr (hidden->reset) | (128, 128) | 16,384 |
| b_ir, b_hr (reset biases) | (128,) x 2 | 256 |
| W_in (input->candidate) | (128, 80) | 10,240 |
| W_hn (hidden->candidate) | (128, 128) | 16,384 |
| b_in, b_hn (candidate biases) | (128,) x 2 | 256 |
| W_out (hidden->output) | (15, 128) | 1,920 |
| b_out (output bias) | (15,) | 15 |
| **Total per agent** | | **82,555** |

### 4.3 Weight Storage Layout

All agent weights are stored as **stacked tensors** (struct of arrays):

```python
# All weights for all agents, stacked along axis 0
class BrainWeights(NamedTuple):
    W_iz: jnp.ndarray   # (N, 128, 80)    float16
    W_hz: jnp.ndarray   # (N, 128, 128)   float16
    b_iz: jnp.ndarray   # (N, 128)        float16
    b_hz: jnp.ndarray   # (N, 128)        float16
    W_ir: jnp.ndarray   # (N, 128, 80)
    W_hr: jnp.ndarray   # (N, 128, 128)
    b_ir: jnp.ndarray   # (N, 128)
    b_hr: jnp.ndarray   # (N, 128)
    W_in: jnp.ndarray   # (N, 128, 80)
    W_hn: jnp.ndarray   # (N, 128, 128)
    b_in: jnp.ndarray   # (N, 128)
    b_hn: jnp.ndarray   # (N, 128)
    W_out: jnp.ndarray  # (N, 15, 128)
    b_out: jnp.ndarray  # (N, 15)
```

### 4.4 Batched Inference

The core pattern uses `jax.vmap` to vectorize the GRU forward pass over all agents:

```python
def single_agent_forward(weights, hidden, observation):
    """Forward pass for ONE agent. Pure function."""
    z = jax.nn.sigmoid(weights.W_iz @ observation + weights.b_iz + 
                        weights.W_hz @ hidden + weights.b_hz)
    r = jax.nn.sigmoid(weights.W_ir @ observation + weights.b_ir + 
                        weights.W_hr @ hidden + weights.b_hr)
    n = jnp.tanh(weights.W_in @ observation + weights.b_in + 
                  r * (weights.W_hn @ hidden + weights.b_hn))
    new_hidden = (1 - z) * n + z * hidden
    output = weights.W_out @ new_hidden + weights.b_out
    return new_hidden, output

# Vectorize over all agents (axis 0 of every argument)
batched_forward = jax.vmap(single_agent_forward)

# Call: processes ALL agents in parallel on GPU
all_new_hidden, all_outputs = batched_forward(all_weights, all_hidden, all_observations)
# Shapes: (N, 128), (N, 15)
```

This compiles to efficient batched GEMM via XLA. The key insight: `jax.vmap` over a function that does matrix-vector multiplies produces batched matrix-vector multiplies, which the XLA compiler fuses into a single kernel.

### 4.5 Memory Persistence

The hidden state `(N, 128)` persists across simulation steps. It is part of the simulation state pytree and is carried from step to step. When an agent dies, its hidden state is zeroed. When a new agent is born, its hidden state is initialized to zeros (blank slate, must learn from scratch).

### 4.6 VRAM Estimate

| Component | Size (float16, 10k agents) |
|-----------|---------------------------|
| Brain weights (all agents) | 1.65 GB |
| Hidden states (all agents) | 2.56 MB |
| Mutation workspace (1x copy) | 1.65 GB |
| **Brain total** | **~3.3 GB** |

With the world grid (~11 MB), agent body states (<1 MB), observation/action buffers (<10 MB), and JAX JIT overhead (~0.5-1 GB), the total VRAM usage is approximately **5-6 GB**, leaving ~94 GB of headroom. This is deliberately conservative and leaves abundant room for scaling, experimentation, and the concurrent PyTorch process using ~9.6 GB.

### 4.7 Initialization

Agent brain weights are initialized randomly using Kaiming uniform (fan-in) scaled to variance `2/fan_in` for weights, zeros for biases. This is standard for neural networks and ensures initial outputs are small-magnitude, preventing extreme initial behaviors. The GRU bias for the update gate (`b_hz`) is initialized to +1.0 (standard practice from Jozefowicz et al. 2015) to encourage learning long-term dependencies from the start.

---

## 5. Evolution Engine

### 5.1 Generation Model: Overlapping Generations (Continuous)

Unlike discrete-generation evolution (where all agents are replaced at once), Genesis uses **overlapping generations** with continuous birth and death. This is more biologically realistic and avoids the artificial synchronization of discrete generations.

**Lifecycle**:
1. Agents live until they die (starvation, dehydration, damage, or old age).
2. When an agent dies, its slot becomes available.
3. Living agents with high fitness and `mate_signal > 0.5` are eligible to reproduce.
4. Reproduction fills dead slots with offspring of fit parents.
5. There is no global "generation boundary" -- evolution is continuous.

**Generation tracking**: Each agent carries a `generation` counter (parent's generation + 1). This allows tracking how many "effective generations" have passed even with overlapping lifetimes.

### 5.2 Fitness Function

Fitness is **implicit** -- determined by survival duration and reproductive success. There is no explicit fitness function that is optimized. Instead, the evolutionary pressure comes from the environment:

- Agents that find food survive longer.
- Agents that find water survive longer.
- Agents that avoid damage survive longer.
- Agents that survive longer have more chances to reproduce.
- Reproduction requires energy > 0.5 and mutual mate signaling.

However, for selection during reproduction (choosing which living parents to breed), we compute a **selection score**:

```
selection_score = w1 * age/max_age + w2 * energy + w3 * food_eaten + w4 * children_born
```

Default weights: `w1=0.3, w2=0.2, w3=0.3, w4=0.2`. This biases reproduction toward agents that have lived long and gathered resources, without making it purely about longevity (which could reward passivity).

### 5.3 Selection Method: Tournament Selection

When a dead slot needs to be filled:
1. Sample `tournament_size` (default: 7) living agents uniformly at random.
2. Select the one with the highest `selection_score` as Parent A.
3. Repeat to select Parent B (must be different from Parent A and within `mating_distance` cells, default: 20).
4. If no suitable Parent B is found within `max_mating_attempts` (default: 5), Parent A reproduces asexually.

**Why tournament selection**: It provides tunable selection pressure via tournament size. Size 7 is a moderate pressure that avoids premature convergence while still favoring fit individuals. It is also trivially parallelizable (no global sorting needed).

### 5.4 Reproduction and Mutation

**Asexual reproduction** (cloning + mutation):
1. Copy parent's brain weights.
2. Add Gaussian noise to each weight: `offspring_w = parent_w + N(0, sigma)`.
3. `sigma` (mutation rate) is per-agent and itself subject to mutation (self-adaptive mutation rates, from evolution strategies literature).
4. Default initial `sigma = 0.02`. Each agent carries its own `sigma`, which is mutated as: `new_sigma = sigma * exp(tau * N(0,1))` where `tau = 1/sqrt(2*n_params)` (Rechenberg's 1/5 rule variant).

**Sexual reproduction** (crossover + mutation):
1. For each weight matrix in the GRU, perform **uniform crossover**: each element is taken from Parent A with probability 0.5, from Parent B otherwise.
2. Then apply mutation as above (using average of parents' sigma).
3. Hidden state of offspring is initialized to zeros.

**Why uniform crossover for neural network weights**: Unlike single-point crossover, uniform crossover does not assume that nearby weights are functionally related (they aren't in a neural network). It provides maximum recombination while preserving the statistical properties of each weight. The literature on neuroevolution (Stanley & Miikkulainen 2002, Such et al. 2017) shows this works adequately for fixed-topology networks.

**Offspring placement**: The offspring is placed at the parent's position (or nearby if occupied). Its energy is set to `parent_energy * birth_energy_fraction` (default: 0.4), and the parent loses the same amount. This creates a real cost to reproduction.

### 5.5 Population Management

**Population capacity**: Fixed at `N_max` (e.g., 10,000). This is the maximum number of agent slots.

**Minimum population**: If the population drops below `N_min` (default: N_max * 0.1 = 1,000), emergency spawning occurs: new agents with random weights are injected at random positions. This prevents extinction.

**Maximum density**: If more than 90% of slots are alive, reproduction rate is throttled by requiring higher energy thresholds for reproduction. This prevents exponential population growth from consuming all resources.

**Slot recycling**: Dead agents' slots are tracked in a free list (array of dead indices). New births fill the first available slot. This avoids dynamic memory allocation on GPU.

### 5.6 Elitism

The top `elite_fraction` (default: 1%) of living agents by selection score are protected from environmental damage (but not from starvation/dehydration). Their brain weights are guaranteed to survive to the next reproduction event. This preserves discovered behaviors.

### 5.7 Novelty Pressure (Optional, Phase 3+)

To combat evolutionary stagnation, an optional **novelty bonus** can be added to the selection score. Novelty is measured as the average distance (in behavior space) between an agent's behavioral descriptor and its K nearest neighbors in the archive.

**Behavioral descriptor**: A fixed-length vector summarizing an agent's lifetime behavior:
- `[mean_x, mean_y, total_distance_traveled, food_eaten, signals_emitted_magnitude, interactions_count]` (6 dims).

This follows the novelty search framework (Lehman & Stanley 2011) but uses it as a bonus rather than the sole selection criterion.

---

## 6. Communication System

### 6.1 Signal Design

Each agent emits an **8-channel acoustic signal** per step (actions 7-14). The signal is a vector in [-1, 1]^8. There is NO pre-defined meaning -- agents must evolve the mapping between signals and semantic content.

**Why 8 channels**: This provides enough capacity for rich communication (256 possible "messages" if discretized to binary, or continuous gradations) without being so high-dimensional that evolution cannot find useful patterns. The choice is informed by the animal communication literature: bird songs use ~5-20 distinct syllable types; vervet monkeys use ~10 alarm call categories.

### 6.2 Signal Propagation

Signals propagate spatially through the `signal_field` grid layers. Each of the 4 signal field layers aggregates 2 of the 8 signal channels (channels are paired to reduce grid memory while maintaining 8 channels of agent-level output):

Actually, a simpler and more GPU-friendly approach: signals do NOT propagate through the grid. Instead, signal reception is computed directly at query time:

```python
def compute_received_signals(agent_positions, agent_signals, agent_alive, receiver_idx):
    """For receiver agent, gather signals from all nearby alive agents."""
    dx = agent_positions[:, 0] - agent_positions[receiver_idx, 0]
    dy = agent_positions[:, 1] - agent_positions[receiver_idx, 1]
    dist = jnp.sqrt(dx**2 + dy**2)
    
    # Attenuation: inverse square law, clamped
    attenuation = jnp.clip(1.0 / (1.0 + dist**2 / signal_range**2), 0, 1)
    attenuation = attenuation * agent_alive  # dead agents don't signal
    attenuation = attenuation.at[receiver_idx].set(0.0)  # don't hear yourself
    
    # Weighted sum of nearby signals (or top-K)
    weighted_signals = agent_signals * attenuation[:, None]  # (N, 8)
    
    # Select top-4 by attenuation (loudest signals)
    top4_idx = jnp.argsort(-attenuation)[:4]
    received = agent_signals[top4_idx]  # (4, 8) -> flatten to (32,)
    return received.flatten()
```

**Problem**: The naive approach is O(N^2) -- each agent checks distance to all others. For N=10,000, that's 100M distance computations per step.

**Solution**: Spatial hashing. Divide the world into coarse cells (e.g., 32x32 grid of 16x16 cells). Each coarse cell maintains a list of agent indices. To find neighbors within `signal_range`, only check agents in the same and adjacent coarse cells.

In JAX, this is implemented as:
1. Compute coarse cell index for each agent: `cell = (pos / cell_size).astype(int)`.
2. Build a fixed-size agent list per cell: `cell_agents[cell_y, cell_x, slot]` = agent_id. Fixed slots (e.g., 32 per cell) with padding.
3. For each agent, read the 3x3 neighborhood of coarse cells, compute distances, find top-4.

This reduces complexity from O(N^2) to O(N * K) where K is the max agents per coarse neighborhood (~100-200).

### 6.3 Signal Reception Input

Each agent receives the top-4 strongest signals as its communication input: 4 signals x 8 channels = 32 values. These are ordered by signal strength (loudest first). If fewer than 4 neighbors are in range, remaining slots are zeros.

This is a fixed-size input that the GRU can learn to process. The ordering by strength provides a natural "attention" mechanism where closer/louder agents dominate the input.

### 6.4 Emergent Communication Analysis

We do NOT design what signals mean. But we track:
- **Signal entropy**: Are agents emitting structured signals or noise? Low entropy = structured.
- **Mutual information**: Between an agent's signal and its state (food_nearby, danger_nearby). High MI = informative signals.
- **Behavioral correlation**: Do other agents change behavior in response to signals? Measure action variance conditioned on received signals.
- **Signal clustering**: Do signals form discrete categories (proto-words)?

These metrics are computed periodically (every 1000 generations) during analysis, not every step.

---

## 7. Logging and Observation

### 7.1 Per-Step Metrics (Computed Every Step, Logged Every `log_interval` Steps)

| Metric | Description |
|--------|-------------|
| `population_alive` | Number of alive agents |
| `mean_energy` | Average energy of alive agents |
| `mean_hydration` | Average hydration |
| `mean_health` | Average health |
| `mean_age` | Average age |
| `deaths_this_step` | Number of deaths |
| `births_this_step` | Number of births |
| `total_food_in_world` | Sum of food grid |
| `mean_move_force` | Average movement intensity |
| `mean_signal_magnitude` | Average L2 norm of emitted signals |

These are cheap to compute (reductions over agent arrays) and are accumulated in a ring buffer, flushed to TensorBoard/W&B every `log_interval` (default: 100 steps).

### 7.2 Per-Epoch Metrics (Computed Every `epoch_length` Steps, Default: 1000)

| Metric | Description |
|--------|-------------|
| `generation_mean` | Average generation number of living agents |
| `generation_max` | Maximum generation number |
| `fitness_distribution` | Histogram of selection scores |
| `spatial_distribution` | Heatmap of agent positions |
| `food_distribution` | Heatmap of remaining food |
| `signal_entropy` | Entropy of emitted signals across population |
| `behavior_diversity` | Average pairwise distance in behavior descriptor space |
| `survival_curve` | Age distribution of living agents |
| `reproduction_rate` | Births per step, averaged over epoch |
| `mutation_rate_mean` | Average sigma across population |

### 7.3 Emergence Detection (Computed Every `analysis_interval`, Default: 10,000 Steps)

**Communication emergence**:
- Compute MI(signal, state) for each agent, average over population.
- Track over time: rising MI indicates learned communication.
- Cluster signals using K-means on the population's emitted signals. If clusters become stable and correlated with environmental states, proto-language has emerged.

**Cooperation emergence**:
- Track `share_food` action frequency and correlation with recipient's need (low energy).
- Measure reciprocity: do agents that share food receive food back more often?
- Detect spatial clustering: do agents form groups that persist over time?

**Specialization emergence**:
- Cluster agents by behavioral descriptor (PCA + K-means on behavior vectors).
- If clusters are stable across generations and show distinct behavioral profiles (e.g., "foragers" vs "scouts"), specialization has emerged.

### 7.4 Visualization

**Real-time** (optional, for debugging/demos):
- Simple 2D renderer using matplotlib or pygame.
- Show world grid (food=green, water=blue, agents=colored dots).
- Can be detached from simulation (reads from shared memory or snapshots).
- Default: OFF during training (too slow), ON for demo runs with <1000 agents.

**Post-hoc**:
- Replay from checkpoints: load simulation state, re-render at arbitrary speed.
- Static plots generated from logged metrics (evolution curves, heatmaps, signal analysis).
- Jupyter notebooks in `/home/azureuser/genesis/notebooks/` for interactive analysis.

### 7.5 Checkpointing

**Full checkpoint** (every `checkpoint_interval`, default: 50,000 steps):
- Save the complete simulation state pytree using `orbax` (JAX checkpointing library) or `jnp.save`.
- Includes: world grid, all agent body states, all brain weights, all hidden states, RNG state, step counter, configuration.
- Checkpoint size estimate: brain weights dominate at ~1.65 GB (fp16) + world state ~11 MB + body states <1 MB = ~1.7 GB per checkpoint.
- With 10 checkpoints retained: ~17 GB disk usage. Well within 435 GB available.

**Lightweight checkpoint** (every `light_checkpoint_interval`, default: 10,000 steps):
- Save only: metrics summary, population statistics, top-10 agent brain weights, RNG state, step counter.
- Size: ~10 MB. Used for fast resume and analysis.

**Resume**: Load checkpoint, reconstruct all JAX arrays, resume from the saved step. The RNG state ensures exact reproducibility.

---

## 8. TRIBE v2 Integration

### 8.1 Conceptual Bridge

The core research question: **Do GRU agents that evolve in a virtual world develop internal representations that resemble the human brain's response patterns?**

TRIBE v2 maps media stimuli to predicted brain activity (20,484 cortical vertices). In Genesis, we reverse the question: instead of mapping stimuli to brain, we extract GRU hidden state activations and ask whether they are predictable by (or correlated with) brain-like representations.

The analysis pipeline:
1. Design "stimulus events" for the evolved agents (specific environmental scenarios).
2. Record GRU hidden activations (128-dim) while agents experience these scenarios.
3. Use representational similarity analysis (RSA) to compare GRU representations to human brain representations (from TRIBE v2 predictions for analogous stimuli).

### 8.2 Activation Extraction

At analysis checkpoints (not every step -- this is offline analysis):

```python
def extract_activations(brain_weights, brain_hidden, scenarios, n_steps=100):
    """
    Run selected agents through controlled scenarios and record hidden states.
    
    scenarios: list of (world_state, description) -- e.g., "food nearby", "predator approaching", "signal heard"
    Returns: dict of {scenario_name: (n_agents, n_steps, 128)} activation trajectories
    """
    activations = {}
    for scenario_name, world_state in scenarios:
        hidden = jnp.zeros((n_agents, 128))  # fresh start
        trajectory = []
        for step in range(n_steps):
            obs = compute_observations(world_state, agent_state)
            hidden, actions = batched_forward(brain_weights, hidden, obs)
            trajectory.append(hidden)
            world_state, agent_state = world_step(world_state, agent_state, actions)
        activations[scenario_name] = jnp.stack(trajectory, axis=1)  # (n_agents, n_steps, 128)
    return activations
```

### 8.3 TRIBE v2 Comparison

**Prerequisite**: Install TRIBE v2 (`tribev2` package) and the `neuralset` events library. Based on the patterns in `/home/azureuser/brain_guided/pilot.py`, the installation requires:
```
pip install tribev2 neuralset
# or clone from: git clone https://github.com/facebookresearch/tribev2
```

**Analysis approach**:

1. **Design analogous stimuli**: Create short video clips that depict scenarios analogous to what Genesis agents experience -- e.g., a scene with food appearing, a threatening agent approaching, a social gathering. These do not need to be pixel-perfect matches; they need to evoke the same high-level categories.

2. **Run TRIBE v2 on analogous stimuli**: Get predicted brain activations (20,484 vertices per TR) for each scenario using the pipeline from `pilot.py` lines 29-34.

3. **Compute RSA (Representational Similarity Analysis)**:
   - Build a **representational dissimilarity matrix (RDM)** for the GRU agents: for each pair of scenarios, compute `1 - cosine_similarity` between the mean GRU hidden states (averaged over agents and timesteps). Matrix shape: `(n_scenarios, n_scenarios)`.
   - Build an RDM for the TRIBE v2 brain predictions: same metric on the 20,484-dim brain vectors.
   - Compute **Spearman correlation** between the upper triangles of the two RDMs. High correlation means the GRU and brain organize information similarly.

4. **Per-region analysis**: Using the Destrieux atlas parcellation (as in the EXPERIMENT_SPEC.md), compute RSA separately for visual cortex (V1/V2), temporal cortex (IT), and prefrontal cortex. This reveals which brain regions the GRU's representations most resemble.

5. **Temporal analysis**: Track how RSA correlation changes across evolutionary time. Does brain-similarity increase as agents become more competent? This would be a key finding.

### 8.4 When to Run Analysis

- **Every 50,000 steps**: Lightweight activation extraction from top-100 agents across 5 standard scenarios. Compute RSA. Log correlation values.
- **Major checkpoints** (every 200,000 steps or at milestones): Full analysis with all scenarios, per-region breakdown, temporal dynamics, and visualization.
- **Final analysis**: At the end of a long run, comprehensive comparison including statistical tests (permutation tests for RSA significance).

### 8.5 Connection to Existing TRIBE v2 Infrastructure

The `tribe_bridge.py` module handles the PyTorch/JAX boundary:
- TRIBE v2 runs in PyTorch (as seen in the existing codebase).
- GRU activations are in JAX.
- The bridge converts JAX arrays to NumPy (zero-copy via `np.asarray(jax_array)`) then to PyTorch tensors for TRIBE v2 comparison.
- Since TRIBE v2 analysis is offline (not in the simulation loop), this boundary crossing has no performance impact.

---

## 9. Implementation Phases

### Phase 1: Minimum Viable World (Days 1-4)

**Goal**: A running simulation with agents moving, eating, and dying. No evolution yet.

**Tasks**:
1. Set up project structure and install dependencies (`jax[cuda12]`, `flax`, `optax`, `orbax`, `chex`).
2. Implement `config.py` with all hyperparameters as a frozen dataclass.
3. Implement `world/grid.py`: terrain generation (Perlin noise), food/water initialization.
4. Implement `world/resources.py`: food regrowth (logistic), basic depletion.
5. Implement `agent/body.py`: body state struct, metabolism (energy/hydration decay).
6. Implement `agent/brain.py`: GRU definition, random initialization, single-agent forward.
7. Implement batched forward with `jax.vmap`.
8. Implement `world/observations.py`: sector-based observation computation.
9. Implement `agent/actions.py`: action interpretation (movement, eating, drinking).
10. Implement `world/physics.py`: movement, collision resolution.
11. Implement `simulation/state.py`: complete state pytree.
12. Implement `simulation/loop.py`: single `jax.jit`-compiled step function.
13. Implement basic logging (step count, population, mean energy to stdout).

**Milestone**: 1,000 agents running at >1000 steps/s. Agents wander randomly (random brains), eat when they stumble on food, and die when energy runs out. Population declines steadily (no reproduction).

**Validation**:
- Profile the step function with `jax.profiler` to verify GPU utilization.
- Check that food depletes where agents eat and regrows elsewhere.
- Verify death conditions trigger correctly.
- Confirm observation vectors contain sensible values.

### Phase 2: Evolution (Days 5-8)

**Goal**: Agents reproduce and evolve. Population sustains itself.

**Tasks**:
1. Implement `evolution/fitness.py`: selection score computation.
2. Implement `evolution/selection.py`: tournament selection.
3. Implement `evolution/mutation.py`: Gaussian weight perturbation with self-adaptive sigma.
4. Implement `evolution/crossover.py`: uniform crossover for sexual reproduction.
5. Implement `evolution/population.py`: death/birth/slot management, mate signaling logic.
6. Integrate evolution into the simulation loop: when agents die, spawn offspring.
7. Add the hydration system (water sources, drinking action).
8. Add day/night cycle and temperature.
9. Implement `logging/checkpoint.py`: save/resume.
10. Implement `logging/tensorboard.py`: metric logging.

**Milestone**: Self-sustaining population. Agents evolve basic foraging behavior (move toward food, eat when hungry). Population stabilizes at some carrying capacity.

**Validation**:
- Mean survival age should increase over generations.
- Food-eaten per lifetime should increase.
- Population should stabilize (not go extinct, not explode).
- Checkpoint save/resume produces identical continuation.
- Verify no VRAM leaks over long runs (10+ minutes).

### Phase 3: Communication and Social Behavior (Days 9-12)

**Goal**: Enable communication, observe emergence of signaling.

**Tasks**:
1. Implement `communication/signals.py`: signal emission from agent actions.
2. Implement `world/spatial.py`: spatial hashing for neighbor queries.
3. Implement `communication/reception.py`: signal gathering with attenuation.
4. Add signal channels to observation vector (the 32-dim communication input).
5. Add `share_food` and `attack` actions with world effects.
6. Implement `analysis/emergence.py`: signal entropy, MI(signal, state), behavioral clustering.
7. Scale to 5,000 agents and verify 1000+ steps/s.
8. Add seasonal resource variation.
9. Add scarcity events.

**Milestone**: Agents can emit and receive signals. Whether they use them meaningfully is observed, not forced. The emergence detection system can measure if/when communication arises.

**Validation**:
- Signal entropy should decrease over evolutionary time (if communication emerges).
- MI(signal, environmental_state) should increase.
- Compare population fitness with and without the communication channel (ablation: set communication input to zeros).
- Performance: 5,000 agents at 1000+ steps/s.

### Phase 4: Analysis and TRIBE v2 Integration (Days 13-16)

**Goal**: Extract and analyze evolved agent representations. Compare to brain data.

**Tasks**:
1. Install TRIBE v2 and dependencies.
2. Implement `analysis/activations.py`: controlled scenario activation extraction.
3. Implement `analysis/tribe_bridge.py`: JAX-to-PyTorch bridge, RSA computation.
4. Design 10-20 stimulus scenarios (food_near, food_far, danger, social, signal, dark, cold, etc.).
5. Create analogous video stimuli for TRIBE v2 processing.
6. Run RSA analysis on evolved agents vs. TRIBE v2 brain predictions.
7. Implement per-region analysis (Destrieux atlas parcellation).
8. Implement temporal analysis (RSA over evolutionary time).
9. Generate analysis notebooks and visualization.

**Milestone**: Quantitative comparison between evolved GRU representations and human brain predictions. Results (whether positive or null) documented.

**Validation**:
- RSA computation produces valid Spearman correlations.
- Permutation tests establish statistical significance.
- Results are reproducible across random seeds.

### Phase 5: Scale, Optimize, and Explore (Days 17+)

**Goal**: Scale to full capacity, run long experiments, explore parameter space.

**Tasks**:
1. Scale to 10,000 agents with fp16 inference.
2. Implement novelty search as optional selection pressure.
3. Add more complex terrain (barriers, bridges, islands).
4. Run long experiments (millions of steps) overnight.
5. Sweep hyperparameters: mutation rate, tournament size, hidden size.
6. Comprehensive TRIBE v2 analysis on the best runs.
7. Implement post-hoc visualization (replay, lineage trees).
8. Write up findings.

**Milestone**: Publication-quality results on whether evolved artificial life develops brain-like representations.

---

## 10. Risks and Decisions

### 10.1 Critical Risks

**Risk 1: Evolutionary Stagnation**
- *What*: Population converges to a local minimum (e.g., all agents learn to sit on food and never move). Evolution stops producing better strategies.
- *Likelihood*: HIGH. This is the most common failure mode in neuroevolution.
- *Mitigations*: (a) Self-adaptive mutation rates (sigma evolves with the agents). (b) Novelty search bonus (Phase 3+). (c) Environmental variability (seasons, scarcity events) prevent any single strategy from dominating. (d) Spatial structure naturally creates diverse niches. (e) Monitor behavior diversity metrics and intervene if they collapse.

**Risk 2: Premature Extinction**
- *What*: All agents die before evolution can discover foraging.
- *Likelihood*: MEDIUM. Especially in early phases before the world is tuned.
- *Mitigations*: (a) Minimum population floor with random respawning. (b) Generous initial resource levels. (c) Tunable decay rates. (d) Start with easy worlds and progressively increase difficulty (curriculum).

**Risk 3: Performance Below Target**
- *What*: Cannot achieve 1000 steps/s at target population.
- *Likelihood*: MEDIUM. The theoretical analysis shows it's tight for 10,000 agents.
- *Mitigations*: (a) Use float16 (bfloat16) for all brain computations (verified in VRAM analysis: enables 10k agents at ~1000 steps/s). (b) Start with 5,000 agents (comfortably hits 1300+ steps/s in fp32). (c) Profile aggressively in Phase 1 and optimize bottlenecks. (d) The observation computation (sector encoding) may be the real bottleneck -- benchmark it separately and simplify if needed. (e) Custom JAX kernels if vmap efficiency is poor (unlikely on H100 with XLA).

**Risk 4: Communication Never Emerges**
- *What*: Agents evolve to survive and reproduce without ever using the signal channel meaningfully.
- *Likelihood*: HIGH. Communication is a coordination problem that requires both sender and receiver to co-evolve. In many artificial life simulations, communication fails to emerge.
- *Mitigations*: (a) Design environments where cooperation provides a clear survival advantage (e.g., food sources that require multiple agents to harvest). (b) Make the signal range much larger than the vision range -- agents can "hear" further than they can "see." This makes signals uniquely useful. (c) Run for many generations (millions of steps). (d) Accept that a null result (communication doesn't emerge) is itself a finding worth analyzing.

**Risk 5: TRIBE v2 Comparison is Meaningless**
- *What*: GRU hidden states and human brain activity are so different in nature that any RSA correlation is noise.
- *Likelihood*: MEDIUM-HIGH. A 128-dim GRU and a 20,484-vertex cortical surface have fundamentally different structure and function.
- *Mitigations*: (a) Use carefully designed matched scenarios. (b) Include negative controls (random GRU weights should show zero RSA correlation; shuffled scenario labels should show zero correlation). (c) Compare to baseline models (untrained GRU, hand-coded agent). (d) Focus on relative comparisons (does evolution increase brain-similarity?) rather than absolute values.

### 10.2 Key Design Decisions

**Decision 1: JAX vs PyTorch**
- *Choice*: JAX for the simulation, PyTorch only for TRIBE v2 analysis.
- *Rationale*: JAX's `vmap` + `jit` is the natural fit for this workload (independent per-agent computations that need to be batched). PyTorch's `vmap` exists but is less mature for this pattern. JAX's functional paradigm also forces the simulation state to be a clean pytree, making checkpointing and analysis straightforward.
- *Risk*: JAX is not currently installed. Installation and CUDA 12.8 compatibility must be verified in Phase 1.

**Decision 2: GRU vs LSTM vs Transformer**
- *Choice*: GRU.
- *Rationale*: GRU has 33% fewer parameters than LSTM (3 gates vs 4), which directly translates to 33% less VRAM for agent weights and 33% faster inference. The memory capacity difference between GRU and LSTM is minimal for the hidden sizes we're using (128). Transformers require sequence buffers and quadratic attention, making them impractical for 10,000 agents running in real-time. GRU is the established choice in neuroevolution of recurrent agents (Ha & Schmidhuber 2018, "World Models").

**Decision 3: Continuous vs Discrete Actions**
- *Choice*: Continuous (all actions are real-valued).
- *Rationale*: Continuous actions are more natural for gradient-free evolution (no need for categorical sampling). They allow nuanced behavior (move slowly vs fast, eat a little vs a lot). The output activations (sigmoid/tanh) naturally bound the values.

**Decision 4: Overlapping vs Discrete Generations**
- *Choice*: Overlapping (continuous birth/death).
- *Rationale*: More biologically realistic. Allows niche differentiation (old experienced agents coexist with young explorers). Avoids artificial synchronization where all agents are replaced at once. More computationally efficient (no need to evaluate and replace the entire population simultaneously).

**Decision 5: Fixed Topology vs NEAT**
- *Choice*: Fixed topology (same GRU architecture for all agents, only weights evolve).
- *Rationale*: NEAT (NeuroEvolution of Augmenting Topologies, Stanley & Miikkulainen 2002) allows the network topology itself to evolve. While powerful, it makes batched GPU inference impossible -- agents with different topologies cannot be stacked into uniform tensors. Fixed topology is essential for the vmap-based parallelism that gives us 1000+ steps/s. The GRU hidden size (128) provides more than enough capacity for the behaviors we expect.

**Decision 6: Observation Format (Sector Encoding vs Raw Grid vs Raycasting)**
- *Choice*: Sector encoding (8 sectors, 5 features each).
- *Rationale*: Raw grid patches require large input dimensions (5x5x6=150) and waste capacity on nearby-but-empty cells. Raycasting is expensive (N agents x R rays x L steps = many memory accesses). Sector encoding is a compact summary (40 dims) that provides all essential information (where is food? water? other agents?) in a form the GRU can efficiently process. It is also rotation-invariant by construction (sectors are defined relative to the agent's facing direction).

**Decision 7: Signal Architecture (Grid-Based Propagation vs Direct Query)**
- *Choice*: Direct query with spatial hashing.
- *Rationale*: Grid-based signal propagation (convolution) requires updating the entire signal field every step, even for cells with no agents. It also introduces a 1-step delay (emit -> propagate -> receive). Direct query computes received signals on-demand, only for alive agents, and signals arrive instantly. Spatial hashing makes the neighbor query O(N*K) instead of O(N^2).

### 10.3 Experimental vs Proven Components

| Component | Status | Reference |
|-----------|--------|-----------|
| GRU brains with weight evolution | PROVEN | Such et al. 2017, Ha & Schmidhuber 2018 |
| Tournament selection | PROVEN | Standard ES, decades of use |
| Self-adaptive mutation rates | PROVEN | Schwefel 1981, Beyer & Schwefel 2002 |
| JAX vmap for batched per-agent inference | PROVEN | JAX documentation, Brax physics engine |
| Sector-based observations | MODERATELY PROVEN | Used in several ALife systems |
| Overlapping generations in ALife | PROVEN | Tierra (Ray 1991), Avida, many others |
| Emergent communication via ES | EXPERIMENTAL | Some success (Mordatch & Abbeel 2018), but not guaranteed |
| TRIBE v2 comparison with ALife | NOVEL | No prior work comparing evolved agent representations to brain encoding models |
| Novelty search + ES | PROVEN separately | Lehman & Stanley 2011; combining with continuous ALife is less tested |
| Spatial hashing for O(N*K) neighbor queries in JAX | PROVEN pattern | Used in particle simulations, Brax |

---

## Appendix: Dependency Installation Plan

```bash
# JAX with CUDA 12 support (must match CUDA 12.8)
pip install jax[cuda12]==0.5.x  # latest compatible version

# Neural network library (choose one)
pip install equinox  # PyTorch-like API, plays well with JAX pytrees
# OR: pip install flax  # Google's library, more established

# Utilities
pip install optax      # Optimizers (useful for optional gradient-based finetuning)
pip install orbax      # Checkpointing
pip install chex       # Testing/assertion utilities
pip install evosax     # Evolutionary strategies library for JAX (optional, for CMA-ES)

# Visualization and logging
pip install tensorboardX  # TensorBoard logging
pip install wandb         # Optional: Weights & Biases
pip install matplotlib    # Plotting
pip install pygame        # Optional: real-time rendering

# Analysis
pip install scikit-learn  # PCA, clustering for emergence analysis
pip install scipy         # RSA, statistical tests

# TRIBE v2 (for Phase 4)
pip install tribev2 neuralset  # or install from source
```

---

### Critical Files for Implementation

- `/home/azureuser/genesis/genesis/simulation/loop.py` -- The JIT-compiled simulation step function that composes world update, observation computation, brain forward pass, action execution, and death/birth. This is the performance-critical core.
- `/home/azureuser/genesis/genesis/agent/brain.py` -- The GRU neural network definition, weight initialization, single-agent forward function, and the `jax.vmap`-batched version. Everything depends on this being correct and fast.
- `/home/azureuser/genesis/genesis/world/observations.py` -- Sector-based observation computation that gathers environmental info into the 80-dim input vector for each agent. This is the most complex spatial operation and a potential performance bottleneck.
- `/home/azureuser/genesis/genesis/evolution/population.py` -- Population management: death detection, slot recycling, parent selection, offspring creation, and mutation. Must handle all edge cases (extinction prevention, density control, slot exhaustion).
- `/home/azureuser/genesis/genesis/analysis/tribe_bridge.py` -- The bridge between JAX-based GRU activations and PyTorch-based TRIBE v2 analysis. Handles activation extraction, RSA computation, and comparison to brain predictions using patterns from `/home/azureuser/brain_guided/pilot.py`.