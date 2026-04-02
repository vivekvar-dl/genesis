# Genesis World v3 — "The Third World"

## Philosophy
We are gods. We give them a rich world with physics, objects, weather,
predators, and raw materials. They start with nothing — no knowledge,
no language, no tools. Everything they become, they figure out.

## World
- 512x512 grid, Perlin terrain (plains, forest, mountain, water, desert, cave)
- Day/night cycle (200 steps), seasons (4000 steps)
- Weather events: storms (damage + movement penalty), droughts (food dies)
- Roaming predators: NPC hunter packs that patrol, chase nearby agents, deal damage
- Temperature: varies by terrain, time, season. Extreme = death.

## Objects (scattered in world, can be picked up)
| Object | Where Found | Use |
|--------|------------|-----|
| Stick | Forest floor | Crafting, tool |
| Stone | Mountain, plains | Crafting, weapon |
| Berry | Forest | Eat (some poison, some safe) |
| Herb | Plains | Eat to heal |
| Flint | Cave, mountain | Fire starting |
| Fiber | Plains, forest | Crafting rope/shelter |

## Crafting (combine 2 objects in inventory)
| Recipe | Result | Effect |
|--------|--------|--------|
| Stick + Stone | Axe | Harvest wood faster, weapon vs predator |
| Stick + Fiber | Shelter-kit | Place to build shelter (reduces temp damage) |
| Flint + Stick | Torch | Light at night, scares predators |
| Stone + Stone | Sharp-stone | Better weapon |
| Herb + Berry | Medicine | Big health restore |

## Agent Body
- Health, energy, hydration, temperature comfort
- Inventory: 3 slots (carry up to 3 objects)
- Can pick up, drop, use, craft, build, eat, drink, signal, mark, attack

## Agent Brain — Hybrid Architecture
NOT just a GRU. Three modules evolved together:

### 1. Perception Encoder (small MLP)
- Processes raw observations into a compact representation
- Input: sector features + internal state + environment
- Output: 64-dim perception vector

### 2. Social Attention (over neighbor signals)
- Attends to received signals from nearby agents
- Learns WHO to listen to and WHAT to focus on
- Input: top-4 received signals (4 x 8 = 32)
- Attention: query from own state, keys from signals
- Output: 32-dim social context

### 3. Core Memory (GRU + Working Memory)
- GRU: temporal processing (hidden_size=128)
- Working Memory: 4 slots x 32 dims = 128 extra memory
  - Each step: agent can READ from memory (attention over slots)
  - Each step: agent can WRITE to one slot (gated write)
  - This gives episodic memory — "I saw poison berry at location X"
- Input: perception (64) + social context (32) + memory read (32)
- Output: 128-dim state

### 4. Action Head (linear)
- Input: core state (128) + memory read (32)
- Output: all actions (movement, eat, pick up, drop, craft, use, signal, etc.)

Total params per agent: ~120K (up from 82K)

## Actions (22 outputs)
| # | Action | Activation | Effect |
|---|--------|-----------|--------|
| 0 | move_force | sigmoid | Forward movement |
| 1 | turn | tanh | Turn left/right |
| 2 | eat | sigmoid | Eat item in slot 0 or food on ground |
| 3 | drink | sigmoid | Drink if near water |
| 4 | pick_up | sigmoid | Pick up nearest object into empty slot |
| 5 | drop | sigmoid | Drop item from slot 0 |
| 6 | use_item | sigmoid | Use item in slot 0 (weapon, torch, etc.) |
| 7 | craft | sigmoid | Combine slot 0 + slot 1 → crafted item |
| 8 | build | sigmoid | Place buildable item at current position |
| 9 | attack | sigmoid | Attack nearest agent/predator |
| 10 | share | sigmoid | Give slot 0 item to nearest agent |
| 11 | mark | sigmoid | Mark current cell |
| 12 | mate_signal | sigmoid | Willingness to reproduce |
| 13-20 | signal[8] | tanh | Communication channels |
| 21 | memory_write_gate | sigmoid | How strongly to write to memory |

## Observations (expanded)
- 8 sectors x 11 features: food, water, agent, terrain, food_density,
  marker, death, PREDATOR_dist, OBJECT_dist, SHELTER_dist, SIGNAL_strength
- Internal: energy, hydration, health, temperature, age (5)
- Inventory: 3 slots x one-hot object type (3 x 7 = 21)
- Communication: top-4 signals (32)
- Environment: time, season, weather, light (4)
- Memory read: 32
Total obs: 88 + 5 + 21 + 32 + 4 + 32 = 182

## Predators (NPC)
- 10-20 predator packs of 3
- Each pack patrols a territory (random walk within region)
- When agent is within chase_range (20), predator chases at 1.5x agent speed
- Predator attack: 0.2 health damage per step in contact
- Predators avoid fire (torch/campfire)
- Predators avoid groups of 5+ agents
- Predators visible in observations (sector: predator_dist)

## Evolution
- Same as before: tournament selection, Gaussian mutation, self-adaptive sigma
- Body params evolve: speed, vision, efficiency, signal range, inventory preference
- Brain modules evolved together as one genome

## What We Expect to Emerge
1. Tool crafting (agents figure out stick+stone = weapon)
2. Predator alarm calls (distinct signals when predator nearby)
3. Food sharing / trading
4. Shelter building near water
5. Poison avoidance (learn from deaths, warn others)
6. Division of labor (gatherers vs craftsmen vs scouts)
7. Fire use (torch scares predators — agents near torch-wielders survive)
8. Proto-language with compositional structure (WHAT + WHERE signals)
