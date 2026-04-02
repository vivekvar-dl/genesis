"""All hyperparameters for the v3 simulation."""

from dataclasses import dataclass


@dataclass(frozen=True)
class V3Config:
    """Single flat config for v3.  Frozen dataclass so JAX can treat it as static."""

    # -- World --
    grid_size: int = 512
    terrain_types: int = 6  # plains, forest, mountain, water, desert, cave
    terrain_octaves: int = 3
    terrain_seed: int = 42
    terrain_fertility: tuple = (1.0, 1.5, 0.3, 0.0, 0.1, 0.2)
    terrain_speed: tuple = (1.0, 0.7, 0.4, 0.2, 0.8, 0.5)
    terrain_move_cost: tuple = (1.0, 1.3, 2.0, 3.0, 1.2, 1.5)

    # -- Agents --
    max_agents: int = 1000
    vision_range: int = 10
    max_speed: float = 1.0
    max_turn_rate: float = 0.785  # pi/4
    base_move_cost: float = 0.0005

    # -- Objects --
    num_object_types: int = 7   # 0=none,1=stick,2=stone,3=berry,4=herb,5=flint,6=fiber
    num_craft_types: int = 6    # 0=none,1=axe,2=shelter_kit,3=torch,4=sharp_stone,5=medicine
    num_item_types: int = 12    # 0=empty,1-6=raw,7-11=crafted (total type space)
    inventory_size: int = 3
    object_spawn_rate: float = 0.05   # fraction of eligible cells with objects
    object_respawn_rate: float = 0.001

    # -- Predators --
    num_predators: int = 30
    predator_speed: float = 1.5
    predator_chase_range: float = 20.0
    predator_damage: float = 0.15
    predator_fear_group_size: int = 5
    predator_patrol_radius: float = 40.0

    # -- Brain --
    perception_dim: int = 64
    social_dim: int = 32
    memory_dim: int = 32
    memory_slots: int = 4
    hidden_size: int = 128

    # -- Observations --
    num_sectors: int = 8
    features_per_sector: int = 11
    internal_dims: int = 5       # energy, hydration, health, temperature, age
    inventory_dims: int = 3      # slot_value / 12.0 per slot
    comm_dims: int = 32          # 4 signals x 8 channels
    env_dims: int = 4            # time, season, weather, light
    memory_read_dims: int = 32

    # -- Actions --
    action_size: int = 22

    # -- Evolution --
    tournament_size: int = 7
    mutation_sigma: float = 0.02
    mutation_tau: float = 0.05
    birth_energy_fraction: float = 0.4

    # -- Metabolism --
    base_energy_decay: float = 0.001
    base_hydration_decay: float = 0.0005
    temperature_comfort: float = 0.6
    temperature_damage: float = 0.002
    food_energy_gain: float = 0.15
    water_hydration_gain: float = 0.2
    max_age: int = 10000
    food_growth_rate: float = 0.02
    food_eat_amount: float = 0.03
    food_initial_density: float = 0.3

    # -- Seasons / weather --
    day_length: int = 200
    year_length: int = 4000
    season_food_multipliers: tuple = (1.5, 1.0, 0.7, 0.3)
    storm_probability: float = 0.002    # per step
    storm_duration: int = 50
    drought_probability: float = 0.001
    drought_duration: int = 100

    # -- Cooperation --
    cooperation_radius: float = 10.0
    danger_damage: float = 0.008
    protection_threshold: int = 2
    rich_food_density: float = 0.20

    # -- Communication --
    signal_range: float = 30.0
    max_heard: int = 4
    num_signal_channels: int = 8

    # -- Attack --
    attack_damage: float = 0.1
    attack_range: float = 2.0

    # -- Misc --
    seed: int = 42

    @property
    def obs_size(self) -> int:
        """Total observation vector length."""
        return (self.num_sectors * self.features_per_sector
                + self.internal_dims
                + self.inventory_dims
                + self.comm_dims
                + self.env_dims
                + self.memory_read_dims)
