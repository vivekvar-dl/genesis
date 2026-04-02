"""All hyperparameters for the Genesis simulation."""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class WorldConfig:
    grid_size: int = 512
    # Terrain
    terrain_types: int = 5  # 0=plains, 1=forest, 2=mountain, 3=water, 4=desert
    terrain_octaves: int = 3
    terrain_seed: int = 42
    # Food
    food_growth_rate: float = 0.02
    food_eat_amount: float = 0.03
    food_initial_density: float = 0.3
    # Terrain fertility: plains, forest, mountain, water, desert
    terrain_fertility: tuple = (1.0, 1.5, 0.3, 0.0, 0.1)
    # Terrain speed: plains, forest, mountain, water, desert
    terrain_speed: tuple = (1.0, 0.7, 0.4, 0.2, 0.8)
    terrain_move_cost: tuple = (1.0, 1.3, 2.0, 3.0, 1.2)
    # Day/night
    day_length: int = 200  # steps per full day cycle
    # Seasons
    year_length: int = 4000  # steps per year (20 days)
    season_food_multipliers: tuple = (1.5, 1.0, 0.7, 0.3)  # spring, summer, autumn, winter
    # Scarcity
    scarcity_interval: int = 5000
    scarcity_severity: float = 0.1


@dataclass(frozen=True)
class AgentConfig:
    max_agents: int = 1000
    # Vision
    vision_range: int = 10
    num_sectors: int = 8
    features_per_sector: int = 9
    # Internal state dims
    internal_dims: int = 5  # energy, hydration, health, age_norm, speed_norm
    # Communication input: top-4 signals × 8 channels
    comm_input_dims: int = 32
    # Environment dims
    env_dims: int = 3  # time_of_day, temperature, light
    # Metabolism
    base_energy_decay: float = 0.001
    base_hydration_decay: float = 0.0005
    temperature_comfort: float = 0.6
    temperature_damage: float = 0.002
    # Food/water gains
    food_energy_gain: float = 0.15
    water_hydration_gain: float = 0.2
    # Movement
    max_speed: float = 1.0
    max_turn_rate: float = 0.785  # pi/4
    base_move_cost: float = 0.0005
    # Death
    max_age: int = 10000
    # Attack
    attack_damage: float = 0.1
    attack_range: float = 2.0
    # Sharing
    share_amount: float = 0.05

    @property
    def obs_size(self) -> int:
        return (self.num_sectors * self.features_per_sector
                + self.internal_dims
                + self.comm_input_dims
                + self.env_dims)

    @property
    def action_size(self) -> int:
        return 16  # move, turn, eat, drink, attack, mate, share, mark, signal[8]


@dataclass(frozen=True)
class BrainConfig:
    hidden_size: int = 128
    use_bfloat16: bool = False  # fp32 for Phase 1, bf16 for scaling


@dataclass(frozen=True)
class EvolutionConfig:
    tournament_size: int = 7
    mutation_sigma: float = 0.02
    mutation_tau: float = 0.05  # self-adaptive rate
    crossover_prob: float = 0.5
    elite_fraction: float = 0.01
    min_population_fraction: float = 0.1
    mating_distance: float = 20.0
    birth_energy_fraction: float = 0.4
    reproduction_energy_threshold: float = 0.5
    mate_signal_threshold: float = 0.5


@dataclass(frozen=True)
class SimConfig:
    world: WorldConfig = field(default_factory=WorldConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    brain: BrainConfig = field(default_factory=BrainConfig)
    evolution: EvolutionConfig = field(default_factory=EvolutionConfig)
    # Logging
    log_interval: int = 100
    checkpoint_interval: int = 50000
    analysis_interval: int = 10000
    # RNG
    seed: int = 42


DEFAULT_CONFIG = SimConfig()
