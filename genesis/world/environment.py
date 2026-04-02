"""Global environment state: time of day, lighting, seasons, temperature.

All outputs are JAX scalars so this is fully jit-compatible.
"""

import jax
import jax.numpy as jnp

from genesis.config import WorldConfig


def compute_environment(
    step: jax.Array | int,
    config: WorldConfig,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Derive environmental variables from the global simulation step.

    Args:
        step: Current simulation step (scalar int or int32 array).
        config: WorldConfig with day_length, year_length,
                season_food_multipliers.

    Returns:
        Tuple of four float32 scalars:
            time_of_day   — in [0, 1), fraction of the current day cycle.
            light_level   — in [0, 1], peaks at midnight=0/1, trough at 0.5.
                            Interpretation: 1.0 = noon (full light),
                            0.0 = midnight (no light).
            season_factor — seasonal food multiplier (interpolated).
            base_temperature — in [0, 1], varies with time-of-day and season.
    """
    step_f = jnp.float32(step)

    # ── Time of day ────────────────────────────────────────────
    time_of_day = jnp.mod(step_f, config.day_length) / config.day_length  # [0, 1)

    # Light peaks at time_of_day=0.5 (midday), trough at 0.0/1.0 (midnight).
    light_level = 0.5 + 0.5 * jnp.cos(2.0 * jnp.pi * (time_of_day - 0.5))

    # ── Season ─────────────────────────────────────────────────
    year_progress = jnp.mod(step_f, config.year_length) / config.year_length  # [0, 1)

    # Four seasons of equal length. Smoothly interpolate between multipliers
    # so there are no hard jumps.
    mults = jnp.array(config.season_food_multipliers, dtype=jnp.float32)  # (4,)
    season_pos = year_progress * 4.0  # [0, 4)
    season_idx = jnp.int32(jnp.floor(season_pos)) % 4
    frac = season_pos - jnp.floor(season_pos)
    next_idx = (season_idx + 1) % 4
    season_factor = mults[season_idx] * (1.0 - frac) + mults[next_idx] * frac

    # ── Temperature ────────────────────────────────────────────
    # Base temperature: warm at midday, cool at midnight.
    day_temp = 0.5 + 0.3 * jnp.cos(2.0 * jnp.pi * (time_of_day - 0.5))
    # Seasonal offset: warmer in spring/summer (season 0-1), cooler in
    # autumn/winter (2-3).
    season_temp_offset = 0.2 * jnp.cos(2.0 * jnp.pi * year_progress)
    base_temperature = jnp.clip(day_temp + season_temp_offset, 0.0, 1.0)

    return time_of_day, light_level, season_factor, base_temperature
