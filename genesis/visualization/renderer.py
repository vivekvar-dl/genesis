"""Visualization renderer for Genesis simulation.

Saves PNG images to disk — no display needed (headless compatible).
Uses the 'Agg' backend so matplotlib never tries to open a window.
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import numpy as np
import jax.numpy as jnp
from matplotlib.collections import PathCollection

# ── Terrain color map ─────────────────────────────────────────────
# 0=plains, 1=forest, 2=mountain, 3=water, 4=desert
TERRAIN_COLORS = [
    '#90EE90',  # plains:   light green
    '#228B22',  # forest:   dark green
    '#808080',  # mountain: gray
    '#4169E1',  # water:    royal blue
    '#DEB887',  # desert:   sandy
]
TERRAIN_LABELS = ['Plains', 'Forest', 'Mountain', 'Water', 'Desert']

TERRAIN_CMAP = mcolors.ListedColormap(TERRAIN_COLORS)
TERRAIN_NORM = mcolors.BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5, 4.5], TERRAIN_CMAP.N)


def _to_numpy(x):
    """Convert JAX or numpy array to plain numpy."""
    if hasattr(x, 'to_py'):
        return np.asarray(x)
    return np.asarray(x)


def _get_alive_data(state):
    """Extract positions, directions, and metadata for alive agents."""
    alive = _to_numpy(state['alive']).astype(bool)
    px = _to_numpy(state['position_x'])[alive]
    py = _to_numpy(state['position_y'])[alive]
    direction = _to_numpy(state['direction'])[alive]
    energy = _to_numpy(state['energy'])[alive]
    hydration = _to_numpy(state['hydration'])[alive]
    health = _to_numpy(state['health'])[alive]
    generation = _to_numpy(state['generation'])[alive]
    age = _to_numpy(state['age'])[alive]
    indices = np.where(alive)[0]
    return px, py, direction, energy, hydration, health, generation, age, indices


def _style_dark(ax, title=None):
    """Apply dark background styling to an axes."""
    ax.set_facecolor('#1a1a2e')
    if title:
        ax.set_title(title, color='white', fontsize=11, fontweight='bold', pad=6)
    ax.tick_params(colors='#aaaaaa', labelsize=7)
    for spine in ax.spines.values():
        spine.set_color('#333355')


def _draw_world(ax, state, config, show_legend=True):
    """Draw the world map with terrain, food overlay, and agents on the given axes."""
    terrain = _to_numpy(state['terrain'])
    food = _to_numpy(state['food'])
    grid_size = config.world.grid_size

    # Terrain base layer
    ax.imshow(terrain, cmap=TERRAIN_CMAP, norm=TERRAIN_NORM,
              origin='upper', aspect='equal', interpolation='nearest',
              extent=[0, grid_size, grid_size, 0])

    # Food overlay: green tint with alpha proportional to food density
    food_rgba = np.zeros((grid_size, grid_size, 4), dtype=np.float32)
    food_rgba[:, :, 1] = 1.0  # green channel
    food_rgba[:, :, 3] = np.clip(food * 0.5, 0.0, 0.5)  # alpha
    ax.imshow(food_rgba, origin='upper', aspect='equal', interpolation='nearest',
              extent=[0, grid_size, grid_size, 0])

    # Agents as dots
    px, py, direction, energy, hydration, health, generation, age, indices = _get_alive_data(state)

    if len(px) > 0:
        # Color by generation: cool (blue) = old gen, hot (red/yellow) = new gen
        max_gen = max(float(generation.max()), 1.0)
        gen_norm = generation.astype(float) / max_gen

        # Size scaled by energy: min 4, max 40
        sizes = 4 + energy * 36

        scatter = ax.scatter(px, py, c=gen_norm, cmap='plasma', s=sizes,
                             alpha=0.85, edgecolors='white', linewidths=0.3,
                             vmin=0, vmax=1, zorder=5)
    else:
        scatter = None

    ax.set_xlim(0, grid_size)
    ax.set_ylim(grid_size, 0)

    if show_legend:
        # Terrain legend
        patches = [mpatches.Patch(color=TERRAIN_COLORS[i], label=TERRAIN_LABELS[i])
                   for i in range(5)]
        leg = ax.legend(handles=patches, loc='lower left', fontsize=6,
                        framealpha=0.7, facecolor='#1a1a2e', edgecolor='#555577',
                        labelcolor='white')

    return scatter


def render_world(state, config, save_path, step=None):
    """Render the full world state as a PNG image.

    Creates a figure with:
    - Main panel: world map showing terrain, food density overlay, and agents as dots
    - Agent dots colored by generation (cool=old gen, hot=new gen)
    - Agent size scaled by energy

    Args:
        state: simulation state dict
        config: SimConfig
        save_path: where to save the PNG
        step: optional step number for title
    """
    fig, ax = plt.subplots(figsize=(10, 10), dpi=120)
    fig.patch.set_facecolor('#0f0f23')
    _style_dark(ax)

    scatter = _draw_world(ax, state, config)

    # Title
    alive_count = int(np.sum(_to_numpy(state['alive']).astype(bool)))
    title = f'Genesis World  |  Population: {alive_count}'
    if step is not None:
        title = f'Step {step:,}  |  {title}'
    ax.set_title(title, color='white', fontsize=14, fontweight='bold', pad=10)

    # Colorbar for generation
    if scatter is not None:
        cbar = fig.colorbar(scatter, ax=ax, shrink=0.6, pad=0.02)
        cbar.set_label('Generation (normalized)', color='white', fontsize=9)
        cbar.ax.tick_params(colors='#aaaaaa', labelsize=7)

    plt.tight_layout(pad=1.0)
    fig.savefig(save_path, facecolor=fig.get_facecolor(), bbox_inches='tight')
    plt.close(fig)


def render_dashboard(state, config, save_path, metrics_history=None, step=None):
    """Render a 2x2 dashboard.

    Top-left:     World map with agents
    Top-right:    Agent density heatmap
    Bottom-left:  Energy/hydration/health distribution histograms
    Bottom-right: Evolution curves (if metrics_history provided)

    Args:
        state: simulation state dict
        config: SimConfig
        save_path: where to save PNG
        metrics_history: optional list of dicts with keys
            {step, alive, avg_energy, avg_hydration, avg_health, avg_age, avg_gen}
        step: optional step number
    """
    fig, axes = plt.subplots(2, 2, figsize=(16, 14), dpi=120)
    fig.patch.set_facecolor('#0f0f23')

    alive_count = int(np.sum(_to_numpy(state['alive']).astype(bool)))
    suptitle = f'Genesis Dashboard  |  Population: {alive_count}'
    if step is not None:
        suptitle = f'Step {step:,}  |  {suptitle}'
    fig.suptitle(suptitle, color='white', fontsize=16, fontweight='bold', y=0.98)

    # ── Top-left: World map ───────────────────────────────────────
    ax_world = axes[0, 0]
    _style_dark(ax_world, 'World Map')
    _draw_world(ax_world, state, config, show_legend=True)

    # ── Top-right: Agent density heatmap ──────────────────────────
    ax_density = axes[0, 1]
    _style_dark(ax_density, 'Agent Density')
    px, py, *_ = _get_alive_data(state)
    grid_size = config.world.grid_size

    if len(px) > 0:
        # Build a 2D histogram
        bins = max(grid_size // 8, 16)
        heatmap, xedges, yedges = np.histogram2d(
            px, py, bins=bins, range=[[0, grid_size], [0, grid_size]]
        )
        im = ax_density.imshow(heatmap.T, origin='upper', cmap='inferno',
                               aspect='equal', interpolation='gaussian',
                               extent=[0, grid_size, grid_size, 0])
        cbar = fig.colorbar(im, ax=ax_density, shrink=0.8, pad=0.02)
        cbar.set_label('Agents per cell', color='white', fontsize=9)
        cbar.ax.tick_params(colors='#aaaaaa', labelsize=7)
    else:
        ax_density.text(0.5, 0.5, 'No alive agents', transform=ax_density.transAxes,
                        ha='center', va='center', color='#888888', fontsize=14)

    # ── Bottom-left: Vital distributions ──────────────────────────
    ax_hist = axes[1, 0]
    _style_dark(ax_hist, 'Vital Signs Distribution')

    _, _, _, energy, hydration, health, *_ = _get_alive_data(state)

    if len(energy) > 0:
        bins_h = np.linspace(0, 1, 30)
        ax_hist.hist(energy, bins=bins_h, alpha=0.7, color='#FFD700',
                     label=f'Energy (avg={energy.mean():.2f})', density=True)
        ax_hist.hist(hydration, bins=bins_h, alpha=0.6, color='#00BFFF',
                     label=f'Hydration (avg={hydration.mean():.2f})', density=True)
        ax_hist.hist(health, bins=bins_h, alpha=0.5, color='#FF6347',
                     label=f'Health (avg={health.mean():.2f})', density=True)

        leg = ax_hist.legend(fontsize=8, facecolor='#1a1a2e', edgecolor='#555577',
                             labelcolor='white', loc='upper left')
        ax_hist.set_xlabel('Value', color='#aaaaaa', fontsize=9)
        ax_hist.set_ylabel('Density', color='#aaaaaa', fontsize=9)
    else:
        ax_hist.text(0.5, 0.5, 'No alive agents', transform=ax_hist.transAxes,
                     ha='center', va='center', color='#888888', fontsize=14)

    # ── Bottom-right: Evolution curves ────────────────────────────
    ax_curves = axes[1, 1]
    _style_dark(ax_curves, 'Evolution Metrics')

    if metrics_history and len(metrics_history) > 1:
        steps_arr = [m['step'] for m in metrics_history]
        pop_arr = [m['alive'] for m in metrics_history]
        avg_energy_arr = [m['avg_energy'] for m in metrics_history]
        avg_hydration_arr = [m['avg_hydration'] for m in metrics_history]
        avg_age_arr = [m['avg_age'] for m in metrics_history]
        avg_gen_arr = [m['avg_gen'] for m in metrics_history]

        # Primary y-axis: population
        color_pop = '#FF6EC7'
        ax_curves.plot(steps_arr, pop_arr, color=color_pop, linewidth=2,
                       label='Population', alpha=0.9)
        ax_curves.set_xlabel('Step', color='#aaaaaa', fontsize=9)
        ax_curves.set_ylabel('Population', color=color_pop, fontsize=9)
        ax_curves.tick_params(axis='y', labelcolor=color_pop)

        # Secondary y-axis: avg generation and avg age
        ax2 = ax_curves.twinx()
        ax2.set_facecolor('none')
        ax2.plot(steps_arr, avg_gen_arr, color='#00FF88', linewidth=1.8,
                 label='Avg Generation', alpha=0.9, linestyle='--')
        ax2.set_ylabel('Avg Generation', color='#00FF88', fontsize=9)
        ax2.tick_params(axis='y', labelcolor='#00FF88')
        for spine in ax2.spines.values():
            spine.set_color('#333355')

        # Third: avg age on a third axis (shared x)
        ax3 = ax_curves.twinx()
        ax3.set_facecolor('none')
        ax3.spines['right'].set_position(('outward', 50))
        ax3.plot(steps_arr, avg_age_arr, color='#FFD700', linewidth=1.5,
                 label='Avg Age', alpha=0.8, linestyle=':')
        ax3.set_ylabel('Avg Age', color='#FFD700', fontsize=9)
        ax3.tick_params(axis='y', labelcolor='#FFD700')
        for spine in ax3.spines.values():
            spine.set_color('#333355')

        # Combine legends
        lines1, labels1 = ax_curves.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        lines3, labels3 = ax3.get_legend_handles_labels()
        leg = ax_curves.legend(lines1 + lines2 + lines3, labels1 + labels2 + labels3,
                               loc='upper left', fontsize=7, facecolor='#1a1a2e',
                               edgecolor='#555577', labelcolor='white')
    else:
        ax_curves.text(0.5, 0.5, 'Not enough data yet\n(need >= 2 data points)',
                       transform=ax_curves.transAxes,
                       ha='center', va='center', color='#888888', fontsize=12)

    plt.tight_layout(pad=2.0, rect=[0, 0, 1, 0.96])
    fig.savefig(save_path, facecolor=fig.get_facecolor(), bbox_inches='tight')
    plt.close(fig)


def render_zoom(state, config, save_path, center_x, center_y, radius=50, step=None):
    """Render a zoomed-in view of a small area.

    Shows individual grid cells with:
    - Terrain type colored
    - Food density as green overlay
    - Water as blue overlay
    - Each agent as a triangle pointing in their direction
    - Triangle color = generation, size = energy
    - Agent ID label next to each

    Args:
        state: simulation state dict
        config: SimConfig
        save_path: where to save PNG
        center_x, center_y: center of zoom area
        radius: half-size of zoom window in cells
        step: optional step number
    """
    grid_size = config.world.grid_size

    # Clamp the view window
    x_lo = max(0, int(center_x - radius))
    x_hi = min(grid_size, int(center_x + radius))
    y_lo = max(0, int(center_y - radius))
    y_hi = min(grid_size, int(center_y + radius))

    terrain_full = _to_numpy(state['terrain'])
    food_full = _to_numpy(state['food'])
    water_full = _to_numpy(state['water'])

    terrain_crop = terrain_full[y_lo:y_hi, x_lo:x_hi]
    food_crop = food_full[y_lo:y_hi, x_lo:x_hi]
    water_crop = water_full[y_lo:y_hi, x_lo:x_hi]

    fig, ax = plt.subplots(figsize=(12, 12), dpi=120)
    fig.patch.set_facecolor('#0f0f23')
    _style_dark(ax)

    # Terrain
    ax.imshow(terrain_crop, cmap=TERRAIN_CMAP, norm=TERRAIN_NORM,
              origin='upper', aspect='equal', interpolation='nearest',
              extent=[x_lo, x_hi, y_hi, y_lo])

    # Food overlay (green)
    h, w = terrain_crop.shape
    food_rgba = np.zeros((h, w, 4), dtype=np.float32)
    food_rgba[:, :, 1] = 1.0
    food_rgba[:, :, 3] = np.clip(food_crop * 0.6, 0.0, 0.6)
    ax.imshow(food_rgba, origin='upper', aspect='equal', interpolation='nearest',
              extent=[x_lo, x_hi, y_hi, y_lo])

    # Water overlay (blue)
    water_rgba = np.zeros((h, w, 4), dtype=np.float32)
    water_rgba[:, :, 2] = 1.0
    water_rgba[:, :, 3] = np.clip(water_crop * 0.3, 0.0, 0.3)
    ax.imshow(water_rgba, origin='upper', aspect='equal', interpolation='nearest',
              extent=[x_lo, x_hi, y_hi, y_lo])

    # Agents as triangles
    px_all, py_all, dir_all, energy_all, _, _, gen_all, age_all, indices_all = _get_alive_data(state)

    if len(px_all) > 0:
        # Filter to agents within the zoom window
        in_view = ((px_all >= x_lo) & (px_all < x_hi) &
                   (py_all >= y_lo) & (py_all < y_hi))
        px_v = px_all[in_view]
        py_v = py_all[in_view]
        dir_v = dir_all[in_view]
        energy_v = energy_all[in_view]
        gen_v = gen_all[in_view]
        idx_v = indices_all[in_view]

        if len(px_v) > 0:
            max_gen = max(float(gen_all.max()), 1.0)
            gen_norm_v = gen_v.astype(float) / max_gen

            # Draw each agent as a triangle
            cmap = plt.cm.plasma
            for i in range(len(px_v)):
                x, y = px_v[i], py_v[i]
                d = dir_v[i]
                e = energy_v[i]
                gn = gen_norm_v[i]

                # Triangle size based on energy
                sz = 0.3 + e * 1.2

                # Three vertices of a triangle pointing in direction d
                angles = [d, d + 2.3, d - 2.3]  # ~132 degrees apart for the rear
                vx = [x + sz * np.cos(a) for a in angles]
                vy = [y + sz * np.sin(a) for a in angles]

                color = cmap(gn)
                triangle = plt.Polygon(list(zip(vx, vy)), closed=True,
                                       facecolor=color, edgecolor='white',
                                       linewidth=0.8, alpha=0.9, zorder=5)
                ax.add_patch(triangle)

                # Agent ID label
                ax.text(x + sz + 0.3, y - sz - 0.3, str(idx_v[i]),
                        color='white', fontsize=5, alpha=0.8, zorder=6,
                        fontweight='bold',
                        bbox=dict(boxstyle='round,pad=0.1', facecolor='black',
                                  alpha=0.5, edgecolor='none'))

    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(y_hi, y_lo)

    # Grid lines for individual cells (only if the window is small enough)
    if (x_hi - x_lo) <= 120:
        grid_step = max(1, (x_hi - x_lo) // 50)
        ax.set_xticks(np.arange(x_lo, x_hi, grid_step), minor=True)
        ax.set_yticks(np.arange(y_lo, y_hi, grid_step), minor=True)
        ax.grid(which='minor', color='#ffffff', alpha=0.08, linewidth=0.3)

    # Title
    n_in_view = int(np.sum(
        (_to_numpy(state['position_x'])[_to_numpy(state['alive']).astype(bool)] >= x_lo) &
        (_to_numpy(state['position_x'])[_to_numpy(state['alive']).astype(bool)] < x_hi) &
        (_to_numpy(state['position_y'])[_to_numpy(state['alive']).astype(bool)] >= y_lo) &
        (_to_numpy(state['position_y'])[_to_numpy(state['alive']).astype(bool)] < y_hi)
    ))
    title = f'Zoom [{x_lo}:{x_hi}, {y_lo}:{y_hi}]  |  {n_in_view} agents in view'
    if step is not None:
        title = f'Step {step:,}  |  {title}'
    ax.set_title(title, color='white', fontsize=13, fontweight='bold', pad=10)

    # Terrain legend
    patches = [mpatches.Patch(color=TERRAIN_COLORS[i], label=TERRAIN_LABELS[i])
               for i in range(5)]
    leg = ax.legend(handles=patches, loc='lower left', fontsize=7,
                    framealpha=0.7, facecolor='#1a1a2e', edgecolor='#555577',
                    labelcolor='white')

    plt.tight_layout(pad=1.0)
    fig.savefig(save_path, facecolor=fig.get_facecolor(), bbox_inches='tight')
    plt.close(fig)
