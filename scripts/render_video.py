#!/usr/bin/env python3
"""
GENESIS — Cinematic Evolution Timelapse Renderer
Renders checkpoint data into stunning HD frames and compiles MP4 videos.
"""

import os
import sys
import re
import csv
import subprocess
import numpy as np
from pathlib import Path
from PIL import Image, ImageDraw, ImageFilter, ImageFont
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.figure import Figure
from io import BytesIO

# ─── Configuration ──────────────────────────────────────────────────────

WIDTH, HEIGHT = 1920, 1080
BG_COLOR = (10, 10, 26)  # #0a0a1a
STATS_PANEL_W = 420
MAP_W = WIDTH - STATS_PANEL_W
MAP_H = HEIGHT - 60  # leave room for timeline bar
TIMELINE_H = 60
WORLD_SIZE = 512

# Terrain colors (R, G, B)
TERRAIN_COLORS = {
    0: (45, 90, 39),    # Plains - lush green
    1: (26, 61, 26),    # Forest - dark green
    2: (74, 74, 90),    # Mountain - grey-purple
    3: (26, 58, 106),   # Water - deep blue
    4: (106, 90, 58),   # Desert - sandy
    5: (80, 40, 90),    # Swamp/special (v3) - purple-brown
}

# Generation colormap: purple -> cyan -> green -> yellow -> red
def gen_to_color(gen, max_gen):
    """Map generation number to a plasma-like color."""
    if max_gen <= 0:
        max_gen = 1
    t = min(gen / max_gen, 1.0)

    # 5-stop gradient: purple -> blue -> cyan -> yellow -> red
    stops = [
        (0.0,  (120, 40, 200)),   # purple
        (0.25, (40, 80, 220)),    # blue
        (0.5,  (40, 200, 200)),   # cyan
        (0.75, (220, 220, 40)),   # yellow
        (1.0,  (240, 60, 40)),    # red/orange
    ]

    for i in range(len(stops) - 1):
        t0, c0 = stops[i]
        t1, c1 = stops[i + 1]
        if t0 <= t <= t1:
            frac = (t - t0) / (t1 - t0)
            r = int(c0[0] + frac * (c1[0] - c0[0]))
            g = int(c0[1] + frac * (c1[1] - c0[1]))
            b = int(c0[2] + frac * (c1[2] - c0[2]))
            return (r, g, b)

    return stops[-1][1]


def load_checkpoint(ckpt_path):
    """Load all relevant arrays from a checkpoint directory."""
    data = {}
    arrays = [
        'alive', 'position_x', 'position_y', 'direction',
        'energy', 'hydration', 'health', 'generation', 'age',
        'terrain', 'food', 'water', 'emitted_signals',
        'marker_intensity', 'death_grid',
        'inventory', 'pred_x', 'pred_y',
        'body_speed_mult', 'body_vision_range', 'body_energy_efficiency',
        'object_grid', 'shelter_grid', 'poison_map',
    ]
    for name in arrays:
        fpath = os.path.join(ckpt_path, f'{name}.npy')
        if os.path.exists(fpath):
            data[name] = np.load(fpath)
    # Load step number
    step_path = os.path.join(ckpt_path, 'step.npy')
    if os.path.exists(step_path):
        data['step_num'] = int(np.load(step_path))
    return data


def get_sorted_checkpoints(run_dir):
    """Get checkpoint directories sorted by step number."""
    ckpt_dir = os.path.join(run_dir, 'checkpoints')
    entries = os.listdir(ckpt_dir)
    checkpoints = []
    for e in entries:
        if e == 'FINAL':
            continue  # We'll add it at the end if needed
        m = re.match(r'step_(\d+)', e)
        if m:
            step = int(m.group(1))
            checkpoints.append((step, os.path.join(ckpt_dir, e)))
    checkpoints.sort(key=lambda x: x[0])
    # Add FINAL
    final_path = os.path.join(ckpt_dir, 'FINAL')
    if os.path.exists(final_path):
        if checkpoints:
            last_step = checkpoints[-1][0]
            # Only add if FINAL differs from last
            checkpoints.append((last_step + 1, final_path))
    return checkpoints


def load_metrics(run_dir):
    """Load metrics.csv into dict of lists."""
    metrics_path = os.path.join(run_dir, 'metrics.csv')
    metrics = {}
    with open(metrics_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            for key, val in row.items():
                if key not in metrics:
                    metrics[key] = []
                try:
                    metrics[key].append(float(val))
                except ValueError:
                    metrics[key].append(val)
    return metrics


def render_terrain(terrain, food, water, marker_intensity=None, death_grid=None,
                   poison_map=None, shelter_grid=None):
    """Render terrain, food, water, markers, death traces into an RGB image."""
    h, w = terrain.shape
    img = np.zeros((h, w, 3), dtype=np.uint8)

    # Paint terrain
    for tid, color in TERRAIN_COLORS.items():
        mask = terrain == tid
        img[mask] = color

    # Darken slightly for moodier look
    img = (img * 0.7).astype(np.uint8)

    # Food overlay: bright green glow
    food_mask = food > 0.01
    food_intensity = np.clip(food, 0, 1)
    for c in range(3):
        food_color = [30, 180, 30]  # bright green
        img[:, :, c] = np.where(
            food_mask,
            np.clip(img[:, :, c].astype(np.float32) + food_intensity * food_color[c] * 0.5, 0, 255).astype(np.uint8),
            img[:, :, c]
        )

    # Water shimmer on water terrain
    water_cells = water > 0.5
    for c in range(3):
        water_color = [30, 60, 140]
        img[:, :, c] = np.where(
            water_cells,
            np.clip(img[:, :, c].astype(np.float32) + water[...] * water_color[c] * 0.3, 0, 255).astype(np.uint8),
            img[:, :, c]
        )

    # Death traces: faint red
    if death_grid is not None:
        death_intensity = np.clip(death_grid / (death_grid.max() + 1e-8), 0, 1)
        death_mask = death_grid > 0.01
        for c, dc in enumerate([160, 20, 20]):
            img[:, :, c] = np.where(
                death_mask,
                np.clip(img[:, :, c].astype(np.float32) + death_intensity * dc * 0.4, 0, 255).astype(np.uint8),
                img[:, :, c]
            )

    # Marker intensity: faint cyan dots
    if marker_intensity is not None:
        mk_mask = marker_intensity > 0.01
        mk_val = np.clip(marker_intensity, 0, 1)
        for c, mc in enumerate([40, 200, 200]):
            img[:, :, c] = np.where(
                mk_mask,
                np.clip(img[:, :, c].astype(np.float32) + mk_val * mc * 0.25, 0, 255).astype(np.uint8),
                img[:, :, c]
            )

    # Poison: faint magenta tint
    if poison_map is not None:
        p_mask = poison_map.astype(bool)
        for c, pc in enumerate([140, 20, 100]):
            img[:, :, c] = np.where(
                p_mask,
                np.clip(img[:, :, c].astype(np.float32) + pc * 0.3, 0, 255).astype(np.uint8),
                img[:, :, c]
            )

    # Shelter: faint warm tint
    if shelter_grid is not None:
        s_mask = shelter_grid > 0.1
        s_val = np.clip(shelter_grid, 0, 1)
        for c, sc in enumerate([140, 120, 60]):
            img[:, :, c] = np.where(
                s_mask,
                np.clip(img[:, :, c].astype(np.float32) + s_val * sc * 0.2, 0, 255).astype(np.uint8),
                img[:, :, c]
            )

    return img


def render_agents_on_image(pil_img, data, max_gen_global, scale_x, scale_y, offset_x=0, offset_y=0):
    """Draw agents as glowing dots on the PIL image."""
    alive = data['alive']
    px = data['position_x']
    py = data['position_y']
    direction = data['direction']
    energy = data['energy']
    generation = data['generation']

    alive_mask = alive.astype(bool)
    n_alive = alive_mask.sum()

    # Create glow layer (slightly blurred bright dots)
    glow_layer = Image.new('RGBA', pil_img.size, (0, 0, 0, 0))
    glow_draw = ImageDraw.Draw(glow_layer)

    # Draw agent trails first (faint lines in facing direction)
    trail_layer = Image.new('RGBA', pil_img.size, (0, 0, 0, 0))
    trail_draw = ImageDraw.Draw(trail_layer)

    for i in np.where(alive_mask)[0]:
        x = int(px[i] * scale_x) + offset_x
        y = int(py[i] * scale_y) + offset_y
        d = direction[i]
        e = energy[i]
        g = generation[i]

        color = gen_to_color(g, max_gen_global)

        # Trail: line from current position backward (opposite of facing direction)
        trail_len = int(6 * scale_x)
        tx = x - int(np.cos(d) * trail_len)
        ty = y - int(np.sin(d) * trail_len)
        trail_draw.line([(tx, ty), (x, y)], fill=(*color, 50), width=1)

        # Agent dot size based on energy (2-5 pixels radius at map scale)
        base_r = max(1.5, 2.0 * scale_x)
        r = base_r * (0.5 + 0.7 * e)

        # Outer glow (larger, more transparent)
        glow_r = r * 2.5
        glow_draw.ellipse(
            [x - glow_r, y - glow_r, x + glow_r, y + glow_r],
            fill=(*color, 35)
        )

        # Inner bright dot
        glow_draw.ellipse(
            [x - r, y - r, x + r, y + r],
            fill=(*color, 220)
        )

    # Draw predators if present
    if 'pred_x' in data and 'pred_y' in data:
        pred_x = data['pred_x']
        pred_y = data['pred_y']
        for i in range(len(pred_x)):
            x = int(pred_x[i] * scale_x) + offset_x
            y = int(pred_y[i] * scale_y) + offset_y
            # Red triangle
            r = int(5 * scale_x)
            pts = [
                (x, y - r),
                (x - r, y + r),
                (x + r, y + r),
            ]
            glow_draw.polygon(pts, fill=(255, 40, 40, 200))
            # Glow
            glow_draw.ellipse(
                [x - r*2, y - r*2, x + r*2, y + r*2],
                fill=(255, 30, 30, 30)
            )

    # Composite: trails first, then glow
    result = pil_img.convert('RGBA')
    result = Image.alpha_composite(result, trail_layer)

    # Blur the glow layer slightly for bloom effect
    glow_blurred = glow_layer.filter(ImageFilter.GaussianBlur(radius=2))
    result = Image.alpha_composite(result, glow_blurred)
    result = Image.alpha_composite(result, glow_layer)

    return result.convert('RGB')


def render_stats_panel(data, metrics, step_num, max_gen_global, run_label, is_v3=False):
    """Render the stats panel as a PIL image using matplotlib."""
    alive = data['alive'].astype(bool)
    n_alive = alive.sum()
    gen = data['generation'][alive]
    age = data['age'][alive]
    energy = data['energy'][alive]
    hydration = data['hydration'][alive]
    health = data['health'][alive]

    avg_gen = gen.mean() if len(gen) > 0 else 0
    max_gen_local = gen.max() if len(gen) > 0 else 0
    avg_age = age.mean() if len(age) > 0 else 0
    avg_energy = energy.mean() if len(energy) > 0 else 0
    avg_hydration = hydration.mean() if len(hydration) > 0 else 0
    avg_health = health.mean() if len(health) > 0 else 0

    # Signal entropy
    if 'emitted_signals' in data:
        sigs = data['emitted_signals'][alive]
        sig_std = sigs.std(axis=0).mean()
    else:
        sig_std = 0

    # Figure for stats panel
    dpi = 100
    fig_w = STATS_PANEL_W / dpi
    fig_h = MAP_H / dpi
    fig = Figure(figsize=(fig_w, fig_h), dpi=dpi, facecolor='#0a0a1a')

    # Use gridspec for layout
    gs = fig.add_gridspec(nrows=10, ncols=1, hspace=0.3,
                          left=0.08, right=0.92, top=0.97, bottom=0.03)

    # ── Title area (row 0) ──
    ax_title = fig.add_subplot(gs[0, 0])
    ax_title.set_xlim(0, 1)
    ax_title.set_ylim(0, 1)
    ax_title.axis('off')
    ax_title.text(0.5, 0.7, run_label, fontsize=14, fontweight='bold',
                  color='#e0e0e0', ha='center', va='center', fontfamily='monospace')

    # ── Stats text (rows 1-3) ──
    ax_stats = fig.add_subplot(gs[1:4, 0])
    ax_stats.set_xlim(0, 1)
    ax_stats.set_ylim(0, 1)
    ax_stats.axis('off')

    stats_lines = [
        (f"Generation     {int(avg_gen):,}", '#e0e0e0'),
        (f"Max Gen        {int(max_gen_local):,}", '#a0a0c0'),
        (f"Population     {n_alive:,}", '#e0e0e0'),
        (f"Avg Age        {int(avg_age):,}", '#a0a0c0'),
        (f"Step           {step_num:,}", '#707090'),
    ]
    for idx, (text, color) in enumerate(stats_lines):
        y = 0.88 - idx * 0.19
        ax_stats.text(0.05, y, text, fontsize=10, color=color,
                      fontfamily='monospace', va='center')

    # ── Bar charts for vitals (rows 4-5) ──
    ax_bars = fig.add_subplot(gs[4:6, 0])
    ax_bars.set_facecolor('#0a0a1a')

    bar_labels = ['Energy', 'Hydration', 'Health']
    bar_vals = [avg_energy, avg_hydration, avg_health]
    bar_colors = ['#f0c040', '#4090f0', '#40d070']

    bars = ax_bars.barh(bar_labels, bar_vals, color=bar_colors, height=0.6, alpha=0.85)
    ax_bars.set_xlim(0, 1)
    ax_bars.tick_params(colors='#808090', labelsize=9)
    ax_bars.set_xticks([0, 0.5, 1.0])
    for spine in ax_bars.spines.values():
        spine.set_color('#303050')
    ax_bars.xaxis.label.set_color('#808090')

    # Add value text on bars
    for bar, val in zip(bars, bar_vals):
        ax_bars.text(val + 0.02, bar.get_y() + bar.get_height() / 2,
                     f'{val:.2f}', va='center', fontsize=9, color='#c0c0d0')

    # ── Body params (v3 only) (rows 6-7) ──
    if is_v3 and 'body_speed_mult' in data:
        ax_body = fig.add_subplot(gs[6:7, 0])
        ax_body.set_facecolor('#0a0a1a')

        speed = data['body_speed_mult'][alive].mean() if 'body_speed_mult' in data else 1.0
        vision = data['body_vision_range'][alive].mean() / 15.0 if 'body_vision_range' in data else 0.67
        efficiency = data['body_energy_efficiency'][alive].mean() if 'body_energy_efficiency' in data else 1.0

        body_labels = ['Speed', 'Vision', 'Efficiency']
        body_vals = [speed, vision, efficiency]
        body_colors = ['#ff8040', '#40c0ff', '#80ff40']

        ax_body.barh(body_labels, body_vals, color=body_colors, height=0.6, alpha=0.75)
        ax_body.set_xlim(0, 1.5)
        ax_body.tick_params(colors='#808090', labelsize=8)
        for spine in ax_body.spines.values():
            spine.set_color('#303050')

        for bval, label_y in zip(body_vals, range(len(body_labels))):
            ax_body.text(bval + 0.02, label_y, f'{bval:.2f}',
                         va='center', fontsize=8, color='#a0a0c0')
        evo_start_row = 7
    else:
        evo_start_row = 6

    # ── Evolution curves (rows 7-9 or 6-9) ──
    ax_evo = fig.add_subplot(gs[evo_start_row:10, 0])
    ax_evo.set_facecolor('#12122a')

    if metrics and 'step' in metrics:
        steps = np.array(metrics['step'])
        # Find metrics up to current step
        mask = steps <= step_num
        if mask.sum() > 1:
            s = steps[mask]

            # Plot avg generation
            if 'avg_gen' in metrics:
                vals = np.array(metrics['avg_gen'])[mask]
                ax_evo.plot(s, vals, color='#40d0f0', linewidth=1.2, label='Avg Gen', alpha=0.9)

            # Plot avg energy (scaled to fit)
            if 'avg_energy' in metrics:
                vals = np.array(metrics['avg_energy'])[mask]
                max_gen_val = np.array(metrics.get('avg_gen', [1]))[mask].max()
                ax_evo.plot(s, vals * max_gen_val * 0.3, color='#f0c040',
                           linewidth=0.8, label='Energy', alpha=0.6)

            ax_evo.set_xlabel('Step', fontsize=8, color='#606080')
            ax_evo.tick_params(colors='#606080', labelsize=7)
            for spine in ax_evo.spines.values():
                spine.set_color('#303050')
            ax_evo.legend(fontsize=7, loc='upper left',
                         facecolor='#0a0a1a', edgecolor='#303050',
                         labelcolor='#a0a0c0')

            # Format x-axis with K/M suffixes
            ax_evo.xaxis.set_major_formatter(
                ticker.FuncFormatter(lambda x, _: f'{x/1e6:.1f}M' if x >= 1e6 else f'{x/1e3:.0f}K')
            )

    # Render figure to PIL image
    buf = BytesIO()
    fig.savefig(buf, format='png', facecolor='#0a0a1a', dpi=dpi)
    buf.seek(0)
    panel_img = Image.open(buf).convert('RGB')
    plt.close(fig)

    return panel_img


def render_timeline_bar(step_num, max_step, frame_w):
    """Render the timeline bar at the bottom."""
    bar = Image.new('RGB', (frame_w, TIMELINE_H), BG_COLOR)
    draw = ImageDraw.Draw(bar)

    # Background bar
    bar_x = 40
    bar_y = 15
    bar_w = frame_w - 80
    bar_h = 20

    # Track
    draw.rounded_rectangle(
        [bar_x, bar_y, bar_x + bar_w, bar_y + bar_h],
        radius=10, fill=(30, 30, 50)
    )

    # Fill
    progress = min(step_num / max(max_step, 1), 1.0)
    fill_w = int(bar_w * progress)
    if fill_w > 0:
        # Gradient fill from purple to cyan
        for x in range(fill_w):
            t = x / max(fill_w, 1)
            r = int(100 * (1 - t) + 40 * t)
            g = int(40 * (1 - t) + 200 * t)
            b = int(180 * (1 - t) + 220 * t)
            draw.line([(bar_x + x, bar_y + 1), (bar_x + x, bar_y + bar_h - 1)],
                     fill=(r, g, b))

    # Glowing dot at the progress point
    dot_x = bar_x + fill_w
    dot_y = bar_y + bar_h // 2
    draw.ellipse([dot_x - 6, dot_y - 6, dot_x + 6, dot_y + 6], fill=(150, 220, 255))
    draw.ellipse([dot_x - 3, dot_y - 3, dot_x + 3, dot_y + 3], fill=(255, 255, 255))

    # Step text
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 14)
    except:
        font = ImageFont.load_default()

    step_text = f"Step {step_num:,}"
    draw.text((bar_x + bar_w + 10, bar_y + 2), step_text,
              fill=(160, 160, 200), font=font)

    # Left label
    draw.text((bar_x, bar_y + bar_h + 4), "0",
              fill=(80, 80, 110), font=font)

    return bar


def render_title_overlay(img, title_text):
    """Add a subtle title at the top of the image."""
    draw = ImageDraw.Draw(img)
    try:
        font_large = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)
        font_small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 13)
    except:
        font_large = ImageFont.load_default()
        font_small = ImageFont.load_default()

    # Semi-transparent banner area at top
    for y in range(40):
        alpha = int(180 * (1 - y / 40))
        for x in range(MAP_W):
            px = img.getpixel((x, y))
            img.putpixel((x, y), (
                max(0, px[0] - alpha // 3),
                max(0, px[1] - alpha // 3),
                min(255, px[2] + alpha // 8),
            ))

    draw.text((20, 8), title_text, fill=(200, 200, 230), font=font_large)
    draw.text((20, 32), "Artificial Life Simulation", fill=(120, 120, 160), font=font_small)

    return img


def render_frame(data, metrics, step_num, max_step, max_gen_global,
                 run_label, is_v3=False, zoom=False, zoom_center=None):
    """Render a single HD frame."""
    # 1. Render terrain base
    terrain = data['terrain']
    food = data['food']
    water = data['water']
    marker_intensity = data.get('marker_intensity')
    death_grid = data.get('death_grid')
    poison_map = data.get('poison_map')
    shelter_grid = data.get('shelter_grid')

    terrain_img = render_terrain(terrain, food, water, marker_intensity,
                                 death_grid, poison_map, shelter_grid)

    if zoom and zoom_center is not None:
        # Crop to 200x200 around center
        cx, cy = zoom_center
        half = 100
        x0 = max(0, min(cx - half, WORLD_SIZE - 200))
        y0 = max(0, min(cy - half, WORLD_SIZE - 200))
        terrain_img = terrain_img[y0:y0+200, x0:x0+200]
        crop_offset = (x0, y0)
        crop_size = 200
    else:
        crop_offset = (0, 0)
        crop_size = WORLD_SIZE

    # 2. Scale terrain to map area
    terrain_pil = Image.fromarray(terrain_img)
    if zoom:
        map_size = min(MAP_W, MAP_H)
        terrain_scaled = terrain_pil.resize((map_size, map_size), Image.NEAREST)
        # Center in map area
        map_img = Image.new('RGB', (MAP_W, MAP_H), BG_COLOR)
        ox = (MAP_W - map_size) // 2
        oy = (MAP_H - map_size) // 2
        map_img.paste(terrain_scaled, (ox, oy))
        scale = map_size / crop_size
        agent_offset_x = ox - int(crop_offset[0] * scale)
        agent_offset_y = oy - int(crop_offset[1] * scale)
    else:
        # Scale terrain to fill map height, maintain aspect ratio
        map_size = min(MAP_W, MAP_H)
        terrain_scaled = terrain_pil.resize((map_size, map_size), Image.BILINEAR)
        map_img = Image.new('RGB', (MAP_W, MAP_H), BG_COLOR)
        ox = (MAP_W - map_size) // 2
        oy = (MAP_H - map_size) // 2
        map_img.paste(terrain_scaled, (ox, oy))
        scale = map_size / WORLD_SIZE
        agent_offset_x = ox
        agent_offset_y = oy

    # 3. Draw agents
    if zoom:
        # Filter agents in the crop area
        alive = data['alive'].astype(bool)
        px = data['position_x']
        py = data['position_y']
        in_view = (alive &
                   (px >= crop_offset[0]) & (px < crop_offset[0] + crop_size) &
                   (py >= crop_offset[1]) & (py < crop_offset[1] + crop_size))

        # Create filtered data for rendering
        filtered_data = dict(data)
        # Keep all agents but the render function uses alive mask
        # We'll temporarily modify alive to only show in-view agents
        filtered_data = dict(data)
        filtered_data['alive'] = in_view

        map_img = render_agents_on_image(
            map_img, filtered_data, max_gen_global,
            scale, scale,
            agent_offset_x, agent_offset_y
        )
    else:
        map_img = render_agents_on_image(
            map_img, data, max_gen_global,
            scale, scale,
            agent_offset_x, agent_offset_y
        )

    # 4. Add title overlay
    map_img = render_title_overlay(map_img, "GENESIS")

    # 5. Render stats panel
    stats_img = render_stats_panel(data, metrics, step_num, max_gen_global,
                                    run_label, is_v3=is_v3)
    # Resize stats to exact panel size
    stats_img = stats_img.resize((STATS_PANEL_W, MAP_H), Image.LANCZOS)

    # 6. Render timeline
    timeline_img = render_timeline_bar(step_num, max_step, WIDTH)

    # 7. Composite everything
    frame = Image.new('RGB', (WIDTH, HEIGHT), BG_COLOR)
    frame.paste(map_img, (0, 0))
    frame.paste(stats_img, (MAP_W, 0))
    frame.paste(timeline_img, (0, MAP_H))

    # Draw subtle divider line between map and stats
    draw = ImageDraw.Draw(frame)
    draw.line([(MAP_W, 0), (MAP_W, MAP_H)], fill=(40, 40, 70), width=2)
    draw.line([(0, MAP_H), (WIDTH, MAP_H)], fill=(40, 40, 70), width=1)

    return frame


def find_densest_cluster(data, radius=50):
    """Find the center of the densest agent cluster."""
    alive = data['alive'].astype(bool)
    px = data['position_x'][alive]
    py = data['position_y'][alive]

    if len(px) == 0:
        return (WORLD_SIZE // 2, WORLD_SIZE // 2)

    # Use a grid-based density estimation
    bins = 16
    hist, xedges, yedges = np.histogram2d(px, py, bins=bins, range=[[0, WORLD_SIZE], [0, WORLD_SIZE]])
    max_idx = np.unravel_index(hist.argmax(), hist.shape)
    cx = int((xedges[max_idx[0]] + xedges[max_idx[0] + 1]) / 2)
    cy = int((yedges[max_idx[1]] + yedges[max_idx[1] + 1]) / 2)

    return (cx, cy)


def compile_video(frames_dir, output_path, fps=4):
    """Compile frames into MP4 using ffmpeg."""
    cmd = [
        '/usr/bin/ffmpeg', '-y',
        '-framerate', str(fps),
        '-i', os.path.join(frames_dir, 'frame_%04d.png'),
        '-c:v', 'libx264',
        '-pix_fmt', 'yuv420p',
        '-crf', '18',
        '-preset', 'medium',
        output_path
    ]
    print(f"  Compiling video: {output_path}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"  ffmpeg error: {result.stderr[-500:]}")
    else:
        size = os.path.getsize(output_path)
        print(f"  Video saved: {output_path} ({size / 1024:.1f} KB)")


def process_run(run_dir, output_dir, run_name, is_v3=False):
    """Process a complete run: render frames and compile videos."""
    print(f"\n{'='*60}")
    print(f"Processing {run_name}")
    print(f"{'='*60}")

    # Setup directories
    frames_dir = os.path.join(output_dir, f'frames_{run_name}')
    zoom_frames_dir = os.path.join(output_dir, f'frames_{run_name}_zoom')
    os.makedirs(frames_dir, exist_ok=True)
    os.makedirs(zoom_frames_dir, exist_ok=True)

    # Load checkpoints
    checkpoints = get_sorted_checkpoints(run_dir)
    print(f"Found {len(checkpoints)} checkpoints")

    # Load metrics
    metrics = load_metrics(run_dir)
    print(f"Loaded metrics: {len(metrics.get('step', []))} rows")

    # Determine max step and max generation for consistent coloring
    max_step = max(ckpt[0] for ckpt in checkpoints)

    # Quick scan for max generation
    print("Scanning for max generation across all checkpoints...")
    max_gen_global = 0
    for step, ckpt_path in checkpoints:
        gen = np.load(os.path.join(ckpt_path, 'generation.npy'))
        mg = int(gen.max())
        if mg > max_gen_global:
            max_gen_global = mg
    print(f"Max generation: {max_gen_global}")

    run_label_text = "v3 — Rich World" if is_v3 else "v2 — Classic"

    # Render frames
    for idx, (step, ckpt_path) in enumerate(checkpoints):
        print(f"  [{idx+1}/{len(checkpoints)}] Rendering step {step:,}...", end='', flush=True)

        data = load_checkpoint(ckpt_path)
        step_num = data.get('step_num', step)

        # Main frame
        frame = render_frame(
            data, metrics, step_num, max_step, max_gen_global,
            run_label_text, is_v3=is_v3
        )
        frame_path = os.path.join(frames_dir, f'frame_{idx:04d}.png')
        frame.save(frame_path, optimize=True)

        # Zoom frame
        center = find_densest_cluster(data)
        zoom_frame = render_frame(
            data, metrics, step_num, max_step, max_gen_global,
            run_label_text + " (zoom)", is_v3=is_v3,
            zoom=True, zoom_center=center
        )
        zoom_path = os.path.join(zoom_frames_dir, f'frame_{idx:04d}.png')
        zoom_frame.save(zoom_path, optimize=True)

        alive_n = data['alive'].sum()
        gen_avg = data['generation'][data['alive'].astype(bool)].mean()
        print(f" pop={alive_n}, gen={gen_avg:.0f} [OK]")

    print(f"\nRendered {len(checkpoints)} frames")

    # Compile videos
    # Aim for ~20-30 second videos
    n_frames = len(checkpoints)
    if n_frames <= 15:
        fps = 2
    elif n_frames <= 40:
        fps = 3
    else:
        fps = 4

    print(f"Using {fps} FPS for {n_frames} frames = {n_frames/fps:.1f}s video")

    world_video = os.path.join(output_dir, f'{run_name}_world.mp4')
    zoom_video = os.path.join(output_dir, f'{run_name}_zoom.mp4')

    compile_video(frames_dir, world_video, fps=fps)
    compile_video(zoom_frames_dir, zoom_video, fps=fps)

    return {
        'frames': n_frames,
        'world_video': world_video,
        'zoom_video': zoom_video,
    }


def main():
    output_dir = '/home/azureuser/genesis/video_output'
    os.makedirs(output_dir, exist_ok=True)

    # Process v2 run
    v2_result = process_run(
        '/home/azureuser/genesis/runs/run_20260401_160213',
        output_dir, 'v2', is_v3=False
    )

    # Process v3 run
    v3_result = process_run(
        '/home/azureuser/genesis/runs/v3_20260402_043918',
        output_dir, 'v3', is_v3=True
    )

    # Summary
    print(f"\n{'='*60}")
    print("RENDERING COMPLETE")
    print(f"{'='*60}")
    for name, result in [('v2', v2_result), ('v3', v3_result)]:
        print(f"\n{name}:")
        print(f"  Frames: {result['frames']}")
        for vtype in ['world_video', 'zoom_video']:
            path = result[vtype]
            if os.path.exists(path):
                size = os.path.getsize(path)
                print(f"  {vtype}: {path} ({size/1024:.1f} KB)")
            else:
                print(f"  {vtype}: FAILED")


if __name__ == '__main__':
    main()
