#!/usr/bin/env python3
"""
Add text overlays to Genesis v2 world video frames.
Renders readable captions for silent viewing on Twitter/X.
"""

import os
from PIL import Image, ImageDraw, ImageFont

# Paths
FRAMES_IN = "/home/azureuser/genesis/video_output/frames_v2"
FRAMES_OUT = "/home/azureuser/genesis/video_output/frames_v2_overlay"
FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

os.makedirs(FRAMES_OUT, exist_ok=True)

# Font sizes
FONT_LARGE = ImageFont.truetype(FONT_PATH, 36)
FONT_SMALL = ImageFont.truetype(FONT_PATH, 28)

# Text overlay definitions: (start_frame, end_frame, lines)
# Each line is (text, font)
OVERLAYS = [
    (0, 5, [
        ("1000 blank AI brains. No knowledge. No instincts.", FONT_LARGE),
        ("Generation 0", FONT_SMALL),
    ]),
    (6, 15, [
        ("They only know one thing: survive or die.", FONT_LARGE),
    ]),
    (16, 25, [
        ("The purple dots are random. They wander aimlessly.", FONT_LARGE),
        ("Most die in minutes.", FONT_SMALL),
    ]),
    (26, 40, [
        ("Evolution kicks in. The survivors reproduce.", FONT_LARGE),
        ("Their children inherit mutated brains.", FONT_SMALL),
    ]),
    (41, 55, [
        ("Generation 200+. They found the water.", FONT_LARGE),
        ("They're forming groups.", FONT_SMALL),
    ]),
    (56, 70, [
        ("Generation 400+. They evolved communication.", FONT_LARGE),
        ('Silencing their signals \u2192 61% die faster.', FONT_SMALL),
    ]),
    (71, 85, [
        ("Generation 600+. Tight colonies. Structured signals.", FONT_LARGE),
        ("Same signal structure as sperm whale codas.", FONT_SMALL),
    ]),
    (86, 100, [
        ("Generation 800. From nothing to organized life.", FONT_LARGE),
        ("No human programmed this. Pure evolution.", FONT_SMALL),
    ]),
]

# Map area: roughly x=20 to x=1290 (centered at ~655)
MAP_CENTER_X = 655
MAP_BOTTOM_Y = 1020  # just above the progress bar


def get_text_bbox(draw, text, font):
    """Get text bounding box width and height."""
    bbox = draw.textbbox((0, 0), text, font=font)
    return bbox[2] - bbox[0], bbox[3] - bbox[1]


def draw_text_with_background(draw, text, font, center_x, y,
                                bg_padding_x=20, bg_padding_y=8):
    """Draw text centered at (center_x, y) with semi-transparent background and outline."""
    tw, th = get_text_bbox(draw, text, font)
    text_x = center_x - tw // 2
    text_y = y

    # Semi-transparent dark rectangle behind text
    rect_x0 = text_x - bg_padding_x
    rect_y0 = text_y - bg_padding_y
    rect_x1 = text_x + tw + bg_padding_x
    rect_y1 = text_y + th + bg_padding_y

    # Draw background rectangle (dark with some transparency)
    # We'll composite an overlay for the semi-transparent rect
    overlay = Image.new('RGBA', draw.im.size, (0, 0, 0, 0))
    overlay_draw = ImageDraw.Draw(overlay)
    overlay_draw.rounded_rectangle(
        [rect_x0, rect_y0, rect_x1, rect_y1],
        radius=10,
        fill=(10, 12, 30, 200)
    )

    # Draw black outline (stroke) for text readability
    outline_color = (0, 0, 0, 255)
    for dx in [-2, -1, 0, 1, 2]:
        for dy in [-2, -1, 0, 1, 2]:
            if dx == 0 and dy == 0:
                continue
            overlay_draw.text((text_x + dx, text_y + dy), text, font=font, fill=outline_color)

    # Draw white text
    overlay_draw.text((text_x, text_y), text, font=font, fill=(255, 255, 255, 255))

    return overlay, (rect_x0, rect_y0, rect_x1, rect_y1)


def process_frame(frame_idx):
    """Load a frame, add text overlay, save."""
    fname = f"frame_{frame_idx:04d}.png"
    img = Image.open(os.path.join(FRAMES_IN, fname)).convert("RGBA")

    # Find which overlay applies
    lines = None
    for start, end, overlay_lines in OVERLAYS:
        if start <= frame_idx <= end:
            lines = overlay_lines
            break

    if lines is None:
        # No overlay for this frame, just save as-is
        img.convert("RGB").save(os.path.join(FRAMES_OUT, fname))
        return

    # Calculate total height of all text lines + gaps
    draw_temp = ImageDraw.Draw(img)
    line_heights = []
    for text, font in lines:
        _, th = get_text_bbox(draw_temp, text, font)
        line_heights.append(th)

    line_gap = 16  # pixels between lines
    bg_padding_y = 10
    total_text_height = sum(line_heights) + line_gap * (len(lines) - 1) + bg_padding_y * 2 * len(lines)

    # Position: bottom of map area, working upward
    start_y = MAP_BOTTOM_Y - total_text_height - 10

    current_y = start_y
    for text, font in lines:
        _, th = get_text_bbox(draw_temp, text, font)
        overlay, rect = draw_text_with_background(
            draw_temp, text, font, MAP_CENTER_X, current_y
        )
        img = Image.alpha_composite(img, overlay)
        current_y = rect[3] + line_gap  # below the rect + gap

    # Save as RGB (PNG doesn't need alpha for video)
    img.convert("RGB").save(os.path.join(FRAMES_OUT, fname))


def main():
    print("Rendering overlay frames...")
    for i in range(101):
        process_frame(i)
        if i % 10 == 0:
            print(f"  Frame {i}/100")
    print("Done rendering all 101 frames.")


if __name__ == "__main__":
    main()
