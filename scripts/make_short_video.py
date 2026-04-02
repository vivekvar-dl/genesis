#!/usr/bin/env python3
"""
Create a short 7-second punchy version of the Genesis v2 overlay video.
Picks 14 key frames at 2fps.
"""

import os
import shutil

FRAMES_IN = "/home/azureuser/genesis/video_output/frames_v2_overlay"
FRAMES_SHORT = "/home/azureuser/genesis/video_output/frames_v2_short"

os.makedirs(FRAMES_SHORT, exist_ok=True)

# Selected frames for maximum impact
SELECTED = [0, 5, 10, 15, 20, 25, 30, 40, 50, 60, 70, 80, 90, 100]

for idx, src_frame in enumerate(SELECTED):
    src = os.path.join(FRAMES_IN, f"frame_{src_frame:04d}.png")
    dst = os.path.join(FRAMES_SHORT, f"frame_{idx:04d}.png")
    shutil.copy2(src, dst)
    print(f"  {src_frame:04d} -> short frame {idx:04d}")

print(f"Copied {len(SELECTED)} frames for short version.")
