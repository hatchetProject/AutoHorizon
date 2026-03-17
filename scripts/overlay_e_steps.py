"""Overlay e_steps on per-episode rollout videos.

For each task{id}_ep{idx}_...mp4 in the input directory, loads the matching
_e_steps.npy and burns "e=XX" into the upper-left corner of every frame.
Annotated videos are written to an output directory.

Usage:
    python scripts/overlay_e_steps.py --input_dir data/libero10_v1 --output_dir data/libero10_v1_annotated
"""

import argparse
import pathlib

import imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def overlay_video(video_path: pathlib.Path, npy_path: pathlib.Path, out_path: pathlib.Path) -> None:
    frames = imageio.mimread(str(video_path))
    e_steps = np.load(str(npy_path))

    # Build per-frame e_step value: each e_steps[i] covers that many frames.
    per_frame_e = []
    for val in e_steps:
        per_frame_e.extend([int(val)] * int(val))
    # Clamp or pad to match actual frame count (episode may end early on success).
    if len(per_frame_e) < len(frames):
        last = per_frame_e[-1] if per_frame_e else 0
        per_frame_e.extend([last] * (len(frames) - len(per_frame_e)))
    per_frame_e = per_frame_e[: len(frames)]

    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
    except OSError:
        font = ImageFont.load_default()

    annotated = []
    for frame, e_val in zip(frames, per_frame_e):
        img = Image.fromarray(np.asarray(frame))
        draw = ImageDraw.Draw(img)
        text = f"e={e_val}"
        # Draw black outline then white text for readability.
        x, y = 8, 6
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx or dy:
                    draw.text((x + dx, y + dy), text, fill=(0, 0, 0), font=font)
        draw.text((x, y), text, fill=(255, 255, 255), font=font)
        annotated.append(np.array(img))

    imageio.mimwrite(str(out_path), annotated, fps=10)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", type=str, default="data/libero10_v1")
    parser.add_argument("--output_dir", type=str, default="data/libero10_v1_annotated")
    args = parser.parse_args()

    input_dir = pathlib.Path(args.input_dir)
    output_dir = pathlib.Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Find all per-episode videos (task*_ep*_*.mp4) that have a matching _e_steps.npy.
    video_files = sorted(input_dir.glob("task*_ep*_*.mp4"))
    if not video_files:
        print(f"No task*_ep*_*.mp4 videos found in {input_dir}")
        return

    matched = 0
    for vf in video_files:
        npy_name = vf.stem + "_e_steps.npy"
        npy_path = vf.parent / npy_name
        if not npy_path.exists():
            print(f"  SKIP (no npy): {vf.name}")
            continue
        out_path = output_dir / vf.name
        print(f"  {vf.name} -> {out_path}")
        overlay_video(vf, npy_path, out_path)
        matched += 1

    print(f"\nDone. Annotated {matched}/{len(video_files)} videos -> {output_dir}")


if __name__ == "__main__":
    main()
