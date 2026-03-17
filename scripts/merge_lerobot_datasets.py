"""
Merge two LeRobot v2.1 datasets (parquet-based, no videos) into one.

Copies dataset A as-is, then appends dataset B with renumbered
episode_index and global index values. Metadata files are merged
accordingly.

Usage:
    uv run python scripts/merge_lerobot_datasets.py \
        --input_a data/freightfranka_water2trash_fixed \
        --input_b data/freightfranka_water2trash_fixed_2 \
        --output  data/freightfranka_water2trash_merged
"""

import argparse
import json
import os
import shutil

import pandas as pd


def read_jsonl(path):
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def write_jsonl(path, records):
    with open(path, "w") as f:
        for r in records:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Merge two LeRobot v2.1 datasets")
    parser.add_argument("--input_a", type=str, required=True, help="Path to first dataset")
    parser.add_argument("--input_b", type=str, required=True, help="Path to second dataset")
    parser.add_argument("--output", type=str, required=True, help="Path to merged output dataset")
    args = parser.parse_args()

    input_a = args.input_a
    input_b = args.input_b
    output = args.output

    if os.path.exists(output):
        raise FileExistsError(f"Output directory already exists: {output}")

    # Load metadata from both datasets
    info_a = json.load(open(os.path.join(input_a, "meta", "info.json")))
    info_b = json.load(open(os.path.join(input_b, "meta", "info.json")))

    episodes_a = read_jsonl(os.path.join(input_a, "meta", "episodes.jsonl"))
    episodes_b = read_jsonl(os.path.join(input_b, "meta", "episodes.jsonl"))

    episodes_stats_a = read_jsonl(os.path.join(input_a, "meta", "episodes_stats.jsonl"))
    episodes_stats_b = read_jsonl(os.path.join(input_b, "meta", "episodes_stats.jsonl"))

    tasks_a = read_jsonl(os.path.join(input_a, "meta", "tasks.jsonl"))

    # Validate compatibility
    assert info_a["codebase_version"] == info_b["codebase_version"], "Codebase version mismatch"
    assert info_a["features"] == info_b["features"], "Feature schema mismatch"
    assert info_a["fps"] == info_b["fps"], "FPS mismatch"

    n_episodes_a = info_a["total_episodes"]
    n_episodes_b = info_b["total_episodes"]
    n_frames_a = info_a["total_frames"]
    n_frames_b = info_b["total_frames"]
    total_episodes = n_episodes_a + n_episodes_b
    total_frames = n_frames_a + n_frames_b

    print(f"Dataset A: {n_episodes_a} episodes, {n_frames_a} frames")
    print(f"Dataset B: {n_episodes_b} episodes, {n_frames_b} frames")
    print(f"Merged:    {total_episodes} episodes, {total_frames} frames")

    # Create output directory structure
    os.makedirs(os.path.join(output, "meta"), exist_ok=True)
    os.makedirs(os.path.join(output, "data", "chunk-000"), exist_ok=True)

    # --- Copy parquet files from dataset A (unchanged) ---
    print(f"Copying {n_episodes_a} episodes from dataset A...")
    for ep_idx in range(n_episodes_a):
        src = os.path.join(input_a, "data", "chunk-000", f"episode_{ep_idx:06d}.parquet")
        dst = os.path.join(output, "data", "chunk-000", f"episode_{ep_idx:06d}.parquet")
        shutil.copy2(src, dst)

    # --- Copy and renumber parquet files from dataset B ---
    print(f"Copying and renumbering {n_episodes_b} episodes from dataset B...")
    for ep_idx in range(n_episodes_b):
        src = os.path.join(input_b, "data", "chunk-000", f"episode_{ep_idx:06d}.parquet")
        new_ep_idx = ep_idx + n_episodes_a
        dst = os.path.join(output, "data", "chunk-000", f"episode_{new_ep_idx:06d}.parquet")

        df = pd.read_parquet(src)
        df["episode_index"] = df["episode_index"] + n_episodes_a
        df["index"] = df["index"] + n_frames_a
        df.to_parquet(dst, index=False)

    # --- Merge metadata ---
    print("Merging metadata...")

    # info.json
    merged_info = info_a.copy()
    merged_info["total_episodes"] = total_episodes
    merged_info["total_frames"] = total_frames
    merged_info["splits"] = {"train": f"0:{total_episodes}"}
    with open(os.path.join(output, "meta", "info.json"), "w") as f:
        json.dump(merged_info, f, indent=4)

    # tasks.jsonl (same task for both datasets)
    write_jsonl(os.path.join(output, "meta", "tasks.jsonl"), tasks_a)

    # episodes.jsonl
    merged_episodes = list(episodes_a)
    for ep in episodes_b:
        new_ep = ep.copy()
        new_ep["episode_index"] = ep["episode_index"] + n_episodes_a
        merged_episodes.append(new_ep)
    write_jsonl(os.path.join(output, "meta", "episodes.jsonl"), merged_episodes)

    # third_view_extrinsics.json (per-episode camera extrinsics, keyed by episode index)
    extrinsics_a_path = os.path.join(input_a, "meta", "third_view_extrinsics.json")
    extrinsics_b_path = os.path.join(input_b, "meta", "third_view_extrinsics.json")
    if os.path.exists(extrinsics_a_path) and os.path.exists(extrinsics_b_path):
        extrinsics_a = json.load(open(extrinsics_a_path))
        extrinsics_b = json.load(open(extrinsics_b_path))
        merged_extrinsics = dict(extrinsics_a)
        for key, value in extrinsics_b.items():
            new_key = str(int(key) + n_episodes_a)
            merged_extrinsics[new_key] = value
        with open(os.path.join(output, "meta", "third_view_extrinsics.json"), "w") as f:
            json.dump(merged_extrinsics, f, indent=2)
        print(f"  Merged third_view_extrinsics.json: {len(merged_extrinsics)} entries")
    elif os.path.exists(extrinsics_a_path) or os.path.exists(extrinsics_b_path):
        print("  WARNING: third_view_extrinsics.json found in only one dataset, skipping merge")

    # episodes_stats.jsonl
    merged_stats = list(episodes_stats_a)
    for stat in episodes_stats_b:
        new_stat = stat.copy()
        new_stat["episode_index"] = stat["episode_index"] + n_episodes_a
        # Offset the index and episode_index stats within the stats dict
        if "stats" in new_stat:
            s = new_stat["stats"]
            if "episode_index" in s:
                for key in ("min", "max", "mean"):
                    if key in s["episode_index"]:
                        s["episode_index"][key] = [v + n_episodes_a for v in s["episode_index"][key]]
            if "index" in s:
                for key in ("min", "max", "mean"):
                    if key in s["index"]:
                        s["index"][key] = [v + n_frames_a for v in s["index"][key]]
        merged_stats.append(new_stat)
    write_jsonl(os.path.join(output, "meta", "episodes_stats.jsonl"), merged_stats)

    print(f"Done! Merged dataset saved to: {output}")

    # Verify
    print("\nVerification:")
    merged_info_check = json.load(open(os.path.join(output, "meta", "info.json")))
    merged_episodes_check = read_jsonl(os.path.join(output, "meta", "episodes.jsonl"))
    n_parquet = len([f for f in os.listdir(os.path.join(output, "data", "chunk-000")) if f.endswith(".parquet")])
    print(f"  info.json: {merged_info_check['total_episodes']} episodes, {merged_info_check['total_frames']} frames")
    print(f"  episodes.jsonl: {len(merged_episodes_check)} entries")
    print(f"  parquet files: {n_parquet}")
    assert merged_info_check["total_episodes"] == total_episodes
    assert len(merged_episodes_check) == total_episodes
    assert n_parquet == total_episodes
    print("  All checks passed!")


if __name__ == "__main__":
    main()
