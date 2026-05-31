"""
Full pipeline: extract landmarks for ALL Arabic videos (skip 30 already done),
normalize, and augment. Everything organized under experiments/exp_1000_classes/.

Structure:
  experiments/exp_1000_classes/
    videos/{class_name}/       — 1 mp4 per class
    landmarks/{class_name}/    — 1 .npy per class (raw T,147)
    normalized/{class_name}/   — 1 .npy per class (64, 294)
    augmented/{class_name}/    — N .npy per class (60 after augmentation)

Supports resume at every step.
"""
from __future__ import annotations

import os
import sys
import random
import zipfile
import shutil
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from extraction.mediapipe_extractor import MediaPipeExtractor
from preprocessing.normalize import normalize_sequence
from preprocessing.augmentation import apply_augmentations

# -- Config -----------------------------------------------------------
RAW_DIR = Path("data/raw/arabe")
EXP_DIR = Path("experiments/exp_1000_classes")

N_WORKERS = 6                      # threads for parallel extraction
TARGET_PER_CLASS = 60              # augment to this many
TARGET_FRAMES = 64
SEED = 42

# Augmentation strategies
STRATEGIES = [
    {"time_warp", "jitter"}, {"mirror", "jitter"}, {"speed", "rotate"},
    {"time_warp", "mirror", "jitter"}, {"speed", "dropout", "jitter"},
    {"time_warp", "rotate", "jitter"}, {"mirror", "speed"}, {"rotate", "dropout"},
    {"time_warp", "speed", "jitter"}, {"mirror", "rotate", "dropout"},
    {"time_warp", "mirror", "speed", "jitter"}, {"rotate", "speed", "dropout", "jitter"},
]

VIDEOS_DIR = EXP_DIR / "videos"
LANDMARKS_DIR = EXP_DIR / "landmarks"
NORMALIZED_DIR = EXP_DIR / "normalized"
AUGMENTED_DIR = EXP_DIR / "augmented"

# Already-done classes (from the 30-class Arabic experiment) — skip these
SKIP_DIR = Path("data/processed/landmarks/arabic/landmarks")


def _get_skip_set() -> set[str]:
    if not SKIP_DIR.exists():
        return set()
    return {d.name for d in SKIP_DIR.iterdir() if d.is_dir() and list(d.glob("*.npy"))}


def _cleanup_empty_dirs(root: Path) -> None:
    for d in sorted(root.rglob("*"), reverse=True):
        if d.is_dir() and d != root and not any(d.iterdir()):
            d.rmdir()


# =====================================================================
# STEP 1: Extract videos from zips
# =====================================================================

def step1_extract_videos(skip_set: set[str]) -> list[tuple[str, Path]]:
    print("=" * 60)
    print("STEP 1: Extract videos from zips")
    print(f"  Skip set: {len(skip_set)} already processed")
    print("=" * 60)

    zips = sorted(f for f in RAW_DIR.iterdir() if f.suffix == ".zip")
    results: list[tuple[str, Path]] = []

    for zp in zips:
        with zipfile.ZipFile(zp, "r") as zf:
            for name in zf.namelist():
                if not name.lower().endswith(".mp4"):
                    continue

                folder_name = Path(name).stem.strip()
                if folder_name in skip_set:
                    continue

                out_dir = VIDEOS_DIR / folder_name
                out_video = out_dir / os.path.basename(name)

                if out_video.exists():
                    results.append((folder_name, out_video))
                    continue

                out_dir.mkdir(parents=True, exist_ok=True)
                zf.extract(name, out_dir)
                extracted = out_dir / name
                if extracted.exists() and extracted != out_video:
                    shutil.move(str(extracted), str(out_video))
                _cleanup_empty_dirs(out_dir)
                results.append((folder_name, out_video))

    print(f"  Done: {len(results)} videos ready in {VIDEOS_DIR.resolve()}")
    return results


# =====================================================================
# STEP 2: Extract landmarks (threaded)
# =====================================================================

def _extract_one(video_path: Path, out_dir: Path) -> str:
    """Extract landmarks for a single video. Called from worker threads."""
    npy_path = out_dir / f"{video_path.stem}.npy"
    if npy_path.exists():
        return "skip"

    extractor = MediaPipeExtractor()
    try:
        landmarks = extractor.extract_video(video_path)
        np.save(npy_path, landmarks)
        return "ok"
    finally:
        extractor.close()


def step2_extract_landmarks(video_list: list[tuple[str, Path]]) -> None:
    print("\n" + "=" * 60)
    print("STEP 2: Extract landmarks (threaded)")
    print(f"  Workers: {N_WORKERS}")
    print("=" * 60)

    # Build work list
    tasks = []
    for folder_name, video_path in video_list:
        out_dir = LANDMARKS_DIR / folder_name
        npy_path = out_dir / f"{video_path.stem}.npy"
        if npy_path.exists():
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        tasks.append((video_path, out_dir))

    if not tasks:
        print("  All landmarks already extracted. Skipping.")
        return

    print(f"  {len(tasks)} videos to process ...")
    ok = 0
    err = 0
    t0 = time.time()

    with ThreadPoolExecutor(max_workers=N_WORKERS) as pool:
        futures = {pool.submit(_extract_one, vp, od): vp for vp, od in tasks}
        for i, f in enumerate(as_completed(futures)):
            try:
                result = f.result()
                if result == "ok":
                    ok += 1
                else:
                    err += 1
            except Exception as e:
                err += 1
                print(f"  [ERROR] {futures[f].name}: {e}")

            if (i + 1) % 20 == 0:
                elapsed = time.time() - t0
                rate = (i + 1) / elapsed
                remaining = (len(tasks) - i - 1) / rate if rate > 0 else 0
                print(f"  {i + 1:4d}/{len(tasks)}  ({rate:.1f}/s, ~{remaining:.0f}s left)")

    elapsed = time.time() - t0
    print(f"  Done in {elapsed:.0f}s: {ok} ok, {err} errors")
    print(f"  Output: {LANDMARKS_DIR.resolve()}")


# =====================================================================
# STEP 3: Normalize
# =====================================================================

def step3_normalize() -> None:
    print("\n" + "=" * 60)
    print("STEP 3: Normalize (shoulder-center + smooth + resample + velocity)")
    print("=" * 60)

    class_dirs = sorted(d for d in LANDMARKS_DIR.iterdir() if d.is_dir())
    processed = 0
    skipped = 0

    for class_dir in class_dirs:
        out_dir = NORMALIZED_DIR / class_dir.name
        out_dir.mkdir(parents=True, exist_ok=True)

        for npy_file in sorted(class_dir.glob("*.npy")):
            dst = out_dir / npy_file.name
            if dst.exists():
                skipped += 1
                continue

            raw = np.load(npy_file)
            if raw.shape[0] < 2:
                skipped += 1
                continue

            norm = normalize_sequence(
                raw, target_frames=TARGET_FRAMES,
                include_velocity=True, include_acceleration=False,
            )
            np.save(dst, norm)
            processed += 1

    print(f"  Done: {processed} processed, {skipped} skipped")
    print(f"  Shape per file: ({TARGET_FRAMES}, 294)")
    print(f"  Output: {NORMALIZED_DIR.resolve()}")


# =====================================================================
# STEP 4: Augment
# =====================================================================

def step4_augment() -> None:
    print("\n" + "=" * 60)
    print(f"STEP 4: Augment (target: {TARGET_PER_CLASS}/class)")
    print("=" * 60)

    class_dirs = sorted(d for d in NORMALIZED_DIR.iterdir() if d.is_dir())
    if not class_dirs:
        print("  No normalized data found.")
        return

    rng = random.Random(SEED)
    total_originals = 0
    total_augmented = 0

    for class_dir in class_dirs:
        cname = class_dir.name
        original_files = sorted(class_dir.glob("*.npy"))
        n_original = len(original_files)
        total_originals += n_original

        out_dir = AUGMENTED_DIR / cname
        out_dir.mkdir(parents=True, exist_ok=True)

        # Copy originals
        for src in original_files:
            dst = out_dir / src.name
            if not dst.exists():
                np.save(dst, np.load(src))

        # Count existing augmented
        existing_aug = len(list(out_dir.glob("*_aug*.npy")))
        existing_total = len(list(out_dir.glob("*.npy")))

        needed = max(0, TARGET_PER_CLASS - existing_total)
        if needed == 0:
            total_augmented += existing_aug
            if len(class_dirs) <= 30:  # print only for smaller experiments
                print(f"  {cname[:30]:<30s}  {existing_total:3d} total -> complete")
            continue

        augmented = 0
        attempts = 0
        max_attempts = needed * 5

        while augmented < needed and attempts < max_attempts:
            src_file = rng.choice(original_files)
            data = np.load(src_file)
            strategy = rng.choice(STRATEGIES)
            aug_data = apply_augmentations(data, augments=list(strategy), min_transforms=2)

            aug_name = f"{src_file.stem}_aug{existing_aug + augmented:03d}.npy"
            dst = out_dir / aug_name
            if dst.exists():
                attempts += 1
                continue

            np.save(dst, aug_data)
            augmented += 1
            attempts += 1

        total_augmented += augmented
        if (existing_total + augmented) % 20 == 0 or augmented > 0:
            print(f"  {cname[:30]:<30s}  {existing_total:3d} + {augmented:3d} = {existing_total + augmented:3d}")

    total = total_originals + total_augmented
    print(f"\n  Originals: {total_originals}")
    print(f"  Augmented: {total_augmented}")
    print(f"  Total:     {total}")
    print(f"  Per class: ~{total // len(class_dirs) if class_dirs else 0}")
    print(f"  Output:    {AUGMENTED_DIR.resolve()}")


# =====================================================================
# MAIN
# =====================================================================

def main() -> None:
    print("=" * 60)
    print("Arabic 1000-Class Pipeline")
    print(f"  Experiment: {EXP_DIR}")
    print(f"  Workers:    {N_WORKERS} threads")
    print(f"  Target:     {TARGET_PER_CLASS} samples/class")
    print("=" * 60)

    skip_set = _get_skip_set()
    print(f"  Skipping {len(skip_set)} already-processed classes\n")

    # Step 1: Extract videos
    video_list = step1_extract_videos(skip_set)

    # Step 2: Extract landmarks (threaded)
    step2_extract_landmarks(video_list)

    # Step 3: Normalize
    step3_normalize()

    # Step 4: Augment
    step4_augment()

    print("\n" + "=" * 60)
    print("Pipeline complete.")
    print(f"  Videos:     {VIDEOS_DIR.resolve()}")
    print(f"  Landmarks:  {LANDMARKS_DIR.resolve()}")
    print(f"  Normalized: {NORMALIZED_DIR.resolve()}")
    print(f"  Augmented:  {AUGMENTED_DIR.resolve()}")
    print("=" * 60)


if __name__ == "__main__":
    main()
