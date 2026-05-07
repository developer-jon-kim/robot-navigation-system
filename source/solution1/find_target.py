"""
Find which exploration keyframe(s) best match a target image.

Usage:
  # If you already know the goal node from a run log:
  python find_target.py --node 1234

  # Or feed a screenshot of the 4-pane Targets window (e.g. saved with the
  # Windows Snipping Tool); the script splits it into front/left/back/right,
  # runs DINOv2 on each, and prints the top-K matches against the keyframe
  # cache built by solution.py.
  python find_target.py --image path/to/target_screenshot.png --topk 5

Outputs the keyframe id, raw exploration frame index, image filename, and
the cosine score so you can open the actual JPEG in
  data/exploration_data/traj_0/<image_name>
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import cv2
import numpy as np

# Reuse cache + extractor from solution.py
from solution import (
    CACHE_DIR,
    DATA_INFO,
    DINOv2Extractor,
    IMAGE_DIR,
    Keyframe,
    TopologicalMap,
)


def split_4pane(img: np.ndarray) -> list[np.ndarray]:
    """Split a 2x2 'Targets' panel into [front, left, back, right]."""
    h, w = img.shape[:2]
    hh, hw = h // 2, w // 2
    front = img[:hh, :hw]
    left  = img[:hh, hw:]
    back  = img[hh:, :hw]
    right = img[hh:, hw:]
    # Crop a small border to remove the white label bar at the top of each pane
    pad = 30
    return [pane[pad:, :] for pane in (front, left, back, right)]


def load_cache(cache_dir: Path) -> tuple[list[Keyframe], np.ndarray]:
    with open(cache_dir / "kf.pkl", "rb") as f:
        keyframes = pickle.load(f)
    feats = np.load(cache_dir / "feats.npy")
    norms = np.linalg.norm(feats, axis=1, keepdims=True) + 1e-8
    feats_n = (feats / norms).astype(np.float32)
    return keyframes, feats_n


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--image", type=str,
                   help="path to a saved screenshot of the 4-pane Targets window")
    p.add_argument("--node", type=int,
                   help="keyframe id from a run log -- skips matching, just prints info")
    p.add_argument("--topk", type=int, default=5)
    p.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    p.add_argument("--front-only", action="store_true",
                   help="match only the front view (most reliable for forward-facing keyframes)")
    args = p.parse_args()

    keyframes, feats_n = load_cache(args.cache_dir)
    print(f"loaded {len(keyframes)} keyframes from {args.cache_dir}")

    if args.node is not None:
        kf = keyframes[args.node]
        print(f"node {kf.node_id} -> raw frame {kf.raw_index}, "
              f"image '{kf.image_name}', action_at_frame={kf.action}")
        print(f"open: {IMAGE_DIR / kf.image_name}")
        return

    if not args.image:
        p.error("provide --image or --node")

    img = cv2.imread(args.image)
    if img is None:
        raise SystemExit(f"could not read {args.image}")
    panes = split_4pane(img)

    extractor = DINOv2Extractor()

    # Front view weighted heavily (matches forward-facing exploration keyframes);
    # other views as soft tie-breakers.
    front_feat = extractor.extract(panes[0])
    front_sim  = feats_n @ front_feat

    if args.front_only:
        combined = front_sim
    else:
        aux = np.zeros_like(front_sim)
        for pane in panes[1:]:
            aux += feats_n @ extractor.extract(pane)
        aux /= 3
        combined = 0.7 * front_sim + 0.3 * aux

    top_idx = np.argsort(-combined)[: args.topk]
    print(f"\ntop-{args.topk} matches:")
    print(f"{'rank':>4} {'node':>6} {'raw':>6} {'score':>7}  image")
    for rank, idx in enumerate(top_idx, 1):
        kf = keyframes[int(idx)]
        print(f"{rank:>4} {kf.node_id:>6} {kf.raw_index:>6} "
              f"{combined[idx]:>7.3f}  {kf.image_name}")

    # Save a side-by-side preview of best match vs the front view
    best = keyframes[int(top_idx[0])]
    best_img = cv2.imread(str(IMAGE_DIR / best.image_name))
    if best_img is not None:
        h = 240
        front = cv2.resize(panes[0], (int(panes[0].shape[1] * h / panes[0].shape[0]), h))
        match = cv2.resize(best_img, (int(best_img.shape[1] * h / best_img.shape[0]), h))
        side  = cv2.hconcat([front, match])
        out_path = Path(args.image).with_name(
            Path(args.image).stem + "_match.png"
        )
        cv2.imwrite(str(out_path), side)
        print(f"\nside-by-side preview saved to {out_path}")


if __name__ == "__main__":
    main()
