# Visual Navigation — Midterm Project (ROB-GY 6203)

Visual place recognition + topological VSLAM for the
[`vis_nav_game`](https://github.com/ai4ce/vis_nav_player) maze-navigation
benchmark. The agent is given (a) a recorded *exploration* trajectory of
~14k–29k first-person frames through the maze and (b) four target images
(front / left / back / right of the goal). It must localize the goal in the
trajectory graph and either drive to it autonomously, or guide a human
keyboard driver to it.

This repository contains the full progression from baseline VLAD up to the
final DINOv2-based solution, plus all six intermediate approaches that were
explored along the way.

---

## Final solution — DINOv2 VSLAM (`source/solution/solution.py`)

The submitted solution. Highlights:

- **DINOv2 ViT-S/14** (384-dim CLS token, L2-normalized) as the global
  descriptor for keyframes, goal localization, and real-time relocalization.
  Discriminative in repetitive corridor environments where SIFT/VLAD struggles.
- **Keyframe selection** with action-aware striding (denser around motion
  changes, sparse during idle runs) plus a `max_gap` densifier.
- **Topological pose-graph**: temporal edges store the *exact* recorded
  action sequence between consecutive keyframes (`gap` frames of
  FORWARD/LEFT/RIGHT/BACKWARD), so multi-action spans replay faithfully
  instead of collapsing to a single dominant vote.
- **Loop-closure edges** verified by ORB ratio-test inlier ratio against the
  smaller of the two feature counts (not a hardcoded 500). Loop edges have
  near-zero weight and `action_seq=[]` so Dijkstra can teleport across them
  without inventing fake FORWARDs.
- **Localizer**: cosine retrieval + ORB re-rank + hysteresis +
  history-vote, with a force-switch escape hatch when the lock has gone stale
  (`max_reject` consecutive rejected switches).
- **Goal localization** weights the front view 0.7 and averages the
  side+back views at 0.3 — exploration keyframes are forward-facing, so back
  views match every place at the wrong yaw and were tied-breaking incorrectly
  when weighted equally.
- **Three modes**: `auto` (open-loop replay from node 0), `manual` (DINOv2
  hints overlaid on screen, human drives), `both` (auto + hints + keyboard
  override; default).

Run from the repo root:

```bash
python source/solution/solution.py --mode both
python source/solution/solution.py --mode auto
python source/solution/solution.py --mode manual
python source/solution/solution.py --mode both --rebuild   # rebuild map cache
```

First run downloads `dinov2_vits14` from `torch.hub` (needs internet) and
builds the feature cache (~30s on GPU, ~3 min CPU). Subsequent runs load
`source/solution/cache/{kf,feats,orb,graph}.pkl` and start in <2s.

---

## Approach progression

| Approach | Descriptor / Backbone | Loop closures | Mode | Notes |
|---|---|---|---|---|
| `baseline.py` | RootSIFT → VLAD (k=128) | Visual shortcut edges (cosine) | Single-shot path | Reference VLAD pipeline. |
| `approach1/` | Compact patch + HSV histogram | Cosine top-K | Manual + on-screen hint | First topological-graph + keyboard-assist. |
| `approach2/` | Hybrid global + ORB | Cosine + ORB inlier verify | Modular (mapping/localization/planner/ui) | Cleanly factored. |
| `approach3/` | Compact + ORB ratio-test | Top-K compact + ORB re-rank | Auto, with hysteresis + dead-reckoning anchor | First fully-automatic run. Pygame-event bug terminated NAV phase early. |
| `approach4/` | Compact cosine only | Top-K cosine | Auto, replays recorded action_hint per edge | cv2.imshow display fixes the pygame bug. Most reliable pre-DINOv2. |
| `approach6/` | ORB-SLAM3 backend (full SLAM) | ORB-SLAM3 internal | `assist`/`auto` modes | Real ORB-SLAM3 used as a pose+confidence gate on top of the topological planner. Requires `ORBvoc.txt`. |
| `solution1/` | DINOv2 ViT-S/14 | DINOv2 + ORB verify | Auto/manual/both | Earlier iteration of the DINOv2 design. |
| **`solution/`** | **DINOv2 ViT-S/14** | **DINOv2 + ORB verify** | **Auto/manual/both** | **Final submission.** |

(Note: there is no `approach5/` — the numbering reflects the dev history.)

Each approach is self-contained in its own folder. Run any of them with:

```bash
python source/<approach_name>/solution.py [--rebuild] [--mode ...]
```

Cache files (`cache/*.pkl`, `cache/*.npy`) are NOT committed to git — every
approach rebuilds them from the exploration data on first run.

---

## Installation

```bash
conda env create -f environment.yaml
conda activate game
```

The DINOv2 solution additionally needs **PyTorch** and **torchvision**.
Install whichever build matches your CUDA setup, e.g.:

```bash
# CUDA 12.x
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# CPU-only (slow but works)
pip install torch torchvision
```

`approach6/` additionally needs an ORB-SLAM3 Python binding and an
`ORBvoc.txt` vocabulary file — see `source/approach6/README.md`.

---

## Data layout

Three exploration datasets are included in this repo:

```
data/
├── exploration_data/              ← 29,420 frames. Default. All code reads from here.
│   └── traj_0/
│       ├── data_info.json         ← per-frame {action, image} records
│       ├── 0.jpg, 1.jpg, ...      ← FPV frames
│
├── exploration_data_subsampled/   ← 18,294 frames + 3,658 in images_subsample/
│   ├── data_info.json
│   ├── images/
│   └── images_subsample/
│
└── exploration_data_midterm/      ← 13,792 frames. Midterm-submission dataset.
    └── traj_0/
        ├── data_info.json
        └── 0.jpg, 1.jpg, ...
```

**Switching datasets.** Every `solution.py` reads from
`data/exploration_data/`. To run against a different dataset, either:

1. Rename the folders (move the active one to `exploration_data/`), or
2. Symlink:
   ```bash
   # macOS / Linux
   ln -s exploration_data_midterm data/exploration_data

   # Windows (PowerShell as admin, or developer mode)
   New-Item -ItemType Junction -Path data\exploration_data -Target data\exploration_data_midterm
   ```

Always delete `source/<approach>/cache/` after switching datasets, otherwise
the cached graph from the previous dataset will load instead of rebuilding.

---

## Running the default keyboard player

```bash
python source/player.py
```

Drive with arrow keys; press `Space` to check in at the goal; press `Esc` to
quit. Use this if you want to record your own exploration trajectory before
running the navigation solutions.

---

## Repository layout

```
.
├── README.md
├── environment.yaml
├── requirements.txt
├── data/                       ← three exploration datasets
└── source/
    ├── player.py               ← default keyboard player
    ├── baseline.py             ← VLAD baseline (single file)
    ├── approach1/              ← topological + manual hints
    ├── approach2/              ← modular hybrid (mapping/loc/planner/ui)
    ├── approach3/              ← ORB-VSLAM auto, hysteresis
    ├── approach4/              ← exploration-replay auto, cv2 display
    ├── approach6/              ← ORB-SLAM3-assisted
    ├── solution1/              ← DINOv2 (earlier iteration)
    └── solution/               ← DINOv2 (final submission)
```

---

## Credits

- Course: NYU ROB-GY 6203 *Robot Perception* (Spring 2026), AI4CE Lab.
- Game framework: [`ai4ce/vis_nav_player`](https://github.com/ai4ce/vis_nav_player).
- DINOv2: Meta AI Research, `facebookresearch/dinov2`.
