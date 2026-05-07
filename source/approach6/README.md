# Approach 6 (ORB-SLAM3 Assisted)

`approach6/solution.py` adds ORB-SLAM3 tracking as a state/confidence gate on top of a lightweight topological map planner.

## Run

From `development/vis_nav_player`:

```bash
python source/approach6/solution.py --mode assist --orb-vocab C:/path/to/ORBvoc.txt
```

Optional:

```bash
python source/approach6/solution.py --mode auto --orb-vocab C:/path/to/ORBvoc.txt --rebuild-map
```

If `--orb-settings` is omitted, the player auto-generates one from the game camera intrinsics under `source/approach6/cache/orbslam3_auto.yaml`.

