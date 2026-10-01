#!/usr/bin/env python3
"""Recompute the sister-validated short corridor on our current world map."""
import argparse
import json
import math
from pathlib import Path

from astar_ego.astar import AStarPlanner
from astar_global.path_safety import segment_safe

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT/'astar_global/voxels/planning/short_corridor_world_path.json'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--height', type=float, default=1.05)
    parser.add_argument('--start-x', type=float, default=4.05)
    parser.add_argument('--start-y', type=float, default=-2.95)
    parser.add_argument('--goal-x', type=float, default=4.85)
    parser.add_argument('--goal-y', type=float, default=-5.95)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    planner = AStarPlanner()
    result = planner.plan([args.start_x, args.start_y, args.height],
                          [args.goal_x, args.goal_y, args.height])
    if result['status'] != 'success':
        raise SystemExit('A* failed: '+json.dumps(result))
    # A* emits intermediate voxel centres (z=1.05 for a z=1.00 request).
    # Keep this derived flight route at the requested height only after an
    # independent point and continuous-segment check on the inflated map.
    projected = [[point[0], point[1], args.height] for point in result['world_path']]
    if not all(planner.map.is_free(*planner.map.world_to_grid(*point)) for point in projected):
        raise SystemExit('A* height projection has a blocked waypoint')
    if not all(segment_safe(a, b, planner.map) for a, b in zip(projected[:-1], projected[1:])):
        raise SystemExit('A* height projection has an unsafe segment')
    result['world_path'] = projected
    result['length_m'] = sum(math.dist(a, b) for a, b in zip(projected[:-1], projected[1:]))
    result['height_projection'] = {'source': 'A* voxel-centre path',
                                   'target_z_m': args.height,
                                   'all_points_free': True, 'all_segments_safe': True}
    args.output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k: result[k] for k in ('status', 'frame', 'map_sha256', 'length_m', 'expanded')}, indent=2))


if __name__ == '__main__':
    main()
