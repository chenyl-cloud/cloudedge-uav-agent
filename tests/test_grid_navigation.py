"""Independent planner tests: documented interfaces and grid data only."""
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / 'ros_ws/src/ego_xtdrone_integration/hospital_astar/local'
sys.path.insert(0, str(LOCAL))
from astar_ego.astar import AStarPlanner
from astar_global.path_safety import segment_safe
from astar_global.planning_map import PlanningMap
from astar_global.waypoint_manager import WaypointManager
import astar_global.waypoint_manager as waypoints


class Grid:
    """Small synthetic map, never invokes any historical planner."""
    def __init__(self, shape=(5, 5, 5), blocked=()):
        self.shape, self.origin, self.resolution = shape, (0., 0., 0.), 1.
        self.blocked = set(blocked)
        self.metadata = {'map_sha256': 'synthetic'}
        self.partial_map_acceptance = False

    def is_free(self, *index):
        return all(0 <= i < n for i, n in zip(index, self.shape)) and index not in self.blocked

    def world_to_grid(self, *point):
        return tuple(math.floor(v) for v in point)

    def grid_to_world(self, *index):
        return tuple(v + 0.5 for v in index)


class StandardAStarTests(unittest.TestCase):
    def test_open_3d_diagonal_is_optimal(self):
        result = AStarPlanner(map_=Grid()).plan([.5, .5, .5], [3.5, 3.5, 3.5])
        self.assertEqual(result['status'], 'success')
        self.assertAlmostEqual(result['length_m'], 3*math.sqrt(3))
        self.assertEqual(result['world_path'][0], [.5, .5, .5])
        self.assertEqual(result['world_path'][-1], [3.5, 3.5, 3.5])

    def test_obstacle_requires_a_vertical_detour(self):
        grid = Grid(blocked=[(2, y, z) for y in range(5) for z in range(3)])
        result = AStarPlanner(map_=grid).plan([.5, 2.5, .5], [4.5, 2.5, .5])
        self.assertEqual(result['status'], 'success')
        self.assertGreater(max(p[2] for p in result['world_path']), 3)
        self.assertTrue(all(segment_safe(a, b, grid) for a, b in
                            zip(result['world_path'], result['world_path'][1:])))

    def test_no_diagonal_corner_cutting_or_boundary_touch(self):
        grid = Grid((2, 2, 1), [(1, 0, 0), (0, 1, 0)])
        self.assertFalse(segment_safe([.5, .5, .5], [1.5, 1.5, .5], grid))
        self.assertEqual(AStarPlanner(map_=grid).plan([.5, .5, .5], [1.5, 1.5, .5])['reason'], 'NO_PATH')
        self.assertFalse(segment_safe([1., .5, .5], [1., .8, .5], grid))
        self.assertFalse(segment_safe([0., .5, .5], [.5, .5, .5], Grid()))

    def test_blocked_invalid_outside_and_search_limit(self):
        planner = AStarPlanner(map_=Grid(blocked=[(2, 2, 2)]))
        self.assertEqual(planner.plan([.5]*3, [2.5]*3)['reason'], 'GOAL_BLOCKED')
        self.assertEqual(planner.plan([2.5]*3, [.5]*3)['reason'], 'START_BLOCKED')
        self.assertEqual(planner.plan([float('nan'), 1, 1], [1]*3)['reason'], 'INVALID_ENDPOINT')
        self.assertEqual(planner.plan([-1]*3, [1]*3)['reason'], 'START_OUTSIDE_DOMAIN')
        self.assertEqual(AStarPlanner(map_=Grid()).plan([.5]*3, [3.5]*3, max_expansions=1)['reason'], 'SEARCH_LIMIT')

    def test_failure_never_returns_a_usable_route(self):
        result = AStarPlanner(map_=Grid((3, 3, 3), [(1, y, z) for y in range(3) for z in range(3)]))
        failure = result.plan([.5, 1.5, 1.5], [2.5, 1.5, 1.5])
        self.assertEqual(failure['reason'], 'NO_PATH')
        self.assertEqual(failure['world_path'], [])


class HospitalDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.map = PlanningMap()

    def test_map_acceptance_sha_and_nonfinite_guards(self):
        path = LOCAL/'astar_global/voxels/planning/planning_voxel_map.npz'
        self.assertEqual(self.map.metadata['map_sha256'], hashlib.sha256(path.read_bytes()).hexdigest())
        self.assertTrue(self.map.acceptance['passed'])
        self.assertEqual(self.map.resolution, .1)
        self.assertFalse(self.map.is_free(-1, 0, 0))
        self.assertFalse(self.map.is_free(.5, 0, 0))
        with self.assertRaises(ValueError):
            self.map.world_to_grid(float('nan'), 0, 1)
        self.assertFalse(segment_safe([float('nan'), 0, 1], [4, 0, 1], self.map))

    def test_tampered_or_unaccepted_map_is_rejected(self):
        source = LOCAL/'astar_global/voxels/planning'
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            for name in ['planning_voxel_map.npz', 'metadata.json', 'acceptance.json']:
                (directory/name).write_bytes((source/name).read_bytes())
            acceptance = json.loads((directory/'acceptance.json').read_text())
            acceptance['passed'] = False
            (directory/'acceptance.json').write_text(json.dumps(acceptance))
            with self.assertRaisesRegex(ValueError, 'acceptance'):
                PlanningMap(directory)
            (directory/'acceptance.json').write_bytes((source/'acceptance.json').read_bytes())
            with (directory/'planning_voxel_map.npz').open('ab') as stream:
                stream.write(b'tamper')
            with self.assertRaisesRegex(ValueError, 'SHA'):
                PlanningMap(directory)

    def test_nominal_and_actual_start_contracts(self):
        for start, count, length in [([4.05, -2.95, 1.], 72, 6.9828427124746),
                                     ([4.0000001, -3.0000008, 1.], 73, 7.1535527541989)]:
            result = AStarPlanner(map_=self.map).plan(start, [4.05, 3.95, 1.])
            self.assertEqual(result['status'], 'success', result)
            path = [[p[0], p[1], 1.] for p in result['world_path']]
            self.assertEqual(len(path), count)
            self.assertTrue(all(segment_safe(a, b, self.map) for a, b in zip(path, path[1:])))
            self.assertAlmostEqual(sum(math.dist(a, b) for a, b in zip(path, path[1:])), length)
            manager = WaypointManager(self.map, path, lookahead_m=1.2)
            position, goals = start, []
            for step in range(len(path)+1):
                update = manager.update(position, step+1., step+1.)
                if update['status'] == 'complete':
                    break
                self.assertEqual(update['status'], 'new_goal', update)
                goals.append(update)
                position = update['goal']
            else:
                self.fail('No route completion')
            self.assertEqual(goals[-1]['goal'], [4.05, 3.95, 1.])
            self.assertEqual(len(goals), 6 if count == 72 else 7)

    def test_terminal_tail_only_coalesces_when_safe_and_bounded(self):
        path = [[4.15, 2.75, 1.], [4.15, 3.75, 1.], [4.05, 3.85, 1.], [4.05, 3.95, 1.]]
        manager = WaypointManager(self.map, path, lookahead_m=1.2)
        result = manager.update(path[0], 1., 1.)
        self.assertEqual(result['goal'], path[-1])
        self.assertEqual(manager.update(path[-1], 2., 2.)['status'], 'complete')
        safe = waypoints.segment_safe
        manager = WaypointManager(self.map, path, lookahead_m=1.2)
        def block_final(a, b, grid):
            return False if a == path[0] and b == path[-1] else safe(a, b, grid)
        with mock.patch.object(waypoints, 'segment_safe', side_effect=block_final):
            self.assertEqual(manager.update(path[0], 1., 1.)['goal'], path[-2])
        manager = WaypointManager(self.map, path, lookahead_m=1.2)
        self.assertEqual(manager.update([4.65, 2.75, 1.], 1., 1.)['goal'], path[-2])

    def test_stale_tracking_and_offroute(self):
        result = AStarPlanner(map_=self.map).plan([4.05, -2.95, 1.05], [4.85, -5.95, 1.05])
        manager = WaypointManager(self.map, result['world_path'], lookahead_m=2.)
        first = manager.update(result['start'], 1., 1.)
        self.assertEqual(first['status'], 'new_goal')
        self.assertEqual(manager.update(result['start'], 1., 1.6)['status'], 'stale_odometry')
        self.assertEqual(manager.update(result['start'], 1.1, 1.1)['status'], 'tracking')
        self.assertEqual(manager.update([4.9, -2.95, 1.05], 2., 2.)['status'], 'off_route')

    def test_public_arrival_positions_preserve_exact_terminal_goal(self):
        # Public regression fixture, not private implementation or a bag replay.
        positions = [
            [4.0549133468, -2.9589078375, .9455472010],
            [4.2040892509, -1.9886602743, .9949885864],
            [4.1479819694, -.8279703947, 1.0058186458],
            [4.1219612690, .4281647980, .9324118910],
            [4.1308629030, 1.5332391153, .9811610686],
            [4.1610153305, 2.7230381958, .9973789440],
        ]
        route = AStarPlanner(map_=self.map).plan(
            [4.0000001, -3.0000008, 1.], [4.05, 3.95, 1.])
        path = [[p[0], p[1], 1.] for p in route['world_path']]
        manager = WaypointManager(self.map, path, lookahead_m=1.2)
        goals = []
        for index, position in enumerate(positions, 1):
            update = manager.update(position, float(index), float(index))
            self.assertEqual(update['status'], 'new_goal', update)
            goals.append(update['goal'])
            self.assertTrue(segment_safe(position, update['goal'], self.map))
        self.assertEqual(goals[-1], [4.05, 3.95, 1.])
        self.assertTrue(all(math.dist(a, b) >= .2 for a, b in zip(goals, goals[1:])))
        self.assertEqual(manager.update(goals[-1], 7., 7.)['status'], 'complete')


if __name__ == '__main__':
    unittest.main()
