"""Offline Agent planner integration with the independent canonical grid code."""
from contextlib import ExitStack
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO/'agent/Multi-DroneAgent'))
import hospital_nav

LOCAL = REPO/'ros_ws/src/ego_xtdrone_integration/hospital_astar/local'
TARGETS = REPO/'simulation/hospital/config/hospital_nav_targets.json'


class HospitalNavTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(mock.patch.object(hospital_nav, 'ASTAR_LOCAL', LOCAL))
        stack.enter_context(mock.patch.object(hospital_nav, 'GENERATOR', LOCAL/'build_short_corridor_route.py'))

    def test_dynamic_astar_preserves_runtime_contract_without_ros(self):
        self.assertNotIn('rospy', sys.modules)
        for start, count, length, handoffs in [([4.05, -2.95, 1.], 72, 6.98284, 6),
                ([4.0000001, -3.0000008, 1.], 73, 7.15355, 7)]:
            with tempfile.TemporaryDirectory() as directory:
                plan = hospital_nav.dry_run_plan('内侧诊室', start,
                    route_output=Path(directory)/'world_path.json', targets_path=TARGETS)
            self.assertEqual(plan['status'], 'success', plan)
            self.assertEqual(plan['route_points'], count)
            self.assertAlmostEqual(plan['route_length_m'], length, places=4)
            self.assertEqual(plan['free_points'], count)
            self.assertEqual(plan['safe_segments'], count-1)
            self.assertEqual(plan['handoff_goal_count'], handoffs)
            self.assertEqual(plan['runtime_config']['max_handoff_goals'], handoffs)
            self.assertEqual(plan['handoff_goals'][-1]['world_goal'], [4.05, 3.95, 1.])
            self.assertFalse(plan['would_launch'])
            self.assertEqual(plan['runtime_config']['lookahead_m'], 1.2)
            self.assertEqual(plan['preflight_requirements'], {'COM_RCL_EXCEPT': 4})
        self.assertNotIn('rospy', sys.modules)

    def test_landmark_rejections_never_plan(self):
        with mock.patch.object(hospital_nav.subprocess, 'run') as run:
            self.assertEqual(hospital_nav.resolve_landmark('未知', TARGETS)['reason'], 'UNKNOWN_LANDMARK')
            with tempfile.TemporaryDirectory() as directory:
                target = Path(directory)/'targets.json'
                for value, reason in [({'enabled': False}, 'LANDMARK_DISABLED'),
                                      ({'enabled': True}, 'LANDMARK_NOT_FLIGHT_VALIDATED')]:
                    target.write_text(json.dumps({'内侧诊室': value}))
                    self.assertEqual(hospital_nav.dry_run_plan('内侧诊室', [4.05, -2.95, 1.],
                        targets_path=target)['reason'], reason)
            run.assert_not_called()

    def test_invalid_start_and_existing_output_fail_closed(self):
        with mock.patch.object(hospital_nav.subprocess, 'run') as run:
            self.assertEqual(hospital_nav.dry_run_plan('内侧诊室', [4.05, -2.95, .05],
                targets_path=TARGETS)['reason'], 'INVALID_START_WORLD')
            with tempfile.TemporaryDirectory() as directory:
                output = Path(directory)/'world_path.json'
                output.write_text('{}')
                self.assertEqual(hospital_nav.dry_run_plan('内侧诊室', [4.05, -2.95, 1.],
                    targets_path=TARGETS, route_output=output)['reason'], 'ROUTE_OUTPUT_EXISTS')
            run.assert_not_called()

    def test_blocked_start_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            plan = hospital_nav.dry_run_plan('内侧诊室', [4., 0., 1.], targets_path=TARGETS,
                route_output=Path(directory)/'world_path.json')
        self.assertEqual(plan['reason'], 'ASTAR_FAILED')
        self.assertFalse(plan['would_launch'])


if __name__ == '__main__':
    unittest.main()
