"""Offline path/config checks; no ROS nodes, model calls, or private env reads."""
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "agent/Multi-DroneAgent/project_config.py"
SETUP = ROOT / "scripts/setup_env.sh"


def load_config(environment):
    with mock.patch.dict(os.environ, environment, clear=True):
        spec = importlib.util.spec_from_file_location("offline_project_config", CONFIG)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module


class ConfigTests(unittest.TestCase):
    def test_defaults_require_no_private_file_read(self):
        with mock.patch.object(Path, "read_text", side_effect=AssertionError("unexpected read")):
            config = load_config({"CLOUD_EDGE_ROS_WS": ""})
            self.assertEqual(config.REPO_ROOT, ROOT)
            self.assertEqual(config.ROS_WS, ROOT / "ros_ws")
            self.assertEqual(config.CONFIG_DIR, Path.home() / ".config/cloudedge-uav-agent")
            with mock.patch.dict(os.environ, {}, clear=True):
                self.assertEqual(config.qwen_env_path(), config.CONFIG_DIR / "qwen.env")
            self.assertIsNone(config.PX4_ROOT)
            self.assertIsNone(config.XTDRONE_ROOT)

    def test_explicit_path_overrides(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            folder = Path(directory)
            env = {"CLOUD_EDGE_ROS_WS": str(folder / "ws"),
                   "PX4_ROOT": str(folder / "px4"), "XTDRONE_ROOT": str(folder / "xtdrone"),
                   "CLOUDEDGE_QWEN_ENV": str(folder / "external.env")}
            config = load_config(env)
            self.assertEqual(config.ROS_WS, folder / "ws")
            self.assertEqual(config.PX4_ROOT, folder / "px4")
            self.assertEqual(config.XTDRONE_ROOT, folder / "xtdrone")
            with mock.patch.dict(os.environ, env, clear=True):
                self.assertEqual(config.qwen_env_path(), folder / "external.env")

    def test_missing_and_empty_qwen_config_fail_without_ambient_key_fallback(self):
        config = load_config({})
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            path = Path(directory) / "mock.env"
            with self.assertRaisesRegex(RuntimeError, "CLOUDEDGE_QWEN_ENV"):
                config.load_qwen_environment(path)
            path.write_text("DASHSCOPE_API_KEY=\n")
            with mock.patch.dict(os.environ, {"DASHSCOPE_API_KEY": "offline-placeholder"}, clear=True):
                with self.assertRaisesRegex(RuntimeError, "缺少 DASHSCOPE_API_KEY"):
                    config.load_qwen_environment(path)

    def test_qwen_loader_uses_fixture_only_and_does_not_execute_shell(self):
        config = load_config({})
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            path = Path(directory) / "mock.env"
            path.write_text("export DASHSCOPE_API_KEY='offline-placeholder'\n"
                            "DASHSCOPE_MODEL=\nDASHSCOPE_BASE_URL=\n")
            with mock.patch.dict(os.environ, {}, clear=True):
                config.load_qwen_environment(path)
                settings = config.qwen_settings()
                self.assertEqual(settings["model"], "qwen3.8-27b")
                self.assertEqual(settings["base_url"], "https://dashscope.aliyuncs.com/compatible-mode/v1")
            path.write_text("UNRECOGNIZED_VAR=do-not-echo-this\n")
            with self.assertRaises(RuntimeError) as error:
                config.load_qwen_environment(path)
            self.assertNotIn("do-not-echo-this", str(error.exception))


class ShellPathsTests(unittest.TestCase):
    def run_setup(self, body, environment=None):
        env = {"PATH": os.environ["PATH"], "HOME": str(Path.home()),
               "PYTHONDONTWRITEBYTECODE": "1", **(environment or {})}
        return subprocess.run(["bash", "--noprofile", "--norc", "-c", body,
                               "offline-path-test", str(SETUP)], env=env,
                              text=True, capture_output=True, timeout=10)

    def test_shell_defaults_match_python_and_empty_overrides(self):
        result = self.run_setup('source "$1" --paths; printf "%s\\n" "$REPO_ROOT" "$ROS_WS" "$CLOUDEDGE_QWEN_ENV"',
                                {"CLOUD_EDGE_ROS_WS": "", "CLOUDEDGE_QWEN_ENV": ""})
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.splitlines(), [str(ROOT), str(ROOT / "ros_ws"),
                          str(Path.home() / ".config/cloudedge-uav-agent/qwen.env")])

    def test_explicit_python_is_selected_without_conda(self):
        result = self.run_setup('source "$1" --paths; cloudedge_select_python; printf "%s" "$AGENT_PYTHON"',
                                {"AGENT_PYTHON": sys.executable})
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, sys.executable)

    def test_activated_agent_env_is_accepted(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            (Path(directory) / "python").symlink_to(sys.executable)
            result = self.run_setup('source "$1" --paths; cloudedge_select_python',
                                   {"CONDA_DEFAULT_ENV": "agent-env", "CONDA_PREFIX": directory,
                                    "PATH": directory + os.pathsep + os.environ["PATH"]})
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_no_python_environment_fails_before_starting_anything(self):
        result = self.run_setup('source "$1" --paths; cloudedge_select_python')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("AGENT_PYTHON", result.stderr)

    def test_missing_workspace_has_no_old_workspace_fallback(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            result = self.run_setup('source "$1" --ros', {"CLOUD_EDGE_ROS_WS": str(Path(directory) / "absent")})
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("ROS", result.stderr)

    def test_missing_external_sim_paths_fail_before_ros_setup(self):
        result = self.run_setup('source "$1" --simulation')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("PX4_ROOT", result.stderr)

    def test_help_entries_never_load_private_config_or_start_runtime(self):
        for entry in [SETUP, ROOT / "agent/run_agent_test.sh",
                      ROOT / "agent/start_agent_demo.sh", ROOT / "scripts/launch_hospital.sh"]:
            result = subprocess.run(["bash", str(entry), "--help"],
                                    env={"PATH": os.environ["PATH"]},
                                    text=True, capture_output=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("Usage:", result.stdout)


if __name__ == "__main__":
    unittest.main()
