"""Repository paths and external Qwen configuration; no ROS or API calls."""
import os
from pathlib import Path
import shlex

REPO_ROOT = Path(__file__).resolve().parents[2]
ROS_WS = Path(os.environ.get("CLOUD_EDGE_ROS_WS") or REPO_ROOT / "ros_ws").expanduser().resolve()
CONFIG_DIR = Path.home() / ".config" / "cloudedge-uav-agent"
PX4_ROOT = Path(os.environ["PX4_ROOT"]).expanduser().resolve() if os.environ.get("PX4_ROOT") else None
XTDRONE_ROOT = Path(os.environ["XTDRONE_ROOT"]).expanduser().resolve() if os.environ.get("XTDRONE_ROOT") else None
QWEN_KEYS = {"DASHSCOPE_API_KEY", "DASHSCOPE_MODEL", "DASHSCOPE_BASE_URL"}


def qwen_env_path():
    return Path(os.environ.get("CLOUDEDGE_QWEN_ENV") or CONFIG_DIR / "qwen.env").expanduser()


def load_qwen_environment(path=None):
    """Explicit startup only: read assignments without executing shell code.

    Importing this module never reads a private configuration file. Errors do
    not include assignment values. Only the three documented Qwen keys apply.
    """
    path = Path(path) if path is not None else qwen_env_path()
    try:
        lines = path.read_text().splitlines()
    except OSError:
        raise RuntimeError("Qwen 配置不可读：设置 CLOUDEDGE_QWEN_ENV，参照 README 和 config/qwen.env.example") from None
    values = {}
    for number, line in enumerate(lines, 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        key, separator, value = line.partition("=")
        if not separator or key.strip() not in QWEN_KEYS:
            raise RuntimeError(f"Qwen 配置第 {number} 行变量无效")
        try:
            tokens = shlex.split(value, comments=True)
        except ValueError:
            raise RuntimeError(f"Qwen 配置第 {number} 行格式无效") from None
        if len(tokens) > 1:
            raise RuntimeError(f"Qwen 配置第 {number} 行应使用引号包围值")
        values[key.strip()] = tokens[0] if tokens else ""
    if not values.get("DASHSCOPE_API_KEY"):
        raise RuntimeError("Qwen 配置缺少 DASHSCOPE_API_KEY；不得使用空 example 启动")
    for key in QWEN_KEYS:
        os.environ[key] = values.get(key, "")


def qwen_settings():
    key = os.environ.get("DASHSCOPE_API_KEY")
    if not key:
        raise RuntimeError("DASHSCOPE_API_KEY 未设置；请配置外部 CLOUDEDGE_QWEN_ENV 文件")
    return {"key": key,
            "model": os.environ.get("DASHSCOPE_MODEL") or "qwen3.8-27b",
            "base_url": os.environ.get("DASHSCOPE_BASE_URL") or
                        "https://dashscope.aliyuncs.com/compatible-mode/v1"}
