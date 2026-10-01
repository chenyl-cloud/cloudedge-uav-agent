#!/usr/bin/env bash
# Source with --paths, --ros (default), or --simulation. Starts no processes.
set -euo pipefail

if [[ "${1:-}" == "--help" ]]; then
    printf 'Usage: source scripts/setup_env.sh [--paths|--ros|--simulation]\n'
    return 0 2>/dev/null || exit 0
fi

export REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export ROS_WS="${CLOUD_EDGE_ROS_WS:-$REPO_ROOT/ros_ws}"
export CLOUD_EDGE_ROS_WS="$ROS_WS"
export CLOUDEDGE_QWEN_ENV="${CLOUDEDGE_QWEN_ENV:-$HOME/.config/cloudedge-uav-agent/qwen.env}"

cloudedge_select_python() {
    local conda_prefix="${CONDA_PREFIX:-}"
    if [[ -n "${AGENT_PYTHON:-}" ]]; then
        AGENT_PYTHON="$(command -v -- "$AGENT_PYTHON")" || {
            printf 'AGENT_PYTHON 无法执行；请参照 README 配置 Python。\n' >&2; return 1;
        }
    elif [[ "${CONDA_DEFAULT_ENV:-}" == agent-env || "${conda_prefix##*/}" == agent-env ]]; then
        AGENT_PYTHON="$(command -v python)" || {
            printf '当前 agent-env 未提供 python；请检查激活环境或设置 AGENT_PYTHON。\n' >&2; return 1;
        }
    else
        printf '请先 conda activate agent-env，或设置 AGENT_PYTHON；参照 README。\n' >&2
        return 1
    fi
    [[ -x "$AGENT_PYTHON" ]] || { printf 'AGENT_PYTHON 不是可执行文件。\n' >&2; return 1; }
    export AGENT_PYTHON
    export PYTHON_BIN="$AGENT_PYTHON"
}

cloudedge_setup_ros() {
    local setup=/opt/ros/noetic/setup.bash
    [[ -r "$setup" ]] || { printf '缺少 ROS Noetic：%s\n' "$setup" >&2; return 1; }
    [[ -r "$ROS_WS/devel/setup.bash" ]] || {
        printf '缺少本项目 ROS workspace 环境：%s/devel/setup.bash；请先按 README 构建。\n' "$ROS_WS" >&2
        return 1
    }
    # ROS setup files may reference unset optional variables.
    set +u
    source "$setup"
    source "$ROS_WS/devel/setup.bash"
    set -u
}

cloudedge_append_path() {
    local name="$1" path="$2" current="${!1:-}"
    case ":$current:" in
        *":$path:"*) ;;
        *) printf -v "$name" '%s' "${current:+$current:}$path"; export "$name" ;;
    esac
}

cloudedge_setup_simulation() {
    [[ -n "${PX4_ROOT:-}" && -n "${XTDRONE_ROOT:-}" ]] || {
        printf '请设置 PX4_ROOT 和 XTDRONE_ROOT，参照 config/paths.env.example。\n' >&2; return 1;
    }
    [[ -r "$PX4_ROOT/Tools/setup_gazebo.bash" && -d "$PX4_ROOT/build/px4_sitl_default" ]] || {
        printf 'PX4_ROOT 缺少 Gazebo setup 或已构建的 px4_sitl_default。\n' >&2; return 1;
    }
    [[ -d "$XTDRONE_ROOT/sitl_config/models" ]] || {
        printf 'XTDRONE_ROOT 缺少 sitl_config/models。\n' >&2; return 1;
    }
    export PX4_ROOT XTDRONE_ROOT
    cloudedge_setup_ros
    local inherited_models="${GAZEBO_MODEL_PATH:-}"
    export GAZEBO_MODEL_PATH="$XTDRONE_ROOT/sitl_config/models"
    export GAZEBO_PLUGIN_PATH="${GAZEBO_PLUGIN_PATH:-}"
    export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
    set +u
    source "$PX4_ROOT/Tools/setup_gazebo.bash" "$PX4_ROOT" "$PX4_ROOT/build/px4_sitl_default"
    set -u
    local model
    local -a models=()
    IFS=: read -r -a models <<< "$inherited_models"
    for model in "${models[@]}"; do
        [[ -z "$model" ]] || cloudedge_append_path GAZEBO_MODEL_PATH "$model"
    done
    cloudedge_append_path ROS_PACKAGE_PATH "$PX4_ROOT"
    cloudedge_append_path ROS_PACKAGE_PATH "$PX4_ROOT/Tools/sitl_gazebo"
    cloudedge_append_path GAZEBO_MODEL_PATH "$REPO_ROOT/agent/model"
}

case "${1:---ros}" in
    --paths) ;;
    --ros) cloudedge_setup_ros ;;
    --simulation) cloudedge_setup_simulation ;;
    *) printf 'Unknown setup_env.sh mode; see --help.\n' >&2; return 2 2>/dev/null || exit 2 ;;
esac
