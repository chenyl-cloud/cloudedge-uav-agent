#!/usr/bin/env bash

set -euo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$PROJECT_ROOT/.." && pwd)"
AGENT_DIR="$PROJECT_ROOT/Multi-DroneAgent"
if [[ "${1:-}" == "--help" ]]; then
    printf 'Usage: activate agent-env or set AGENT_PYTHON, then run agent/run_agent_test.sh\n'
    exit 0
fi
source "$REPO_ROOT/scripts/setup_env.sh" --paths
cloudedge_select_python
SLAVE_PIDS=()

if [[ "${ALL_PROXY:-}" == socks://* ]]; then
    export ALL_PROXY="socks5://${ALL_PROXY#socks://}"
fi

if [[ "${all_proxy:-}" == socks://* ]]; then
    export all_proxy="socks5://${all_proxy#socks://}"
fi

cleanup() {
    local deadline
    local pid
    local still_running

    for pid in "${SLAVE_PIDS[@]}"; do
        kill -TERM "$pid" 2>/dev/null || true
    done

    deadline=$((SECONDS + 8))
    while ((SECONDS < deadline)); do
        still_running=0
        for pid in "${SLAVE_PIDS[@]}"; do
            if kill -0 "$pid" 2>/dev/null; then
                still_running=1
                break
            fi
        done
        ((still_running == 0)) && break
        sleep 0.2
    done

    # 仅回收本脚本亲自启动、且在 TERM 后仍未退出的 Slave PID。
    for pid in "${SLAVE_PIDS[@]}"; do
        if kill -0 "$pid" 2>/dev/null; then
            kill -KILL "$pid" 2>/dev/null || true
        fi
    done
    for pid in "${SLAVE_PIDS[@]}"; do
        wait "$pid" 2>/dev/null || true
    done
}

trap cleanup EXIT INT TERM

cd "$AGENT_DIR"
if ! "$PYTHON_BIN" -c 'from project_config import load_qwen_environment; load_qwen_environment()'; then
    echo "错误：请按 README 配置外部 Qwen env 文件。" >&2
    exit 1
fi
source "$REPO_ROOT/scripts/setup_env.sh" --ros

if ! rostopic list >/dev/null 2>&1; then
    echo "错误：无法连接 ROS Master。请先按 README 启动仿真。" >&2
    exit 1
fi

if ! "$PYTHON_BIN" -c "from project_config import load_qwen_environment; load_qwen_environment(); import agent_slave, agent_master"; then
    echo "错误：Multi-DroneAgent 启动依赖不完整，请按 README 配置 AGENT_PYTHON 和依赖。" >&2
    exit 1
fi

for vehicle_id in 0 1 2; do
    "$PYTHON_BIN" agent_slave.py "$vehicle_id" &
    SLAVE_PIDS+=("$!")
done

sleep 2
"$PYTHON_BIN" agent_master.py
