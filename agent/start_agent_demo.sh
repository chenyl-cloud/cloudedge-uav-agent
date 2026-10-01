#!/usr/bin/env bash

set -Eeuo pipefail
umask 077

export GAZEBO_PLUGIN_PATH="${GAZEBO_PLUGIN_PATH:-}"
export GAZEBO_MODEL_PATH="${GAZEBO_MODEL_PATH:-}"
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
readonly PROJECT_ROOT
REPO_ROOT="$(cd -- "$PROJECT_ROOT/.." && pwd)"
if [[ "${1:-}" == "--help" ]]; then
    printf 'Usage: configure PX4_ROOT, XTDRONE_ROOT, Agent Python and Qwen env; run agent/start_agent_demo.sh\n'
    exit 0
fi
source "$REPO_ROOT/scripts/setup_env.sh" --paths
readonly ROS_SETUP="/opt/ros/noetic/setup.bash"
readonly SIM_ENV_SETUP="$REPO_ROOT/scripts/setup_env.sh"
readonly QWEN_ENV="$CLOUDEDGE_QWEN_ENV"
readonly SIM_LAUNCH="$PROJECT_ROOT/model/multi_vehicle.launch"
readonly COMM_LAUNCH="$PROJECT_ROOT/launch/multi_vehicle_communication.sh"
readonly AGENT_LAUNCH="$PROJECT_ROOT/run_agent_test.sh"
readonly STOP_SCRIPT="$PROJECT_ROOT/stop_agent_demo.sh"
readonly STATE_ROOT="/tmp/agent_master_demo"
readonly CURRENT_FILE="$STATE_ROOT/current"

readonly ROS_TIMEOUT="${AGENT_DEMO_ROS_TIMEOUT:-60}"
readonly MAVROS_TIMEOUT="${AGENT_DEMO_MAVROS_TIMEOUT:-240}"
readonly COMM_TIMEOUT="${AGENT_DEMO_COMM_TIMEOUT:-60}"
readonly AGENT_TIMEOUT="${AGENT_DEMO_AGENT_TIMEOUT:-90}"

RUN_ID=""
RUN_DIR=""
STARTED=0

log() {
    printf '[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*"
}

die() {
    log "错误：$*" >&2
    return 1
}

require_file() {
    [[ -r "$1" ]] || die "所需文件不可读：$1"
}

require_command() {
    command -v "$1" >/dev/null 2>&1 || die "缺少命令：$1"
}

validate_timeout() {
    [[ "$2" =~ ^[1-9][0-9]*$ ]] || die "$1 必须是正整数。"
}

process_component() {
    local pid="$1"
    local comm="$2"
    local arg
    local base

    case "$comm" in
        rosmaster|roscore|gzserver|gzclient|px4|mavros|mavros_node)
            printf '%s\n' "$comm"
            return 0
            ;;
    esac

    while IFS= read -r -d '' arg; do
        base="${arg##*/}"
        case "$base" in
            rosmaster|roscore|mavros|mavros_node|agent_master.py|agent_slave.py|multirotor_communication.py|position_control.py|attitude_control.py|hover.py|land.py|detect_crack.py)
                printf '%s\n' "$base"
                return 0
                ;;
        esac
    done < "/proc/$pid/cmdline"
    return 1
}

check_clean_runtime() {
    local proc_dir
    local pid
    local owner
    local comm
    local component
    local found=0

    for proc_dir in /proc/[0-9]*; do
        pid="${proc_dir##*/}"
        owner="$(stat -c '%u' "$proc_dir" 2>/dev/null || true)"
        [[ "$owner" == "$EUID" ]] || continue
        comm="$(<"$proc_dir/comm")" 2>/dev/null || continue
        component="$(process_component "$pid" "$comm" 2>/dev/null || true)"
        [[ -n "$component" ]] || continue
        printf '发现已有目标进程：PID=%s COMPONENT=%s\n' "$pid" "$component" >&2
        found=1
    done

    ((found == 0)) || die "为避免误杀，未启动。请先确认并停止已有仿真/Agent。"
}

validate_qwen_env() {
    local mode

    [[ -f "$QWEN_ENV" && ! -L "$QWEN_ENV" ]] || die "Qwen 配置不是可信普通文件：$QWEN_ENV"
    [[ "$(stat -c '%u' "$QWEN_ENV")" == "$EUID" ]] || die "Qwen 配置不属于当前用户。"
    mode="$(stat -c '%a' "$QWEN_ENV")"
    [[ "$mode" == "600" ]] || die "Qwen 配置权限必须为 600（当前：$mode）。"

    (cd "$PROJECT_ROOT/Multi-DroneAgent" && "$AGENT_PYTHON" -c \
        'from project_config import load_qwen_environment; load_qwen_environment()') ||
        die "请按 README 和 config/qwen.env.example 配置 Qwen。"
}

prepare_state() {
    local current_tmp

    if [[ -L "$STATE_ROOT" ]]; then
        die "运行状态根目录不能是符号链接：$STATE_ROOT"
    fi
    mkdir -p -- "$STATE_ROOT"
    [[ "$(stat -c '%u' "$STATE_ROOT")" == "$EUID" ]] || die "运行状态根目录不属于当前用户。"
    chmod 700 -- "$STATE_ROOT"

    RUN_ID="$(date '+%Y%m%dT%H%M%S')-$$"
    RUN_DIR="$STATE_ROOT/run-$RUN_ID"
    mkdir -m 700 -- "$RUN_DIR"
    printf 'RUN_ID=%s\nPROJECT_ROOT=%s\nOWNER_UID=%s\nSTATUS=starting\n' \
        "$RUN_ID" "$PROJECT_ROOT" "$EUID" > "$RUN_DIR/state.env"
    chmod 600 -- "$RUN_DIR/state.env"

    current_tmp="$STATE_ROOT/.current.$$"
    printf '%s\n' "$RUN_DIR" > "$current_tmp"
    chmod 600 -- "$current_tmp"
    mv -f -- "$current_tmp" "$CURRENT_FILE"
    STARTED=1
}

record_terminal_pid() {
    local component="$1"
    local pid="$2"
    printf '%s\t%s\n' "$component" "$pid" >> "$RUN_DIR/terminal_pids.tsv"
    chmod 600 -- "$RUN_DIR/terminal_pids.tsv"
}

launch_terminal() {
    local component="$1"
    local title="$2"
    local runner="$3"
    shift 3
    local client_pid

    AGENT_MASTER_DEMO_RUN_ID="$RUN_ID" \
    AGENT_MASTER_DEMO_PROJECT_ROOT="$PROJECT_ROOT" \
        gnome-terminal --wait \
            --title="$title" -- \
            bash --noprofile --norc -c "$runner" "$component" "$@" \
            </dev/null >"$RUN_DIR/${component}_terminal_client.log" 2>&1 &
    client_pid=$!
    record_terminal_pid "$component-terminal" "$client_pid"
    disown "$client_pid" 2>/dev/null || true
}

wait_until() {
    local timeout_seconds="$1"
    local description="$2"
    shift 2
    local deadline=$((SECONDS + timeout_seconds))

    while ((SECONDS < deadline)); do
        if "$@"; then
            log "通过：$description"
            return 0
        fi
        sleep 1
    done
    die "等待超时：$description"
}

ros_master_ready() {
    timeout 3 rosnode list >/dev/null 2>&1
}

mavros_connected() {
    local index
    local state

    for index in 0 1 2; do
        state="$(timeout 4 rostopic echo -n 1 "/iris_${index}/mavros/state" 2>/dev/null || true)"
        grep -Eq '^connected:[[:space:]]+True$' <<< "$state" || return 1
    done
}

communication_ready() {
    local index
    for index in 0 1 2; do
        timeout 3 rosnode ping -c 1 "/iris_${index}_communication" >/dev/null 2>&1 || return 1
    done
}

agent_ready() {
    local node
    for node in /master_node /agent_iris_0 /agent_iris_1 /agent_iris_2; do
        timeout 3 rosnode ping -c 1 "$node" >/dev/null 2>&1 || return 1
    done
}

mark_ready() {
    printf 'RUN_ID=%s\nPROJECT_ROOT=%s\nOWNER_UID=%s\nSTATUS=ready\nREADY_AT=%s\n' \
        "$RUN_ID" "$PROJECT_ROOT" "$EUID" "$(date --iso-8601=seconds)" > "$RUN_DIR/state.env"
    chmod 600 -- "$RUN_DIR/state.env"
}

cleanup_failed_start() {
    local code=$?
    trap - ERR INT TERM
    if ((STARTED == 1)); then
        log "启动未完成，调用本轮安全停止器清理。"
        "$STOP_SCRIPT" >/dev/null 2>&1 || true
    fi
    exit "$code"
}

main() {
    local simulation_runner
    local communication_runner
    local agent_runner

    (($# == 0)) || die "用法：./start_agent_demo.sh"

    require_file "$ROS_SETUP"
    require_file "$SIM_ENV_SETUP"
    cloudedge_select_python
    require_file "$AGENT_PYTHON"
    require_file "$SIM_LAUNCH"
    require_file "$COMM_LAUNCH"
    require_file "$AGENT_LAUNCH"
    require_file "$STOP_SCRIPT"
    require_command gnome-terminal
    require_command timeout
    validate_timeout AGENT_DEMO_ROS_TIMEOUT "$ROS_TIMEOUT"
    validate_timeout AGENT_DEMO_MAVROS_TIMEOUT "$MAVROS_TIMEOUT"
    validate_timeout AGENT_DEMO_COMM_TIMEOUT "$COMM_TIMEOUT"
    validate_timeout AGENT_DEMO_AGENT_TIMEOUT "$AGENT_TIMEOUT"
    [[ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]] || die "没有可用图形桌面显示环境。"

    check_clean_runtime
    validate_qwen_env
    prepare_state
    trap cleanup_failed_start ERR INT TERM

    # Readiness checks use the same ROS/simulation environment as the terminals.
    # shellcheck disable=SC1090
    source "$ROS_SETUP"
    # shellcheck disable=SC1090
    source "$SIM_ENV_SETUP" --simulation

    simulation_runner=$(cat <<'RUNNER'
set -Eeuo pipefail
source "$1"
source "$2" --simulation
cd "$3"
printf '%s\n' "$BASHPID" > "$4/simulation.pid"
chmod 600 "$4/simulation.pid"
exec roslaunch "$5"
RUNNER
)
    log "启动可见 Simulation 终端。"
    launch_terminal simulation "Simulation" "$simulation_runner" \
        "$ROS_SETUP" "$SIM_ENV_SETUP" "$PROJECT_ROOT" "$RUN_DIR" "$SIM_LAUNCH"
    wait_until "$ROS_TIMEOUT" "ROS Master 可达" ros_master_ready
    wait_until "$MAVROS_TIMEOUT" "iris_0/1/2 MAVROS connected=True" mavros_connected

    communication_runner=$(cat <<'RUNNER'
set -Eeuo pipefail
source "$1"
source "$2" --simulation
export AGENT_PYTHON="$6"
cd "$3"
printf '%s\n' "$BASHPID" > "$4/communication_shell.pid"
chmod 600 "$4/communication_shell.pid"
bash "$5"
for node in /iris_0_communication /iris_1_communication /iris_2_communication; do
    until timeout 3 rosnode ping -c 1 "$node" >/dev/null 2>&1; do sleep 1; done
done
printf 'Communication bridge ready.\n'
while true; do
    for node in /iris_0_communication /iris_1_communication /iris_2_communication; do
        timeout 3 rosnode ping -c 1 "$node" >/dev/null 2>&1 || exit 1
    done
    sleep 5
done
RUNNER
)
    log "启动可见 Communication 终端。"
    launch_terminal communication "Communication" "$communication_runner" \
        "$ROS_SETUP" "$SIM_ENV_SETUP" "$PROJECT_ROOT" "$RUN_DIR" "$COMM_LAUNCH" "$AGENT_PYTHON"
    wait_until "$COMM_TIMEOUT" "iris_0/1/2 communication 节点存活" communication_ready

    agent_runner=$(cat <<'RUNNER'
set -Eeuo pipefail
source "$1"
source "$2" --simulation
export AGENT_PYTHON="$6"
export CLOUDEDGE_QWEN_ENV="$4"
cd "$3"
printf '%s\n' "$BASHPID" > "$5/agent.pid"
chmod 600 "$5/agent.pid"
exec ./run_agent_test.sh
RUNNER
)
    log "启动可见 Agent 终端（真实交互 PTY）。"
    launch_terminal agent "Agent" "$agent_runner" \
        "$ROS_SETUP" "$SIM_ENV_SETUP" "$PROJECT_ROOT" "$QWEN_ENV" "$RUN_DIR" "$AGENT_PYTHON"
    wait_until "$AGENT_TIMEOUT" "Master 与三个 Slave ROS 节点存活" agent_ready

    mark_ready
    trap - ERR INT TERM
    log "READY：Simulation、Communication、Agent 已启动。"
    log "请在 Agent 终端的 请输入集群任务 提示处输入自然语言任务。"
}

main "$@"
