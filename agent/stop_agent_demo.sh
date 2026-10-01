#!/usr/bin/env bash

set -uo pipefail
umask 077

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
readonly PROJECT_ROOT
readonly ROS_SETUP="/opt/ros/noetic/setup.bash"
readonly STATE_ROOT="/tmp/agent_master_demo"
readonly CURRENT_FILE="$STATE_ROOT/current"

RUN_DIR=""
RUN_ID=""

log() {
    printf '[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*"
}

state_value() {
    local key="$1"
    awk -F= -v wanted="$key" '$1 == wanted {print substr($0, index($0, "=") + 1); exit}' "$RUN_DIR/state.env"
}

process_owned() {
    local pid="$1"
    local environment

    [[ "$pid" =~ ^[0-9]+$ && "$pid" != "$$" && -r "/proc/$pid/environ" ]] || return 1
    environment="$(tr '\0' '\n' < "/proc/$pid/environ" 2>/dev/null)" || return 1
    grep -Fxq -- "AGENT_MASTER_DEMO_RUN_ID=$RUN_ID" <<< "$environment" &&
        grep -Fxq -- "AGENT_MASTER_DEMO_PROJECT_ROOT=$PROJECT_ROOT" <<< "$environment"
}

owned_pids() {
    local proc_dir
    local pid
    for proc_dir in /proc/[0-9]*; do
        pid="${proc_dir##*/}"
        process_owned "$pid" && printf '%s\n' "$pid"
    done
}

signal_owned() {
    local signal_name="$1"
    local pid
    local -a pids=()

    mapfile -t pids < <(owned_pids)
    for pid in "${pids[@]}"; do
        process_owned "$pid" || continue
        kill "-$signal_name" "$pid" 2>/dev/null || true
    done
}

wait_owned_exit() {
    local seconds="$1"
    local deadline=$((SECONDS + seconds))
    local -a pids=()

    while ((SECONDS < deadline)); do
        mapfile -t pids < <(owned_pids)
        ((${#pids[@]} == 0)) && return 0
        sleep 1
    done
    return 1
}

stop_ros_node_if_owned() {
    local node="$1"
    local info
    local pid

    info="$(timeout 3 rosnode info "$node" 2>/dev/null || true)"
    pid="$(awk '/^[[:space:]]*Pid:/ {print $2; exit}' <<< "$info")"
    if [[ "$pid" =~ ^[0-9]+$ ]] && process_owned "$pid"; then
        log "请求 ROS 节点退出：$node"
        timeout 3 rosnode kill "$node" >/dev/null 2>&1 || true
    fi
}

process_component() {
    local pid="$1"
    local comm="$2"
    local arg
    local base

    case "$comm" in
        rosmaster|roscore|gzserver|gzclient|px4|mavros|mavros_node|rqt_image_view)
            printf '%s\n' "$comm"
            return 0
            ;;
    esac
    while IFS= read -r -d '' arg; do
        base="${arg##*/}"
        case "$base" in
            rosmaster|roscore|mavros|mavros_node|agent_master.py|agent_slave.py|multirotor_communication.py|position_control.py|attitude_control.py|hover.py|land.py|detect_crack.py|rqt_image_view)
                printf '%s\n' "$base"
                return 0
                ;;
        esac
    done < "/proc/$pid/cmdline"
    return 1
}

report_target_residue() {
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
        printf '残留目标进程：PID=%s COMPONENT=%s\n' "$pid" "$component" >&2
        found=1
    done
    return "$found"
}

load_state() {
    local state_project
    local state_owner

    [[ -d "$STATE_ROOT" && ! -L "$STATE_ROOT" ]] || return 1
    [[ "$(stat -c '%u' "$STATE_ROOT")" == "$EUID" ]] || return 1
    [[ -f "$CURRENT_FILE" && ! -L "$CURRENT_FILE" ]] || return 1
    IFS= read -r RUN_DIR < "$CURRENT_FILE"
    [[ "$RUN_DIR" == "$STATE_ROOT"/run-* && -d "$RUN_DIR" && ! -L "$RUN_DIR" ]] || return 1
    [[ "$(stat -c '%u' "$RUN_DIR")" == "$EUID" ]] || return 1
    [[ -f "$RUN_DIR/state.env" && ! -L "$RUN_DIR/state.env" ]] || return 1

    RUN_ID="$(state_value RUN_ID)"
    state_project="$(state_value PROJECT_ROOT)"
    state_owner="$(state_value OWNER_UID)"
    [[ "$RUN_ID" =~ ^[0-9]{8}T[0-9]{6}-[0-9]+$ ]] || return 1
    [[ "$state_project" == "$PROJECT_ROOT" && "$state_owner" == "$EUID" ]] || return 1
}

write_stopped_state() {
    printf 'RUN_ID=%s\nPROJECT_ROOT=%s\nOWNER_UID=%s\nSTATUS=stopped\nSTOPPED_AT=%s\n' \
        "$RUN_ID" "$PROJECT_ROOT" "$EUID" "$(date --iso-8601=seconds)" > "$RUN_DIR/state.env"
    chmod 600 -- "$RUN_DIR/state.env"
}

main() {
    local node
    local -a remaining=()

    (($# == 0)) || {
        printf '用法：./stop_agent_demo.sh\n' >&2
        return 2
    }

    if ! load_state; then
        log "没有可信的本轮运行状态；未终止任何进程。"
        if report_target_residue; then
            log "当前未发现目标进程。"
            return 0
        fi
        log "存在未归属本轮的目标进程，已保留并报告。"
        return 1
    fi

    if [[ -r "$ROS_SETUP" ]]; then
        # shellcheck disable=SC1090
        source "$ROS_SETUP"
    fi

    log "停止一键运行：$RUN_ID"
    for node in \
        /master_node /agent_iris_0 /agent_iris_1 /agent_iris_2 \
        /iris_0_communication /iris_1_communication /iris_2_communication; do
        stop_ros_node_if_owned "$node"
    done

    signal_owned INT
    if ! wait_owned_exit 15; then
        mapfile -t remaining < <(owned_pids)
        log "SIGINT 后仍有 ${#remaining[@]} 个本轮进程，升级为 SIGTERM。"
        signal_owned TERM
    fi
    if ! wait_owned_exit 8; then
        mapfile -t remaining < <(owned_pids)
        log "SIGTERM 后仍有 ${#remaining[@]} 个本轮进程，仅对这些精确归属 PID 使用 SIGKILL。"
        signal_owned KILL
        wait_owned_exit 3 || true
    fi

    mapfile -t remaining < <(owned_pids)
    if ((${#remaining[@]} > 0)); then
        log "错误：仍有本轮进程未退出：${remaining[*]}"
        return 1
    fi

    write_stopped_state
    if report_target_residue; then
        log "STOPPED：本轮目标进程已清零。"
        return 0
    fi
    log "错误：停止后存在未归属本轮的目标进程；未擅自终止。"
    return 1
}

main "$@"
