#!/usr/bin/env bash
# Hospital-only entry derived from the validated bundle's launch_scene.sh.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ "${1:-}" == "--help" ]]; then
  printf 'Usage: configure PX4_ROOT and XTDRONE_ROOT; %s [hospital|hospital_depth]\n' "$0"
  exit 0
fi
ASSETS="$ROOT/simulation/hospital"
case "${1:-hospital_depth}" in
  hospital) SDF=iris ;;
  hospital_depth) SDF=iris_depth_camera ;;
  *) printf 'Expected hospital or hospital_depth\n' >&2; exit 2 ;;
esac
while IFS= read -r model; do
  [[ -z "$model" || "$model" == \#* ]] && continue
  if [[ ! -f "$ASSETS/fuel_models/$model/model.config" ]]; then
    printf 'Missing external Fuel model: %s. See scripts/fetch_hospital_assets.sh.\n' "$model" >&2
    exit 3
  fi
done < "$ASSETS/fuel_models.txt"
source "$ROOT/scripts/setup_env.sh" --simulation
export ROS_HOSTNAME=localhost
export ROS_MASTER_URI="${ROS_MASTER_URI:-http://localhost:11311}"
export GAZEBO_MODEL_DATABASE_URI=""
export GAZEBO_MODEL_PATH="$ASSETS/models:$ASSETS/fuel_models:${GAZEBO_MODEL_PATH:-}"
exec roslaunch "$ASSETS/launch/indoor_scene.launch" \
  world:="$ASSETS/worlds/hospital.world" x:=4.0 y:=-3.0 z:=0.35 sdf:="$SDF" gui:=true
