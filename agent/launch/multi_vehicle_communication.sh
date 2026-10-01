#!/bin/bash
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
iris_num=3


vehicle_num=0
while(( $vehicle_num< iris_num)) 
do
    "${AGENT_PYTHON:-python}" "${PROJECT_ROOT}/uav_control/multirotor_communication.py" iris $vehicle_num&
    let "vehicle_num++"
done
