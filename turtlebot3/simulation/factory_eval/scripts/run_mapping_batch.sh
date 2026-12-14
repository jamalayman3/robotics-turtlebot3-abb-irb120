#!/bin/bash
# Runs coverage-mapping experiments unattended, each with a fresh headless Gazebo,
# then generates the report figures.
# Usage: run_mapping_batch.sh "slam_toolbox_odom:2 slam_toolbox:3 cartographer:3"
source /opt/ros/humble/setup.bash
source ~/factory_ws/install/setup.bash
PLAN=${1:-"slam_toolbox_odom:2 slam_toolbox:3 cartographer:3"}
RES=~/factory_ws/results/mapping
LOGS=$RES/logs
mkdir -p "$LOGS"

cleanup() {
  pkill -INT -f "ros2 launch" 2>/dev/null; sleep 5
  killall -9 gzserver gzclient 2>/dev/null
  pkill -9 -f -- "--ros-args" 2>/dev/null
  pkill -9 -f "ros2 launch" 2>/dev/null
  sleep 5
}

for item in $PLAN; do
  slam=${item%%:*}; n=${item##*:}
  for i in $(seq 1 "$n"); do
    run=run$i; out=$RES/${run}_${slam}
    if [ -f "$out/summary.json" ]; then echo "Skipping $run $slam (already done)"; continue; fi
    echo "=== $(date +%H:%M) starting $slam $run ==="
    cleanup
    ros2 launch factory_world factory.launch.py gui:=false > "$LOGS/${run}_${slam}_gazebo.log" 2>&1 &
    sleep 20
    ros2 launch factory_nav coverage_mapping.launch.py slam:="$slam" run_name:="$run" \
      > "$LOGS/${run}_${slam}_mapping.log" 2>&1 &
    for t in $(seq 1 720); do
      [ -f "$out/summary.json" ] && break
      grep -q "Restart Gazebo" "$LOGS/${run}_${slam}_mapping.log" && { echo "  start check failed"; break; }
      sleep 5
    done
    sleep 5
    [ -f "$out/summary.json" ] && echo "  done: $(grep waypoints_reached "$out/summary.json")" \
                               || echo "  no result for $slam $run (see logs)"
    cleanup
  done
done
echo "=== Batch finished $(date +%H:%M) ==="
python3 ~/factory_ws/src/factory_eval/scripts/make_report_figures.py "$RES"
