#!/bin/bash
# Start the whole factory system from one terminal. Ctrl+C stops everything.
# Usage: factory [gazebo_gui:=false] [rviz:=false] [panel:=false]
echo "[factory] Cleaning up any previous session..."
killall -9 gzserver gzclient 2>/dev/null
pkill -f factory_gui/control_panel 2>/dev/null
pkill -x rviz2 2>/dev/null
sleep 1
source /opt/ros/humble/setup.bash
source ~/factory_ws/install/setup.bash
ros2 launch factory_nav factory_demo.launch.py "$@" 2>&1 | tee ~/factory_log.txt
