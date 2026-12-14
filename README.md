# Robotics: TurtleBot3 Factory Navigation and ABB IRB 120 Analysis

Two applied-robotics projects from my MSc in AI.

## 1. TurtleBot3 autonomous factory robot (ROS 2)

A **TurtleBot3 Burger** that maps a factory, navigates between stations and runs pick-and-place missions, first in a **Gazebo** simulation and then on the physical robot.

**Simulation** (`turtlebot3/simulation/`, ROS 2 Humble, Gazebo Classic 11, Nav2):

| Package | What it does |
|---|---|
| `factory_world` | Gazebo factory with 10 racks, entrances, exits, obstacles and custom models |
| `factory_nav` | SLAM and Nav2 configuration, keep-out and speed zones, a custom behaviour tree, one-command start |
| `factory_perception` | Rule-based LiDAR object detection (rack ID, new and moving obstacles), rack alignment, costmap helpers |
| `factory_mission` | Factory layout, hands-off mission runner with route optimisation and E-stop, box pick/place and inventory |
| `factory_gui` | PyQt5 operator control panel |
| `factory_eval` | Coverage-mapping driver, image capture and evaluation scripts |
| `factory_robot` | Robot spawn description |

Mapping was compared across SLAM Toolbox and Cartographer, using a fixed 26-waypoint coverage route.

**Physical robot** (`turtlebot3/physical/`, group work): Nav2 + AMCL on a saved Cartographer map, with an arena control panel that shows the live pose, LiDAR and plan, runs multi-point missions, and draws keep-out zones that Nav2 avoids immediately.

```bash
# inside a ROS 2 Humble workspace
cp -r turtlebot3/simulation/* ~/ros2_ws/src/
cd ~/ros2_ws && colcon build && source install/setup.bash
export TURTLEBOT3_MODEL=burger
ros2 launch factory_world factory.launch.py
```

## 2. ABB IRB 120 accuracy and kinematics analysis

`abb_irb120_analysis/` analyses logged runs of a writing program on an **ABB IRB 120** arm at different speeds and zone settings:

- **Positioning error:** logged TCP positions vs the targets, split into along-track and cross-track error
- **Forward kinematics:** the logged joint angles are passed through an IRB 120 **Denavit-Hartenberg model**, and the resulting pose is compared with the controller's reported pose

```bash
python abb_irb120_analysis/j3_analysis.py abb_irb120_analysis/runs/J3_v100_fine_s0.0.csv
python abb_irb120_analysis/make_figures.py
```

## Tech
ROS 2 Humble · Nav2 · SLAM Toolbox · Cartographer · Gazebo · Python · PyQt5 · ABB RobotStudio
