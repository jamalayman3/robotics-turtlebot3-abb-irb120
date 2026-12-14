import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource


def generate_launch_description():
    gazebo_ros = get_package_share_directory('gazebo_ros')
    tb3_gazebo = get_package_share_directory('turtlebot3_gazebo')
    world = os.path.join(tb3_gazebo, 'worlds', 'empty_world.world')

    def include(pkg_dir, file, args=None):
        return IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(pkg_dir, 'launch', file)),
            launch_arguments=(args or {}).items())

    return LaunchDescription([
        include(gazebo_ros, 'gzserver.launch.py', {'world': world}),
        include(gazebo_ros, 'gzclient.launch.py'),
        include(tb3_gazebo, 'robot_state_publisher.launch.py', {'use_sim_time': 'true'}),
        include(tb3_gazebo, 'spawn_turtlebot3.launch.py', {'x_pose': '0.0', 'y_pose': '0.0'}),
    ])
    
