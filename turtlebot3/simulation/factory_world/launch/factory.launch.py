import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, SetEnvironmentVariable
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    gazebo_ros = get_package_share_directory('gazebo_ros')
    tb3_gazebo = get_package_share_directory('turtlebot3_gazebo')
    pkg = get_package_share_directory('factory_world')
    world = os.path.join(pkg, 'worlds', 'factory.world')

    def include(pkg_dir, file, args=None, condition=None):
        return IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(pkg_dir, 'launch', file)),
            launch_arguments=(args or {}).items(), condition=condition)

    overhead_camera = Node(
        package='gazebo_ros', executable='spawn_entity.py', output='screen',
        arguments=['-entity', 'overhead_camera',
                   '-file', os.path.join(pkg, 'models', 'overhead_camera', 'model.sdf')])

    return LaunchDescription([
        DeclareLaunchArgument('gui', default_value='true'),
        DeclareLaunchArgument('x_pose', default_value='-10.5'),
        DeclareLaunchArgument('y_pose', default_value='0.0'),
        SetEnvironmentVariable('GAZEBO_MODEL_PATH',
                               os.path.join(pkg, 'models') + ':' + os.environ.get('GAZEBO_MODEL_PATH', '')),
        include(gazebo_ros, 'gzserver.launch.py', {'world': world}),
        include(gazebo_ros, 'gzclient.launch.py', condition=IfCondition(LaunchConfiguration('gui'))),
        include(tb3_gazebo, 'robot_state_publisher.launch.py', {'use_sim_time': 'true'}),
        include(tb3_gazebo, 'spawn_turtlebot3.launch.py',
                {'x_pose': LaunchConfiguration('x_pose'), 'y_pose': LaunchConfiguration('y_pose')}),
        overhead_camera,
    ])
