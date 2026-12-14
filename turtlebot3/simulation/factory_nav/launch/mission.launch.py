"""One hands-off factory mission (requires factory_services.launch.py to be running).
Single pick: ros2 launch factory_nav mission.launch.py rack:=C1 shelf:=2 entrance:=E2 exit:=X2
Order:       ros2 launch factory_nav mission.launch.py order:=B1:2,E2:1,A2:3 entrance:=E2 exit:=X2"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    args = {'rack': 'C1', 'shelf': '2', 'order': 'none', 'entrance': 'E2', 'exit': 'X2',
            'run_name': 'mission1', 'align': 'true', 'boxes': 'true', 'optimize': 'true', 'return_only': 'false'}
    return LaunchDescription(
        [DeclareLaunchArgument(k, default_value=v) for k, v in args.items()] + [
            Node(package='factory_mission', executable='mission_runner', name='mission_runner',
                 output='screen',
                 parameters=[{'use_sim_time': True}, {k: LaunchConfiguration(k) for k in args}])])
