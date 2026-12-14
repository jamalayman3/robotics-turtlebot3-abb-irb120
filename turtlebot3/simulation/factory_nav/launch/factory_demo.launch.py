"""Whole factory system in one launch: Gazebo -> navigation -> RViz -> factory services -> control panel.
Usage: ros2 launch factory_nav factory_demo.launch.py [gazebo_gui:=true] [rviz:=true] [panel:=true]"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, LogInfo, TimerAction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def include(pkg, name, args=None):
    path = os.path.join(get_package_share_directory(pkg), 'launch', name)
    return IncludeLaunchDescription(PythonLaunchDescriptionSource(path),
                                    launch_arguments=(args or {}).items())


def generate_launch_description():
    lc = LaunchConfiguration
    rviz_cfg = os.path.expanduser('~/factory_ws/src/factory_world/config/nav.rviz')
    return LaunchDescription([
        DeclareLaunchArgument('x_pose', default_value='-14.0'),
        DeclareLaunchArgument('y_pose', default_value='0.0'),
        DeclareLaunchArgument('gazebo_gui', default_value='true'),
        DeclareLaunchArgument('rviz', default_value='true'),
        DeclareLaunchArgument('panel', default_value='true'),
        LogInfo(msg='[factory] Starting Gazebo...'),
        include('factory_world', 'factory.launch.py',
                {'x_pose': lc('x_pose'), 'y_pose': lc('y_pose'), 'gui': lc('gazebo_gui')}),
        TimerAction(period=10.0, actions=[
            LogInfo(msg='[factory] Starting navigation...'),
            include('factory_nav', 'nav_factory.launch.py')]),
        TimerAction(period=14.0, actions=[
            Node(package='rviz2', executable='rviz2', name='rviz2', arguments=['-d', rviz_cfg],
                 parameters=[{'use_sim_time': True}], output='log', condition=IfCondition(lc('rviz')))]),
        TimerAction(period=25.0, actions=[
            LogInfo(msg='[factory] Starting factory services...'),
            include('factory_nav', 'factory_services.launch.py')]),
        TimerAction(period=30.0, actions=[
            LogInfo(msg='[factory] Opening control panel...'),
            Node(package='factory_gui', executable='control_panel', name='control_panel_proc',
                 output='screen', condition=IfCondition(lc('panel')))]),
    ])
