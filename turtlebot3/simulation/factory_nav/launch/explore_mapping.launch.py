import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, TimerAction, GroupAction
from launch.conditions import LaunchConfigurationEquals
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

# Map-frame offset relative to the factory frame, per SLAM method.
# SLAM Toolbox: map frame = odom frame = factory frame (offset 0).
# Cartographer: map frame starts at the robot's start pose (-10.5, 0) -> +10.5 in x.
OFFSET_X = {'slam_toolbox': 0.0, 'cartographer': 10.5}
HOME_X, HOME_Y = -10.5, 0.0
BOUNDS = (-11.8, 11.8, -7.8, 7.8)


def generate_launch_description():
    nav = get_package_share_directory('factory_nav')
    nav2_bringup = get_package_share_directory('nav2_bringup')
    slam_tb = get_package_share_directory('slam_toolbox')
    sim = {'use_sim_time': True}
    explore_yaml = os.path.join(nav, 'config', 'explore.yaml')

    scan_filler = Node(package='factory_perception', executable='scan_filler', name='scan_filler',
                       output='screen', parameters=[sim])

    # Free threshold for exploration: SLAM Toolbox marks free cells as 0; Cartographer's
    # free cells start near 45-49 and only gradually approach 0.
    map_trinary_st = Node(package='factory_perception', executable='map_trinary', name='map_trinary',
                          output='screen', condition=LaunchConfigurationEquals('slam', 'slam_toolbox'),
                          parameters=[sim, {'free_thresh': 25, 'occupied_thresh': 65}])
    map_trinary_carto = Node(package='factory_perception', executable='map_trinary', name='map_trinary',
                             output='screen', condition=LaunchConfigurationEquals('slam', 'cartographer'),
                             parameters=[sim, {'free_thresh': 49, 'occupied_thresh': 65}])

    slam_toolbox = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(slam_tb, 'launch', 'online_async_launch.py')),
        launch_arguments={'use_sim_time': 'true',
                          'slam_params_file': os.path.join(nav, 'config', 'slam_toolbox.yaml')}.items(),
        condition=LaunchConfigurationEquals('slam', 'slam_toolbox'))

    cartographer = GroupAction(condition=LaunchConfigurationEquals('slam', 'cartographer'), actions=[
        Node(package='cartographer_ros', executable='cartographer_node', name='cartographer_node',
             output='screen', parameters=[sim], remappings=[('scan', 'scan_filled')],
             arguments=['-configuration_directory', os.path.join(nav, 'config'),
                        '-configuration_basename', 'factory_carto_2d.lua']),
        Node(package='cartographer_ros', executable='cartographer_occupancy_grid_node',
             name='occupancy_grid_node', output='screen', parameters=[sim],
             arguments=['-resolution', '0.05', '-publish_period_sec', '1.0']),
    ])

    navigation = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(nav2_bringup, 'launch', 'navigation_launch.py')),
        launch_arguments={'use_sim_time': 'true', 'autostart': 'true',
                          'params_file': os.path.join(nav, 'config', 'nav2_burger.yaml')}.items())

    explore_nodes, monitor_nodes = [], []
    for slam, ox in OFFSET_X.items():
        cond = LaunchConfigurationEquals('slam', slam)
        explore_nodes.append(Node(
            package='explore_lite', executable='explore', name='explore_node', output='screen',
            respawn=True, respawn_delay=3.0, condition=cond,
            parameters=[explore_yaml, sim, {
                'bounds_min_x': BOUNDS[0] + ox, 'bounds_max_x': BOUNDS[1] + ox,
                'bounds_min_y': BOUNDS[2], 'bounds_max_y': BOUNDS[3]}]))
        monitor_nodes.append(Node(
            package='factory_eval', executable='mapping_monitor', name='mapping_monitor',
            output='screen', condition=cond,
            parameters=[sim, {'slam': slam, 'run_name': LaunchConfiguration('run_name'),
                              'home_x': HOME_X + ox, 'home_y': HOME_Y}]))

    return LaunchDescription([
        DeclareLaunchArgument('slam', default_value='slam_toolbox'),
        DeclareLaunchArgument('run_name', default_value='run1'),
        scan_filler, map_trinary_st, map_trinary_carto, slam_toolbox, cartographer, navigation,
        TimerAction(period=10.0, actions=monitor_nodes),
        TimerAction(period=15.0, actions=explore_nodes),
    ])
