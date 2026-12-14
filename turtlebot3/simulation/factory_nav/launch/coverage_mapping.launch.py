import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, TimerAction, GroupAction
from launch.conditions import LaunchConfigurationEquals
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

# Map-frame offset relative to the factory frame, per SLAM configuration.
# SLAM Toolbox: map frame = factory frame. Cartographer: map origin = robot start (-10.5, 0).
OFFSET_X = {'slam_toolbox': 0.0, 'slam_toolbox_odom': 0.0, 'cartographer': 10.5}


def generate_launch_description():
    nav = get_package_share_directory('factory_nav')
    nav2_bringup = get_package_share_directory('nav2_bringup')
    slam_tb = get_package_share_directory('slam_toolbox')
    sim = {'use_sim_time': True}

    scan_filler = Node(package='factory_perception', executable='scan_filler', name='scan_filler',
                       output='screen', parameters=[sim])

    capture = Node(package='factory_eval', executable='report_capture', name='report_capture',
                   output='screen', parameters=[sim])

    def slam_toolbox_with(params_file, slam_name):
        return IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(slam_tb, 'launch', 'online_async_launch.py')),
            launch_arguments={'use_sim_time': 'true',
                              'slam_params_file': os.path.join(nav, 'config', params_file)}.items(),
            condition=LaunchConfigurationEquals('slam', slam_name))

    slam_toolbox = slam_toolbox_with('slam_toolbox.yaml', 'slam_toolbox')
    slam_toolbox_odom = slam_toolbox_with('slam_toolbox_odom.yaml', 'slam_toolbox_odom')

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
                          'params_file': os.path.join(nav, 'config', 'nav2_mapping.yaml')}.items())

    mappers = [Node(package='factory_eval', executable='coverage_mapper', name='coverage_mapper',
                    output='screen', condition=LaunchConfigurationEquals('slam', slam),
                    parameters=[sim, {'slam': slam, 'offset_x': ox,
                                      'run_name': LaunchConfiguration('run_name')}])
               for slam, ox in OFFSET_X.items()]

    return LaunchDescription([
        DeclareLaunchArgument('slam', default_value='slam_toolbox'),
        DeclareLaunchArgument('run_name', default_value='run1'),
        scan_filler, capture, slam_toolbox, slam_toolbox_odom, cartographer, navigation,
        TimerAction(period=15.0, actions=mappers),
    ])
