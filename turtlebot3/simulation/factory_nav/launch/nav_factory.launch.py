"""Nav2 on the saved factory map, with AMCL and keepout/speed costmap filters."""
import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node


def generate_launch_description():
    nav = get_package_share_directory('factory_nav')
    bringup = get_package_share_directory('nav2_bringup')
    maps = os.path.join(nav, 'maps')
    sim = {'use_sim_time': True}

    nav2 = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(bringup, 'launch', 'bringup_launch.py')),
        launch_arguments={'map': os.path.join(maps, 'factory_nav_map.yaml'),
                          'params_file': os.path.join(nav, 'config', 'nav2_nav.yaml'),
                          'use_sim_time': 'true', 'autostart': 'true', 'slam': 'False',
                          'use_composition': 'False'}.items())

    def mask_server(name, topic, yaml_file):
        return Node(package='nav2_map_server', executable='map_server', name=name, output='screen',
                    parameters=[sim, {'yaml_filename': os.path.join(maps, yaml_file),
                                      'topic_name': topic, 'frame_id': 'map'}])

    def info_server(name, ftype, info_topic, mask_topic):
        return Node(package='nav2_map_server', executable='costmap_filter_info_server', name=name,
                    output='screen',
                    parameters=[sim, {'type': ftype, 'filter_info_topic': info_topic,
                                      'mask_topic': mask_topic, 'base': 0.0, 'multiplier': 1.0}])

    filters = [
        mask_server('keepout_mask_server', 'keepout_filter_mask', 'keepout_mask.yaml'),
        info_server('keepout_info_server', 0, '/costmap_filter_info', '/keepout_filter_mask'),
        mask_server('speed_mask_server', 'speed_filter_mask', 'speed_mask.yaml'),
        info_server('speed_info_server', 1, '/speed_filter_info', '/speed_filter_mask'),
        Node(package='nav2_lifecycle_manager', executable='lifecycle_manager',
             name='lifecycle_manager_filters', output='screen',
             parameters=[sim, {'autostart': True,
                               'node_names': ['keepout_mask_server', 'keepout_info_server',
                                              'speed_mask_server', 'speed_info_server']}]),
    ]
    return LaunchDescription(filters + [nav2])
