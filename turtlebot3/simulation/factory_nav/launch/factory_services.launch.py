"""Long-running factory services: overhead capture, LiDAR detector, rack aligner, box manager.
Start once after navigation; missions can then run back-to-back."""
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    sim = {'use_sim_time': True}
    nodes = [('factory_eval', 'report_capture'), ('factory_perception', 'lidar_detector'),
             ('factory_perception', 'rack_aligner'), ('factory_mission', 'box_manager')]
    return LaunchDescription([Node(package=pkg, executable=exe, name=exe, output='screen', parameters=[sim])
                              for pkg, exe in nodes])
