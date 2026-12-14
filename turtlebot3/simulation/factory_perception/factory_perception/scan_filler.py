"""Replaces 'no hit' LiDAR readings so SLAM Toolbox marks open space as free.

SLAM Toolbox (Karto) discards inf readings entirely. Readings between its
max_laser_range and the sensor's range_max are instead used to clear free
space up to max_laser_range without marking an obstacle. Replacing inf with a
value in that band (e.g. 3.4 m with max_laser_range = 3.0 m) lets open areas be
mapped as free space.
"""
import math

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan


class ScanFiller(Node):
    def __init__(self):
        super().__init__('scan_filler')
        self.fill = self.declare_parameter('fill_range', 3.45).value
        self.pub = self.create_publisher(LaserScan, 'scan_filled', qos_profile_sensor_data)
        self.create_subscription(LaserScan, 'scan', self.cb, qos_profile_sensor_data)
        self.get_logger().info(f'Filling inf readings with {self.fill} m: /scan -> /scan_filled')

    def cb(self, msg):
        fill = min(self.fill, msg.range_max - 0.01)
        msg.ranges = [fill if (math.isinf(r) or r > msg.range_max) else r for r in msg.ranges]
        self.pub.publish(msg)


def main():
    rclpy.init()
    node = ScanFiller()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
