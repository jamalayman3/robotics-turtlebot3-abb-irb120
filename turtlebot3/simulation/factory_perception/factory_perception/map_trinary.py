"""Converts an occupancy grid to trinary values (free 0 / occupied 100 / unknown -1).

Cartographer publishes graded probabilities (e.g. 10-20 for free cells), but
explore_lite only treats cells with value exactly 0 as free. Thresholding with
the same values Nav2 and map_saver use (0.25 / 0.65) makes both SLAM methods
usable for frontier exploration.
"""
import numpy as np
import rclpy
from nav_msgs.msg import OccupancyGrid
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy


class MapTrinary(Node):
    def __init__(self):
        super().__init__('map_trinary')
        self.free = self.declare_parameter('free_thresh', 25).value
        self.occ = self.declare_parameter('occupied_thresh', 65).value
        sub_qos = QoSProfile(depth=1, durability=DurabilityPolicy.VOLATILE,
                             reliability=ReliabilityPolicy.RELIABLE)
        pub_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=ReliabilityPolicy.RELIABLE)
        self.pub = self.create_publisher(OccupancyGrid, 'map_explore', pub_qos)
        self.create_subscription(OccupancyGrid, 'map', self.cb, sub_qos)
        self.get_logger().info(f'/map -> /map_explore (free < {self.free}, occupied > {self.occ})')

    def cb(self, msg):
        d = np.asarray(msg.data, dtype=np.int16)
        out = np.full(d.shape, -1, dtype=np.int8)
        out[(d >= 0) & (d <= self.free)] = 0
        out[d >= self.occ] = 100
        msg.data = out.tolist()
        self.pub.publish(msg)


def main():
    rclpy.init()
    node = MapTrinary()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
