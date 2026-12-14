"""Gives depth to NEW obstacles for navigation.

A 2D LiDAR only sees the near face of an object, so the costmap treats the space behind it as free
and the planner may route 'around' a box through its own body. For every detection flagged NEW or
MOVING, this node extrudes the visible face away from the robot into a solid rectangle (depth =
max(min_depth, measured width)) and publishes it as a PointCloud2 in the map frame. The costmaps
use it as an extra marking-only obstacle source (/new_objects_cloud).
"""
import json
import math

import rclpy
import tf2_ros
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header, String


class ObstacleExtruder(Node):
    def __init__(self):
        super().__init__('obstacle_extruder')
        self.min_depth = float(self.declare_parameter('min_depth', 0.8).value)
        self.spacing = float(self.declare_parameter('spacing', 0.05).value)
        self.statuses = ('new', 'moving')
        self.pub = self.create_publisher(PointCloud2, '/new_objects_cloud', 10)
        self.create_subscription(String, '/detections', self.on_detections, 10)
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.get_logger().info(f'Obstacle extruder running (min depth {self.min_depth} m)')

    def on_detections(self, msg):
        try:
            t = self.tf_buffer.lookup_transform('map', 'base_footprint', Time()).transform.translation
        except Exception:
            return
        points = []
        for d in json.loads(msg.data):
            if d.get('status') not in self.statuses:
                continue
            a = d.get('angle', 0.0)
            ux, uy = math.cos(a), math.sin(a)          # along the visible face
            nx, ny = -uy, ux                           # face normal
            if nx * (d['x'] - t.x) + ny * (d['y'] - t.y) < 0:
                nx, ny = -nx, -ny                      # point the normal away from the robot
            length = max(d.get('length', 0.2), 0.2)
            depth = max(self.min_depth, d.get('width', 0.0))
            ns, nt = int(length / self.spacing) + 1, int(depth / self.spacing) + 1
            for i in range(ns):
                s = -length / 2 + i * self.spacing
                for j in range(nt):
                    k = j * self.spacing
                    points.append((d['x'] + ux * s + nx * k, d['y'] + uy * s + ny * k, 0.2))
        header = Header(frame_id='map', stamp=self.get_clock().now().to_msg())
        self.pub.publish(point_cloud2.create_cloud_xyz32(header, points))


def main():
    rclpy.init()
    node = ObstacleExtruder()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
