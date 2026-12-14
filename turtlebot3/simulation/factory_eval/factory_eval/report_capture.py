"""Saves overhead-camera images when the coverage mapper publishes a report event.

Events arrive on /report_event as "label|output_dir"; the latest camera frame is
written to output_dir/overhead/label.png.
"""
import os

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import String


class ReportCapture(Node):
    def __init__(self):
        super().__init__('report_capture')
        topic = self.declare_parameter('image_topic', '/overhead_camera/overhead/image_raw').value
        self.latest = None
        self.create_subscription(Image, topic, self.on_image, qos_profile_sensor_data)
        self.create_subscription(String, '/report_event', self.on_event, 50)
        self.get_logger().info(f'Capturing {topic} on /report_event')

    def on_image(self, msg):
        self.latest = msg

    def on_event(self, msg):
        label, _, out = msg.data.partition('|')
        if self.latest is None:
            self.get_logger().warn(f'No camera image yet for event {label}')
            return
        m = self.latest
        arr = np.frombuffer(m.data, np.uint8).reshape(m.height, m.step)[:, :m.width * 3]
        img = arr.reshape(m.height, m.width, 3)
        if m.encoding == 'rgb8':
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        folder = os.path.join(out, 'overhead')
        os.makedirs(folder, exist_ok=True)
        cv2.imwrite(os.path.join(folder, f'{label}.png'), img)


def main():
    rclpy.init()
    node = ReportCapture()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
