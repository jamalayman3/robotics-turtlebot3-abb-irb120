"""Hands-off mapping along a fixed coverage route, with metrics, path logging and report events.

The robot drives a serpentine route through every rack aisle and around the
rest of the factory, then returns home. Using the same route for every run
makes SLAM comparisons fair: each method sees the same sensor data.
Waypoints are given in factory coordinates and shifted into the SLAM map
frame with offset_x (0 for SLAM Toolbox, +10.5 for Cartographer).

Outputs per run: map.pgm/yaml, final_map.png, snapshots/, path.csv
(SLAM-estimated pose and Gazebo ground-truth pose), waypoints.csv, summary.json,
and /report_event messages used by report_capture for overhead images.
"""
import csv
import json
import math
import os
import subprocess
import time

import cv2
import numpy as np
import psutil
import rclpy
import tf2_ros
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from std_msgs.msg import String

# Factory-frame waypoints: corners, serpentine through the rack aisles, then the east side.
WAYPOINTS = [
    (-8.0, 0.0), (-10.5, 6.5),
    (-7.5, 6.0), (0.8, 6.0),
    (0.8, 3.75), (-7.5, 3.75),
    (-7.5, 1.25), (1.2, 1.25),
    (0.8, -1.25), (-7.5, -1.25),
    (-7.5, -3.75), (0.8, -3.75),
    (0.8, -6.0), (-7.5, -6.0), (-10.5, -6.5),
    (4.5, -5.6), (8.5, -5.6), (11.0, -5.8), (10.5, -4.0), (10.5, -1.0), (10.5, 2.5),
    (11.2, 4.2), (7.0, 3.6), (4.5, 6.3), (4.8, 1.5), (4.5, -1.8),
]
PROC_KEYS = {
    'slam_toolbox': ['async_slam_toolbox_node'],
    'slam_toolbox_odom': ['async_slam_toolbox_node'],
    'cartographer': ['cartographer_node', 'cartographer_occupancy_grid_node'],
}


class CoverageMapper(Node):
    def __init__(self):
        super().__init__('coverage_mapper')
        self.slam = self.declare_parameter('slam', 'slam_toolbox').value
        self.run_name = self.declare_parameter('run_name', 'run1').value
        self.base = os.path.expanduser(self.declare_parameter(
            'out_dir', '~/factory_ws/results/mapping').value)
        self.offset_x = float(self.declare_parameter('offset_x', 0.0).value)
        self.home_x = float(self.declare_parameter('home_x', -10.5).value)
        self.home_y = float(self.declare_parameter('home_y', 0.0).value)
        self.snapshot_period = self.declare_parameter('snapshot_period', 30.0).value
        self.goal_timeout = self.declare_parameter('goal_timeout', 120.0).value
        self.start_tolerance = self.declare_parameter('start_tolerance', 0.5).value

        self.goals = [(x + self.offset_x, y) for x, y in WAYPOINTS]
        self.goals.append((self.home_x + self.offset_x, self.home_y))

        self.out = os.path.join(self.base, f'{self.run_name}_{self.slam}')
        os.makedirs(os.path.join(self.out, 'snapshots'), exist_ok=True)

        qos = QoSProfile(depth=1, durability=DurabilityPolicy.VOLATILE,
                         reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(OccupancyGrid, '/map', self.on_map, qos)
        self.create_subscription(Odometry, '/odom', self.on_odom, 10)
        self.nav = ActionClient(self, NavigateToPose, 'navigate_to_pose')
        self.event_pub = self.create_publisher(String, '/report_event', 10)
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        self.map = None
        self.first_odom = None
        self.odom_xy = None
        self.last_xy = None
        self.distance = 0.0
        self.state = 'waiting'
        self.idx = -1
        self.busy = False
        self.goal_handle = None
        self.goal_start = None
        self.results = []
        self.wp_log = []
        self.path = []
        self.start = self.wall_start = self.last_snapshot = None
        self.procs, self.cpu_samples, self.mem_samples = [], [], []

        self.create_timer(1.0, self.check)
        self.create_timer(2.0, self.sample_cpu)
        self.create_timer(0.5, self.record_path)
        self.get_logger().info(
            f'Coverage mapping with {self.slam}, {len(WAYPOINTS)} waypoints + home -> {self.out}')

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def event(self, label):
        self.event_pub.publish(String(data=f'{label}|{self.out}'))

    def on_map(self, msg):
        self.map = msg

    def on_odom(self, msg):
        p = msg.pose.pose.position
        if self.first_odom is None:
            self.first_odom = (p.x, p.y)
        if self.state == 'running' and self.last_xy is not None:
            self.distance += math.hypot(p.x - self.last_xy[0], p.y - self.last_xy[1])
        self.last_xy = self.odom_xy = (p.x, p.y)

    def record_path(self):
        if self.state != 'running' or self.odom_xy is None:
            return
        try:
            tf = self.tf_buffer.lookup_transform('map', 'base_footprint', Time())
        except Exception:
            return
        t = tf.transform.translation
        self.path.append((round(self.now() - self.start, 2), round(t.x, 3), round(t.y, 3),
                          round(self.odom_xy[0], 3), round(self.odom_xy[1], 3)))

    def known_cells(self):
        d = np.asarray(self.map.data, dtype=np.int16)
        return int(np.count_nonzero(((d >= 0) & (d < 25)) | (d >= 65)))

    def save_png(self, path):
        m = self.map
        d = np.asarray(m.data, dtype=np.int16).reshape(m.info.height, m.info.width)
        img = np.full(d.shape, 205, np.uint8)
        img[(d >= 0) & (d < 25)] = 254
        img[d >= 65] = 0
        cv2.imwrite(path, np.flipud(img))

    def find_procs(self):
        keys = PROC_KEYS.get(self.slam, [])
        found = []
        for p in psutil.process_iter(['cmdline']):
            cmd = ' '.join(p.info['cmdline'] or [])
            if any(k in cmd for k in keys):
                p.cpu_percent(None)
                found.append(p)
        return found

    def sample_cpu(self):
        if self.state != 'running':
            return
        if not self.procs:
            self.procs = self.find_procs()
            return
        cpu, mem = 0.0, 0.0
        for p in list(self.procs):
            try:
                cpu += p.cpu_percent(None)
                mem += p.memory_info().rss / 1e6
            except psutil.NoSuchProcess:
                self.procs.remove(p)
        self.cpu_samples.append(cpu)
        self.mem_samples.append(mem)

    def check(self):
        if self.state == 'waiting':
            if self.map is None or self.first_odom is None or not self.nav.server_is_ready():
                return
            dx = self.first_odom[0] - self.home_x
            dy = self.first_odom[1] - self.home_y
            if math.hypot(dx, dy) > self.start_tolerance:
                self.get_logger().error(
                    f'Robot started at ({self.first_odom[0]:.2f}, {self.first_odom[1]:.2f}), '
                    f'not at home ({self.home_x}, {self.home_y}). Restart Gazebo and try again.')
                self.state = 'done'
                return
            self.state = 'running'
            self.start = self.last_snapshot = self.now()
            self.wall_start = time.time()
            self.get_logger().info('Robot at home. Starting coverage route.')
            self.event('00_start')
            return
        if self.state != 'running':
            return
        t = self.now()
        if t - self.last_snapshot >= self.snapshot_period and self.map is not None:
            self.save_png(os.path.join(self.out, 'snapshots', f't{int(t - self.start):04d}s.png'))
            self.last_snapshot = t
        if not self.busy:
            self.send_next()
        elif t - self.goal_start > self.goal_timeout:
            self.get_logger().warn(f'Goal {self.idx + 1} timed out, skipping')
            if self.goal_handle is not None:
                self.goal_handle.cancel_goal_async()
            self.record('timeout')

    def send_next(self):
        self.idx += 1
        if self.idx >= len(self.goals):
            self.finish()
            return
        x, y = self.goals[self.idx]
        label = 'home' if self.idx == len(self.goals) - 1 else f'waypoint {self.idx + 1}/{len(WAYPOINTS)}'
        self.get_logger().info(f'Going to {label} at map ({x:.2f}, {y:.2f})')
        goal = NavigateToPose.Goal()
        goal.pose = PoseStamped()
        goal.pose.header.frame_id = 'map'
        goal.pose.header.stamp = self.get_clock().now().to_msg()
        goal.pose.pose.position.x = x
        goal.pose.pose.position.y = y
        goal.pose.pose.orientation.w = 1.0
        self.busy = True
        self.goal_handle = None
        self.goal_start = self.now()
        idx = self.idx
        self.nav.send_goal_async(goal).add_done_callback(lambda f: self.on_goal_response(f, idx))

    def on_goal_response(self, future, idx):
        if idx != self.idx:
            return
        handle = future.result()
        if not handle.accepted:
            self.get_logger().warn(f'Goal {idx + 1} rejected, skipping')
            self.record('rejected')
            return
        self.goal_handle = handle
        handle.get_result_async().add_done_callback(lambda f: self.on_result(f, idx))

    def on_result(self, future, idx):
        if idx != self.idx or not self.busy:
            return
        ok = future.result().status == 4
        if not ok:
            self.get_logger().warn(f'Goal {idx + 1} failed, skipping')
        self.record('reached' if ok else 'failed')

    def record(self, status):
        idx = self.idx
        xm, ym = self.goals[idx]
        name = 'home' if idx == len(self.goals) - 1 else f'wp{idx + 1}'
        self.results.append(status)
        self.wp_log.append({'index': idx + 1, 'name': name,
                            'x_factory': round(xm - self.offset_x, 3), 'y_factory': ym,
                            'x_map': xm, 'y_map': ym, 'status': status,
                            'time_s': round(self.now() - self.start, 1)})
        self.event(f'{idx + 1:02d}_{name}_{status}')
        self.busy = False

    def write_csv(self, name, rows, header):
        with open(os.path.join(self.out, name), 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(rows)

    def finish(self):
        self.state = 'done'
        t = self.now()
        self.event('99_done')
        self.save_png(os.path.join(self.out, 'final_map.png'))
        subprocess.run(['ros2', 'run', 'nav2_map_server', 'map_saver_cli',
                        '-f', os.path.join(self.out, 'map'),
                        '--ros-args', '-p', 'use_sim_time:=true', '-p', 'save_map_timeout:=10.0',
                        '-p', 'map_subscribe_transient_local:=false'], timeout=60)
        self.write_csv('path.csv', self.path, ['t', 'x_map', 'y_map', 'x_odom', 'y_odom'])
        keys = ['index', 'name', 'x_factory', 'y_factory', 'x_map', 'y_map', 'status', 'time_s']
        self.write_csv('waypoints.csv', [[r[k] for k in keys] for r in self.wp_log], keys)
        res = self.map.info.resolution
        wp = self.results[:-1]
        summary = {
            'run_name': self.run_name,
            'slam': self.slam,
            'offset_x': self.offset_x,
            'waypoints_reached': f'{wp.count("reached")}/{len(WAYPOINTS)}',
            'return_home': self.results[-1] if self.results else 'n/a',
            'total_time_s': round(t - self.start, 1),
            'wall_duration_s': round(time.time() - self.wall_start, 1),
            'distance_m': round(self.distance, 2),
            'known_area_m2': round(self.known_cells() * res * res, 2),
            'cpu_mean_pct': round(float(np.mean(self.cpu_samples)), 1) if self.cpu_samples else None,
            'cpu_max_pct': round(float(np.max(self.cpu_samples)), 1) if self.cpu_samples else None,
            'mem_max_mb': round(float(np.max(self.mem_samples)), 1) if self.mem_samples else None,
        }
        with open(os.path.join(self.out, 'summary.json'), 'w') as f:
            json.dump(summary, f, indent=2)
        csv_path = os.path.join(self.base, 'summary.csv')
        new = not os.path.exists(csv_path)
        with open(csv_path, 'a', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(summary.keys()))
            if new:
                w.writeheader()
            w.writerow(summary)
        self.get_logger().info('=' * 60)
        self.get_logger().info('MAPPING COMPLETE')
        for k, v in summary.items():
            self.get_logger().info(f'  {k}: {v}')
        self.get_logger().info(f'Saved to {self.out}')
        self.get_logger().info('=' * 60)


def main():
    rclpy.init()
    node = CoverageMapper()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
