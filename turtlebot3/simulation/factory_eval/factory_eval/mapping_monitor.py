"""Measures an autonomous mapping run, returns the robot home, and saves the map."""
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
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

PROC_KEYS = {
    'slam_toolbox': ['async_slam_toolbox_node'],
    'cartographer': ['cartographer_node', 'cartographer_occupancy_grid_node'],
}


class MappingMonitor(Node):
    def __init__(self):
        super().__init__('mapping_monitor')
        self.slam = self.declare_parameter('slam', 'slam_toolbox').value
        self.run_name = self.declare_parameter('run_name', 'run1').value
        self.base = os.path.expanduser(self.declare_parameter(
            'out_dir', '~/factory_ws/results/mapping').value)
        self.idle_timeout = self.declare_parameter('idle_timeout', 45.0).value
        self.snapshot_period = self.declare_parameter('snapshot_period', 30.0).value
        self.max_duration = self.declare_parameter('max_duration', 1500.0).value
        self.home_x = self.declare_parameter('home_x', -10.5).value
        self.home_y = self.declare_parameter('home_y', 0.0).value
        self.return_timeout = self.declare_parameter('return_timeout', 240.0).value

        self.out = os.path.join(self.base, f'{self.run_name}_{self.slam}')
        os.makedirs(os.path.join(self.out, 'snapshots'), exist_ok=True)

        qos = QoSProfile(depth=1, durability=DurabilityPolicy.VOLATILE,
                         reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(OccupancyGrid, '/map_explore', self.on_map, qos)
        self.create_subscription(Odometry, '/odom', self.on_odom, 10)
        self.nav = ActionClient(self, NavigateToPose, 'navigate_to_pose')

        self.map = None
        self.known = 0
        self.start = None
        self.wall_start = None
        self.last_growth = None
        self.last_moving = None
        self.last_snapshot = None
        self.explore_end = None
        self.return_start = None
        self.distance = 0.0
        self.last_xy = None
        self.state = 'exploring'
        self.procs = []
        self.cpu_samples = []
        self.mem_samples = []

        self.create_timer(1.0, self.check)
        self.create_timer(2.0, self.sample_cpu)
        self.get_logger().info(f'Monitoring {self.slam} run "{self.run_name}" -> {self.out}')

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_map(self, msg):
        t = self.now()
        known = int(np.count_nonzero(np.asarray(msg.data) != -1))
        if self.start is None:
            self.start = self.last_growth = self.last_moving = self.last_snapshot = t
            self.wall_start = time.time()
        if known > self.known + 50:
            self.last_growth = t
        self.known = max(self.known, known)
        self.map = msg

    def on_odom(self, msg):
        if self.start is None or self.state == 'done':
            return
        p = msg.pose.pose.position
        if self.last_xy is not None:
            self.distance += math.hypot(p.x - self.last_xy[0], p.y - self.last_xy[1])
        self.last_xy = (p.x, p.y)
        tw = msg.twist.twist
        if abs(tw.linear.x) > 0.02 or abs(tw.angular.z) > 0.05:
            self.last_moving = self.now()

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
        if self.state != 'exploring' or self.start is None:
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

    def save_png(self, path):
        m = self.map
        d = np.asarray(m.data, dtype=np.int16).reshape(m.info.height, m.info.width)
        img = np.full(d.shape, 205, np.uint8)
        img[(d >= 0) & (d < 50)] = 254
        img[d >= 50] = 0
        cv2.imwrite(path, np.flipud(img))

    def check(self):
        if self.state == 'done' or self.start is None or self.map is None:
            return
        t = self.now()
        elapsed = t - self.start
        if self.state == 'exploring' and t - self.last_snapshot >= self.snapshot_period:
            self.save_png(os.path.join(self.out, 'snapshots', f't{int(elapsed):04d}s.png'))
            self.last_snapshot = t
        if self.state == 'exploring':
            idle = (t - self.last_growth > self.idle_timeout) and (t - self.last_moving > 10.0)
            if idle or elapsed > self.max_duration:
                self.explore_end = t
                self.end_reason = 'map stopped growing' if idle else 'max duration reached'
                self.go_home()
        elif self.state == 'returning' and t - self.return_start > self.return_timeout:
            self.finish('return home timed out')

    def go_home(self):
        self.state = 'returning'
        self.return_start = self.now()
        self.get_logger().info(f'Exploration ended ({self.end_reason}). Returning home...')
        if not self.nav.wait_for_server(timeout_sec=5.0):
            self.finish('Nav2 not available for return')
            return
        goal = NavigateToPose.Goal()
        goal.pose = PoseStamped()
        goal.pose.header.frame_id = 'map'
        goal.pose.header.stamp = self.get_clock().now().to_msg()
        goal.pose.pose.position.x = self.home_x
        goal.pose.pose.position.y = self.home_y
        goal.pose.pose.orientation.w = 1.0
        self.nav.send_goal_async(goal).add_done_callback(self.on_goal_response)

    def on_goal_response(self, future):
        handle = future.result()
        if not handle.accepted:
            self.finish('return goal rejected')
            return
        handle.get_result_async().add_done_callback(
            lambda f: self.finish('returned home' if f.result().status == 4 else 'return home failed'))

    def finish(self, return_status):
        if self.state == 'done':
            return
        self.state = 'done'
        t = self.now()
        self.save_png(os.path.join(self.out, 'final_map.png'))
        subprocess.run(['ros2', 'run', 'nav2_map_server', 'map_saver_cli',
                        '-f', os.path.join(self.out, 'map'),
                        '--ros-args', '-p', 'use_sim_time:=true', '-p', 'save_map_timeout:=10.0',
                        '-p', 'map_subscribe_transient_local:=false'], timeout=60)
        res = self.map.info.resolution
        summary = {
            'run_name': self.run_name,
            'slam': self.slam,
            'end_reason': getattr(self, 'end_reason', 'unknown'),
            'return_status': return_status,
            'explore_time_s': round(self.explore_end - self.start, 1) if self.explore_end else None,
            'total_time_s': round(t - self.start, 1),
            'wall_duration_s': round(time.time() - self.wall_start, 1),
            'distance_m': round(self.distance, 2),
            'known_area_m2': round(self.known * res * res, 2),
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
    node = MappingMonitor()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
