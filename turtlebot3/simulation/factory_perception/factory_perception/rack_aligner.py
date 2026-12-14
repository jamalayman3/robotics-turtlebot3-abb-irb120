"""Precise rack approach using the rack's front legs, detected directly in the LiDAR scan.

On a request (/align_request = rack id), each scan: segment the points in the robot frame,
keep small clusters ahead of the robot as leg candidates, choose the pair whose spacing is
closest to the known leg spacing (1.95 m) and most centred, and compute the front-leg line.
Target: centred on the rack, ALIGN standoff from the leg line, facing it squarely.
Control (closed loop, re-detected every scan): drive to the target point at <= 0.05 m/s,
then rotate to the final heading. Result published on /align_result (JSON).
"""
import json
import math

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String

LEG_SEP, SEP_TOL = 1.95, 0.15
LAMBDA, SIGMA = math.radians(10.0), 0.01
SCAN_X = -0.032          # TurtleBot3 Burger LiDAR sits 3.2 cm behind the base centre


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


class RackAligner(Node):
    def __init__(self):
        super().__init__('rack_aligner')
        self.standoff = float(self.declare_parameter('standoff', 0.45).value)
        self.max_v = float(self.declare_parameter('max_speed', 0.05).value)
        self.timeout = float(self.declare_parameter('timeout', 40.0).value)
        self.cmd = self.create_publisher(Twist, '/cmd_vel', 10)
        self.result_pub = self.create_publisher(String, '/align_result', 10)
        self.create_subscription(String, '/align_request', self.on_request, 10)
        self.create_subscription(LaserScan, '/scan', self.on_scan, qos_profile_sensor_data)
        self.create_subscription(String, '/mission_cancel',
                                 lambda m: self.finish('cancelled') if self.active else None, 10)
        self.active = False
        self.get_logger().info('Rack aligner ready')

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_request(self, msg):
        self.rack, self.active, self.phase = msg.data, True, 'drive'
        self.start, self.lost, self.first, self.sep = self.now(), 0, None, 0.0
        self.get_logger().info(f'Aligning at rack {self.rack}')

    def find_legs(self, msg):
        r = np.asarray(msg.ranges, dtype=float)
        ang = msg.angle_min + np.arange(len(r)) * msg.angle_increment
        idx = np.nonzero(np.isfinite(r) & (r > msg.range_min) & (r < 2.0))[0]
        if len(idx) < 2:
            return None
        P = np.column_stack([r[idx] * np.cos(ang[idx]) + SCAN_X, r[idx] * np.sin(ang[idx])])
        legs, start = [], 0
        for i in range(1, len(idx) + 1):
            split = i == len(idx)
            if not split:
                dphi = (idx[i] - idx[i - 1]) * msg.angle_increment
                thr = r[idx[i - 1]] * math.sin(dphi) / math.sin(max(LAMBDA - dphi, 1e-3)) + 3 * SIGMA
                split = idx[i] - idx[i - 1] > 2 or np.hypot(*(P[i] - P[i - 1])) > thr
            if split:
                c = P[start:i]
                ext = np.hypot(*(c.max(0) - c.min(0)))
                cen = c.mean(0)
                if ext < 0.15 and len(c) <= 8 and -0.2 < cen[0] < 1.6 and abs(cen[1]) < 1.5:
                    legs.append(cen)
                start = i
        best, score = None, 1e9
        for i in range(len(legs)):
            for j in range(i + 1, len(legs)):
                sep = np.hypot(*(legs[i] - legs[j]))
                if abs(sep - LEG_SEP) < SEP_TOL:
                    s = abs(sep - LEG_SEP) + 0.3 * abs((legs[i][1] + legs[j][1]) / 2)
                    if s < score:
                        best, score = (legs[i], legs[j]), s
        if best is None:
            return None
        return best if best[0][1] > best[1][1] else (best[1], best[0])

    def on_scan(self, msg):
        if not self.active:
            return
        if self.now() - self.start > self.timeout:
            self.finish('timeout')
            return
        pair = self.find_legs(msg)
        if pair is None:
            self.lost += 1
            self.cmd.publish(Twist())
            if self.lost > 15:
                self.finish('legs_not_found')
            return
        self.lost = 0
        left, right = pair
        m = (left + right) / 2
        u = (right - left) / np.hypot(*(right - left))
        n = np.array([-u[1], u[0]])
        if np.dot(n, -m) < 0:
            n = -n
        t = m + n * self.standoff
        e_h = math.atan2(-n[1], -n[0])
        rho, bearing = float(np.hypot(*t)), math.atan2(t[1], t[0])
        self.sep = float(np.hypot(*(right - left)))
        if self.first is None:
            self.first = (rho, e_h)
        tw = Twist()
        if self.phase == 'drive':
            if rho < 0.015:
                self.phase = 'turn'
            elif abs(bearing) > math.pi / 2:
                b = wrap(bearing - math.pi)
                tw.linear.x = -min(self.max_v, 0.6 * rho)
                tw.angular.z = float(np.clip(1.2 * b, -0.4, 0.4))
            else:
                tw.linear.x = 0.0 if (abs(bearing) > 0.3 and rho > 0.05) else min(self.max_v, 0.6 * rho)
                tw.angular.z = float(np.clip(1.2 * bearing, -0.4, 0.4))
        if self.phase == 'turn':
            if abs(e_h) < 0.015:
                self.finish('aligned', rho, e_h)
                return
            w = float(np.clip(1.5 * e_h, -0.3, 0.3))
            tw.angular.z = w if abs(w) >= 0.05 else math.copysign(0.05, w)
        self.cmd.publish(tw)

    def finish(self, status, rho=float('nan'), e_h=float('nan')):
        self.active = False
        for _ in range(3):
            self.cmd.publish(Twist())
        res = {'status': status, 'rack': self.rack, 'duration_s': round(self.now() - self.start, 1),
               'start_offset_m': round(self.first[0], 3) if self.first else None,
               'start_heading_deg': round(math.degrees(self.first[1]), 2) if self.first else None,
               'est_residual_m': round(rho, 4), 'est_heading_deg': round(math.degrees(e_h), 2),
               'leg_separation_m': round(self.sep, 3)}
        self.result_pub.publish(String(data=json.dumps(res)))
        self.get_logger().info(f'Alignment {status}: {res}')


def main():
    rclpy.init()
    node = RackAligner()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
