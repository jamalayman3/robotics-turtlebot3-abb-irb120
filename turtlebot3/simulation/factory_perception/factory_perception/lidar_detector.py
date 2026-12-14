"""LiDAR object detection: segmentation, geometric classification and map-based change detection.

Per scan:
 1. Points -> map frame using the robot pose at the scan timestamp (AMCL + odometry TF).
 2. Adaptive-breakpoint segmentation (Borges & Aldon): a new cluster starts where the gap
    between consecutive points exceeds r*sin(dphi)/sin(lambda - dphi) + 3*sigma.
 3. Shape features: PCA length/width/direction, corner (L-shape) test, circle fit, and
    end context from neighbouring scan points (free ends, standing-out posts).
 4. Rules: post (thin, stands out) / fragment (thin, part of a larger surface) / barrel
    (circle r 0.15-0.35 m) / pillar (<= 0.65 m) / rack (straight 1.6-2.4 m with two free ends,
    or a straight 1.2-2.4 m line with legs 0.4-0.75 m in front) / structure (straight > 1.3 m) / box.
 5. Change detection against the saved map: mapped / unmapped (map never observed there) /
    NEW (not on the map for 3 consecutive scans) / MOVING (NEW and > 0.25 m/s).
Publishes /detections (JSON) and /detections/markers; logs detections.csv into the mission
folder between the 00_start and 99_done report events.
"""
import csv
import json
import math
import os
import time

import numpy as np
import rclpy
import tf2_ros
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from scipy import ndimage
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String
from visualization_msgs.msg import Marker, MarkerArray

try:
    from factory_mission.layout import RACK_X, RACK_Y
    RACKS = {r + c: (RACK_X[c], RACK_Y[r]) for r in RACK_Y for c in RACK_X}
except ImportError:
    RACKS = {}

COLORS = {'structure': (0.6, 0.6, 0.6), 'rack': (1.0, 0.55, 0.0), 'post': (1.0, 0.85, 0.0),
          'pillar': (0.6, 0.3, 0.8), 'barrel': (0.9, 0.1, 0.1), 'box': (0.2, 0.45, 0.95)}
NEW_COLOR = (1.0, 0.0, 1.0)
LAMBDA, SIGMA = math.radians(10.0), 0.01


def quat_yaw(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def circle_fit(p):
    x, y = p[:, 0], p[:, 1]
    A = np.column_stack([2 * x, 2 * y, np.ones(len(p))])
    c, *_ = np.linalg.lstsq(A, x * x + y * y, rcond=None)
    r = math.sqrt(max(c[2] + c[0] ** 2 + c[1] ** 2, 0.0))
    return r, float(np.sqrt(np.mean((np.hypot(x - c[0], y - c[1]) - r) ** 2)))


def describe(p):
    c = p.mean(0)
    if len(p) < 2:
        return {'centroid': c, 'length': 0.0, 'width': 0.0, 'angle': 0.0, 'corner': False}
    _, v = np.linalg.eigh(np.cov((p - c).T))
    major, minor = v[:, 1], v[:, 0]
    proj, perp = (p - c) @ major, (p - c) @ minor
    a, b = p[0], p[-1]
    d = b - a
    n = float(np.hypot(*d))
    corner = False
    if n > 1e-6 and len(p) >= 6:
        dist = np.abs(d[0] * (p[:, 1] - a[1]) - d[1] * (p[:, 0] - a[0])) / n
        corner = bool(dist.max() > max(0.06, 0.15 * n))
    return {'centroid': c, 'length': float(proj.max() - proj.min()), 'width': float(perp.max() - perp.min()),
            'angle': math.atan2(major[1], major[0]), 'corner': corner}


def classify(p, f, free_ends, stands_out, closed=False):
    L, W = f['length'], f['width']
    if len(p) < 3 or L < 0.15:
        return 'post' if stands_out else 'fragment'
    if len(p) >= 5 and W > 0.04 and L < 0.8 and not f['corner']:
        r, res = circle_fit(p)
        if 0.15 <= r <= 0.35 and res < 0.015:
            return 'barrel'
    if f['corner']:
        if L <= 0.65:
            return 'structure' if closed else 'pillar'
        return 'structure' if L > 2.3 else 'box'
    if W < 0.08:
        if L > 2.6:
            return 'structure'
        if 1.6 <= L <= 2.4 and free_ends == 2:
            return 'rack'
        if L > 1.3 or (L >= 0.8 and closed):
            return 'structure'
    if L <= 0.65:
        return 'structure' if closed else 'pillar'
    return 'box'


def seg_dist(q, a, b):
    d = b - a
    t = np.clip(np.dot(q - a, d) / max(np.dot(d, d), 1e-9), 0.0, 1.0)
    return float(np.hypot(*(q - (a + t * d)))), float(t)


class LidarDetector(Node):
    def __init__(self):
        super().__init__('lidar_detector')
        self.map_tol = float(self.declare_parameter('map_tolerance', 0.25).value)
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        map_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(OccupancyGrid, '/map', self.on_map, map_qos)
        self.create_subscription(LaserScan, '/scan', self.on_scan, qos_profile_sensor_data)
        self.create_subscription(Odometry, '/odom', self.on_odom, 10)
        self.create_subscription(String, '/report_event', self.on_event, 50)
        self.marker_pub = self.create_publisher(MarkerArray, '/detections/markers', 10)
        self.det_pub = self.create_publisher(String, '/detections', 10)
        self.known = self.unknown = None
        self.odom = None
        self.tracks = []
        self.log_file = self.writer = None
        self.t0 = None
        self.get_logger().info('LiDAR detector v3 running')

    def on_map(self, msg):
        h, w = msg.info.height, msg.info.width
        data = np.asarray(msg.data, dtype=np.int16).reshape(h, w)
        r = max(1, int(round(self.map_tol / msg.info.resolution)))
        yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
        self.known = ndimage.binary_dilation(data >= 65, xx * xx + yy * yy <= r * r)
        self.unknown = data < 0
        self.res = msg.info.resolution
        self.origin = np.array([msg.info.origin.position.x, msg.info.origin.position.y])
        self.get_logger().info(f'Map received for change detection ({w}x{h})')

    def on_odom(self, msg):
        p = msg.pose.pose.position
        self.odom = (p.x, p.y)

    def on_event(self, msg):
        label, _, out = msg.data.partition('|')
        if label == '00_start':
            os.makedirs(out, exist_ok=True)
            self.log_file = open(os.path.join(out, 'detections.csv'), 'w', newline='')
            self.writer = csv.writer(self.log_file)
            self.writer.writerow(['t', 'robot_x', 'robot_y', 'gt_x', 'gt_y', 'cx', 'cy', 'cls', 'status',
                                  'rack_id', 'length', 'width', 'n', 'known_frac', 'proc_ms'])
            self.t0 = self.get_clock().now().nanoseconds * 1e-9
            self.get_logger().info(f'Logging detections to {out}')
        elif label == '99_done' and self.log_file:
            self.log_file.close()
            self.log_file = self.writer = None

    def map_fractions(self, p):
        if self.known is None:
            return float('nan'), 0.0
        ij = np.floor((p - self.origin) / self.res).astype(int)
        h, w = self.known.shape
        ok = (ij[:, 0] >= 0) & (ij[:, 0] < w) & (ij[:, 1] >= 0) & (ij[:, 1] < h)
        if not ok.any():
            return 0.0, 1.0
        return (float(self.known[ij[ok, 1], ij[ok, 0]].mean()),
                float(self.unknown[ij[ok, 1], ij[ok, 0]].mean()))

    def lookup(self, frame, stamp):
        try:
            return self.tf_buffer.lookup_transform('map', frame, Time.from_msg(stamp),
                                                   timeout=Duration(seconds=0.05))
        except Exception:
            try:
                return self.tf_buffer.lookup_transform('map', frame, Time())
            except Exception:
                return None

    def on_scan(self, msg):
        tf = self.lookup(msg.header.frame_id, msg.header.stamp)
        if tf is None:
            return
        t_start = time.perf_counter()
        tr, yaw = tf.transform.translation, quat_yaw(tf.transform.rotation)
        r = np.asarray(msg.ranges, dtype=float)
        ang = msg.angle_min + np.arange(len(r)) * msg.angle_increment
        idx = np.nonzero(np.isfinite(r) & (r > msg.range_min) & (r < msg.range_max))[0]
        if len(idx) < 2:
            return
        xs, ys = r[idx] * np.cos(ang[idx]), r[idx] * np.sin(ang[idx])
        c, s = math.cos(yaw), math.sin(yaw)
        P = np.column_stack([tr.x + c * xs - s * ys, tr.y + s * xs + c * ys])
        R = r[idx]

        bounds, start = [], 0
        for i in range(1, len(idx)):
            dphi = (idx[i] - idx[i - 1]) * msg.angle_increment
            thr = R[i - 1] * math.sin(dphi) / math.sin(max(LAMBDA - dphi, 1e-3)) + 3 * SIGMA
            if idx[i] - idx[i - 1] > 2 or np.hypot(*(P[i] - P[i - 1])) > thr:
                bounds.append((start, i))
                start = i
        bounds.append((start, len(idx)))

        def neighbour_range(pos, step):
            q = pos + step
            if 0 <= q < len(idx) and abs(idx[q] - idx[pos]) <= 2:
                return R[q]
            return None   # nothing measured next to this end (open space or out of range)

        dets = []
        for a, b in bounds:
            p = P[a:b]
            left, right = neighbour_range(a, -1), neighbour_range(b - 1, 1)
            free = int(left is not None and left > R[a] + 0.3) + int(right is not None and right > R[b - 1] + 0.3)
            stands_out = all(n is None or n > R[a:b].mean() + 0.2 for n in (left, right))
            closed = any(n is not None and n <= e + 0.3 for n, e in ((left, R[a]), (right, R[b - 1])))
            f = describe(p)
            known, unknown = self.map_fractions(p)
            dets.append({'p': p, 'f': f, 'cls': classify(p, f, free, stands_out, closed),
                         'known': known, 'unknown': unknown, 'rack_id': ''})

        posts = [d for d in dets if d['cls'] == 'post']
        for d in dets:
            straight = not d['f']['corner'] and d['f']['width'] < 0.08 and 1.2 <= d['f']['length'] <= 2.4
            if d['cls'] in ('structure', 'box') and straight:
                a, b = d['p'][0], d['p'][-1]
                for q in posts:
                    dist, t = seg_dist(q['f']['centroid'], a, b)
                    if 0.4 <= dist <= 0.75 and 0.0 < t < 1.0:
                        d['cls'] = 'rack'
                        break
        panels = [(d['p'][0], d['p'][-1]) for d in dets if d['cls'] == 'rack']
        for d in dets:
            if d['cls'] == 'rack':
                d['rack_id'] = self.rack_id(d['f']['centroid'] - np.array([0.0, 0.29]))
            elif d['cls'] == 'post':
                for a, b in panels:
                    if seg_dist(d['f']['centroid'], a, b)[0] < 0.8:
                        d['cls'] = 'rack'
                        d['rack_id'] = self.rack_id(d['f']['centroid'] + np.array([0.0, 0.275]))
                        break

        now = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        tracks = []
        for d in dets:
            if self.known is None or d['cls'] == 'fragment':
                d['status'] = 'unknown' if self.known is None else 'mapped'
                continue
            if d['unknown'] >= 0.5:
                d['status'] = 'unmapped'
            elif d['known'] >= 0.5 or len(d['p']) < 3 or d['cls'] == 'post':
                d['status'] = 'mapped'
            else:
                cen = d['f']['centroid']
                best = min(self.tracks, key=lambda t: np.hypot(*(t['c'] - cen)), default=None)
                hits, speed = 1, 0.0
                if best is not None and np.hypot(*(best['c'] - cen)) < 0.6 and now > best['t']:
                    hits = best['hits'] + 1
                    speed = 0.6 * best['speed'] + 0.4 * np.hypot(*(best['c'] - cen)) / (now - best['t'])
                tracks.append({'c': cen, 't': now, 'speed': speed, 'hits': hits})
                d['status'] = 'pending' if hits < 3 else ('moving' if speed > 0.25 else 'new')
        self.tracks = tracks
        proc_ms = (time.perf_counter() - t_start) * 1000.0

        self.publish(dets, msg.header.stamp)
        if self.writer is not None and self.odom is not None:
            t = self.get_clock().now().nanoseconds * 1e-9 - self.t0
            for d in dets:
                f = d['f']
                self.writer.writerow([round(t, 2), round(tr.x, 3), round(tr.y, 3), round(self.odom[0], 3),
                                      round(self.odom[1], 3), round(f['centroid'][0], 3),
                                      round(f['centroid'][1], 3), d['cls'], d['status'], d['rack_id'],
                                      round(f['length'], 3), round(f['width'], 3), len(d['p']),
                                      round(d['known'], 2), round(proc_ms, 2)])

    def rack_id(self, centre):
        if not RACKS:
            return ''
        rid, pos = min(RACKS.items(), key=lambda kv: np.hypot(kv[1][0] - centre[0], kv[1][1] - centre[1]))
        return rid if np.hypot(pos[0] - centre[0], pos[1] - centre[1]) < 0.7 else ''

    def publish(self, dets, stamp):
        arr = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        arr.markers.append(clear)
        out = []
        for i, d in enumerate(dets):
            if d['cls'] == 'fragment':
                continue
            f = d['f']
            flagged = d['status'] in ('new', 'moving')
            col = NEW_COLOR if flagged else COLORS[d['cls']]
            m = Marker()
            m.header.frame_id, m.header.stamp = 'map', stamp
            m.ns, m.id, m.type, m.action = 'clusters', i, Marker.CUBE, Marker.ADD
            m.pose.position.x, m.pose.position.y, m.pose.position.z = float(f['centroid'][0]), float(f['centroid'][1]), 0.15
            m.pose.orientation.z, m.pose.orientation.w = math.sin(f['angle'] / 2), math.cos(f['angle'] / 2)
            m.scale.x, m.scale.y, m.scale.z = max(f['length'], 0.08), max(f['width'], 0.08), 0.3
            m.color.r, m.color.g, m.color.b, m.color.a = col[0], col[1], col[2], 0.8
            arr.markers.append(m)
            if d['cls'] != 'post' or flagged:
                label = d['cls'] + (f" {d['rack_id']}" if d['rack_id'] else '')
                if flagged:
                    label += f" {d['status'].upper()}"
                t = Marker()
                t.header = m.header
                t.ns, t.id, t.type, t.action = 'labels', i, Marker.TEXT_VIEW_FACING, Marker.ADD
                t.pose.position.x, t.pose.position.y, t.pose.position.z = m.pose.position.x, m.pose.position.y, 0.6
                t.scale.z = 0.25
                t.color.r, t.color.g, t.color.b, t.color.a = 1.0, 1.0, 1.0, 1.0
                t.text = label
                arr.markers.append(t)
            out.append({'cls': d['cls'], 'status': d['status'], 'rack_id': d['rack_id'],
                        'x': round(float(f['centroid'][0]), 3), 'y': round(float(f['centroid'][1]), 3),
                        'length': round(f['length'], 3), 'width': round(f['width'], 3),
                        'angle': round(f['angle'], 3)})
        self.marker_pub.publish(arr)
        self.det_pub.publish(String(data=json.dumps(out)))


def main():
    rclpy.init()
    node = LidarDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node.log_file:
            node.log_file.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
