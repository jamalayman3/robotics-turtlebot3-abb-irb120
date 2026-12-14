#!/usr/bin/env python3
"""Arena control panel for the physical TurtleBot3 (Nav2 + AMCL + DWB on a saved Cartographer map).

Left: the saved map with walls, live robot pose, lidar dots, Nav2 plan, mission points and keep-out zones.
Right: mission list, quick-pick points, START MISSION / E-STOP / CONTINUE / RETURN TO START, keep-out tools, status.

Missions send one Nav2 NavigateToPose goal per point (start -> points -> optionally back to START).
Keep-out zones are drawn on the map and published live as a Nav2 keep-out costmap filter mask
(/keepout_filter_mask + /costmap_filter_info), so Nav2 avoids them immediately without a restart.

Run from ~/ar_physical:  python3 gui/arena_gui.py   (robot IP, domain, map, params: config/robot.yaml)
Then press 1. Start robot, 2. Start Nav2, 3. Calibrate. Bringup/Nav2 started elsewhere are detected too.
"""
import argparse
import math
import os
import signal
import subprocess
import threading
import time

import cv2

import numpy as np
import rclpy
import yaml
from action_msgs.srv import CancelGoal
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, Twist
from nav2_msgs.action import NavigateToPose
from nav2_msgs.msg import CostmapFilterInfo
from nav2_msgs.srv import ClearEntireCostmap
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from PIL import Image
from PyQt5 import QtCore, QtGui, QtWidgets
from rcl_interfaces.msg import Log
from rclpy.action import ActionClient
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from tf2_ros import Buffer, TransformListener

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ROBOT_RADIUS = 0.11          # same as Nav2 robot_radius; keep-out zones are padded by this
ZONES_FILE = os.path.join(ROOT, 'config', 'keepout_zones.yaml')
LOGS = os.path.join(ROOT, 'results', 'logs')
NAV2_RVIZ = '/opt/ros/humble/share/nav2_bringup/rviz/nav2_default_view.rviz'


def yaw_to_q(yaw):
    return math.sin(yaw / 2), math.cos(yaw / 2)


class SavedMap:
    """The .pgm/.yaml map: image for drawing plus geometry for the keep-out mask."""

    def __init__(self, base):
        meta = yaml.safe_load(open(base + '.yaml'))
        img = Image.open(os.path.join(os.path.dirname(base), meta['image']))
        self.gray = np.array(img.convert('L'))
        self.h, self.w = self.gray.shape
        self.res = float(meta['resolution'])
        self.ox, self.oy = float(meta['origin'][0]), float(meta['origin'][1])
        self.name = os.path.basename(base)
        self.base = base
        g = self.gray[::-1]          # row 0 = bottom, like the map frame
        self.wall_dist = cv2.distanceTransform((g >= 50).astype(np.uint8), cv2.DIST_L2, 5) * self.res

    def mask(self, zones, pad):
        """OccupancyGrid data (row 0 = bottom) with 100 inside each zone grown by pad, else 0."""
        m = np.zeros((self.h, self.w), np.int8)
        for (x0, y0, x1, y1) in zones:
            c0 = int(math.floor((min(x0, x1) - pad - self.ox) / self.res))
            c1 = int(math.ceil((max(x0, x1) + pad - self.ox) / self.res))
            r0 = int(math.floor((min(y0, y1) - pad - self.oy) / self.res))
            r1 = int(math.ceil((max(y0, y1) + pad - self.oy) / self.res))
            m[max(r0, 0):max(min(r1, self.h), 0), max(c0, 0):max(min(c1, self.w), 0)] = 100
        return m


class Bridge(Node):
    """All ROS traffic. The Qt window only reads the state dict and calls the methods below."""

    def __init__(self, smap):
        super().__init__('arena_gui')
        self.smap = smap
        self.lock = threading.Lock()
        self.state = {'pose': None, 'scan': None, 'plan': [], 'wp': -1, 'running': False, 'result': '',
                      'recoveries': 0, 'progress_fails': 0, 'clear': None, 't0': None, 'dist': 0.0, 'align': None}
        self.tf = Buffer()
        self.tfl = TransformListener(self.tf, self)
        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.mask_pub = self.create_publisher(OccupancyGrid, '/keepout_filter_mask', latched)
        self.info_pub = self.create_publisher(CostmapFilterInfo, '/costmap_filter_info', latched)
        self.init_pub = self.create_publisher(PoseWithCovarianceStamped, '/initialpose', 10)
        self.vel_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.create_subscription(LaserScan, '/scan', self.on_scan, qos_profile_sensor_data)
        self.create_subscription(Odometry, '/odom', self.on_odom, qos_profile_sensor_data)
        self.odom = {'yaw': None, 't': 0.0, 'delays': []}
        self.scan_msg, self.scan_t = None, 0.0
        self.create_subscription(Path, '/plan', self.on_plan, 10)
        self.create_subscription(Log, '/rosout', self.on_log, QoSProfile(depth=50))
        self.nav_client = ActionClient(self, NavigateToPose, 'navigate_to_pose')
        self.mission, self.done_cb, self.stopped = [], None, False
        self.stopped_cal = False
        self.cancel_clients = [self.create_client(CancelGoal, s) for s in
                               ('/navigate_to_pose/_action/cancel_goal',)]
        self.clear_clients = [self.create_client(ClearEntireCostmap, s) for s in
                              ('/global_costmap/clear_entirely_global_costmap',
                               '/local_costmap/clear_entirely_local_costmap')]
        self.goal_handle = None
        self.last_xy = None
        self.create_timer(0.1, self.update_pose)

    # ---------- subscriptions ----------
    def on_scan(self, m):
        r = np.array(m.ranges, float)
        a = m.angle_min + np.arange(len(r)) * m.angle_increment
        ok = np.isfinite(r) & (r > m.range_min)
        clear = float(np.min(np.hypot(r[ok] * np.cos(a[ok]) - 0.032, r[ok] * np.sin(a[ok])))) if ok.any() else None
        with self.lock:
            self.state['scan'] = (r[ok], a[ok])
            self.state['clear'] = clear
        self.scan_msg, self.scan_t = m, time.time()

    def on_odom(self, m):
        q = m.pose.pose.orientation
        now = time.time()
        d = self.odom['delays']
        d.append(now - (m.header.stamp.sec + m.header.stamp.nanosec * 1e-9))
        del d[:-40]
        self.odom.update(yaw=math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)), t=now)

    def health(self):
        now = time.time()
        d = sorted(self.odom['delays'])
        return {'robot': now - self.scan_t < 1.5 and now - self.odom['t'] < 1.5,
                'nav2': self.nav_client.server_is_ready(),
                'clock': d[len(d) // 2] if d else None}

    def alignment(self):
        """Share of current lidar points within 5 cm of a saved-map wall (localisation check)."""
        m = self.scan_msg
        if m is None:
            return None
        try:
            t = self.tf.lookup_transform('map', m.header.frame_id, rclpy.time.Time(),
                                         timeout=rclpy.duration.Duration(seconds=1.0))
        except Exception:
            return None
        q = t.transform.rotation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        r = np.array(m.ranges, float)
        a = m.angle_min + np.arange(len(r)) * m.angle_increment + yaw
        ok = np.isfinite(r) & (r > 0.12) & (r < 3.5)
        x = t.transform.translation.x + r[ok] * np.cos(a[ok])
        y = t.transform.translation.y + r[ok] * np.sin(a[ok])
        sm = self.smap
        c = ((x - sm.ox) / sm.res).astype(int)
        rr = ((y - sm.oy) / sm.res).astype(int)
        ins = (c >= 0) & (c < sm.w) & (rr >= 0) & (rr < sm.h)
        if ins.sum() < 50:
            return None
        return float((sm.wall_dist[rr[ins], c[ins]] < 0.05).mean())

    def calibrate(self, start, report):
        """Set pose to START, turn 360 deg slowly (closed loop on odom), clear costmaps, score localisation."""
        report('Calibrating: setting pose to START...')
        self.set_pose(start['x'], start['y'], math.radians(start['yaw']))
        time.sleep(2.0)
        report('Calibrating: turning 360 deg slowly (about 35 s)...')
        tw, done, last, t0 = Twist(), 0.0, self.odom['yaw'], time.time()
        if last is None or time.time() - self.odom['t'] > 1.0:
            report('Calibrate failed: no odometry from the robot.')
            return
        stopped_reason = ''
        while done < 2 * math.pi - math.radians(1):
            if self.stopped_cal:
                stopped_reason = 'stopped by E-STOP'
                break
            if time.time() - self.odom['t'] > 0.6 or time.time() - self.scan_t > 0.6:
                self.vel_pub.publish(Twist())          # data gap: hold still until it returns
                time.sleep(0.05)
                if time.time() - t0 > 120:
                    stopped_reason = 'no data from the robot'
                    break
                continue
            c = self.state['clear']
            if c is not None and c < 0.13:
                stopped_reason = f'obstacle {c*100:.0f} cm from robot centre'
                break
            y = self.odom['yaw']
            done += abs(math.atan2(math.sin(y - last), math.cos(y - last)))
            last = y
            tw.angular.z = 0.2
            self.vel_pub.publish(tw)
            time.sleep(0.05)
        for _ in range(10):
            self.vel_pub.publish(Twist())
            time.sleep(0.05)
        if stopped_reason:
            report(f'Calibrate stopped after {math.degrees(done):.0f} deg: {stopped_reason}.')
            return
        time.sleep(1.5)
        self.clear_costmaps()
        time.sleep(1.5)
        score = self.alignment()
        if score is None:
            report('Calibrated, but could not score localisation (no map pose yet?).')
        elif score >= 0.9:
            report(f'Calibrated: {score*100:.0f}% of lidar points on map walls - ready.')
        else:
            report(f'Calibrated, but only {score*100:.0f}% of lidar points on map walls - '
                   'check the robot is on START, then calibrate again.')
        with self.lock:
            self.state['align'] = score

    def on_plan(self, m):
        with self.lock:
            self.state['plan'] = [(p.pose.position.x, p.pose.position.y) for p in m.poses]

    def on_log(self, m):
        if not self.state['running']:
            return
        with self.lock:
            if m.name == 'behavior_server' and m.msg.startswith('Running '):
                self.state['recoveries'] += 1
            if 'Failed to make progress' in m.msg:
                self.state['progress_fails'] += 1

    def update_pose(self):
        try:
            t = self.tf.lookup_transform('map', 'base_link', rclpy.time.Time())
        except Exception:
            return
        p, q = t.transform.translation, t.transform.rotation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        with self.lock:
            self.state['pose'] = (p.x, p.y, yaw)
            if self.state['running'] and self.last_xy is not None:
                self.state['dist'] += math.hypot(p.x - self.last_xy[0], p.y - self.last_xy[1])
            self.last_xy = (p.x, p.y)

    # ---------- keep-out ----------
    def publish_keepout(self, zones):
        sm = self.smap
        grid = OccupancyGrid()
        grid.header.frame_id = 'map'
        grid.header.stamp = self.get_clock().now().to_msg()
        grid.info.resolution = sm.res
        grid.info.width, grid.info.height = sm.w, sm.h
        grid.info.origin.position.x, grid.info.origin.position.y = sm.ox, sm.oy
        grid.info.origin.orientation.w = 1.0
        grid.data = sm.mask(zones, ROBOT_RADIUS).flatten().tolist()
        info = CostmapFilterInfo()
        info.header.frame_id = 'map'
        info.header.stamp = grid.header.stamp
        info.type = 0                       # 0 = keep-out
        info.filter_mask_topic = '/keepout_filter_mask'
        info.base, info.multiplier = 0.0, 1.0
        self.info_pub.publish(info)
        self.mask_pub.publish(grid)

    # ---------- missions ----------
    # Points are sent one NavigateToPose goal at a time (not Nav2's waypoint follower, which hung after
    # E-STOP + CONTINUE in testing). A point Nav2 cannot reach is recorded as missed and the mission moves on.
    def start_mission(self, points, done_cb):
        if not self.nav_client.wait_for_server(timeout_sec=3.0):
            return 'Nav2 navigate_to_pose not available - is Nav2 running?'
        with self.lock:
            self.state.update(running=True, wp=0, result='', recoveries=0, progress_fails=0, t0=time.time(),
                              dist=0.0, missed=[])
        self.mission = list(points)
        self.done_cb = done_cb
        self.stopped = False
        self.send_point(0)
        return ''

    def send_point(self, i):
        if self.stopped:
            return
        if i >= len(self.mission):
            with self.lock:
                missed = self.state['missed']
                self.state.update(running=False, result='succeeded' if not missed else f'finished, missed points {missed}')
            self.done_cb()
            return
        x, y, yaw = self.mission[i]
        g = NavigateToPose.Goal()
        g.pose.header.frame_id = 'map'
        g.pose.header.stamp = self.get_clock().now().to_msg()
        g.pose.pose.position.x, g.pose.pose.position.y = float(x), float(y)
        g.pose.pose.orientation.z, g.pose.pose.orientation.w = yaw_to_q(yaw)
        with self.lock:
            self.state['wp'] = i
        self.nav_client.send_goal_async(g).add_done_callback(lambda f, i=i: self.on_accepted(f, i))

    def on_accepted(self, fut, i):
        gh = fut.result()
        if gh is None or not gh.accepted:
            with self.lock:
                self.state['missed'].append(i)
            self.send_point(i + 1)
            return
        self.goal_handle = gh
        gh.get_result_async().add_done_callback(lambda f, i=i: self.on_result(f, i))

    def on_result(self, fut, i):
        self.goal_handle = None
        status = fut.result().status
        if self.stopped or status == 5:          # cancelled (E-STOP)
            with self.lock:
                self.state.update(running=False, result='cancelled')
            self.done_cb()
            return
        if status != 4:                          # 4 = succeeded
            with self.lock:
                self.state['missed'].append(i)
        self.send_point(i + 1)

    def estop(self):
        """Stop the mission, cancel every navigation goal and hold zero velocity for 1.5 s."""
        self.stopped = True
        self.stopped_cal = True
        if self.goal_handle is not None:
            self.goal_handle.cancel_goal_async()
        for c in self.cancel_clients:
            if c.service_is_ready():
                c.call_async(CancelGoal.Request())      # empty request cancels all goals on that server
        stop = Twist()
        for _ in range(15):
            self.vel_pub.publish(stop)
            time.sleep(0.1)
        with self.lock:
            if self.state['running']:
                self.state.update(running=False, result='cancelled')
        if self.done_cb:
            self.done_cb()

    def clear_costmaps(self):
        for c in self.clear_clients:
            if c.service_is_ready():
                c.call_async(ClearEntireCostmap.Request())

    def set_pose(self, x, y, yaw):
        m = PoseWithCovarianceStamped()
        m.header.frame_id = 'map'
        m.header.stamp = self.get_clock().now().to_msg()
        m.pose.pose.position.x, m.pose.pose.position.y = x, y
        m.pose.pose.orientation.z, m.pose.pose.orientation.w = yaw_to_q(yaw)
        cov = [0.0] * 36
        cov[0] = cov[7] = 0.0025
        cov[35] = 0.0076
        m.pose.covariance = cov
        self.init_pub.publish(m)


class MapWidget(QtWidgets.QWidget):
    point_added = QtCore.pyqtSignal(float, float)
    zone_added = QtCore.pyqtSignal(float, float, float, float)

    def __init__(self, bridge, smap):
        super().__init__()
        self.b, self.sm = bridge, smap
        g = smap.gray
        rgb = np.dstack([g, g, g]).astype(np.uint8).copy()
        self.qimg = QtGui.QImage(rgb.data, smap.w, smap.h, 3 * smap.w, QtGui.QImage.Format_RGB888).copy()
        self.mode = 'point'
        self.points = []          # [(x, y, name)]
        self.zones = []           # [(x0, y0, x1, y1)]
        self.drag = None
        self.setMinimumSize(560, 560)
        self.setMouseTracking(True)

    # map metres <-> widget pixels (map drawn with x right, y up)
    def scale(self):
        s = min(self.width() / self.sm.w, self.height() / self.sm.h)
        ox = (self.width() - s * self.sm.w) / 2
        oy = (self.height() - s * self.sm.h) / 2
        return s, ox, oy

    def to_px(self, x, y):
        s, ox, oy = self.scale()
        return QtCore.QPointF(ox + (x - self.sm.ox) / self.sm.res * s,
                              oy + (self.sm.h - (y - self.sm.oy) / self.sm.res) * s)

    def to_m(self, p):
        s, ox, oy = self.scale()
        return (self.sm.ox + (p.x() - ox) / s * self.sm.res,
                self.sm.oy + (self.sm.h - (p.y() - oy) / s) * self.sm.res)

    def mousePressEvent(self, e):
        x, y = self.to_m(e.pos())
        if self.mode == 'point':
            self.point_added.emit(x, y)
        elif self.mode == 'zone':
            self.drag = (x, y, x, y)
        self.update()

    def mouseMoveEvent(self, e):
        if self.drag:
            x, y = self.to_m(e.pos())
            self.drag = (self.drag[0], self.drag[1], x, y)
            self.update()

    def mouseReleaseEvent(self, e):
        if self.drag:
            x0, y0, x1, y1 = self.drag
            self.drag = None
            if abs(x1 - x0) > 0.03 and abs(y1 - y0) > 0.03:
                self.zone_added.emit(x0, y0, x1, y1)
            self.update()

    def paintEvent(self, _):
        qp = QtGui.QPainter(self)
        qp.setRenderHint(QtGui.QPainter.Antialiasing)
        qp.fillRect(self.rect(), QtGui.QColor('#cfd3d6'))
        s, ox, oy = self.scale()
        qp.drawImage(QtCore.QRectF(ox, oy, s * self.sm.w, s * self.sm.h), self.qimg)
        px = s / self.sm.res          # pixels per metre
        # keep-out zones: padded area light red, drawn area red
        for (x0, y0, x1, y1) in self.zones + ([self.drag] if self.drag else []):
            for pad, col in ((ROBOT_RADIUS, QtGui.QColor(229, 57, 53, 50)), (0.0, QtGui.QColor(229, 57, 53, 140))):
                a = self.to_px(min(x0, x1) - pad, max(y0, y1) + pad)
                b = self.to_px(max(x0, x1) + pad, min(y0, y1) - pad)
                qp.fillRect(QtCore.QRectF(a, b), col)
        with self.b.lock:
            st = dict(self.b.state)
        # planned path
        if st['plan']:
            qp.setPen(QtGui.QPen(QtGui.QColor('#1e88e5'), 2))
            qp.drawPolyline(QtGui.QPolygonF([self.to_px(x, y) for x, y in st['plan']]))
        # mission points and route lines
        pts = self.points
        if pts:
            qp.setPen(QtGui.QPen(QtGui.QColor('#fb8c00'), 1.5, QtCore.Qt.DashLine))
            qp.drawPolyline(QtGui.QPolygonF([self.to_px(x, y) for x, y, _ in pts]))
        for i, (x, y, name) in enumerate(pts):
            c = self.to_px(x, y)
            done = st['running'] and i < st['wp']
            qp.setBrush(QtGui.QColor('#9e9e9e' if done else '#fdd835'))
            qp.setPen(QtGui.QPen(QtGui.QColor('#212121'), 1.5))
            qp.drawEllipse(c, 9, 9)
            qp.drawText(QtCore.QRectF(c.x() - 9, c.y() - 9, 18, 18), QtCore.Qt.AlignCenter, str(i + 1))
            qp.drawText(c + QtCore.QPointF(11, -6), name)
        # robot, lidar dots
        if st['pose']:
            x, y, yaw = st['pose']
            if st['scan'] is not None:
                r, a = st['scan']
                qp.setPen(QtGui.QPen(QtGui.QColor('#43a047'), 3))
                lx, ly = x - 0.032 * math.cos(yaw), y - 0.032 * math.sin(yaw)
                qp.drawPoints(QtGui.QPolygonF([self.to_px(lx + ri * math.cos(yaw + ai), ly + ri * math.sin(yaw + ai))
                                               for ri, ai in zip(r[::2], a[::2])]))
            c = self.to_px(x, y)
            qp.setBrush(QtGui.QColor(30, 136, 229, 120))
            qp.setPen(QtGui.QPen(QtGui.QColor('#0d47a1'), 2))
            qp.drawEllipse(c, ROBOT_RADIUS * px, ROBOT_RADIUS * px)
            qp.drawLine(c, self.to_px(x + 0.16 * math.cos(yaw), y + 0.16 * math.sin(yaw)))
        qp.end()


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, bridge, smap, named, cfg=None):
        super().__init__()
        self.b, self.sm, self.named = bridge, smap, named
        self.cfg = cfg or {}
        self.nav_proc = self.rviz_proc = None
        self.start = next((p for p in named if p['name'] == 'START'), {'x': 0.03, 'y': 0.0, 'yaw': 0})
        self.remaining = []
        self.setWindowTitle(f'Arena control - {smap.name}')
        self.map = MapWidget(bridge, smap)
        self.map.point_added.connect(lambda x, y: self.add_point(x, y, 'P'))
        self.map.zone_added.connect(self.add_zone)

        side = QtWidgets.QVBoxLayout()

        def btn(text, style='', slot=None):
            w = QtWidgets.QPushButton(text)
            w.setStyleSheet(style + ';padding:7px;font-weight:bold')
            if slot:
                w.clicked.connect(slot)
            return w

        sbox = QtWidgets.QGroupBox(f"System - robot {self.cfg.get('ip', '?')}, domain {self.cfg.get('domain_id', '?')}")
        sl = QtWidgets.QGridLayout(sbox)
        sl.addWidget(btn('1. Start robot', 'background:#455a64;color:white', self.start_robot), 0, 0)
        sl.addWidget(btn('2. Start Nav2', 'background:#455a64;color:white', self.start_nav2), 0, 1)
        sl.addWidget(btn('3. Calibrate', 'background:#00838f;color:white', self.calibrate), 1, 0)
        sl.addWidget(btn('Show RViz', '', self.show_rviz), 1, 1)
        sl.addWidget(btn('Stop all', 'background:#6d4c41;color:white', self.stop_all), 2, 0, 1, 2)
        self.lights = QtWidgets.QLabel('')
        self.lights.setStyleSheet('font-size:12px')
        sl.addWidget(self.lights, 3, 0, 1, 2)
        side.addWidget(sbox)

        box = QtWidgets.QGroupBox('Mission points (in order)')
        bl = QtWidgets.QVBoxLayout(box)
        self.list = QtWidgets.QListWidget()
        bl.addWidget(self.list)
        quick = QtWidgets.QGridLayout()
        for i, p in enumerate([p for p in named if p['name'] != 'START']):
            quick.addWidget(btn('+ ' + p['name'], '', lambda _, p=p: self.add_point(p['x'], p['y'], p['name'])), i // 2, i % 2)
        bl.addLayout(quick)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(btn('Remove last', '', self.remove_last))
        row.addWidget(btn('Clear points', '', self.clear_points))
        bl.addLayout(row)
        self.return_cb = QtWidgets.QCheckBox('Return to START at the end')
        self.return_cb.setChecked(True)
        bl.addWidget(self.return_cb)
        side.addWidget(box)

        self.start_btn = btn('START MISSION', 'background:#2e7d32;color:white', self.start_mission)
        self.estop_btn = btn('E-STOP', 'background:#c62828;color:white;font-size:16px', self.estop)
        self.cont_btn = btn('CONTINUE', 'background:#f9a825', self.continue_mission)
        self.home_btn = btn('RETURN TO START', 'background:#1565c0;color:white', self.return_home)
        for w in (self.start_btn, self.estop_btn, self.cont_btn, self.home_btn):
            side.addWidget(w)

        kbox = QtWidgets.QGroupBox('Map clicks / keep-out zones')
        kl = QtWidgets.QVBoxLayout(kbox)
        self.mode_point = QtWidgets.QRadioButton('Click = add mission point')
        self.mode_zone = QtWidgets.QRadioButton('Drag = draw keep-out zone')
        self.mode_point.setChecked(True)
        self.mode_point.toggled.connect(lambda on: setattr(self.map, 'mode', 'point' if on else 'zone'))
        kl.addWidget(self.mode_point)
        kl.addWidget(self.mode_zone)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(btn('Undo zone', '', self.undo_zone))
        row.addWidget(btn('Clear zones', '', self.clear_zones))
        kl.addLayout(row)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(btn('Save zones', '', self.save_zones))
        row.addWidget(btn('Load zones', '', self.load_zones))
        kl.addLayout(row)
        side.addWidget(kbox)

        tbox = QtWidgets.QGroupBox('Tools')
        tl = QtWidgets.QVBoxLayout(tbox)
        tl.addWidget(btn('Set pose = START', '', self.set_start_pose))
        tl.addWidget(btn('Clear costmaps', '', self.b.clear_costmaps))
        side.addWidget(tbox)

        self.status = QtWidgets.QLabel('Idle')
        self.status.setWordWrap(True)
        self.status.setStyleSheet('font-size:13px;padding:6px;background:#eceff1')
        self.status.setMinimumHeight(95)
        side.addWidget(self.status)
        side.addStretch(1)

        central = QtWidgets.QWidget()
        lay = QtWidgets.QHBoxLayout(central)
        lay.addWidget(self.map, 3)
        sw = QtWidgets.QWidget()
        sw.setLayout(side)
        scroll = QtWidgets.QScrollArea()          # side panel scrolls on smaller screens
        scroll.setWidget(sw)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        scroll.setFixedWidth(372)
        lay.addWidget(scroll)
        self.setCentralWidget(central)
        self.resize(1240, 900)
        self.set_running(False)
        self.b.publish_keepout(self.map.zones)        # empty mask, so Nav2's filter has something to read
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(100)
        self.done_flag = False
        self.note = None

    def say(self, text):
        self.note = (text, time.time())
        try:
            os.makedirs(LOGS, exist_ok=True)
            with open(os.path.join(LOGS, 'gui_events.log'), 'a') as f:
                f.write(time.strftime('%H:%M:%S ') + text + '\n')
        except OSError:
            pass

    # ---------- points ----------
    def add_point(self, x, y, name):
        self.map.points.append((x, y, name))
        self.list.addItem(f'{len(self.map.points)}. {name}  ({x:+.2f}, {y:+.2f})')
        self.map.update()

    def remove_last(self):
        if self.map.points and not self.b.state['running']:
            self.map.points.pop()
            self.list.takeItem(self.list.count() - 1)
            self.map.update()

    def clear_points(self):
        if not self.b.state['running']:
            self.map.points.clear()
            self.list.clear()
            self.map.update()

    def headings(self, pts, start):
        """Each point faces the direction of travel into it (START keeps its stored heading)."""
        out, prev = [], start
        for (x, y, name) in pts:
            if name == 'START':
                yaw = math.radians(self.start['yaw'])
            else:
                yaw = math.atan2(y - prev[1], x - prev[0])
            out.append((x, y, yaw))
            prev = (x, y)
        return out

    # ---------- mission control ----------
    def mission_points(self, pts):
        pts = list(pts)
        if self.return_cb.isChecked() and (not pts or pts[-1][2] != 'START'):
            pts.append((self.start['x'], self.start['y'], 'START'))
        return pts

    def launch(self, pts):
        with self.b.lock:
            pose = self.b.state['pose']
        if pose is None:
            self.say('No robot pose yet (no map -> base_link transform). Is Nav2/AMCL running?')
            return
        self.remaining = pts
        err = self.b.start_mission(self.headings(pts, pose[:2]), self.mark_done)
        if err:
            self.say(err)
            return
        self.set_running(True)

    def start_mission(self):
        if not self.map.points:
            self.say('Add at least one point (quick-pick buttons or click the map).')
            return
        self.launch(self.mission_points([(x, y, n) for x, y, n in self.map.points]))

    def continue_mission(self):
        if self.remaining:
            self.launch(self.remaining)

    def return_home(self):
        self.launch([(self.start['x'], self.start['y'], 'START')])

    def estop(self):
        with self.b.lock:
            wp = self.b.state['wp']
        threading.Thread(target=self.b.estop, daemon=True).start()
        if self.remaining and wp >= 0:
            self.remaining = self.remaining[wp:]
        self.say('E-STOP: all goals cancelled, zero velocity sent. CONTINUE resumes the remaining points.')

    def mark_done(self):
        self.done_flag = True

    def set_running(self, running):
        self.start_btn.setEnabled(not running)
        self.home_btn.setEnabled(not running)
        self.cont_btn.setEnabled(not running and bool(self.remaining))

    # ---------- keep-out ----------
    def add_zone(self, x0, y0, x1, y1):
        self.map.zones.append((x0, y0, x1, y1))
        self.b.publish_keepout(self.map.zones)
        self.map.update()

    def undo_zone(self):
        if self.map.zones:
            self.map.zones.pop()
            self.b.publish_keepout(self.map.zones)
            self.map.update()

    def clear_zones(self):
        self.map.zones.clear()
        self.b.publish_keepout(self.map.zones)
        self.map.update()

    def save_zones(self):
        yaml.safe_dump({'map': self.sm.name, 'zones': [list(map(float, z)) for z in self.map.zones]},
                       open(ZONES_FILE, 'w'))
        self.say(f'Saved {len(self.map.zones)} zone(s) to {ZONES_FILE}')

    def load_zones(self):
        if not os.path.exists(ZONES_FILE):
            self.say('No saved zones yet.')
            return
        d = yaml.safe_load(open(ZONES_FILE)) or {}
        self.map.zones = [tuple(z) for z in d.get('zones', [])]
        self.b.publish_keepout(self.map.zones)
        self.map.update()
        self.say(f'Loaded {len(self.map.zones)} zone(s) (saved for map {d.get("map")}).')

    def set_start_pose(self):
        self.b.set_pose(self.start['x'], self.start['y'], math.radians(self.start['yaw']))
        self.say('Initial pose set to START. Do a slow full turn so AMCL settles, then clear costmaps.')

    # ---------- system: robot bringup, Nav2, calibration ----------
    def ssh(self, remote_cmd, ok_msg, fail_msg):
        def run():
            target = f"{self.cfg['user']}@{self.cfg['ip']}"
            r = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=6', target, remote_cmd],
                               capture_output=True, text=True, timeout=25)
            if r.returncode == 0:
                self.say(ok_msg)
            elif 'Permission denied' in r.stderr:
                self.say(f"No SSH key on the robot yet. Run once in a terminal: ssh-copy-id {target}")
            else:
                self.say(f"{fail_msg}: {(r.stderr or r.stdout).strip()[:120]}")
        threading.Thread(target=run, daemon=True).start()

    def start_robot(self):
        # bringup inside tmux on the robot, so it keeps running if Wi-Fi drops; bash -i loads the robot's ROS setup
        cmd = ("tmux kill-session -t bringup 2>/dev/null; "
               "tmux new -d -s bringup \"bash -ic 'ros2 launch turtlebot3_bringup robot.launch.py'\"")
        self.say('Starting bringup on the robot (about 15 s until the lidar is up)...')
        self.ssh(cmd, 'Robot bringup started (tmux session "bringup" on the robot).', 'Could not start robot bringup')

    def start_nav2(self):
        if self.b.health()['nav2']:
            self.say('Nav2 is already running.')
            return
        if self.nav_proc and self.nav_proc.poll() is None:
            self.say('Nav2 is still starting...')
            return
        os.makedirs(LOGS, exist_ok=True)
        log = open(os.path.join(LOGS, 'gui_nav2.log'), 'w')
        cmd = ['ros2', 'launch', 'nav2_bringup', 'bringup_launch.py',
               f"map:={os.path.join(ROOT, self.cfg['map'])}.yaml",
               f"params_file:={os.path.join(ROOT, self.cfg['nav2_params'])}",
               'use_sim_time:=False', 'autostart:=True']
        self.nav_proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        self.say('Starting Nav2 (about 10-20 s). Then press 3. Calibrate.')

    def show_rviz(self):
        if self.rviz_proc and self.rviz_proc.poll() is None:
            return
        self.rviz_proc = subprocess.Popen(['rviz2', '-d', NAV2_RVIZ], stdout=subprocess.DEVNULL,
                                          stderr=subprocess.DEVNULL, start_new_session=True)

    def calibrate(self):
        h = self.b.health()
        if not (h['robot'] and h['nav2']):
            self.say('Calibrate needs the robot connected and Nav2 active (lights below).')
            return
        if self.b.state['running']:
            self.say('Finish or E-STOP the mission first.')
            return
        self.b.stopped_cal = False
        self.say('Calibrating - keep clear of the robot.')
        threading.Thread(target=self.b.calibrate, args=(self.start, self.say), daemon=True).start()

    def stop_proc(self, p):
        if p and p.poll() is None:
            try:
                os.killpg(p.pid, signal.SIGINT)
                p.wait(timeout=10)
            except Exception:
                os.killpg(p.pid, signal.SIGKILL)

    def stop_all(self):
        threading.Thread(target=self.b.estop, daemon=True).start()
        self.stop_proc(self.rviz_proc)
        self.stop_proc(self.nav_proc)
        self.ssh('tmux kill-session -t bringup', 'Stopped: robot bringup, Nav2 and RViz.',
                 'Nav2 stopped; could not stop robot bringup')

    def closeEvent(self, e):
        self.stop_proc(self.rviz_proc)
        self.stop_proc(self.nav_proc)        # only stops Nav2 if this GUI started it; robot bringup keeps running
        e.accept()

    # ---------- refresh ----------
    def tick(self):
        with self.b.lock:
            st = dict(self.b.state)
        if self.done_flag:
            self.done_flag = False
            if st['result'].startswith('succeeded') and not st.get('missed'):
                self.remaining = []
            self.set_running(False)
        lines = []
        if st['running']:
            n = len(self.remaining)
            name = self.remaining[min(st['wp'], n - 1)][2] if n else ''
            lines.append(f'<b>Running</b> - point {min(st["wp"] + 1, n)}/{n}: {name}')
            lines.append(f'Time {time.time() - st["t0"]:.0f} s, distance {st["dist"]:.2f} m')
        else:
            lines.append('<b>Idle</b>' + (f' - last mission {st["result"]}' if st['result'] else ''))
        lines.append(f'Recoveries {st["recoveries"]}, progress stalls {st["progress_fails"]}')
        if st['clear'] is not None:
            col = '#c62828' if st['clear'] < 0.13 else '#2e7d32'
            lines.append(f'Closest obstacle (lidar, robot centre): <span style="color:{col}">{st["clear"]*100:.1f} cm</span>')
        if st['pose']:
            x, y, yaw = st['pose']
            lines.append(f'Pose ({x:+.2f}, {y:+.2f}) {math.degrees(yaw):+.0f} deg')
        else:
            lines.append('<span style="color:#c62828">No robot pose (map frame) yet</span>')
        lines.append(f'Keep-out zones: {len(self.map.zones)}')
        h = self.b.health()
        dot = lambda ok: '<span style="color:#2e7d32">&#9679;</span>' if ok else '<span style="color:#c62828">&#9679;</span>'
        clk = h['clock']
        clk_ok = clk is not None and -0.08 < clk < 0.15
        al = st.get('align')
        self.lights.setText(
            f"{dot(h['robot'])} Robot  {dot(h['nav2'])} Nav2  "
            f"{dot(clk_ok)} Clock {'' if clk is None else f'{clk:+.2f} s'}  "
            f"{dot(al is not None and al >= 0.9)} Localised {'' if al is None else f'{al*100:.0f}%'}")
        if self.note and time.time() - self.note[1] < 8:
            lines.insert(0, f'<span style="color:#e65100"><b>{self.note[0]}</b></span>')
        self.status.setText('<br>'.join(lines))
        self.set_running(st['running'])
        self.map.update()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default=os.path.join(ROOT, 'config', 'robot.yaml'))
    ap.add_argument('--domain', type=int, help='override the ROS domain in the config (e.g. for simulation)')
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    if args.domain is not None:
        cfg['domain_id'] = args.domain
    os.environ['ROS_DOMAIN_ID'] = str(cfg['domain_id'])     # this GUI, Nav2 and RViz all use the robot's domain
    os.environ.setdefault('TURTLEBOT3_MODEL', 'burger')
    smap = SavedMap(os.path.join(ROOT, cfg['map']))
    named = yaml.safe_load(open(os.path.join(ROOT, cfg['points'])))
    rclpy.init()
    bridge = Bridge(smap)
    ex = MultiThreadedExecutor(num_threads=3)
    ex.add_node(bridge)
    threading.Thread(target=ex.spin, daemon=True).start()
    app = QtWidgets.QApplication([])
    w = MainWindow(bridge, smap, named, cfg)
    w.show()
    app.exec_()
    if bridge.state['running']:
        bridge.estop()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
