"""Factory control panel (PyQt5 + ROS 2).

Left: live factory map with zones, racks and their three shelves (green = box, grey = empty,
orange = selected with its order number), the robot and its trail, obstacles added from the GUI,
and (optionally) live LiDAR detections, with NEW obstacles outlined in magenta.
Right: order, entrance/exit, options, speed, START / E-STOP / CONTINUE / RETURN TO START,
obstacle tools, live mission status and results.

Missions start from wherever the robot is; boxes still on the robot after an E-stop are delivered
by the next mission; START with nothing selected continues an E-stopped mission. Obstacles can be
placed at any time (also during a mission) and are logged to the running mission's folder.
"""
import csv
import glob
import json
import math
import os
import signal
import subprocess
import sys
import threading
import time

import rclpy
import tf2_ros
import yaml
from action_msgs.srv import CancelGoal
from ament_index_python.packages import get_package_share_directory
from gazebo_msgs.srv import DeleteEntity, SpawnEntity
from nav2_msgs.srv import ClearEntireCostmap
from geometry_msgs.msg import Pose, Twist
from PyQt5 import QtCore, QtGui, QtWidgets
from rcl_interfaces.srv import SetParameters
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.time import Time
from std_msgs.msg import String

from factory_mission.layout import DROPOFF, ENTRANCE_Y, EXIT_Y, RACK_X, RACK_Y, START, box_name

SHELF_DX = {1: -0.62, 2: 0.0, 3: 0.62}   # shelf squares drawn side by side across the rack (top view)
SQ = 0.5                                  # shelf square size [m]
RESULTS = os.path.expanduser('~/factory_ws/results/navigation')
LOG_DIR = os.path.join(RESULTS, 'gui_logs')
OBSTACLES = {'Crate stack (1.0 x 1.0 m)': ('crate_stack', 1.0, 1.0),
             'Pallet stack (1.2 x 1.0 m)': ('pallet_stack_low', 1.2, 1.0),
             'Tool cart (0.8 x 0.5 m)': ('tool_cart', 0.8, 0.5),
             'Barrel (0.5 m)': ('barrel', 0.5, 0.5)}
DET_COLORS = {'rack': (255, 140, 0), 'post': (255, 200, 0), 'pillar': (150, 80, 200), 'barrel': (220, 30, 30),
              'box': (40, 110, 240), 'structure': (120, 120, 120)}


class Bridge(Node):
    """ROS side: inventory, mission status, robot pose, detections; E-stop, speed, obstacles."""

    def __init__(self):
        super().__init__('factory_gui', parameter_overrides=[Parameter('use_sim_time', value=True)])
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.inventory = {'on_shelf': [], 'carrying': [], 'delivered': 0}
        self.status = None
        self.pose = None
        self.trail = []
        self.detections = []
        self.added = []
        self.obs_count = 0
        self.obs_log_dir = None
        self.models = os.path.join(get_package_share_directory('factory_world'), 'models')
        self.create_subscription(String, '/box_inventory', self.on_inventory, latched)
        self.create_subscription(String, '/mission_status', self.on_status, 10)
        self.create_subscription(String, '/detections', self.on_detections, 10)
        self.cancel_pub = self.create_publisher(String, '/mission_cancel', 10)
        self.box_pub = self.create_publisher(String, '/box_request', 10)
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.nav_cancel = self.create_client(CancelGoal, '/navigate_to_pose/_action/cancel_goal')
        self.ctrl_params = self.create_client(SetParameters, '/controller_server/set_parameters')
        self.smooth_params = self.create_client(SetParameters, '/velocity_smoother/set_parameters')
        self.spawn_cli = self.create_client(SpawnEntity, '/spawn_entity')
        self.delete_cli = self.create_client(DeleteEntity, '/delete_entity')
        self.clear_clis = [self.create_client(ClearEntireCostmap, s) for s in
                           ('/global_costmap/clear_entirely_global_costmap',
                            '/local_costmap/clear_entirely_local_costmap')]
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.create_timer(0.1, self.update_pose)

    def sim_now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_inventory(self, msg):
        self.inventory = json.loads(msg.data)

    def on_status(self, msg):
        self.status = json.loads(msg.data)

    def on_detections(self, msg):
        self.detections = json.loads(msg.data)

    def update_pose(self):
        try:
            tf = self.tf_buffer.lookup_transform('map', 'base_footprint', Time())
        except Exception:
            return
        t, q = tf.transform.translation, tf.transform.rotation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        self.pose = (t.x, t.y, yaw)
        if not self.trail or math.hypot(t.x - self.trail[-1][0], t.y - self.trail[-1][1]) > 0.05:
            self.trail.append((t.x, t.y))
            del self.trail[:-6000]

    def emergency_stop(self):
        self.cancel_pub.publish(String(data='cancel'))
        if self.nav_cancel.service_is_ready():
            self.nav_cancel.call_async(CancelGoal.Request())   # empty request = cancel all goals
        for _ in range(5):
            self.cmd_pub.publish(Twist())

    def set_speed(self, v, w):
        if self.ctrl_params.service_is_ready():
            req = SetParameters.Request()
            req.parameters = [Parameter(n, value=float(x)).to_parameter_msg() for n, x in
                              (('FollowPath.max_vel_x', v), ('FollowPath.max_speed_xy', v),
                               ('FollowPath.max_vel_theta', w))]
            self.ctrl_params.call_async(req)
        if self.smooth_params.service_is_ready():
            req = SetParameters.Request()
            req.parameters = [Parameter('max_velocity', value=[float(v), 0.0, float(w)]).to_parameter_msg()]
            self.smooth_params.call_async(req)

    def add_obstacle(self, label, x, y):
        model, length, width = OBSTACLES[label]
        name = f'added_obstacle_{self.obs_count}'
        self.obs_count += 1
        req = SpawnEntity.Request()
        req.name = name
        req.xml = open(os.path.join(self.models, model, 'model.sdf')).read()
        req.initial_pose = Pose()
        req.initial_pose.position.x, req.initial_pose.position.y = float(x), float(y)
        t_mission = self.status.get('elapsed') if self.status and self.status.get('state') == 'running' else ''
        self.spawn_cli.call_async(req).add_done_callback(
            lambda f: self.on_added(f, {'name': name, 'type': model, 'x': round(x, 2), 'y': round(y, 2),
                                        'length': length, 'width': width, 't_sim': round(self.sim_now(), 2),
                                        't_mission': t_mission}))

    def on_added(self, future, rec):
        res = future.result()
        if res is None or not res.success:
            self.get_logger().warn(f"Could not add obstacle {rec['name']}")
            return
        self.added.append(rec)
        if self.obs_log_dir and os.path.isdir(self.obs_log_dir):
            path = os.path.join(self.obs_log_dir, 'obstacles.csv')
            new = not os.path.exists(path)
            with open(path, 'a', newline='') as f:
                w = csv.DictWriter(f, fieldnames=list(rec.keys()))
                if new:
                    w.writeheader()
                w.writerow(rec)

    def clear_costmaps(self):
        for c in self.clear_clis:
            if c.service_is_ready():
                c.call_async(ClearEntireCostmap.Request())

    def remove_obstacles(self):
        for rec in list(self.added):
            req = DeleteEntity.Request()
            req.name = rec['name']
            self.delete_cli.call_async(req)
        self.added.clear()
        self.clear_costmaps()


class MapWidget(QtWidgets.QWidget):
    selection_changed = QtCore.pyqtSignal()
    obstacle_placed = QtCore.pyqtSignal()

    def __init__(self, bridge):
        super().__init__()
        self.bridge = bridge
        nav = get_package_share_directory('factory_nav')
        meta = yaml.safe_load(open(os.path.join(nav, 'maps', 'factory_nav_map.yaml')))
        self.image = QtGui.QImage(os.path.join(nav, 'maps', meta['image']))
        self.res, (self.ox, self.oy) = meta['resolution'], meta['origin'][:2]
        self.zones = yaml.safe_load(open(os.path.join(nav, 'config', 'zones.yaml')))
        self.selected = []
        self.locked = False
        self.place_type = None        # obstacle label while in placement mode
        self.show_detections = False
        self.setMinimumSize(700, 480)

    def geometry_scale(self):
        s = min(self.width() / self.image.width(), self.height() / self.image.height())
        return s, (self.width() - self.image.width() * s) / 2, (self.height() - self.image.height() * s) / 2

    def w2p(self, x, y):
        s, ox, oy = self.geometry_scale()
        return QtCore.QPointF(ox + (x - self.ox) / self.res * s,
                              oy + (self.image.height() - (y - self.oy) / self.res) * s)

    def p2w(self, px, py):
        s, ox, oy = self.geometry_scale()
        return self.ox + (px - ox) / s * self.res, self.oy + (self.image.height() - (py - oy) / s) * self.res

    def wrect(self, x0, x1, y0, y1):
        return QtCore.QRectF(self.w2p(x0, y1), self.w2p(x1, y0))

    def wpoly(self, x, y, length, width, angle):
        c, s = math.cos(angle), math.sin(angle)
        pts = []
        for dx, dy in ((length / 2, width / 2), (-length / 2, width / 2), (-length / 2, -width / 2),
                       (length / 2, -width / 2)):
            pts.append(self.w2p(x + c * dx - s * dy, y + s * dx + c * dy))
        return QtGui.QPolygonF(pts)

    def shelf_rect(self, rack, shelf):
        x, y = RACK_X[rack[1]] + SHELF_DX[shelf], RACK_Y[rack[0]]
        return self.wrect(x - SQ / 2, x + SQ / 2, y - SQ / 2, y + SQ / 2)

    def paintEvent(self, _):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        s, ox, oy = self.geometry_scale()
        p.drawImage(QtCore.QRectF(ox, oy, self.image.width() * s, self.image.height() * s), self.image)
        for z in self.zones['keepout']:
            p.fillRect(self.wrect(z['x'][0], z['x'][1], z['y'][0], z['y'][1]), QtGui.QColor(220, 50, 50, 60))
        for z in self.zones['speed']:
            p.fillRect(self.wrect(z['x'][0], z['x'][1], z['y'][0], z['y'][1]), QtGui.QColor(50, 100, 220, 35))
        on_shelf = set(self.bridge.inventory.get('on_shelf', []))
        font = p.font()
        font.setPointSize(8)
        p.setFont(font)
        for row in RACK_Y:
            for col in RACK_X:
                rack = row + col
                x, y = RACK_X[col], RACK_Y[row]
                p.setPen(QtGui.QPen(QtGui.QColor(90, 60, 30), 1.5))
                p.setBrush(QtGui.QColor(255, 235, 200))
                p.drawRect(self.wrect(x - 1.0, x + 1.0, y - 0.3, y + 0.3))
                for shelf in (1, 2, 3):
                    r = self.shelf_rect(rack, shelf)
                    if (rack, shelf) in self.selected:
                        color = QtGui.QColor(255, 140, 0)
                    elif box_name(rack, shelf) in on_shelf:
                        color = QtGui.QColor(40, 170, 60)
                    else:
                        color = QtGui.QColor(170, 170, 170)
                    p.setPen(QtGui.QPen(QtCore.Qt.black, 1))
                    p.setBrush(color)
                    p.drawRect(r)
                    label = str(self.selected.index((rack, shelf)) + 1) if (rack, shelf) in self.selected else str(shelf)
                    p.drawText(r, QtCore.Qt.AlignCenter, label)
                p.setPen(QtCore.Qt.black)
                p.drawText(self.w2p(x - 1.0, y + 0.75), rack)
        for ys, xw, off in ((ENTRANCE_Y, -12.0, -1.3), (EXIT_Y, 12.0, 0.4)):
            for k, yv in ys.items():
                p.drawText(self.w2p(xw + off, yv + 0.2), k)
        p.setBrush(QtGui.QColor(0, 160, 255))
        p.drawEllipse(self.w2p(DROPOFF[0], DROPOFF[1]), 5, 5)
        p.drawText(self.w2p(DROPOFF[0] + 0.3, DROPOFF[1] - 0.2), 'drop-off')
        p.setBrush(QtGui.QColor(0, 150, 0))
        p.drawEllipse(self.w2p(START[0], START[1]), 5, 5)
        p.drawText(self.w2p(START[0] - 0.8, START[1] - 0.5), 'start')
        # obstacles added from the GUI
        for rec in self.bridge.added:
            p.setPen(QtGui.QPen(QtGui.QColor(120, 70, 20), 1.5))
            p.setBrush(QtGui.QColor(190, 130, 60, 200))
            p.drawPolygon(self.wpoly(rec['x'], rec['y'], rec['length'], rec['width'], 0.0))
        # live LiDAR detections
        for d in self.bridge.detections:
            flagged = d.get('status') in ('new', 'moving')
            if flagged:
                p.setPen(QtGui.QPen(QtGui.QColor(255, 0, 255), 2.5))
                p.setBrush(QtCore.Qt.NoBrush)
                p.drawPolygon(self.wpoly(d['x'], d['y'], max(d['length'], 0.2), max(d['width'], 0.2),
                                         d.get('angle', 0.0)))
                p.drawText(self.w2p(d['x'] + 0.3, d['y'] + 0.3), d['status'].upper())
            elif self.show_detections:
                col = DET_COLORS.get(d['cls'], (0, 0, 0))
                p.setPen(QtCore.Qt.NoPen)
                p.setBrush(QtGui.QColor(*col))
                p.drawEllipse(self.w2p(d['x'], d['y']), 3, 3)
        trail = self.bridge.trail
        if len(trail) > 1:
            p.setPen(QtGui.QPen(QtGui.QColor(0, 120, 255), 2))
            p.drawPolyline(QtGui.QPolygonF([self.w2p(x, y) for x, y in trail]))
        if self.bridge.pose:
            x, y, yaw = self.bridge.pose
            c = self.w2p(x, y)
            p.setPen(QtGui.QPen(QtCore.Qt.black, 2))
            p.setBrush(QtGui.QColor(255, 220, 0))
            p.drawEllipse(c, 7, 7)
            p.drawLine(c, self.w2p(x + 0.45 * math.cos(yaw), y + 0.45 * math.sin(yaw)))
        p.setPen(QtGui.QColor(200, 0, 0))
        if self.place_type:
            p.drawText(10, 20, f'Click on the map to place: {self.place_type}')
        elif self.locked:
            p.drawText(10, 20, 'Mission running - shelf selection locked (obstacles can still be placed)')

    def mousePressEvent(self, ev):
        if self.place_type:
            x, y = self.p2w(ev.pos().x(), ev.pos().y())
            pose = self.bridge.pose
            if pose and math.hypot(x - pose[0], y - pose[1]) < 0.8:
                QtWidgets.QMessageBox.information(self, 'Too close', 'Place obstacles at least 0.8 m from the robot.')
                return
            self.bridge.add_obstacle(self.place_type, x, y)
            self.place_type = None
            self.obstacle_placed.emit()
            self.update()
            return
        if self.locked:
            return
        on_shelf = set(self.bridge.inventory.get('on_shelf', []))
        for row in RACK_Y:
            for col in RACK_X:
                for shelf in (1, 2, 3):
                    rack = row + col
                    if not self.shelf_rect(rack, shelf).contains(QtCore.QPointF(ev.pos())):
                        continue
                    key = (rack, shelf)
                    if key in self.selected:
                        self.selected.remove(key)
                    elif box_name(rack, shelf) not in on_shelf:
                        QtWidgets.QMessageBox.information(self, 'Empty shelf',
                                                          f'{rack} shelf {shelf} is empty. Use "Restock shelves".')
                        return
                    elif any(r == rack for r, _ in self.selected):
                        QtWidgets.QMessageBox.information(self, 'One box per rack',
                                                          'Only one shelf per rack can be ordered per mission.')
                        return
                    else:
                        self.selected.append(key)
                    self.selection_changed.emit()
                    self.update()
                    return


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, bridge):
        super().__init__()
        self.bridge = bridge
        self.proc = None
        self.run = None
        self.last_out = None
        self.last = None          # last mission: order, entrance, exit, outcome
        self.setWindowTitle('Automobile Factory - Robot Control Panel')
        self.map = MapWidget(bridge)
        self.map.selection_changed.connect(self.refresh_order)
        self.map.obstacle_placed.connect(lambda: self.place_btn.setChecked(False))

        self.entrance = QtWidgets.QComboBox()
        self.entrance.addItems(list(ENTRANCE_Y))
        self.entrance.setCurrentText('E2')
        self.exit = QtWidgets.QComboBox()
        self.exit.addItems(list(EXIT_Y))
        self.speed = QtWidgets.QComboBox()
        self.speed.addItem('Real Burger (0.22 m/s)', (0.22, 1.0))
        self.speed.addItem('Fast (0.35 m/s)', (0.35, 1.5))
        self.speed.addItem('Demo (0.50 m/s)', (0.50, 2.0))
        self.align = QtWidgets.QCheckBox('Align at racks (LiDAR)')
        self.align.setChecked(True)
        self.optimise = QtWidgets.QCheckBox('Optimise route')
        self.optimise.setChecked(True)
        self.order_list = QtWidgets.QListWidget()

        def button(text, style):
            b = QtWidgets.QPushButton(text)
            b.setStyleSheet(style)
            return b
        self.start_btn = button('START', 'background:#2e7d32;color:white;font-weight:bold;padding:8px')
        self.stop_btn = button('E-STOP', 'background:#c62828;color:white;font-weight:bold;padding:8px')
        self.cont_btn = button('CONTINUE', 'background:#ef6c00;color:white;font-weight:bold;padding:8px')
        self.home_btn = button('RETURN TO START', 'background:#1565c0;color:white;font-weight:bold;padding:8px')
        self.clear_btn = QtWidgets.QPushButton('Clear selection')
        self.restock_btn = QtWidgets.QPushButton('Restock shelves')
        self.obs_type = QtWidgets.QComboBox()
        self.obs_type.addItems(list(OBSTACLES))
        self.place_btn = button('PLACE OBSTACLE (click map)', 'QPushButton{background:#6d4c41;color:white;'
                                'font-weight:bold;padding:6px} QPushButton:checked{background:#ff00ff}')
        self.place_btn.setCheckable(True)
        self.remove_obs_btn = QtWidgets.QPushButton('Remove added obstacles')
        self.clear_cm_btn = QtWidgets.QPushButton('Clear costmaps (forget removed obstacles)')
        self.show_det = QtWidgets.QCheckBox('Show LiDAR detections (NEW always shown)')
        self.state_lbl = QtWidgets.QLabel('Idle')
        self.state_lbl.setWordWrap(True)
        self.step_lbl = QtWidgets.QLabel('-')
        self.step_lbl.setWordWrap(True)
        self.progress = QtWidgets.QProgressBar()
        self.metrics_lbl = QtWidgets.QLabel('Time 0 s   Distance 0.0 m')
        self.inv_lbl = QtWidgets.QLabel('')
        self.inv_lbl.setWordWrap(True)
        self.history = QtWidgets.QListWidget()
        self.history.setWordWrap(True)
        self.history.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.history.setTextElideMode(QtCore.Qt.ElideNone)

        form = QtWidgets.QFormLayout()
        form.addRow('Entrance', self.entrance)
        form.addRow('Exit', self.exit)
        form.addRow('Speed', self.speed)
        panel = QtWidgets.QVBoxLayout()
        panel.addWidget(QtWidgets.QLabel('<b>Order</b> (click shelves on the map)'))
        panel.addWidget(self.order_list, 1)
        panel.addLayout(form)
        panel.addWidget(self.align)
        panel.addWidget(self.optimise)
        grid = QtWidgets.QGridLayout()
        grid.addWidget(self.start_btn, 0, 0)
        grid.addWidget(self.stop_btn, 0, 1)
        grid.addWidget(self.cont_btn, 1, 0)
        grid.addWidget(self.home_btn, 1, 1)
        grid.addWidget(self.clear_btn, 2, 0)
        grid.addWidget(self.restock_btn, 2, 1)
        panel.addLayout(grid)
        panel.addWidget(QtWidgets.QLabel('<b>Obstacles</b>'))
        panel.addWidget(self.obs_type)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.place_btn)
        row.addWidget(self.remove_obs_btn)
        panel.addLayout(row)
        panel.addWidget(self.clear_cm_btn)
        panel.addWidget(self.show_det)
        panel.addWidget(QtWidgets.QLabel('<b>Mission status</b>'))
        panel.addWidget(self.state_lbl)
        panel.addWidget(self.step_lbl)
        panel.addWidget(self.progress)
        panel.addWidget(self.metrics_lbl)
        panel.addWidget(self.inv_lbl)
        panel.addWidget(QtWidgets.QLabel('<b>Results</b>'))
        panel.addWidget(self.history, 2)
        side = QtWidgets.QWidget()
        side.setLayout(panel)
        side.setFixedWidth(400)
        central = QtWidgets.QWidget()
        lay = QtWidgets.QHBoxLayout(central)
        lay.addWidget(self.map, 1)
        lay.addWidget(side)
        self.setCentralWidget(central)
        self.resize(1320, 820)

        self.start_btn.clicked.connect(self.start_mission)
        self.stop_btn.clicked.connect(self.estop)
        self.cont_btn.clicked.connect(self.continue_mission)
        self.home_btn.clicked.connect(self.return_home)
        self.clear_btn.clicked.connect(self.clear)
        self.restock_btn.clicked.connect(lambda: self.bridge.box_pub.publish(String(data='restock||')))
        self.speed.currentIndexChanged.connect(self.apply_speed)
        self.place_btn.toggled.connect(self.toggle_place)
        self.remove_obs_btn.clicked.connect(self.bridge.remove_obstacles)
        self.clear_cm_btn.clicked.connect(self.bridge.clear_costmaps)
        self.show_det.toggled.connect(lambda on: setattr(self.map, 'show_detections', on))
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(200)
        self.set_running(False)

    def toggle_place(self, on):
        self.map.place_type = self.obs_type.currentText() if on else None
        self.map.update()

    def apply_speed(self, *_):
        v, w = self.speed.currentData()
        self.bridge.set_speed(v, w)

    def set_running(self, running):
        self.map.locked = running
        for w in (self.entrance, self.exit, self.align, self.optimise, self.start_btn, self.clear_btn,
                  self.restock_btn, self.home_btn):
            w.setEnabled(not running)
        self.stop_btn.setEnabled(True)
        self.cont_btn.setEnabled(not running and bool(self.last) and self.last.get('outcome') == 'cancelled')

    def refresh_order(self):
        self.order_list.clear()
        for i, (rack, shelf) in enumerate(self.map.selected, 1):
            self.order_list.addItem(f'{i}. Rack {rack} - shelf {shelf}')

    def clear(self):
        self.map.selected.clear()
        self.refresh_order()
        self.map.update()

    def carried(self):
        return len(self.bridge.inventory.get('carrying') or [])

    def launch(self, order, entrance, exit_, label, return_only=False):
        self.apply_speed()
        os.makedirs(LOG_DIR, exist_ok=True)
        run = 'gui' + time.strftime('%H%M%S')
        order_arg = ','.join(f'{r}:{s}' for r, s in order) if order else 'empty'
        cmd = ['ros2', 'launch', 'factory_nav', 'mission.launch.py', f'order:={order_arg}',
               f'entrance:={entrance}', f'exit:={exit_}', f'run_name:={run}',
               f'align:={str(self.align.isChecked()).lower()}', f'optimize:={str(self.optimise.isChecked()).lower()}',
               f'return_only:={str(return_only).lower()}']
        self.log_file = open(os.path.join(LOG_DIR, f'{run}.log'), 'w')
        self.run = run
        self.proc = subprocess.Popen(cmd, stdout=self.log_file, stderr=subprocess.STDOUT,
                                     env=dict(os.environ, PYTHONUNBUFFERED='1'))
        self.bridge.status = None
        self.bridge.trail.clear()
        self.last_out = None
        self.last = {'order': list(order), 'entrance': entrance, 'exit': exit_, 'outcome': None,
                     'return_only': return_only}
        self.run_label = f'{time.strftime("%H:%M")}  {label}  [{self.speed.currentText().split(" (")[0]}]'
        self.state_lbl.setText('Starting mission...')
        self.progress.setValue(0)
        self.set_running(True)

    def start_mission(self):
        if not self.map.selected and self.last and self.last.get('outcome') == 'cancelled':
            self.continue_mission()
            return
        order = list(self.map.selected)
        if not order and not self.carried():
            QtWidgets.QMessageBox.warning(self, 'No order', 'Click at least one shelf on the map.')
            return
        label = ', '.join(f'{r}:{s}' for r, s in order) or 'deliver carried boxes'
        if self.carried():
            label += f' (+{self.carried()} carried)'
        self.launch(order, self.entrance.currentText(), self.exit.currentText(),
                    f'{label}  ({self.entrance.currentText()} -> {self.exit.currentText()})')

    def continue_mission(self):
        on_shelf = set(self.bridge.inventory.get('on_shelf', []))
        remaining = [(r, s) for r, s in self.last['order'] if box_name(r, s) in on_shelf]
        label = 'CONTINUE ' + (', '.join(f'{r}:{s}' for r, s in remaining) or 'delivery/exit')
        if self.carried():
            label += f' (+{self.carried()} carried)'
        self.launch(remaining, self.last['entrance'], self.last['exit'], label)

    def return_home(self):
        self.launch([], self.entrance.currentText(), self.exit.currentText(), 'RETURN TO START', return_only=True)

    def estop(self):
        self.bridge.emergency_stop()
        self.state_lbl.setText('E-STOP - robot stopped')
        if self.proc is not None:
            p = self.proc
            QtCore.QTimer.singleShot(12000, lambda: self.force_stop(p))

    def force_stop(self, p):
        # only the mission that was E-stopped, and only if it is still running
        if p.poll() is None:
            p.send_signal(signal.SIGINT)
            QtCore.QTimer.singleShot(5000, lambda: p.poll() is None and p.terminate())

    def tick(self):
        st = self.bridge.status
        if st and self.proc is not None:
            self.last_out = st.get('out') or self.last_out
            if st.get('state') == 'planning':
                self.state_lbl.setText('Planning route...')
            elif st.get('state') == 'running':
                self.state_lbl.setText('Running')
            if st.get('total'):
                self.progress.setMaximum(st['total'])
                self.progress.setValue(max(st['step'] - 1, 0))
                self.step_lbl.setText(f"Step {min(st['step'], st['total'])}/{st['total']}: {st['name'] or 'finished'}")
            self.metrics_lbl.setText(f"Time {st.get('elapsed', 0):.0f} s   Distance {st.get('distance', 0):.1f} m")
            if st.get('error'):
                self.state_lbl.setText(f"Error: {st['error']}")
        self.bridge.obs_log_dir = self.last_out if self.proc is not None else None
        inv = self.bridge.inventory
        carrying = inv.get('carrying') or []
        text = f"Boxes on shelves: {len(inv.get('on_shelf', []))}   delivered: {inv.get('delivered', 0)}"
        if carrying:
            text += f"\nCarrying {len(carrying)} box(es) - delivered by the next mission"
        n_new = sum(d.get('status') in ('new', 'moving') for d in self.bridge.detections)
        text += f"\nObstacles added: {len(self.bridge.added)}   NEW objects in view: {n_new}"
        self.inv_lbl.setText(text)
        if self.proc is not None and self.proc.poll() is not None:
            self.finish_mission()
        self.map.update()

    def finish_mission(self):
        self.proc = None
        self.log_file.close()
        outcome, detail = 'ended', 'no summary written'
        if not self.last_out:
            found = sorted(glob.glob(os.path.join(RESULTS, f'{self.run}_*')))
            self.last_out = found[0] if found else None
        summ = os.path.join(self.last_out or '', 'summary.json')
        if self.last_out and os.path.exists(summ):
            s = json.load(open(summ))
            outcome = s.get('outcome', 'completed')
            route = s.get('route') or {}
            saving = f", route -{route['saving_pct']}%" if route.get('saving_pct') else ''
            detail = (f"{s.get('bt', '?')} BT, steps {s['steps_ok']}, {s['total_time_s']:.0f} s, {s['distance_m']:.1f} m{saving}, "
                      f"{s.get('recoveries', 0)} recoveries")
            if outcome == 'completed':
                self.progress.setValue(self.progress.maximum())
        self.last['outcome'] = outcome
        self.history.insertItem(0, f'{self.run_label}\n   {outcome.upper()}: {detail}')
        self.state_lbl.setText('Stopped - press START/CONTINUE to resume, start a new order, or RETURN TO START'
                               if outcome == 'cancelled' else 'Idle - ready for the next mission')
        self.clear()
        self.set_running(False)


def main():
    rclpy.init()
    bridge = Bridge()
    threading.Thread(target=rclpy.spin, args=(bridge,), daemon=True).start()
    app = QtWidgets.QApplication(sys.argv)
    win = MainWindow(bridge)
    win.show()
    code = app.exec_()
    bridge.destroy_node()
    rclpy.try_shutdown()
    sys.exit(code)
