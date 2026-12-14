"""Runs one factory mission hands-off: enter, visit each ordered rack (go, align, pick), deliver all
boxes at the assembly unit, leave through the chosen exit and return to the start.

Multi-pick orders are re-ordered before starting: Nav2's planner gives the real path length between
every pair of stops (entrance gate, racks, drop-off) and the shortest visiting order is chosen by
exhaustive search (<= 7 racks). Logs path.csv, steps.csv (with ground-truth pose per step) and
summary.json (incl. route optimisation and picking-pose errors). Publishes /report_event.
"""
import csv
import itertools
import json
import math
import os
import time

import rclpy
import tf2_ros
from geometry_msgs.msg import PoseStamped, Twist
from nav2_msgs.action import ComputePathToPose, NavigateToPose
from nav2_msgs.msg import SpeedLimit
from nav2_msgs.srv import ClearEntireCostmap
from nav_msgs.msg import Odometry
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.time import Time
from std_msgs.msg import String

from factory_mission.layout import (DROPOFF, START, build_mission, entrance_gate, parse_order,
                                    rack_aligned_pose, rack_pick_pose)


def quat_yaw(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def pose_error(gt, ideal):
    return {'lateral_cm': round((gt[0] - ideal[0]) * 100, 1), 'distance_cm': round((gt[1] - ideal[1]) * 100, 1),
            'heading_deg': round(math.degrees(math.atan2(math.sin(gt[2] - ideal[2]), math.cos(gt[2] - ideal[2]))), 2)}


def as_bool(v):
    return str(v).lower() in ('true', '1', 'yes')


class MissionRunner(Node):
    def __init__(self):
        super().__init__('mission_runner')
        rack = str(self.declare_parameter('rack', 'C1').value).upper()
        shelf = int(self.declare_parameter('shelf', 2).value)
        order_text = str(self.declare_parameter('order', 'none').value)
        if order_text.lower() in ('empty', 'deliver'):
            self.order = []
        elif order_text.lower() in ('', 'none'):
            self.order = [(rack, shelf)]
        else:
            self.order = parse_order(order_text)
        self.requested = list(self.order)
        self.entrance = self.declare_parameter('entrance', 'E2').value
        self.exit = self.declare_parameter('exit', 'X2').value
        self.run_name = self.declare_parameter('run_name', 'mission1').value
        self.align = as_bool(self.declare_parameter('align', True).value)
        self.boxes = as_bool(self.declare_parameter('boxes', True).value)
        self.optimize = as_bool(self.declare_parameter('optimize', True).value)
        self.return_only = as_bool(self.declare_parameter('return_only', False).value)
        if self.return_only:
            self.order, self.requested = [], []
        base = os.path.expanduser(self.declare_parameter('out_dir', '~/factory_ws/results/navigation').value)
        self.pick_time = float(self.declare_parameter('pick_time', 5.0).value)
        self.drop_time = float(self.declare_parameter('drop_time', 5.0).value)
        self.goal_timeout = float(self.declare_parameter('goal_timeout', 300.0).value)
        tag = '-'.join(f'{r}L{s}' for r, s in self.order) or ('return' if self.return_only else 'deliver')
        self.out = os.path.join(base, f'{self.run_name}_{tag}_{self.entrance}_{self.exit}')
        os.makedirs(self.out, exist_ok=True)

        self.create_subscription(Odometry, '/odom', self.on_odom, 10)
        self.create_subscription(SpeedLimit, '/speed_limit', self.on_speed, 10)
        self.create_subscription(String, '/align_result', self.on_align_result, 10)
        self.create_subscription(String, '/box_result', self.on_box_result, 10)
        self.create_subscription(String, '/box_status', self.on_box_status,
                                 QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.carried = 0
        self.create_subscription(String, '/box_inventory', self.on_inventory,
                                 QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.event_pub = self.create_publisher(String, '/report_event', 10)
        self.align_pub = self.create_publisher(String, '/align_request', 10)
        self.box_pub = self.create_publisher(String, '/box_request', 10)
        self.status_pub = self.create_publisher(String, '/mission_status', 10)
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.create_subscription(String, '/mission_cancel', self.on_cancel, 10)
        self.nav = ActionClient(self, NavigateToPose, 'navigate_to_pose')
        self.planner = ActionClient(self, ComputePathToPose, 'compute_path_to_pose')
        self.clear_global = self.create_client(ClearEntireCostmap,
                                               '/global_costmap/clear_entirely_global_costmap')
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        self.state = 'waiting'
        self.steps = []
        self.idx = -1
        self.active = None
        self.goal_handle = None
        self.odom = None
        self.v = 0.0
        self.limit = 0.0
        self.distance = 0.0
        self.last_xy = None
        self.path, self.log = [], []
        self.align_results = []
        self.box_ready = not self.boxes
        self.box_done = self.box_ok = False
        self.box_log = []
        self.plan_info = None
        self.start = self.wall_start = self.step_start = None
        self.recoveries = 0
        self.total_recoveries = 0
        self.created = time.time()
        self.error = None
        self.from_yard = True

        self.create_timer(0.5, self.check)
        self.create_timer(0.2, self.record)
        self.get_logger().info(f'Order {self.order}, entrance {self.entrance}, exit {self.exit}, '
                               f'align {self.align}, boxes {self.boxes}, optimise {self.optimize}')

    # ---------- helpers ----------
    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def event(self, label):
        self.event_pub.publish(String(data=f'{label}|{self.out}'))

    def stamped(self, x, y, yaw):
        p = PoseStamped()
        p.header.frame_id = 'map'
        p.header.stamp = self.get_clock().now().to_msg()
        p.pose.position.x, p.pose.position.y = x, y
        p.pose.orientation.z, p.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        return p

    def on_odom(self, msg):
        p = msg.pose.pose.position
        if self.state == 'running' and self.last_xy is not None:
            self.distance += math.hypot(p.x - self.last_xy[0], p.y - self.last_xy[1])
        self.last_xy = (p.x, p.y)
        self.odom = (p.x, p.y, quat_yaw(msg.pose.pose.orientation))
        self.v = msg.twist.twist.linear.x

    def on_speed(self, msg):
        self.limit = msg.speed_limit

    def on_box_status(self, msg):
        if msg.data == 'ready' and not self.box_ready:
            self.box_ready = True
            self.get_logger().info('Shelf boxes ready')

    def on_inventory(self, msg):
        self.carried = len(json.loads(msg.data).get('carrying') or [])

    def map_pose(self):
        try:
            t = self.tf_buffer.lookup_transform('map', 'base_footprint', Time()).transform.translation
            return t.x, t.y
        except Exception:
            return None

    def near_goal(self, pose, tol=0.25):
        mp = self.map_pose()
        return mp is not None and math.hypot(mp[0] - pose[0], mp[1] - pose[1]) < tol

    def record(self):
        if self.state != 'running' or self.odom is None:
            return
        mp = self.map_pose()
        if mp is None:
            return
        self.path.append((round(self.now() - self.start, 2), round(mp[0], 3), round(mp[1], 3),
                          round(self.odom[0], 3), round(self.odom[1], 3), round(self.v, 3), self.limit))

    # ---------- GUI interface ----------
    def publish_status(self):
        st = {'state': self.state, 'step': self.idx + 1, 'total': len(self.steps),
              'name': self.active['name'] if self.active else '',
              'elapsed': round(self.now() - self.start, 1) if self.start else 0.0,
              'distance': round(self.distance, 1), 'out': self.out,
              'order': [f'{r}:{s}' for r, s in self.order], 'route': self.plan_info, 'error': self.error}
        self.status_pub.publish(String(data=json.dumps(st)))

    def on_cancel(self, msg):
        if self.state == 'done':
            return
        self.get_logger().warn('Mission cancelled (E-stop)')
        if self.goal_handle is not None:
            self.goal_handle.cancel_goal_async()
        for _ in range(5):
            self.cmd_pub.publish(Twist())
        if self.active is not None:
            self.complete('cancelled')
        self.finish('cancelled')

    def quit(self):
        raise SystemExit

    # ---------- start-up and route planning ----------
    def check(self):
        self.publish_status()
        if self.state == 'waiting':
            if not self.box_ready and time.time() - self.created > 120.0:
                self.get_logger().warn('Box manager not ready after 120 s - continuing without boxes')
                self.box_ready = True
            if not self.box_ready or self.odom is None or self.map_pose() is None or \
                    not self.nav.server_is_ready() or \
                    (self.event_pub.get_subscription_count() == 0 and time.time() - self.created < 10.0):
                return
            self.from_yard = self.odom[0] < -12.0
            if len(self.order) > 1 and self.optimize and self.planner.server_is_ready():
                self.start_planning()
            else:
                self.begin_running()
            return
        if self.state != 'running':
            return
        if self.active is None:
            self.start_next()
        elif self.active['type'] == 'wait':
            if self.now() - self.step_start >= self.active['seconds']:
                self.complete('done')
        elif self.active['type'] == 'box':
            if self.box_done and self.now() - self.step_start >= self.active['seconds']:
                self.complete('done' if self.box_ok else 'failed')
        elif self.active.get('free_yaw') and self.near_goal(self.active['pose']):
            if self.goal_handle is not None:   # pass-through waypoint: position is enough
                self.goal_handle.cancel_goal_async()
            self.complete('reached')
        elif self.now() - self.step_start > self.goal_timeout:
            self.get_logger().warn(f'Step {self.idx + 1} timed out')
            if self.goal_handle is not None:
                self.goal_handle.cancel_goal_async()
            self.complete('timeout')

    def start_planning(self):
        self.state = 'planning'
        n = len(self.order)
        first = entrance_gate(self.entrance) if self.from_yard else self.odom
        self.points = [first] + [rack_pick_pose(r) for r, _ in self.order] + [DROPOFF]
        pairs = [(0, i) for i in range(1, n + 1)]
        pairs += [(i, j) for i in range(1, n + 1) for j in range(1, n + 1) if i != j]
        pairs += [(i, n + 1) for i in range(1, n + 1)]
        self.costs, self.pair_queue = {}, pairs
        self.plan_t0 = time.time()
        self.get_logger().info(f'Planning route: {len(pairs)} path queries for {n} racks')
        self.plan_next()

    def fallback(self, i, j):
        a, b = self.points[i], self.points[j]
        return 1.5 * math.hypot(a[0] - b[0], a[1] - b[1])

    def plan_next(self):
        if not self.pair_queue:
            self.finish_planning()
            return
        i, j = self.pair_queue.pop(0)
        goal = ComputePathToPose.Goal()
        goal.start, goal.goal = self.stamped(*self.points[i]), self.stamped(*self.points[j])
        goal.use_start = True
        self.planner.send_goal_async(goal).add_done_callback(lambda f: self.on_plan_accepted(f, i, j))

    def on_plan_accepted(self, future, i, j):
        handle = future.result()
        if not handle.accepted:
            self.costs[(i, j)] = self.fallback(i, j)
            self.plan_next()
            return
        handle.get_result_async().add_done_callback(lambda f: self.on_plan_result(f, i, j))

    def on_plan_result(self, future, i, j):
        poses = future.result().result.path.poses
        if len(poses) > 1:
            self.costs[(i, j)] = sum(math.hypot(b.pose.position.x - a.pose.position.x,
                                                b.pose.position.y - a.pose.position.y)
                                     for a, b in zip(poses, poses[1:]))
        else:
            self.costs[(i, j)] = self.fallback(i, j)
        self.plan_next()

    def finish_planning(self):
        n = len(self.order)

        def cost(seq):
            return (self.costs[(0, seq[0])] + sum(self.costs[(a, b)] for a, b in zip(seq, seq[1:]))
                    + self.costs[(seq[-1], n + 1)])
        given = list(range(1, n + 1))
        if n <= 7:
            best = min(itertools.permutations(given), key=cost)
        else:
            best, left = [], set(given)
            cur = 0
            while left:
                nxt = min(left, key=lambda k: self.costs[(cur, k)])
                best.append(nxt)
                left.remove(nxt)
                cur = nxt
        c_given, c_best = cost(given), cost(list(best))
        self.order = [self.requested[k - 1] for k in best]
        self.plan_info = {'requested_order': [f'{r}:{s}' for r, s in self.requested],
                          'optimised_order': [f'{r}:{s}' for r, s in self.order],
                          'planned_length_requested_m': round(c_given, 2),
                          'planned_length_optimised_m': round(c_best, 2),
                          'saving_pct': round(100 * (c_given - c_best) / max(c_given, 1e-6), 1),
                          'planning_time_s': round(time.time() - self.plan_t0, 2)}
        self.get_logger().info(f'Route optimised: {self.plan_info}')
        self.begin_running()

    def begin_running(self):
        self.steps = build_mission(self.order, self.entrance, self.exit, self.pick_time, self.drop_time,
                                   align=self.align, boxes=self.boxes, carried=self.carried,
                                   from_yard=self.from_yard, return_only=self.return_only)
        self.get_logger().info(f'Start: {"loading yard" if self.from_yard else "inside/other"}, '
                               f'carried boxes to deliver: {self.carried}')
        for i, s in enumerate(self.steps, 1):
            self.get_logger().info(f'  {i}. {s["name"]}')
        self.state = 'running'
        self.start = self.now()
        self.wall_start = time.time()
        self.get_logger().info('Mission running.')
        self.event('00_start')

    # ---------- step execution ----------
    def start_next(self):
        self.idx += 1
        if self.idx >= len(self.steps):
            self.finish()
            return
        self.active = self.steps[self.idx]
        self.step_start = self.now()
        self.recoveries = 0
        self.get_logger().info(f'Step {self.idx + 1}/{len(self.steps)}: {self.active["name"]}')
        a = self.active
        if a['type'] == 'align':
            self.align_pub.publish(String(data=a['rack']))
        elif a['type'] == 'box':
            self.box_done = self.box_ok = False
            self.box_pub.publish(String(data=f"{a['action']}|{a.get('rack', '')}|{a.get('shelf', '')}"))
        elif a['type'] == 'goto':
            if self.clear_global.service_is_ready():   # forget obstacles no longer in view
                self.clear_global.call_async(ClearEntireCostmap.Request())
            goal = NavigateToPose.Goal()
            goal.pose = self.stamped(*a['pose'])
            self.goal_handle = None
            idx = self.idx
            self.nav.send_goal_async(goal, feedback_callback=self.on_feedback).add_done_callback(
                lambda f: self.on_goal_response(f, idx))

    def on_feedback(self, fb):
        self.recoveries = fb.feedback.number_of_recoveries

    def on_align_result(self, msg):
        if self.active is None or self.active['type'] != 'align':
            return
        res = json.loads(msg.data)
        self.align_results.append(res)
        self.complete('reached' if res.get('status') == 'aligned' else 'failed')

    def on_box_result(self, msg):
        if self.active is None or self.active['type'] != 'box':
            return
        self.box_ok = msg.data.split('|')[0] in ('picked', 'placed')
        self.box_done = True
        self.box_log.append(msg.data)
        self.get_logger().info(f'  box: {msg.data}')

    def on_goal_response(self, future, idx):
        if idx != self.idx:
            return
        handle = future.result()
        if not handle.accepted:
            self.complete('rejected')
            return
        self.goal_handle = handle
        handle.get_result_async().add_done_callback(lambda f: self.on_result(f, idx))

    def on_result(self, future, idx):
        if idx != self.idx or self.active is None:
            return
        self.complete('reached' if future.result().status == 4 else 'failed')

    def complete(self, status):
        mp = self.map_pose() or (float('nan'), float('nan'))
        gt = self.odom or (float('nan'),) * 3
        t = self.now()
        self.log.append({'index': self.idx + 1, 'name': self.active['name'], 'type': self.active['type'],
                         'status': status, 't_start': round(self.step_start - self.start, 1),
                         't_end': round(t - self.start, 1), 'duration': round(t - self.step_start, 1),
                         'x_map': round(mp[0], 3), 'y_map': round(mp[1], 3), 'recoveries': self.recoveries,
                         'gt_x': round(gt[0], 4), 'gt_y': round(gt[1], 4), 'gt_yaw': round(gt[2], 4)})
        self.total_recoveries += self.recoveries
        slug = self.active['name'].lower().replace(' ', '_').replace('-', '').replace('/', 'of')
        self.event(f'{self.idx + 1:02d}_{slug}_{status}')
        self.get_logger().info(f'  -> {status} after {t - self.step_start:.1f} s')
        self.active = None

    def finish(self, outcome='completed'):
        self.state = 'done'
        if self.start is None:
            self.start, self.wall_start = self.now(), time.time()
        t = self.now()
        self.event('99_done')
        with open(os.path.join(self.out, 'path.csv'), 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['t', 'x_map', 'y_map', 'x_odom', 'y_odom', 'v', 'speed_limit_pct'])
            w.writerows(self.path)
        keys = ['index', 'name', 'type', 'status', 't_start', 't_end', 'duration', 'x_map', 'y_map',
                'recoveries', 'gt_x', 'gt_y', 'gt_yaw']
        with open(os.path.join(self.out, 'steps.csv'), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(self.log)
        picks = []
        for s in self.log:
            gt = (s['gt_x'], s['gt_y'], s['gt_yaw'])
            if s['name'].startswith('Go to rack') and s['status'] == 'reached':
                rack = s['name'].split()[-1]
                picks.append({'rack': rack, 'nav2_error': pose_error(gt, rack_pick_pose(rack))})
            elif s['type'] == 'align' and picks and s['status'] == 'reached':
                picks[-1]['aligned_error'] = pose_error(gt, rack_aligned_pose(picks[-1]['rack']))
        try:
            import yaml
            cfg = yaml.safe_load(open(os.path.expanduser('~/factory_ws/src/factory_nav/config/nav2_nav.yaml')))
            bt = 'custom' if cfg['bt_navigator']['ros__parameters'].get('default_nav_to_pose_bt_xml') else 'default'
        except Exception:
            bt = 'unknown'
        if outcome == 'completed' and any(s['status'] not in ('reached', 'done') for s in self.log):
            outcome = 'incomplete'
        summary = {'run_name': self.run_name, 'outcome': outcome, 'bt': bt, 'order': [f'{r}:{s}' for r, s in self.order],
                   'entrance': self.entrance, 'exit': self.exit, 'align': self.align,
                   'steps_ok': f"{sum(s['status'] in ('reached', 'done') for s in self.log)}/{len(self.log)}",
                   'total_time_s': round(t - self.start, 1),
                   'wall_duration_s': round(time.time() - self.wall_start, 1),
                   'distance_m': round(self.distance, 2), 'recoveries': self.total_recoveries,
                   'route': self.plan_info, 'box_events': self.box_log, 'picks': picks,
                   'aligner': self.align_results}
        if len(picks) == 1:   # keep the single-pick fields used by earlier analysis
            summary['rack'] = picks[0]['rack']
            summary['nav2_pick_error'] = picks[0]['nav2_error']
            if 'aligned_error' in picks[0]:
                summary['aligned_pick_error'] = picks[0]['aligned_error']
        with open(os.path.join(self.out, 'summary.json'), 'w') as f:
            json.dump(summary, f, indent=2)
        self.get_logger().info('=' * 60)
        self.get_logger().info('MISSION COMPLETE')
        for k, v in summary.items():
            self.get_logger().info(f'  {k}: {v}')
        self.get_logger().info(f'Saved to {self.out}')
        self.get_logger().info('=' * 60)
        self.publish_status()
        self.create_timer(1.5, self.quit)


def main():
    rclpy.init()
    node = MissionRunner()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
