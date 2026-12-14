"""Persistent cargo-box service: fills every rack shelf with a box, tracks inventory, and handles
pick (remove from shelf), place (add to the assembly unit) and restock requests.
Boxes sit above the LiDAR scan plane. Spawns are paced (one per 0.25 s) to keep Gazebo light.

Topics: /box_request (String "pick|<rack>|<shelf>", "place||", "restock||")
        /box_result (String "picked|<name>", "placed|<name>", "restocked|<n>", "failed|<reason>")
        /box_status (String "ready", latched), /box_inventory (JSON, latched)
        /carried_box_marker (RViz marker on the robot while carrying)
"""
import json

import rclpy
from gazebo_msgs.srv import DeleteEntity, SpawnEntity
from geometry_msgs.msg import Pose
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import String
from visualization_msgs.msg import Marker

from factory_mission.layout import BOX_SIZE, SHELF_Z, box_name, box_shelf_pose, delivery_pose, racks


def box_sdf(name, material):
    sx, sy, sz = BOX_SIZE
    return (f'<?xml version="1.0"?><sdf version="1.6"><model name="{name}"><static>true</static>'
            f'<link name="link"><collision name="col"><geometry><box><size>{sx} {sy} {sz}</size></box>'
            f'</geometry></collision><visual name="vis"><geometry><box><size>{sx} {sy} {sz}</size></box>'
            f'</geometry><material><script><uri>file://media/materials/scripts/gazebo.material</uri>'
            f'<name>{material}</name></script></material></visual></link></model></sdf>')


class BoxManager(Node):
    def __init__(self):
        super().__init__('box_manager')
        self.spawn_cli = self.create_client(SpawnEntity, '/spawn_entity')
        self.delete_cli = self.create_client(DeleteEntity, '/delete_entity')
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.status_pub = self.create_publisher(String, '/box_status', latched)
        self.inventory_pub = self.create_publisher(String, '/box_inventory', latched)
        self.result_pub = self.create_publisher(String, '/box_result', 10)
        self.marker_pub = self.create_publisher(Marker, '/carried_box_marker', 10)
        self.create_subscription(String, '/box_request', self.on_request, 10)
        targets = str(self.declare_parameter('targets', 'all').value)
        if targets == 'all':
            self.pairs = [(r, s) for r in racks() for s in SHELF_Z]
        else:
            self.pairs = [(t.split(':')[0], int(t.split(':')[1])) for t in targets.split(',') if ':' in t]
        self.queue = [('shelf', box_name(r, s), box_shelf_pose(r, s)) for r, s in self.pairs]
        self.on_shelf = set()
        self.carrying = []
        self.delivered = 0
        self.pending = False
        self.ready_sent = False
        self.restock_count = None
        self.get_logger().info(f'Filling {len(self.queue)} shelves...')
        self.create_timer(0.25, self.pump)
        self.create_timer(0.5, self.publish_marker)

    def publish_inventory(self):
        self.inventory_pub.publish(String(data=json.dumps(
            {'on_shelf': sorted(self.on_shelf), 'carrying': self.carrying, 'delivered': self.delivered})))

    def pump(self):
        if self.pending or not self.spawn_cli.service_is_ready() or not self.delete_cli.service_is_ready():
            return
        if not self.queue:
            if not self.ready_sent:
                self.ready_sent = True
                self.status_pub.publish(String(data='ready'))
                self.publish_inventory()
                self.get_logger().info(f'Shelves ready: {len(self.on_shelf)} boxes')
            if self.restock_count is not None:
                self.result_pub.publish(String(data=f'restocked|{self.restock_count}'))
                self.restock_count = None
                self.publish_inventory()
            return
        kind, name, pos = self.queue.pop(0)
        req = SpawnEntity.Request()
        req.name, req.xml = name, box_sdf(name, 'Gazebo/Green')
        req.initial_pose = Pose()
        req.initial_pose.position.x, req.initial_pose.position.y, req.initial_pose.position.z = pos
        self.pending = True
        self.spawn_cli.call_async(req).add_done_callback(lambda f: self.on_spawned(f, kind, name))

    def on_spawned(self, future, kind, name):
        self.pending = False
        res = future.result()
        ok = res is not None and (res.success or 'exists' in res.status_message.lower())
        if kind == 'shelf':
            if ok:
                self.on_shelf.add(name)
            else:
                self.get_logger().warn(f'Could not spawn {name}')
        elif kind == 'place':
            if ok:
                self.delivered += 1
                self.carrying.pop(0)
                self.result_pub.publish(String(data=f'placed|{name}'))
                self.get_logger().info(f'Placed {name}')
            else:
                self.result_pub.publish(String(data=f'failed|could not place {name}'))
            self.publish_inventory()

    def on_request(self, msg):
        action, rack, shelf = (msg.data.split('|') + ['', ''])[:3]
        if action == 'pick':
            name = box_name(rack, shelf)
            if name not in self.on_shelf:
                self.result_pub.publish(String(data=f'failed|shelf empty ({name})'))
                return
            req = DeleteEntity.Request()
            req.name = name
            self.delete_cli.call_async(req).add_done_callback(lambda f: self.on_picked(f, name))
        elif action == 'place':
            if not self.carrying:
                self.result_pub.publish(String(data='failed|not carrying a box'))
                return
            self.queue.insert(0, ('place', f'delivered_{self.delivered}_{self.carrying[0]}',
                                  delivery_pose(self.delivered)))
        elif action == 'restock':
            missing = [(r, s) for r, s in self.pairs
                       if box_name(r, s) not in self.on_shelf and box_name(r, s) not in self.carrying]
            self.queue += [('shelf', box_name(r, s), box_shelf_pose(r, s)) for r, s in missing]
            self.restock_count = len(missing)
            self.get_logger().info(f'Restocking {len(missing)} shelves')

    def on_picked(self, future, name):
        res = future.result()
        if res is not None and res.success:
            self.on_shelf.discard(name)
            self.carrying.append(name)
            self.result_pub.publish(String(data=f'picked|{name}'))
            self.get_logger().info(f'Picked {name}')
        else:
            self.result_pub.publish(String(data=f'failed|could not remove {name}'))
        self.publish_inventory()

    def publish_marker(self):
        m = Marker()
        m.header.frame_id = 'base_footprint'
        m.ns, m.id, m.type = 'carried_box', 0, Marker.CUBE
        if not self.carrying:
            m.action = Marker.DELETE
        else:
            m.action = Marker.ADD
            m.pose.position.z = 0.26 + 0.06 * len(self.carrying)
            m.pose.orientation.w = 1.0
            m.scale.x, m.scale.y, m.scale.z = 0.22, 0.22, 0.12 * len(self.carrying)
            m.color.g, m.color.a = 0.8, 0.9
        self.marker_pub.publish(m)


def main():
    rclpy.init()
    node = BoxManager()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
