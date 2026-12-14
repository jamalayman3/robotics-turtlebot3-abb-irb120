"""Switch Nav2's navigate-to-pose behaviour tree: python3 set_bt.py custom|default
custom : factory BT (2 Hz replanning, back-off recoveries, no spin)
default: Nav2 Humble default BT
Both use the same progress check (0.2 m within 15 s, suited to the 40 % speed zones), so a
comparison isolates the behaviour tree. Restart navigation (factory) afterwards."""
import pathlib
import sys

import yaml

mode = sys.argv[1] if len(sys.argv) > 1 else 'custom'
src = pathlib.Path.home() / 'factory_ws/src/factory_nav'
p = src / 'config/nav2_nav.yaml'
d = yaml.safe_load(p.read_text())
bt = d['bt_navigator']['ros__parameters']
ctrl = d['controller_server']['ros__parameters']
checker = next(v for k, v in ctrl.items() if isinstance(v, dict) and 'ProgressChecker' in str(v.get('plugin', '')))
if mode == 'custom':
    bt['default_nav_to_pose_bt_xml'] = str(src / 'behavior_trees/navigate_factory.xml')
elif mode == 'default':
    bt.pop('default_nav_to_pose_bt_xml', None)
else:
    sys.exit('usage: set_bt.py custom|default')
checker['required_movement_radius'] = 0.2
checker['movement_time_allowance'] = 15.0
p.write_text(yaml.safe_dump(d, sort_keys=False))
print(f"BT: {mode} | xml: {bt.get('default_nav_to_pose_bt_xml', 'Nav2 default')} | "
      f"progress: {checker['required_movement_radius']} m in {checker['movement_time_allowance']} s")
