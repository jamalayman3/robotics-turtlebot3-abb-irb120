#!/usr/bin/env python3
"""Builds the navigation map and costmap-filter masks.

Inputs : maps/factory_map.{pgm,yaml} (SLAM map), config/zones.yaml
Outputs: maps/factory_nav_map.*  - SLAM map padded with 3 m of free yard so the robot
                                   can start outside and drive through entrances/exits
         maps/keepout_mask.*     - raw mask, 100 inside keepout zones
         maps/speed_mask.*       - raw mask, speed percent inside speed zones (0 = no limit)
         ~/factory_ws/results/navigation/figures/fig_zones.png
"""
import os

import cv2
import matplotlib
import numpy as np
import yaml

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

PKG = os.path.expanduser('~/factory_ws/src/factory_nav')
MAPS = os.path.join(PKG, 'maps')
FIG = os.path.expanduser('~/factory_ws/results/navigation/figures')
PAD = 3.0

meta = yaml.safe_load(open(os.path.join(MAPS, 'factory_map.yaml')))
img = cv2.imread(os.path.join(MAPS, meta['image']), cv2.IMREAD_GRAYSCALE)
res = meta['resolution']
ox, oy = meta['origin'][:2]
p = int(round(PAD / res))
nav = cv2.copyMakeBorder(img, p, p, p, p, cv2.BORDER_CONSTANT, value=254)
nox, noy = ox - p * res, oy - p * res
H, W = nav.shape


def write(name, image, mode):
    cv2.imwrite(os.path.join(MAPS, name + '.pgm'), image)
    data = {'image': name + '.pgm', 'mode': mode, 'resolution': res, 'origin': [nox, noy, 0.0],
            'negate': 0, 'occupied_thresh': 0.65, 'free_thresh': 0.25}
    with open(os.path.join(MAPS, name + '.yaml'), 'w') as f:
        yaml.safe_dump(data, f, sort_keys=False)


def rect_px(z):
    (x0, x1), (y0, y1) = z['x'], z['y']
    c0, c1 = int(np.floor((x0 - nox) / res)), int(np.ceil((x1 - nox) / res))
    r0, r1 = H - int(np.ceil((y1 - noy) / res)), H - int(np.floor((y0 - noy) / res))
    return max(r0, 0), min(r1, H), max(c0, 0), min(c1, W)


zones = yaml.safe_load(open(os.path.join(PKG, 'config', 'zones.yaml')))
keep = np.zeros_like(nav)
for z in zones['keepout']:
    r0, r1, c0, c1 = rect_px(z)
    keep[r0:r1, c0:c1] = 100
speed = np.zeros_like(nav)
for z in zones['speed']:
    r0, r1, c0, c1 = rect_px(z)
    block = speed[r0:r1, c0:c1]
    speed[r0:r1, c0:c1] = np.where(block == 0, z['percent'], np.minimum(block, z['percent']))

write('factory_nav_map', nav, 'trinary')
write('keepout_mask', keep, 'raw')
write('speed_mask', speed, 'raw')

os.makedirs(FIG, exist_ok=True)
fig, ax = plt.subplots(figsize=(12, 8))
ax.imshow(nav, cmap='gray', extent=[nox, nox + W * res, noy, noy + H * res], origin='upper',
          vmin=0, vmax=255)
for z in zones['keepout']:
    (x0, x1), (y0, y1) = z['x'], z['y']
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, color='tab:red', alpha=0.35))
    ax.text((x0 + x1) / 2, (y0 + y1) / 2, z['name'].replace('_', ' '), ha='center', va='center',
            fontsize=7, color='darkred')
for z in zones['speed']:
    (x0, x1), (y0, y1) = z['x'], z['y']
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, color='tab:blue', alpha=0.15 if
                           z['name'] == 'rack_aisles' else 0.3))
    ax.text((x0 + x1) / 2, y1 - 0.25, f"{z['percent']}%", ha='center', va='top', fontsize=7,
            color='navy')
ax.plot(-14.0, 0.0, 'g*', ms=14, label='Start (loading yard)')
ax.set_title('Navigation map with keepout zones (red) and speed zones (blue, % of max speed)')
ax.set_xlabel('x [m]')
ax.set_ylabel('y [m]')
ax.set_aspect('equal')
ax.legend(loc='lower right')
fig.tight_layout()
fig.savefig(os.path.join(FIG, 'fig_zones.png'), dpi=200)
print(f'Navigation map {W}x{H} cells, origin ({nox:.2f}, {noy:.2f}); masks and fig_zones.png written')
