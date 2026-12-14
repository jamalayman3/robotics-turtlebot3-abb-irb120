#!/usr/bin/env python3
"""Generates mission figures: path on the navigation map (zones, speed colouring, numbered steps)
and the speed profile against the zone speed limit. Also reports AMCL localization error.
Usage: make_mission_figures.py [results_dir]
"""
import csv
import glob
import json
import os
import sys

import cv2
import matplotlib
import numpy as np
import yaml

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

RES = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else '~/factory_ws/results/navigation')
NAV = os.path.expanduser('~/factory_ws/src/factory_nav')
MAX_V = 0.22   # TurtleBot3 Burger max linear speed in nav2 config [m/s]


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


meta = yaml.safe_load(open(os.path.join(NAV, 'maps', 'factory_nav_map.yaml')))
img = cv2.imread(os.path.join(NAV, 'maps', meta['image']), cv2.IMREAD_GRAYSCALE)
r, (ox, oy) = meta['resolution'], meta['origin'][:2]
extent = [ox, ox + img.shape[1] * r, oy, oy + img.shape[0] * r]
zones = yaml.safe_load(open(os.path.join(NAV, 'config', 'zones.yaml')))

for summ in sorted(glob.glob(os.path.join(RES, '*', 'summary.json'))):
    run = os.path.dirname(summ)
    s = json.load(open(summ))
    path, steps = read_csv(os.path.join(run, 'path.csv')), read_csv(os.path.join(run, 'steps.csv'))
    if not path:
        continue
    a = np.array([[float(p[k]) for k in ('t', 'x_map', 'y_map', 'x_odom', 'y_odom', 'v', 'speed_limit_pct')]
                  for p in path])
    t, est, gt, v, lim = a[:, 0], a[:, 1:3], a[:, 3:5], a[:, 5], a[:, 6]
    loc_err = np.hypot(*(est - gt).T)
    title = (f"Mission: {('rack ' + s['rack']) if 'rack' in s else ('order ' + ' > '.join(s.get('order', [])))}, "
             f"entrance {s['entrance']}, exit {s['exit']} - "
             f"{s['total_time_s']:.0f} s, {s['distance_m']:.1f} m, steps {s['steps_ok']}")

    fig, ax = plt.subplots(figsize=(13, 8.5))
    ax.imshow(img, cmap='gray', extent=extent, origin='upper', vmin=0, vmax=255)
    for z in zones['keepout']:
        (x0, x1), (y0, y1) = z['x'], z['y']
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, color='tab:red', alpha=0.25))
    for z in zones['speed']:
        (x0, x1), (y0, y1) = z['x'], z['y']
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, color='tab:blue', alpha=0.12))
    seg = np.stack([gt[:-1], gt[1:]], axis=1)
    lc = LineCollection(seg, cmap='viridis', norm=plt.Normalize(0, MAX_V), linewidth=2.5)
    lc.set_array(np.abs(v[:-1]))
    ax.add_collection(lc)
    fig.colorbar(lc, ax=ax, orientation='horizontal', fraction=0.04, pad=0.08, label='Speed [m/s] (ground truth path)')
    ax.plot(est[:, 0], est[:, 1], 'k--', lw=0.8, label='AMCL estimate')
    ax.plot(gt[0, 0], gt[0, 1], 'g*', ms=16, label='Start')
    groups = []
    for st in steps:
        x, y = float(st['x_map']), float(st['y_map'])
        if not np.isfinite(x):
            continue
        stop = st['type'] in ('wait', 'box', 'align')
        if groups and np.hypot(x - groups[-1]['x'], y - groups[-1]['y']) < 0.4:
            groups[-1]['last'] = st['index']
            groups[-1]['stop'] |= stop
        else:
            groups.append({'x': x, 'y': y, 'first': st['index'], 'last': st['index'], 'stop': stop})
    for g in groups:
        label = g['first'] if g['first'] == g['last'] else f"{g['first']}-{g['last']}"
        ax.plot(g['x'], g['y'], 'o', ms=9, color='tab:orange' if g['stop'] else 'white', mec='black')
        ax.annotate(label, (g['x'], g['y']), xytext=(6, 6), textcoords='offset points', fontsize=9,
                    fontweight='bold')
    legend_text = '\n'.join(f"{st['index']}. {st['name']} ({st['status']}, {float(st['duration']):.0f} s, {st.get('recoveries', '0')} rec.)"
                            for st in steps)
    ax.text(1.02, 0.0, legend_text, transform=ax.transAxes, fontsize=8, va='bottom',
            bbox=dict(boxstyle='round', fc='white', ec='gray'))
    ax.set_title(title, fontsize=10)
    ax.set_xlabel('x [m]')
    ax.set_ylabel('y [m]')
    ax.set_aspect('equal')
    ax.legend(loc='upper left', fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(run, 'fig_mission_path.png'), dpi=200, bbox_inches='tight')
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(13, 4.5))
    ax.plot(t, v, color='tab:green', lw=1.2, label='Robot speed')
    allowed = np.where(lim > 0, lim / 100.0 * MAX_V, MAX_V)
    ax.step(t, allowed, where='post', color='tab:red', lw=1.2, ls='--', label='Allowed speed (zone limit)')
    for st in steps:
        ax.axvline(float(st['t_end']), color='gray', lw=0.6)
        ax.text(float(st['t_end']), MAX_V * 1.12, st['index'], ha='center', fontsize=8)
    ax.set_ylim(-0.05, MAX_V * 1.2)
    ax.set_xlabel('Mission time [s]')
    ax.set_ylabel('Speed [m/s]')
    ax.set_title('Speed profile vs speed-zone limit (vertical lines = step completions)', fontsize=10)
    ax.legend(loc='lower right', fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(run, 'fig_speed_profile.png'), dpi=200)
    plt.close(fig)

    metrics = {'localization_error_rms_m': round(float(np.sqrt(np.mean(loc_err ** 2))), 3),
               'localization_error_max_m': round(float(loc_err.max()), 3),
               'mean_speed_mps': round(float(np.mean(np.abs(v))), 3),
               'over_limit_samples': int(np.sum(np.abs(v) > allowed + 0.02))}
    json.dump(metrics, open(os.path.join(run, 'mission_metrics.json'), 'w'), indent=2)
    print(f'{os.path.basename(run)}: {title} | {metrics}')
