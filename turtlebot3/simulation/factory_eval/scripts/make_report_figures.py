#!/usr/bin/env python3
"""Generates report figures from coverage-mapping results.

Per run: fig_route.png (map + waypoints + ground-truth and estimated paths)
         fig_growth.png (map building up over time)
Overall: figures/fig_comparison.png and figures/comparison_table.csv
Trajectory error (ATE RMSE) = RMS distance between the SLAM-estimated pose and
the Gazebo ground-truth pose over the run.
Usage: make_report_figures.py [results_dir]
"""
import csv
import glob
import json
import math
import os
import sys

import cv2
import matplotlib
import numpy as np
import yaml

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

RES = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else '~/factory_ws/results/mapping')
FIG = os.path.join(RES, 'figures')
LABELS = {'slam_toolbox': 'SLAM Toolbox (scan matching)',
          'slam_toolbox_odom': 'SLAM Toolbox (odometry-based)',
          'cartographer': 'Cartographer'}


def read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return list(csv.DictReader(f))


def run_figures(run_dir):
    s = json.load(open(os.path.join(run_dir, 'summary.json')))
    off = float(s.get('offset_x', 0.0))
    meta = yaml.safe_load(open(os.path.join(run_dir, 'map.yaml')))
    img = cv2.imread(os.path.join(run_dir, meta['image']), cv2.IMREAD_GRAYSCALE)
    r, (ox, oy) = meta['resolution'], meta['origin'][:2]
    h, w = img.shape
    extent = [ox, ox + w * r, oy, oy + h * r]

    fig, ax = plt.subplots(figsize=(11, 7.5))
    ax.imshow(img, cmap='gray', extent=extent, origin='upper', vmin=0, vmax=255)
    ate = None
    path = read_csv(os.path.join(run_dir, 'path.csv'))
    if path:
        est = np.array([[float(p['x_map']), float(p['y_map'])] for p in path])
        gt = np.array([[float(p['x_odom']) + off, float(p['y_odom'])] for p in path])
        ate = float(np.sqrt(np.mean(np.sum((est - gt) ** 2, axis=1))))
        ax.plot(gt[:, 0], gt[:, 1], color='tab:green', lw=1.4, label='Ground truth (Gazebo)')
        ax.plot(est[:, 0], est[:, 1], color='tab:blue', lw=1.2, ls='--', label='SLAM estimate')
    for wpt in read_csv(os.path.join(run_dir, 'waypoints.csv')):
        x, y = float(wpt['x_map']), float(wpt['y_map'])
        ok = wpt['status'] == 'reached'
        ax.plot(x, y, 'o', ms=7, color='tab:green' if ok else 'tab:red', mec='black', mew=0.6)
        ax.annotate(wpt['index'], (x, y), xytext=(4, 4), textcoords='offset points', fontsize=7)
    title = f"{LABELS.get(s['slam'], s['slam'])} - {s['run_name']}"
    if ate is not None:
        title += f'   (trajectory error {ate:.2f} m)'
    ax.set_title(title)
    ax.set_xlabel('x [m] (map frame)')
    ax.set_ylabel('y [m]')
    ax.set_aspect('equal')
    ax.legend(loc='lower right', fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(run_dir, 'fig_route.png'), dpi=200)
    plt.close(fig)

    snaps = sorted(glob.glob(os.path.join(run_dir, 'snapshots', '*.png')))
    if snaps:
        pick = [snaps[int(i)] for i in np.linspace(0, len(snaps) - 1, min(6, len(snaps)))]
        fig, axes = plt.subplots(2, 3, figsize=(12, 7))
        for a in axes.flat:
            a.axis('off')
        for a, pth in zip(axes.flat, pick):
            a.imshow(cv2.imread(pth, cv2.IMREAD_GRAYSCALE), cmap='gray', vmin=0, vmax=255)
            a.set_title(f"t = {int(os.path.basename(pth)[1:5])} s", fontsize=10)
        fig.suptitle(f'Map growth - {title.split("   ")[0]}')
        fig.tight_layout()
        fig.savefig(os.path.join(run_dir, 'fig_growth.png'), dpi=150)
        plt.close(fig)
    return ate


def main():
    os.makedirs(FIG, exist_ok=True)
    rows = read_csv(os.path.join(RES, 'summary.csv'))
    by_slam = {}
    for row in rows:
        run_dir = os.path.join(RES, f"{row['run_name']}_{row['slam']}")
        if not os.path.exists(os.path.join(run_dir, 'map.yaml')):
            continue
        ate = run_figures(run_dir)
        a, b = row['waypoints_reached'].split('/')
        rec = {'Waypoints reached [%]': 100.0 * int(a) / int(b),
               'Total time [s]': float(row['total_time_s']),
               'Distance [m]': float(row['distance_m']),
               'Known area [m2]': float(row['known_area_m2']),
               'Trajectory error [m]': ate if ate is not None else float('nan'),
               'CPU mean [%]': float(row['cpu_mean_pct'] or 'nan'),
               'Memory max [MB]': float(row['mem_max_mb'] or 'nan')}
        by_slam.setdefault(row['slam'], []).append(rec)
        print(f"  figures done: {os.path.basename(run_dir)}")
    if not by_slam:
        print('No completed runs found.')
        return
    metrics = list(next(iter(by_slam.values()))[0].keys())
    slams = [k for k in LABELS if k in by_slam] + [k for k in by_slam if k not in LABELS]
    table = []
    for sl in slams:
        recs = by_slam[sl]
        row = {'Configuration': LABELS.get(sl, sl), 'Runs': len(recs)}
        for m in metrics:
            vals = np.array([r[m] for r in recs], dtype=float)
            row[m] = f'{np.nanmean(vals):.2f} ± {np.nanstd(vals):.2f}' if len(vals) > 1 else f'{vals[0]:.2f}'
        table.append(row)
    with open(os.path.join(FIG, 'comparison_table.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(table[0].keys()))
        w.writeheader()
        w.writerows(table)

    fig, axes = plt.subplots(2, 4, figsize=(16, 7.5))
    colors = ['tab:blue', 'tab:green', 'tab:orange', 'tab:purple']
    for ax, m in zip(axes.flat, metrics):
        means = [np.nanmean([r[m] for r in by_slam[sl]]) for sl in slams]
        stds = [np.nanstd([r[m] for r in by_slam[sl]]) for sl in slams]
        ax.bar(range(len(slams)), means, yerr=stds, capsize=4, color=colors[:len(slams)])
        ax.set_xticks(range(len(slams)))
        ax.set_xticklabels([LABELS.get(sl, sl).replace(' (', '\n(') for sl in slams], fontsize=7)
        ax.set_title(m, fontsize=10)
    axes.flat[-1].axis('off')
    fig.suptitle('SLAM configuration comparison (identical coverage route)')
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'fig_comparison.png'), dpi=200)
    plt.close(fig)
    print(f"Comparison figure and table saved in {FIG}")
    for row in table:
        print(row)


if __name__ == '__main__':
    main()
