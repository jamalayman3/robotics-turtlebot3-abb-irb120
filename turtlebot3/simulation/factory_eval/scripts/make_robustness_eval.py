#!/usr/bin/env python3
"""Robustness evaluation: missions where obstacles were added during the run (GUI, obstacles.csv).

Per run and obstacle: outcome, BT, time, distance, recoveries, detection latency (placement ->
first NEW detection on the obstacle), detection range (robot-obstacle distance at that moment),
minimum clearance (robot edge to obstacle footprint), recoveries after placement.
Outputs (results/robustness/): robustness_runs.csv, fig_bt_comparison.png, <run>_path.png.

Usage: make_robustness_eval.py [--runs gui101710 gui102726 ...]   (default: all runs with obstacles.csv)
"""
import argparse
import csv
import glob
import json
import math
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

NAV_MAP = os.path.expanduser('~/factory_ws/src/factory_nav/maps/factory_nav_map.yaml')
RESULTS = os.path.expanduser('~/factory_ws/results/navigation')
OUT = os.path.expanduser('~/factory_ws/results/robustness')
ROBOT_R = 0.105          # TurtleBot3 Burger radius [m]
MATCH = 0.45             # detection counts as 'on the obstacle' within this distance of its footprint [m]


def read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return list(csv.DictReader(f))


def fnum(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def pick(cols, names):
    return next((n for n in names if n in cols), None)


def rect_dist(x, y, ob):
    dx = max(abs(x - ob['x']) - ob['length'] / 2, 0.0)
    dy = max(abs(y - ob['y']) - ob['width'] / 2, 0.0)
    return math.hypot(dx, dy)


def load_map():
    meta = yaml.safe_load(open(NAV_MAP))
    img = np.array(Image.open(os.path.join(os.path.dirname(NAV_MAP), meta['image'])))
    h, w = img.shape[:2]
    ox, oy = meta['origin'][:2]
    return img, [ox, ox + w * meta['resolution'], oy, oy + h * meta['resolution']]


def detections_in_mission_time(run_dir, obstacles):
    """Return list of (t_mission, x, y, status) from detections.csv, converting sim time if needed."""
    rows = read_csv(os.path.join(run_dir, 'detections.csv'))
    if not rows:
        return []
    cols = rows[0].keys()
    tcol = pick(cols, ['t_mission', 't', 'time', 't_sim', 'stamp'])
    xcol, ycol = pick(cols, ['x', 'x_map']), pick(cols, ['y', 'y_map'])
    scol = pick(cols, ['status'])
    if not all((tcol, xcol, ycol, scol)):
        print(f'  detections.csv columns not recognised: {list(cols)}')
        return []
    times = [fnum(r[tcol]) for r in rows if fnum(r[tcol]) is not None]
    offset = 0.0     # sim time -> mission time
    ref = next((o for o in obstacles if o['t_mission'] is not None), None)
    if ref and times:
        lo, hi = min(times), max(times)
        if tcol in ('t_sim', 'stamp') or not (lo - 5 <= ref['t_mission'] <= hi + 5) and (lo - 5 <= ref['t_sim'] <= hi + 5):
            offset = ref['t_sim'] - ref['t_mission']
    out = []
    for r in rows:
        t, x, y = fnum(r[tcol]), fnum(r[xcol]), fnum(r[ycol])
        if None not in (t, x, y):
            out.append((t - offset, x, y, str(r[scol]).lower()))
    return out


def evaluate_run(run_dir):
    summ = json.load(open(os.path.join(run_dir, 'summary.json')))
    obstacles = []
    for r in read_csv(os.path.join(run_dir, 'obstacles.csv')):
        obstacles.append({'name': r['name'], 'type': r['type'], 'x': float(r['x']), 'y': float(r['y']),
                          'length': float(r['length']), 'width': float(r['width']),
                          't_sim': fnum(r['t_sim']), 't_mission': fnum(r['t_mission'])})
    path = [(fnum(r['t']), fnum(r['x_map']), fnum(r['y_map'])) for r in read_csv(os.path.join(run_dir, 'path.csv'))]
    path = [p for p in path if None not in p]
    steps = read_csv(os.path.join(run_dir, 'steps.csv'))
    dets = detections_in_mission_time(run_dir, obstacles)
    rows = []
    for ob in obstacles:
        t0 = ob['t_mission'] if ob['t_mission'] is not None else 0.0
        hits = [d for d in dets if d[0] >= t0 - 0.5 and d[3] in ('new', 'moving') and rect_dist(d[1], d[2], ob) < MATCH]
        first = min(hits, key=lambda d: d[0]) if hits else None
        latency = round(first[0] - t0, 2) if first else None
        det_range = None
        if first and path:
            p = min(path, key=lambda q: abs(q[0] - first[0]))
            det_range = round(rect_dist(p[1], p[2], ob), 2)
        after = [p for p in path if p[0] >= t0]
        clearance = round(min(rect_dist(p[1], p[2], ob) for p in after) - ROBOT_R, 3) if after else None
        rec_after = sum(int(float(s['recoveries'])) for s in steps if float(s['t_end']) >= t0)
        rows.append({'run': os.path.basename(run_dir.rstrip('/')), 'bt': summ.get('bt', '?'),
                     'outcome': summ.get('outcome', '?'),
                     'success': int(all(s['status'] in ('reached', 'done') for s in steps)),
                     'total_time_s': summ['total_time_s'], 'distance_m': summ['distance_m'],
                     'recoveries': summ['recoveries'], 'obstacle': ob['type'],
                     'obstacle_xy': f"({ob['x']:.1f}, {ob['y']:.1f})", 't_placed_s': round(t0, 1),
                     'detect_latency_s': latency, 'detect_range_m': det_range, 'min_clearance_m': clearance,
                     'recoveries_after': rec_after,
                     'time_after_placement_s': round(summ['total_time_s'] - t0, 1)})
    return summ, obstacles, path, dets, rows


def plot_run(run_dir, summ, obstacles, path, rows, base):
    img, ext = base
    fig, ax = plt.subplots(figsize=(11, 7.5))
    ax.imshow(img, cmap='gray', extent=ext, origin='upper', vmin=0, vmax=255)
    t0 = min((o['t_mission'] for o in obstacles if o['t_mission'] is not None), default=0.0)
    before = np.array([(x, y) for t, x, y in path if t < t0])
    after = np.array([(x, y) for t, x, y in path if t >= t0])
    if len(before):
        ax.plot(before[:, 0], before[:, 1], color='tab:blue', lw=1.6, label='path before obstacle')
    if len(after):
        ax.plot(after[:, 0], after[:, 1], color='tab:red', lw=1.6, label='path after obstacle placed')
    for ob, r in zip(obstacles, rows):
        ax.add_patch(Rectangle((ob['x'] - ob['length'] / 2, ob['y'] - ob['width'] / 2), ob['length'], ob['width'],
                               color='saddlebrown', alpha=0.85, label='added obstacle'))
        txt = f"{ob['type']}\nlatency {r['detect_latency_s']} s, range {r['detect_range_m']} m\nclearance {r['min_clearance_m']} m"
        ax.annotate(txt, (ob['x'], ob['y']), xytext=(12, 12), textcoords='offset points', fontsize=8,
                    bbox=dict(boxstyle='round', fc='white', alpha=0.85))
        if r['detect_latency_s'] is not None and path:
            td = ob['t_mission'] + r['detect_latency_s']
            p = min(path, key=lambda q: abs(q[0] - td))
            ax.plot(p[1], p[2], marker='*', ms=15, color='magenta', mec='black', label='robot when obstacle detected')
    if path:
        ax.plot(path[0][1], path[0][2], marker='o', ms=9, color='green', mec='black', label='start')
    handles, labels = ax.get_legend_handles_labels()
    uniq = dict(zip(labels, handles))
    ax.legend(uniq.values(), uniq.keys(), loc='upper left', fontsize=8)
    ax.set_xlim(-15.5, 15.5)
    ax.set_ylim(-9.5, 9.5)
    ax.set_xlabel('x [m]')
    ax.set_ylabel('y [m]')
    ax.set_title(f"{summ.get('bt', '?')} BT - {summ.get('outcome')} - steps {summ['steps_ok']}, "
                 f"{summ['total_time_s']:.0f} s, {summ['distance_m']:.1f} m, {summ['recoveries']} recoveries")
    name = os.path.basename(run_dir.rstrip('/'))
    fig.savefig(os.path.join(OUT, f'{name}_path.png'), dpi=180, bbox_inches='tight')
    plt.close(fig)


def plot_comparison(all_rows):
    runs = {}
    for r in all_rows:
        runs.setdefault(r['run'], r)
    bts = sorted({r['bt'] for r in runs.values()})
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    colors = {'custom': 'tab:green', 'default': 'tab:gray'}
    for i, bt in enumerate(bts):
        rs = [r for r in runs.values() if r['bt'] == bt]
        succ = 100 * np.mean([r['success'] for r in rs])
        ok_times = [r['total_time_s'] for r in rs if r['success']]
        recs = [r['recoveries'] for r in rs]
        c = colors.get(bt, 'tab:blue')
        axes[0].bar(i, succ, color=c)
        axes[0].text(i, succ + 2, f'{succ:.0f} %\n(n={len(rs)})', ha='center', fontsize=9)
        if ok_times:
            axes[1].bar(i, np.mean(ok_times), color=c, alpha=0.6)
            axes[1].scatter([i] * len(ok_times), ok_times, color='black', zorder=3, s=18)
        axes[2].bar(i, np.mean(recs), color=c, alpha=0.6)
        axes[2].scatter([i] * len(recs), recs, color='black', zorder=3, s=18)
    for ax, title in zip(axes, ['Mission success [%]', 'Total time, successful runs [s]', 'Recoveries per mission']):
        ax.set_xticks(range(len(bts)))
        ax.set_xticklabels([f'{b} BT' for b in bts])
        ax.set_title(title)
    axes[0].set_ylim(0, 115)
    fig.suptitle('Blocked-entrance scenario: default vs custom behaviour tree (points = individual runs)')
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'fig_bt_comparison.png'), dpi=180)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='*', help='run name prefixes to include (e.g. gui101710)')
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    dirs = sorted(d for d in glob.glob(os.path.join(RESULTS, 'gui*/'))
                  if os.path.exists(os.path.join(d, 'obstacles.csv')) and os.path.exists(os.path.join(d, 'summary.json')))
    if args.runs:
        dirs = [d for d in dirs if any(os.path.basename(d.rstrip('/')).startswith(p) for p in args.runs)]
    if not dirs:
        print('No runs with obstacles.csv found.')
        return
    base = load_map()
    all_rows = []
    for d in dirs:
        summ, obstacles, path, dets, rows = evaluate_run(d)
        all_rows += rows
        plot_run(d, summ, obstacles, path, rows, base)
    with open(os.path.join(OUT, 'robustness_runs.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    plot_comparison(all_rows)
    keys = ['run', 'bt', 'outcome', 'total_time_s', 'recoveries', 'obstacle', 'detect_latency_s',
            'detect_range_m', 'min_clearance_m', 'recoveries_after']
    print(' | '.join(keys))
    for r in all_rows:
        print(' | '.join(str(r[k]) for k in keys))
    print('\nPer BT (runs):')
    runs = {r['run']: r for r in all_rows}
    for bt in sorted({r['bt'] for r in runs.values()}):
        rs = [r for r in runs.values() if r['bt'] == bt]
        ok = [r for r in rs if r['success']]
        lat = [r['detect_latency_s'] for r in all_rows if r['bt'] == bt and r['detect_latency_s'] is not None]
        print(f"  {bt}: n={len(rs)}, success {len(ok)}/{len(rs)}, "
              f"mean time (successful) {np.mean([r['total_time_s'] for r in ok]):.0f} s, " if ok else f"  {bt}: n={len(rs)}, success 0/{len(rs)}, ",
              end='')
        print(f"mean recoveries {np.mean([r['recoveries'] for r in rs]):.1f}, "
              f"mean detection latency {np.mean(lat):.2f} s" if lat else f"mean recoveries {np.mean([r['recoveries'] for r in rs]):.1f}")
    print(f'\nSaved to {OUT}')


if __name__ == '__main__':
    main()
