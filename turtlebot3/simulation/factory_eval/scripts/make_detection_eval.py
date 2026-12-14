#!/usr/bin/env python3
"""Evaluates logged LiDAR detections against the ground-truth objects in factory.world.

Each detection is labelled with the class of the nearest real object (within 0.4 m of its
centroid, using the collision shapes at scan height and the world's <state> poses), else 'none'.
Outputs per mission: fig_detection_confusion.png, fig_detections_map.png, detection_metrics.json.
Usage: make_detection_eval.py [results_dir]
"""
import csv
import glob
import json
import math
import os
import sys
import xml.etree.ElementTree as ET

import cv2
import matplotlib
import numpy as np
import yaml

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

RES = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else '~/factory_ws/results/navigation')
WORLD = os.path.expanduser('~/factory_ws/src/factory_world/worlds/factory.world')
MODELS = os.path.expanduser('~/factory_ws/src/factory_world/models')
NAV = os.path.expanduser('~/factory_ws/src/factory_nav')
SCAN_Z, MATCH = 0.17, 0.4
CLASSES = ['rack', 'pillar', 'barrel', 'box', 'structure', 'none']
PRED_MAP = {'rack': 'rack', 'post': 'rack', 'pillar': 'pillar', 'barrel': 'barrel', 'box': 'box',
            'structure': 'structure'}
COLORS = {'rack': 'tab:orange', 'pillar': 'tab:purple', 'barrel': 'tab:red', 'box': 'tab:blue',
          'structure': 'tab:gray', 'post': 'gold'}


def gt_class(name):
    n = name.lower()
    for key, cls in (('rack', 'rack'), ('pillar', 'pillar'), ('barrel', 'barrel'),
                     ('wall', 'structure'), ('assembly', 'structure')):
        if key in n:
            return cls
    return 'box'


def pose_of(el):
    p = el.find('pose')
    v = [float(x) for x in p.text.split()] if p is not None and p.text else [0.0] * 6
    return v[0], v[1], v[2], v[5]


def compose(a, b):
    c, s = math.cos(a[3]), math.sin(a[3])
    return a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], a[2] + b[2], a[3] + b[3]


def gt_objects():
    world = ET.parse(WORLD).getroot().find('world')
    state = {}
    st = world.find('state')
    if st is not None:
        for m in st.findall('model'):
            state[m.get('name')] = (pose_of(m), {ln.get('name'): pose_of(ln) for ln in m.findall('link')})
    items = [(m.get('name'), m, pose_of(m)) for m in world.findall('model')]
    for inc in world.findall('include'):
        mname = inc.findtext('uri', '').replace('model://', '')
        sdf = os.path.join(MODELS, mname, 'model.sdf')
        if os.path.exists(sdf):
            m = ET.parse(sdf).getroot().find('model')
            items.append((inc.findtext('name') or mname, m, pose_of(inc) if inc.find('pose') is not None
                          else pose_of(m)))
    objs = []
    for name, m, default in items:
        if name in ('ground_plane', 'burger', 'overhead_camera'):
            continue
        mpose, links = state.get(name, (default, None))
        shapes = []
        for link in m.findall('link'):
            lp = links[link.get('name')] if links and link.get('name') in links else compose(mpose, pose_of(link))
            for col in link.findall('collision'):
                cp = compose(lp, pose_of(col))
                g = col.find('geometry')
                if g.find('box') is not None:
                    sx, sy, sz = [float(v) for v in g.find('box/size').text.split()]
                    if cp[2] - sz / 2 <= SCAN_Z <= cp[2] + sz / 2:
                        shapes.append(('box', cp, sx, sy))
                elif g.find('cylinder') is not None:
                    r, ln = float(g.find('cylinder/radius').text), float(g.find('cylinder/length').text)
                    if cp[2] - ln / 2 <= SCAN_Z <= cp[2] + ln / 2:
                        shapes.append(('cyl', cp, r, r))
        if shapes:
            objs.append({'name': name, 'cls': gt_class(name), 'shapes': shapes})
    return objs


def dist_to(obj, x, y):
    best = 1e9
    for kind, (px, py, _, yaw), a, b in obj['shapes']:
        if kind == 'cyl':
            d = max(math.hypot(x - px, y - py) - a, 0.0)
        else:
            c, s = math.cos(-yaw), math.sin(-yaw)
            lx, ly = c * (x - px) - s * (y - py), s * (x - px) + c * (y - py)
            d = math.hypot(max(abs(lx) - a / 2, 0.0), max(abs(ly) - b / 2, 0.0))
        best = min(best, d)
    return best


def main():
    objs = gt_objects()
    print(f'{len(objs)} ground-truth objects:',
          {c: sum(o['cls'] == c for o in objs) for c in CLASSES[:-1]})
    meta = yaml.safe_load(open(os.path.join(NAV, 'maps', 'factory_nav_map.yaml')))
    img = cv2.imread(os.path.join(NAV, 'maps', meta['image']), cv2.IMREAD_GRAYSCALE)
    r, (ox, oy) = meta['resolution'], meta['origin'][:2]
    extent = [ox, ox + img.shape[1] * r, oy, oy + img.shape[0] * r]

    for csv_path in sorted(glob.glob(os.path.join(RES, '*', 'detections.csv'))):
        run = os.path.dirname(csv_path)
        rows = list(csv.DictReader(open(csv_path)))
        if not rows:
            continue
        cm = np.zeros((len(CLASSES), len(CLASSES)), int)
        false_new = mapped_total = 0
        frags = sum(rw['cls'] == 'fragment' for rw in rows)
        unmapped = sum(rw['status'] == 'unmapped' for rw in rows)
        for row in rows:
            if row['cls'] == 'fragment':
                continue
            x, y = float(row['cx']), float(row['cy'])
            d, o = min(((dist_to(o, x, y), o) for o in objs), key=lambda t: t[0])
            gt = o['cls'] if d < MATCH else 'none'
            pred = PRED_MAP.get(row['cls'], 'box')
            cm[CLASSES.index(gt), CLASSES.index(pred)] += 1
            if gt != 'none':
                mapped_total += 1
                false_new += row['status'] in ('new', 'moving')
        n = cm.sum()
        valid = cm[:-1, :-1]
        metrics = {'detections': int(n),
                   'accuracy_on_real_objects': round(float(np.trace(valid) / max(valid.sum(), 1)), 3),
                   'unmatched_detections_pct': round(100.0 * cm[-1].sum() / max(n, 1), 2),
                   'false_new_alarm_pct': round(100.0 * false_new / max(mapped_total, 1), 2),
                   'fragment_pct': round(100.0 * frags / max(len(rows), 1), 2),
                   'unmapped_pct': round(100.0 * unmapped / max(len(rows), 1), 2),
                   'proc_ms_mean': round(float(np.mean([float(rw['proc_ms']) for rw in rows])), 2),
                   'per_class': {}}
        for i, c in enumerate(CLASSES[:-1]):
            tp = cm[i, i]
            metrics['per_class'][c] = {'precision': round(float(tp / max(cm[:, i].sum(), 1)), 3),
                                       'recall': round(float(tp / max(cm[i, :].sum(), 1)), 3),
                                       'support': int(cm[i, :].sum())}
        json.dump(metrics, open(os.path.join(run, 'detection_metrics.json'), 'w'), indent=2)

        norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        fig, ax = plt.subplots(figsize=(7.5, 6.5))
        ax.imshow(norm, cmap='Blues', vmin=0, vmax=1)
        for i in range(len(CLASSES)):
            for j in range(len(CLASSES)):
                if cm[i, j]:
                    ax.text(j, i, f'{norm[i, j]:.2f}\n({cm[i, j]})', ha='center', va='center', fontsize=8,
                            color='white' if norm[i, j] > 0.5 else 'black')
        ax.set_xticks(range(len(CLASSES)))
        ax.set_xticklabels(CLASSES)
        ax.set_yticks(range(len(CLASSES)))
        ax.set_yticklabels(CLASSES)
        ax.set_xlabel('Predicted class (detector)')
        ax.set_ylabel('True class (nearest ground-truth object)')
        ax.set_title(f"LiDAR detection confusion matrix - accuracy {metrics['accuracy_on_real_objects']:.2f}",
                     fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(run, 'fig_detection_confusion.png'), dpi=200)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(12, 8))
        ax.imshow(img, cmap='gray', extent=extent, origin='upper', vmin=0, vmax=255)
        step = max(1, len(rows) // 4000)
        for cls, col in COLORS.items():
            pts = [(float(rw['cx']), float(rw['cy'])) for rw in rows[::step] if rw['cls'] == cls]
            if pts:
                pts = np.array(pts)
                ax.scatter(pts[:, 0], pts[:, 1], s=4, color=col, label=cls)
        new = np.array([(float(rw['cx']), float(rw['cy'])) for rw in rows if rw['status'] in ('new', 'moving')])
        if len(new):
            ax.scatter(new[:, 0], new[:, 1], s=14, facecolors='none', edgecolors='magenta', label='flagged NEW')
        ax.set_title('Detected object centroids by class over the mission', fontsize=10)
        ax.set_aspect('equal')
        ax.legend(loc='lower right', fontsize=8, markerscale=3)
        fig.tight_layout()
        fig.savefig(os.path.join(run, 'fig_detections_map.png'), dpi=200)
        plt.close(fig)
        print(f"{os.path.basename(run)}: {json.dumps({k: v for k, v in metrics.items() if k != 'per_class'})}")
        for c, m in metrics['per_class'].items():
            print(f"   {c:10s} precision {m['precision']:.2f}  recall {m['recall']:.2f}  (n={m['support']})")


if __name__ == '__main__':
    main()
