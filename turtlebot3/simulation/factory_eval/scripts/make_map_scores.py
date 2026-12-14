#!/usr/bin/env python3
"""Scores SLAM maps against a ground-truth map built from the Gazebo world file.

Ground truth: every collision shape in factory.world (and included models)
that intersects the LiDAR scan plane (z = 0.17 m), rasterised at 5 cm.
Observable edges: ground-truth edge cells facing the reachable floor
(cells >= 0.25 m from obstacles, inside the hall, connected to home).

Metrics (tolerance 0.10 m), computed raw (map frame, minus the known
per-SLAM offset) and aligned (after ICP best fit, whose shift is the drift):
  precision  - share of mapped occupied cells lying on a real edge
  recall     - share of observable real edge cells that were mapped
  IoU        - TP / (TP + FP + FN)
  wall error - mean distance of mapped occupied cells to the nearest real edge
  coverage   - share of the reachable floor that is known in the map
Usage: make_map_scores.py [results_dir] [world_file]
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
from scipy import ndimage
from scipy.spatial import cKDTree

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

RES_DIR = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else '~/factory_ws/results/mapping')
WORLD = os.path.expanduser(sys.argv[2] if len(sys.argv) > 2 else
                           '~/factory_ws/src/factory_world/worlds/factory.world')
MODELS = os.path.join(os.path.dirname(os.path.dirname(WORLD)), 'models')
FIG = os.path.join(RES_DIR, 'figures')

RES = 0.05
XMIN, YMIN, W, H = -13.0, -9.0, 520, 360
SCAN_Z = 0.17
TAU = 0.10
CLEARANCE = 0.25
HALL = (-11.9, 11.9, -7.9, 7.9)
HOME = (-10.5, 0.0)
SKIP = ('ground_plane', 'burger', 'turtlebot', 'overhead_camera')
LABELS = {'slam_toolbox': 'SLAM Toolbox (scan matching)',
          'slam_toolbox_odom': 'SLAM Toolbox (odometry-based)',
          'cartographer': 'Cartographer'}


# ---------- ground truth ----------
def pose_of(el):
    p = el.find('pose')
    v = [float(x) for x in p.text.split()] if p is not None and p.text else [0.0] * 6
    return v[0], v[1], v[2], v[5]


def compose(a, b):
    ax, ay, az, ayaw = a
    bx, by, bz, byaw = b
    c, s = math.cos(ayaw), math.sin(ayaw)
    return ax + c * bx - s * by, ay + s * bx + c * by, az + bz, ayaw + byaw


def state_poses(world):
    """Final poses saved in the world's <state> section (link poses are in the world frame)."""
    st = {}
    state = world.find('state')
    if state is not None:
        for m in state.findall('model'):
            st[m.get('name')] = (pose_of(m), {ln.get('name'): pose_of(ln) for ln in m.findall('link')})
    return st


def model_shapes(model_el, mpose, shapes, links_world=None):
    for link in model_el.findall('link'):
        if links_world and link.get('name') in links_world:
            lp = links_world[link.get('name')]
        else:
            lp = compose(mpose, pose_of(link))
        for col in link.findall('collision'):
            cp = compose(lp, pose_of(col))
            geom = col.find('geometry')
            box, cyl = geom.find('box'), geom.find('cylinder')
            if box is not None:
                sx, sy, sz = [float(v) for v in box.find('size').text.split()]
                if cp[2] - sz / 2 <= SCAN_Z <= cp[2] + sz / 2:
                    shapes.append(('box', cp, sx, sy))
            elif cyl is not None:
                r, length = float(cyl.find('radius').text), float(cyl.find('length').text)
                if cp[2] - length / 2 <= SCAN_Z <= cp[2] + length / 2:
                    shapes.append(('cyl', cp, r, r))


def world_shapes():
    world = ET.parse(WORLD).getroot().find('world')
    st = state_poses(world)
    shapes = []
    for m in world.findall('model'):
        name = m.get('name', '')
        if any(k in name for k in SKIP):
            continue
        mpose, links = st.get(name, (pose_of(m), None))
        model_shapes(m, mpose, shapes, links)
    for inc in world.findall('include'):
        uri = inc.findtext('uri', '')
        model_name = uri.replace('model://', '')
        inst = inc.findtext('name') or model_name
        if any(k in inst for k in SKIP) or any(k in model_name for k in SKIP):
            continue
        sdf = os.path.join(MODELS, model_name, 'model.sdf')
        if not os.path.exists(sdf):
            print(f'  warning: model file not found for {uri}')
            continue
        m = ET.parse(sdf).getroot().find('model')
        default = pose_of(inc) if inc.find('pose') is not None else pose_of(m)
        mpose, links = st.get(inst, (default, None))
        model_shapes(m, mpose, shapes, links)
    print(f'  {len(shapes)} collision shapes at scan height ({len(st)} models with saved state poses)')
    return shapes


def to_px(x, y):
    return (x - XMIN) / RES, (H - (y - YMIN) / RES)


def rasterise(shapes):
    occ = np.zeros((H, W), np.uint8)
    for kind, (x, y, _, yaw), a, b in shapes:
        if kind == 'box':
            c, s = math.cos(yaw), math.sin(yaw)
            pts = []
            for dx, dy in ((a / 2, b / 2), (-a / 2, b / 2), (-a / 2, -b / 2), (a / 2, -b / 2)):
                pts.append(to_px(x + c * dx - s * dy, y + s * dx + c * dy))
            cv2.fillPoly(occ, [np.round(np.array(pts) * 8).astype(np.int32)], 1, cv2.LINE_8, shift=3)
        else:
            cx, cy = to_px(x, y)
            cv2.circle(occ, (int(round(cx * 8)), int(round(cy * 8))), int(round(a / RES * 8)), 1, -1,
                       cv2.LINE_8, shift=3)
    return occ.astype(bool)


def dist_to(mask):
    return cv2.distanceTransform(np.where(mask, 0, 1).astype(np.uint8), cv2.DIST_L2, 5) * RES


def build_ground_truth():
    occ = rasterise(world_shapes())
    edge = occ & ~ndimage.binary_erosion(occ, np.ones((3, 3)))
    cols = (np.arange(W) + 0.5) * RES + XMIN
    rows_y = YMIN + (H - np.arange(H) - 0.5) * RES
    X, Y = np.meshgrid(cols, rows_y)
    hall = (X > HALL[0]) & (X < HALL[1]) & (Y > HALL[2]) & (Y < HALL[3])
    free_ok = (dist_to(occ) > CLEARANCE) & hall
    labels, _ = ndimage.label(free_ok)
    hc, hr = to_px(*HOME)
    reach = labels == labels[int(hr), int(hc)]
    obs_edge = edge & (dist_to(reach) <= CLEARANCE + TAU)
    return occ, edge, obs_edge, reach


# ---------- SLAM maps ----------
def load_map(run_dir):
    meta = yaml.safe_load(open(os.path.join(run_dir, 'map.yaml')))
    img = cv2.imread(os.path.join(run_dir, meta['image']), cv2.IMREAD_GRAYSCALE)
    r, (ox, oy) = meta['resolution'], meta['origin'][:2]
    h = img.shape[0]

    def xy(mask):
        rr, cc = np.nonzero(mask)
        return np.column_stack([ox + (cc + 0.5) * r, oy + (h - rr - 0.5) * r])
    return xy(img < 50), xy(img != 205)


def apply(T, pts):
    th, tx, ty = T
    c, s = math.cos(th), math.sin(th)
    return np.column_stack([c * pts[:, 0] - s * pts[:, 1] + tx, s * pts[:, 0] + c * pts[:, 1] + ty])


def to_idx(pts):
    cc = np.floor((pts[:, 0] - XMIN) / RES).astype(int)
    rr = H - 1 - np.floor((pts[:, 1] - YMIN) / RES).astype(int)
    ok = (cc >= 0) & (cc < W) & (rr >= 0) & (rr < H)
    return rr, cc, ok


def icp(src, dst, T0, iters=40):
    tree = cKDTree(dst)
    T = list(T0)
    for i in range(iters):
        cur = apply(T, src)
        d, j = tree.query(cur)
        thr = 0.5 if i < 20 else 0.2
        m = d < thr
        if m.sum() < 20:
            break
        a, b = cur[m], dst[j[m]]
        ca, cb = a.mean(0), b.mean(0)
        U, _, Vt = np.linalg.svd((a - ca).T @ (b - cb))
        R = (U @ Vt).T
        if np.linalg.det(R) < 0:
            Vt[1] *= -1
            R = (U @ Vt).T
        dth = math.atan2(R[1, 0], R[0, 0])
        t = cb - R @ ca
        th, tx, ty = T
        c, s = math.cos(dth), math.sin(dth)
        T = [th + dth, c * tx - s * ty + t[0], s * tx + c * ty + t[1]]
        if abs(dth) < 1e-5 and np.hypot(*t) < 1e-4:
            break
    return T


def score(occ_xy, known_xy, T, gt):
    occ, edge, obs_edge, reach = gt
    d_edge = dist_to(edge)
    p = apply(T, occ_xy)
    rr, cc, ok = to_idx(p)
    d = np.full(len(p), 1.0)
    d[ok] = np.minimum(d_edge[rr[ok], cc[ok]], 1.0)
    tp = d <= TAU
    slam = np.zeros((H, W), bool)
    slam[rr[ok], cc[ok]] = True
    matched = obs_edge & (dist_to(slam) <= TAU)
    fn = obs_edge & ~matched
    kr, kc, kok = to_idx(apply(T, known_xy))
    known = np.zeros((H, W), bool)
    known[kr[kok], kc[kok]] = True
    known = ndimage.binary_dilation(known, np.ones((3, 3)))
    n_tp, n_fp, n_fn = int(tp.sum()), int((~tp).sum()), int(fn.sum())
    metrics = {
        'precision': n_tp / max(len(p), 1),
        'recall': int(matched.sum()) / max(int(obs_edge.sum()), 1),
        'iou': n_tp / max(n_tp + n_fp + n_fn, 1),
        'wall_error_cm': float(np.mean(d) * 100),
        'coverage': int((reach & known).sum()) / max(int(reach.sum()), 1),
    }
    return metrics, (rr[ok], cc[ok], tp[ok], fn)


def error_figure(path, title, draw, gt):
    occ, edge, obs_edge, reach = gt
    rr, cc, tp, fn = draw
    img = np.ones((H, W, 3))
    img[reach] = (0.95, 0.95, 0.95)
    img[edge] = (0.7, 0.7, 0.7)
    img[fn] = (0.15, 0.35, 0.95)
    img[rr[tp], cc[tp]] = (0.1, 0.65, 0.2)
    img[rr[~tp], cc[~tp]] = (0.9, 0.15, 0.15)
    fig, ax = plt.subplots(figsize=(11, 7.5))
    ax.imshow(img, extent=[XMIN, XMIN + W * RES, YMIN, YMIN + H * RES], origin='upper')
    ax.set_title(title, fontsize=10)
    ax.set_xlabel('x [m] (factory frame)')
    ax.set_ylabel('y [m]')
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=(0.1, 0.65, 0.2), label='Mapped, correct'),
                       Patch(color=(0.9, 0.15, 0.15), label='Mapped, false'),
                       Patch(color=(0.15, 0.35, 0.95), label='Real edge, missed'),
                       Patch(color=(0.7, 0.7, 0.7), label='Real edge (ground truth)')],
              loc='lower right', fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    os.makedirs(FIG, exist_ok=True)
    print(f'Ground truth from {WORLD}')
    gt = build_ground_truth()
    occ, edge, obs_edge, reach = gt
    fig, ax = plt.subplots(figsize=(11, 7.5))
    img = np.ones((H, W, 3))
    img[reach] = (0.85, 0.95, 0.85)
    img[occ] = (0.0, 0.0, 0.0)
    img[obs_edge] = (0.15, 0.35, 0.95)
    ax.imshow(img, extent=[XMIN, XMIN + W * RES, YMIN, YMIN + H * RES], origin='upper')
    ax.plot(*HOME, 'r*', ms=12, label='Home')
    ax.set_title('Ground truth at LiDAR height (0.17 m): obstacles (black), observable edges (blue), '
                 'reachable floor (green)', fontsize=9)
    ax.legend(loc='lower right')
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'fig_ground_truth.png'), dpi=200)
    plt.close(fig)
    print(f'  {int(occ.sum())} occupied cells, {int(obs_edge.sum())} observable edge cells, '
          f'{reach.sum() * RES * RES:.1f} m2 reachable floor')

    dst = np.column_stack(np.nonzero(edge))
    dst = np.column_stack([XMIN + (dst[:, 1] + 0.5) * RES, YMIN + (H - dst[:, 0] - 0.5) * RES])
    rows = []
    for summ in sorted(glob.glob(os.path.join(RES_DIR, '*', 'summary.json'))):
        run_dir = os.path.dirname(summ)
        if not os.path.exists(os.path.join(run_dir, 'map.yaml')):
            continue
        s = json.load(open(summ))
        off = float(s.get('offset_x', 0.0))
        occ_xy, known_xy = load_map(run_dir)
        T_raw = [0.0, -off, 0.0]
        T_al = icp(occ_xy, dst, T_raw)
        m_raw, draw = score(occ_xy, known_xy, T_raw, gt)
        m_al, _ = score(occ_xy, known_xy, T_al, gt)
        drift = {'drift_x_m': T_al[1] - T_raw[1], 'drift_y_m': T_al[2] - T_raw[2],
                 'drift_rot_deg': math.degrees(T_al[0])}
        label = LABELS.get(s['slam'], s['slam'])
        error_figure(os.path.join(run_dir, 'fig_map_error.png'),
                     f"{label} - {s['run_name']}: precision {m_raw['precision']:.2f}, "
                     f"recall {m_raw['recall']:.2f}, IoU {m_raw['iou']:.2f}, "
                     f"wall error {m_raw['wall_error_cm']:.1f} cm, coverage {m_raw['coverage']:.2f}",
                     draw, gt)
        row = {'run': os.path.basename(run_dir), 'slam': s['slam']}
        row.update({f'raw_{k}': round(v, 4) for k, v in m_raw.items()})
        row.update({f'aligned_{k}': round(v, 4) for k, v in m_al.items()})
        row.update({k: round(v, 3) for k, v in drift.items()})
        json.dump(row, open(os.path.join(run_dir, 'map_score.json'), 'w'), indent=2)
        rows.append(row)
        print(f"  {row['run']}: raw P={m_raw['precision']:.2f} R={m_raw['recall']:.2f} "
              f"IoU={m_raw['iou']:.2f} err={m_raw['wall_error_cm']:.1f}cm cov={m_raw['coverage']:.2f} | "
              f"aligned IoU={m_al['iou']:.2f} | drift ({drift['drift_x_m']:.2f}, "
              f"{drift['drift_y_m']:.2f}) m, {drift['drift_rot_deg']:.2f} deg")
    if not rows:
        print('No completed runs with maps found.')
        return
    with open(os.path.join(FIG, 'map_scores.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    slams = [k for k in LABELS if any(r['slam'] == k for r in rows)]
    metrics = ['precision', 'recall', 'iou', 'wall_error_cm', 'coverage']
    titles = ['Precision', 'Recall', 'IoU', 'Wall error [cm]', 'Coverage']
    fig, axes = plt.subplots(1, 5, figsize=(18, 4.5))
    x = np.arange(len(slams))
    for ax, m, t in zip(axes, metrics, titles):
        for k, (mode, colr) in enumerate((('raw', 'tab:blue'), ('aligned', 'tab:orange'))):
            vals = [[r[f'{mode}_{m}'] for r in rows if r['slam'] == sl] for sl in slams]
            ax.bar(x + (k - 0.5) * 0.38, [np.mean(v) for v in vals], 0.38,
                   yerr=[np.std(v) for v in vals], capsize=3, color=colr, label=mode)
        ax.set_xticks(x)
        ax.set_xticklabels([LABELS[sl].replace(' (', '\n(') for sl in slams], fontsize=7)
        ax.set_title(t)
    axes[0].legend(fontsize=8)
    fig.suptitle('Map quality vs ground truth (raw = map frame, aligned = after best-fit ICP)')
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'fig_map_quality.png'), dpi=200)
    plt.close(fig)
    print(f'Saved map_scores.csv, fig_map_quality.png and fig_ground_truth.png in {FIG}')


if __name__ == '__main__':
    main()
