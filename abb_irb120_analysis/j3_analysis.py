"""
CT097-3-M-AR Lab - Analysis of the "J3" writing program (ABB IRB 120)

1. Positioning error: logged TCP position vs. the calculated target, split
   into an along-track component (direction of travel when the point was
   reached) and a cross-track component.
2. Forward kinematics: the logged joint angles are passed through the
   IRB 120 D-H model (Figure 1 frame assignment) and the resulting TCP
   pose is compared with the pose reported by the controller (CRobT).

Usage:  python j3_analysis.py <points.csv> [<points.csv> ...]
"""
import csv
import math
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Calculated targets (paper work object, mm) and direction of travel on arrival
# ---------------------------------------------------------------------------
def arc_pt(cx, cy, r, ang):
    return (cx + r * math.cos(math.radians(ang)), cy + r * math.sin(math.radians(ang)), 0.0)

def cw_tangent(ang):
    """Unit tangent of a clockwise arc at angle ang (deg)."""
    a = math.radians(ang)
    return (math.sin(a), -math.cos(a), 0.0)

def unit(v):
    n = math.sqrt(sum(c * c for c in v))
    return tuple(c / n for c in v)

GAP = 70.0
DOWN = (0.0, 0.0, -1.0)  # pen-down points are approached vertically
TARGETS = {
    "J1_StemTop":    ((30, 80, 0), DOWN),
    "J2_StemBottom": ((30, 15, 0), (0, -1, 0)),
    "J3_HookBottom": (arc_pt(15, 15, 15, -90), cw_tangent(-90)),
    "J4_HookTip":    (arc_pt(15, 15, 15, -180), cw_tangent(-180)),
    "J5_BarLeft":    ((10, 80, 0), DOWN),
    "J6_BarRight":   ((50, 80, 0), (1, 0, 0)),
    "N1_BarLeft":    ((GAP + 0, 80, 0), DOWN),
    "N2_BarRight":   ((GAP + 40, 80, 0), (1, 0, 0)),
    "N3_Junction":   ((GAP + 20, 50, 0), unit((-20, -30, 0))),
    "N4_BowlRight":  (arc_pt(GAP + 20, 25, 25, 0), cw_tangent(0)),
    "N5_BowlBottom": (arc_pt(GAP + 20, 25, 25, -90), cw_tangent(-90)),
    "N6_TailEnd":    (arc_pt(GAP + 20, 25, 25, -135), cw_tangent(-135)),
}

# ---------------------------------------------------------------------------
# IRB 120 standard D-H parameters: (theta offset deg, d mm, a mm, alpha deg)
# ---------------------------------------------------------------------------
DH = [
    (0,   290, 0,   -90),
    (-90, 0,   270, 0),
    (0,   0,   70,  -90),
    (0,   302, 0,   90),
    (0,   0,   0,   -90),
    (180, 72,  0,   0),
]
TOOL_Z = 120.0  # pen length along the flange Z axis (tPen)

def matmul(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(4)) for j in range(4)] for i in range(4)]

def dh_matrix(theta, d, a, alpha):
    t, al = math.radians(theta), math.radians(alpha)
    ct, st, ca, sa = math.cos(t), math.sin(t), math.cos(al), math.sin(al)
    return [[ct, -st * ca, st * sa, a * ct],
            [st, ct * ca, -ct * sa, a * st],
            [0, sa, ca, d],
            [0, 0, 0, 1]]

def forward_kinematics(joints):
    T = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    for q, (off, d, a, alpha) in zip(joints, DH):
        T = matmul(T, dh_matrix(q + off, d, a, alpha))
    tcp = tuple(T[i][3] + TOOL_Z * T[i][2] for i in range(3))
    return tcp, [row[:3] for row in T[:3]]

def rot_to_quat(R):
    """Rotation matrix -> quaternion [w, x, y, z] (ABB q1..q4 order)."""
    tr = R[0][0] + R[1][1] + R[2][2]
    if tr > 0:
        s = 2 * math.sqrt(tr + 1)
        return (s / 4, (R[2][1] - R[1][2]) / s, (R[0][2] - R[2][0]) / s, (R[1][0] - R[0][1]) / s)
    i = max(range(3), key=lambda k: R[k][k])
    j, k = (i + 1) % 3, (i + 2) % 3
    s = 2 * math.sqrt(1 + R[i][i] - R[j][j] - R[k][k])
    q = [0.0] * 4
    q[0] = (R[k][j] - R[j][k]) / s
    q[i + 1] = s / 4
    q[j + 1] = (R[j][i] + R[i][j]) / s
    q[k + 1] = (R[k][i] + R[i][k]) / s
    return tuple(q)

def quat_angle_deg(q1, q2):
    """Rotation angle between two orientations. Uses atan2 on the relative
    quaternion, which stays accurate for very small angles (acos does not)."""
    def norm(q):
        n = math.sqrt(sum(c * c for c in q))
        return tuple(c / n for c in q)
    w1, x1, y1, z1 = norm(q1)
    w2, x2, y2, z2 = norm(q2)
    # q_rel = conj(q1) * q2
    w = w1 * w2 + x1 * x2 + y1 * y2 + z1 * z2
    x = w1 * x2 - x1 * w2 - y1 * z2 + z1 * y2
    y = w1 * y2 + x1 * z2 - y1 * w2 - z1 * x2
    z = w1 * z2 - x1 * y2 + y1 * x2 - z1 * w2
    return math.degrees(2 * math.atan2(math.sqrt(x * x + y * y + z * z), abs(w)))

# ---------------------------------------------------------------------------
def analyse(path):
    rows = list(csv.DictReader(open(path, newline="")))
    err_rows, fk_rows = [], []
    for r in rows:
        name = r["Point"]
        target, travel = TARGETS[name]
        actual = (float(r["Xw"]), float(r["Yw"]), float(r["Zw"]))
        e = tuple(a - t for a, t in zip(actual, target))
        along = sum(ei * di for ei, di in zip(e, travel))  # < 0 means stopped short
        cross = math.sqrt(max(0.0, sum(ei * ei for ei in e) - along * along))
        err_rows.append((name, *target, *actual, math.dist(actual, target), along, cross))

        joints = [float(r[f"A{i}"]) for i in range(1, 7)]
        tcp_fk, R = forward_kinematics(joints)
        tcp_log = (float(r["Xb"]), float(r["Yb"]), float(r["Zb"]))
        q_fk = rot_to_quat(R)
        q_log = tuple(float(r[f"q{i}"]) for i in range(1, 5))
        fk_rows.append((name, *joints, *tcp_fk, *tcp_log,
                        math.dist(tcp_fk, tcp_log), quat_angle_deg(q_fk, q_log)))
    return err_rows, fk_rows

def main():
    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(exist_ok=True)
    for p in sys.argv[1:]:
        tag = Path(p).stem
        err_rows, fk_rows = analyse(p)

        print(f"\n=== {tag}: positioning error (paper frame, mm) ===")
        print(f"{'Point':15s} {'target x':>9s} {'target y':>9s} {'|e|':>7s} {'along':>7s} {'cross':>7s}")
        for n, tx, ty, tz, ax, ay, az, emag, al, cr in err_rows:
            print(f"{n:15s} {tx:9.3f} {ty:9.3f} {emag:7.3f} {al:7.3f} {cr:7.3f}")
        mags = [r[7] for r in err_rows]
        shorts = sum(1 for r in err_rows if r[8] < 0)
        print(f"max |e| = {max(mags):.3f} mm, mean |e| = {sum(mags) / len(mags):.3f} mm, "
              f"stopped short on {shorts}/{len(err_rows)} points")

        print(f"\n=== {tag}: forward kinematics vs controller ===")
        print(f"{'Point':15s} {'X_fk':>9s} {'Y_fk':>9s} {'Z_fk':>9s} {'dPos mm':>8s} {'dRot deg':>8s}")
        for row in fk_rows:
            n, x, y, z, dpos, drot = row[0], row[7], row[8], row[9], row[13], row[14]
            print(f"{n:15s} {x:9.3f} {y:9.3f} {z:9.3f} {dpos:8.4f} {drot:8.4f}")
        print(f"max position deviation = {max(r[13] for r in fk_rows):.4f} mm, "
              f"max orientation deviation = {max(r[14] for r in fk_rows):.4f} deg")

        with open(out_dir / f"{tag}_errors.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["Point", "Xt", "Yt", "Zt", "Xa", "Ya", "Za", "Error_mm", "AlongTrack_mm", "CrossTrack_mm"])
            w.writerows([[r[0]] + [round(v, 4) for v in r[1:]] for r in err_rows])
        with open(out_dir / f"{tag}_fk.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["Point", "A1", "A2", "A3", "A4", "A5", "A6", "X_fk", "Y_fk", "Z_fk",
                        "X_ctrl", "Y_ctrl", "Z_ctrl", "dPos_mm", "dRot_deg"])
            w.writerows([[r[0]] + [round(v, 4) for v in r[1:]] for r in fk_rows])
    print(f"\nResult tables written to {out_dir}")

if __name__ == "__main__":
    main()
