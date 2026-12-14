"""Generates the report figures from the logged RobotStudio data.

Usage:  python make_figures.py   (run from any folder)
"""
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle

import j3_analysis as A

LAB = Path(__file__).resolve().parent.parent
OUT = LAB / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "Times New Roman",
    "font.size": 10,
    "axes.titlesize": 10,
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})
INK = "#1f2933"
BLUE = "#2b6cb0"
ORANGE = "#dd6b20"
GREEN = "#2f855a"
GREY = "#8a96a3"
LIGHT = "#d9dee4"

RUNS = {
    "v100": LAB / "runs" / "J3_v100_fine_s0.0.csv",
    "v500": LAB / "runs" / "J3_v500_fine_s0.0.csv",
    "v1000": LAB / "runs" / "J3_v1000_fine_s0.0.csv",
    "v100 + 0.5 s settle": LAB / "runs" / "J3_v100_fine_s0.5.csv",
}
GAP = A.GAP


def arc_samples(c, r, a0, a1, n=120):
    return [(c[0] + r * math.cos(math.radians(a0 + (a1 - a0) * i / n)),
             c[1] + r * math.sin(math.radians(a0 + (a1 - a0) * i / n))) for i in range(n + 1)]


def line_samples(p, q):
    return [p, q]


# Pen-down strokes in the paper frame
STROKES = [
    line_samples((30, 80), (30, 15)) + arc_samples((15, 15), 15, 0, -180)[1:],
    line_samples((10, 80), (50, 80)),
    line_samples((GAP, 80), (GAP + 40, 80)) + [(GAP + 20, 50)] + arc_samples((GAP + 20, 25), 25, 90, -135)[1:],
]
PEN_UP = [((0, 15), (10, 80)), ((50, 80), (GAP, 80))]
LABEL_OFFSETS = {
    "J1": (-9, 3), "J2": (3, 2), "J3": (-2, -8), "J4": (-10, -1), "J5": (-4, 4), "J6": (1, 4),
    "N1": (-4, 4), "N2": (1, 4), "N3": (-9, 1), "N4": (2.5, 0), "N5": (-2, -8), "N6": (-11, -4),
}
CIRCLE_PTS = [A.arc_pt(15, 15, 15, -45), A.arc_pt(15, 15, 15, -135),
              A.arc_pt(GAP + 20, 25, 25, 45), A.arc_pt(GAP + 20, 25, 25, -45),
              A.arc_pt(GAP + 20, 25, 25, -112.5)]
CENTRES = [(15, 15), (GAP + 20, 25)]


def draw_letters(ax, colour=INK, lw=2.2, alpha=1.0):
    for s in STROKES:
        ax.plot([p[0] for p in s], [p[1] for p in s], color=colour, lw=lw, alpha=alpha,
                solid_capstyle="round", zorder=2)


def fig_planned_path():
    fig, ax = plt.subplots(figsize=(6.3, 4.6))
    draw_letters(ax)
    for a, b in PEN_UP:
        ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="->", color=GREY, lw=1, ls="--"), zorder=1)
    # stroke direction arrows
    for (x, y), (dx, dy) in [((30, 50), (0, -6)), ((15, 80), (6, 0)),
                             ((GAP + 25, 80), (6, 0)), ((GAP + 31, 66.5), (-3.3, -5))]:
        if dx or dy:
            ax.annotate("", xy=(x + dx, y + dy), xytext=(x, y),
                        arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=1.4), zorder=4)
    for name, ((x, y, _), _) in A.TARGETS.items():
        key = name.split("_")[0]
        ax.plot(x, y, "o", ms=6, color=BLUE, zorder=5)
        dx, dy = LABEL_OFFSETS[key]
        ax.text(x + dx, y + dy, key, fontsize=9, color=BLUE, fontweight="bold", zorder=6)
    for x, y, _ in CIRCLE_PTS:
        ax.plot(x, y, "o", ms=5, mfc="white", mec=GREEN, mew=1.4, zorder=5)
    for c in CENTRES:
        ax.plot(*c, "+", ms=9, color=GREEN, mew=1.5, zorder=5)
    ax.text(15, 15 + 2, "C(15, 15)\nr = 15", fontsize=8, color=GREEN, ha="center", va="bottom")
    ax.text(GAP + 20, 25 + 2, "C(90, 25)\nr = 25", fontsize=8, color=GREEN, ha="center", va="bottom")
    ax.plot([], [], "o", color=BLUE, label="Programmed target (stop point)")
    ax.plot([], [], "o", mfc="white", mec=GREEN, mew=1.4, label="MoveC circle point")
    ax.plot([], [], "+", color=GREEN, mew=1.5, label="Arc centre")
    ax.plot([], [], color=INK, lw=2.2, label="Pen down (drawn)")
    ax.plot([], [], color=GREY, lw=1, ls="--", label="Pen up (air move)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, frameon=False)
    ax.set_aspect("equal")
    ax.set_xlim(-14, 124)
    ax.set_ylim(-11, 92)
    ax.set_xlabel("x in wobjPaper (mm)")
    ax.set_ylabel("y in wobjPaper (mm)")
    ax.grid(color=LIGHT, lw=0.5)
    fig.savefig(OUT / "fig_planned_path.png")
    plt.close(fig)


def fig_error_bars():
    results = {k: A.analyse(p)[0] for k, p in RUNS.items()}
    names = [r[0].split("_")[0] for r in results["v100"]]
    colours = [BLUE, ORANGE, GREEN, INK]
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    w = 0.2
    for i, (k, rows) in enumerate(results.items()):
        xs = [j + (i - 1.5) * w for j in range(len(rows))]
        ax.bar(xs, [r[7] for r in rows], width=w, color=colours[i], label=k, zorder=2)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names)
    ax.set_ylabel("Position error |e| (mm)")
    ax.set_xlabel("Target point")
    ax.set_ylim(0, 0.5)
    ax.grid(axis="y", color=LIGHT, lw=0.5, zorder=0)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.12), frameon=False)
    for j, n in enumerate(names):
        if n in ("J1", "J5", "N1"):
            ax.annotate("pen-down", (j, 0.43), ha="center", fontsize=7.5, color=GREY)
    ax.text(len(names) - 0.5, 0.47, "v100 + 0.5 s settle: 0.000 mm at every point",
            ha="right", fontsize=8, color=INK)
    fig.savefig(OUT / "fig_error_bars.png")
    plt.close(fig)


def fig_error_vectors():
    rows = A.analyse(RUNS["v100"])[0]
    scale = 100
    fig, ax = plt.subplots(figsize=(6.3, 4.4))
    draw_letters(ax, colour=GREY, lw=1.6, alpha=0.6)
    for n, tx, ty, tz, axx, ayy, azz, emag, al, cr in rows:
        key = n.split("_")[0]
        ax.plot(tx, ty, "o", ms=4, color=INK, zorder=4)
        if abs(azz - tz) > 0.1:  # pen-down points: error is vertical (above the paper)
            ax.plot(tx, ty, "o", ms=13, mfc="none", mec=ORANGE, mew=1.5, zorder=4)
            dx = {"J5": -14, "J1": 1, "N1": -6}[key]
            ax.text(tx + dx, ty + 6, f"{key}: +{azz:.2f} mm (Z)", fontsize=7.5, color=ORANGE)
        else:
            ax.annotate("", xy=(tx + (axx - tx) * scale, ty + (ayy - ty) * scale), xytext=(tx, ty),
                        arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.4), zorder=5)
            lx, ly = (-16, 2) if key == "N6" else (2, -5)
            ax.text(tx + lx, ty + ly, f"{key}: {emag:.2f}", fontsize=7.5, color=BLUE)
    ax.plot([], [], color=BLUE, lw=1.4, label=f"In-plane error vector (×{scale})")
    ax.plot([], [], "o", ms=9, mfc="none", mec=ORANGE, mew=1.5, label="Vertical error at pen-down point")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, frameon=False)
    ax.set_aspect("equal")
    ax.set_xlim(-16, 128)
    ax.set_ylim(-21, 95)
    ax.set_xlabel("x in wobjPaper (mm)")
    ax.set_ylabel("y in wobjPaper (mm)")
    ax.grid(color=LIGHT, lw=0.5)
    fig.savefig(OUT / "fig_error_vectors.png")
    plt.close(fig)


def fig_cycle_time():
    times = {}
    with open(LAB / "runs" / "J3_runs.csv", newline="") as f:
        for tag, t in csv.reader(f):
            times[tag] = float(t)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.5, 2.9), gridspec_kw={"width_ratios": [1, 1.25]})
    sp = [("v100", "v100_fine_s0.0"), ("v500", "v500_fine_s0.0"), ("v1000", "v1000_fine_s0.0")]
    b = a1.bar([s[0] for s in sp], [times[s[1]] for s in sp], color=BLUE, width=0.55, zorder=2)
    a1.bar_label(b, fmt="%.2f s", fontsize=8)
    a1.set_title("(a) Drawing speed (zone = fine)")
    zn = [("fine", "v100_fine_s0.0"), ("z1", "v100_z1_s0.0"), ("z10", "v100_z10_s0.0"), ("z20", "v100_z20_s0.0")]
    b = a2.bar([z[0] for z in zn], [times[z[1]] for z in zn], color=ORANGE, width=0.55, zorder=2)
    a2.bar_label(b, fmt="%.2f s", fontsize=8)
    a2.set_title("(b) Zone data (speed = v100)")
    for a in (a1, a2):
        a.set_ylabel("Drawing time (s)")
        a.set_ylim(0, 7.6)
        a.grid(axis="y", color=LIGHT, lw=0.5, zorder=0)
    fig.tight_layout()
    fig.savefig(OUT / "fig_cycle_time.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Flowchart (ISO 5807 symbols)
# ---------------------------------------------------------------------------
def _box(ax, x, y, text, kind="process", w=3.2, h=0.62):
    style = dict(fc="white", ec=INK, lw=1.1, zorder=2)
    if kind == "terminal":
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.31", **style))
    elif kind == "decision":
        ax.add_patch(Polygon([(x, y + h * 0.85), (x + w / 2, y), (x, y - h * 0.85), (x - w / 2, y)], **style))
    elif kind == "io":
        s = 0.22
        ax.add_patch(Polygon([(x - w / 2 + s, y + h / 2), (x + w / 2 + s, y + h / 2),
                              (x + w / 2 - s, y - h / 2), (x - w / 2 - s, y - h / 2)], **style))
    elif kind == "sub":
        ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, **style))
        for dx in (0.16, w - 0.16):
            ax.plot([x - w / 2 + dx] * 2, [y - h / 2, y + h / 2], color=INK, lw=1.1, zorder=3)
    else:
        ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, **style))
    ax.text(x, y, text, ha="center", va="center", fontsize=8, zorder=4, linespacing=1.15)


def _arrow(ax, p, q, text=None, tpos=None):
    ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.9), zorder=1)
    if text:
        ax.text(*(tpos or ((p[0] + q[0]) / 2 + 0.1, (p[1] + q[1]) / 2)), text, fontsize=7.5)


def fig_flowchart():
    fig, ax = plt.subplots(figsize=(6.6, 8.4))
    ax.set_xlim(-0.2, 9.95)
    ax.set_ylim(2.2, 13.1)
    ax.axis("off")

    def chain(x, items):
        for y, t, k, *w in items:
            _box(ax, x, y, t, k, w=w[0] if w else 3.2)

    def vlink(x, y1, k1, y2, k2, label=None):
        top = y1 - (0.53 if k1 == "decision" else 0.31)
        bot = y2 + (0.53 if k2 == "decision" else 0.31)
        _arrow(ax, (x, top), (x, bot), label, (x + 0.1, (top + bot) / 2))

    # (a) main routine
    X = 2.0
    m = [
        (12.6, "Start (PROC main)", "terminal"),
        (11.75, "ConfJ\\Off, ConfL\\Off;\nSetDO doPenDown, 0", "process"),
        (10.9, "MoveAbsJ jHome\n(pen vertical, above paper)", "process"),
        (9.85, "zDraw = fine\nAND bLogOn", "decision"),
        (8.75, "Open log CSV, write header", "io"),
        (7.9, "Reset and start clock", "process"),
        (7.05, "DrawJ pO\n(strokes 1 and 2)", "sub"),
        (6.2, "Draw3 Pt(pO, GAP, 0)\n(stroke 3)", "sub"),
        (5.35, "Stop clock;\nclose log CSV if open", "process"),
        (4.5, "Append settings and\ndrawing time to J3_runs.csv", "io"),
        (3.65, "TPWrite drawing time;\nMoveAbsJ jHome", "process"),
        (2.8, "End", "terminal"),
    ]
    chain(X, m)
    for a, b in zip(m[:-1], m[1:]):
        vlink(X, a[0], a[2], b[0], b[2], "Yes" if a[2] == "decision" else None)
    ax.plot([X + 1.6, X + 1.95, X + 1.95], [9.85, 9.85, 7.9], color=INK, lw=0.9)
    _arrow(ax, (X + 1.95, 7.9), (X + 1.6, 7.9))
    ax.text(X + 1.62, 9.95, "No", fontsize=7.5)
    ax.text(X, 2.25, "(a) Main routine", ha="center", fontsize=9, fontweight="bold")

    # (b) stroke routine used by DrawJ and Draw3
    X2 = 6.9
    s = [
        (12.6, "Start of stroke", "terminal"),
        (11.75, "PenDown: MoveJ to point\n20 mm above first target", "process"),
        (10.9, "MoveL onto paper (fine);\nSetDO doPenDown, 1; LogPoint", "process"),
        (9.6, "Next segment\nstraight", "decision"),
    ]
    chain(X2, s)
    for a, b in zip(s[:-1], s[1:]):
        vlink(X2, a[0], a[2], b[0], b[2])
    for side, text, label in ((-1, "MoveL to end\npoint (zDraw)", "Yes"), (1, "MoveC via circle\npoint to end point", "No")):
        bx = X2 + side * 1.75
        _box(ax, bx, 8.35, text, "process", w=1.9)
        ax.plot([X2 + side * 1.6, bx], [9.6, 9.6], color=INK, lw=0.9)
        _arrow(ax, (bx, 9.6), (bx, 8.66))
        ax.text(X2 + side * 1.62 + (-0.42 if side < 0 else 0.05), 9.7, label, fontsize=7.5)
        _arrow(ax, (bx, 8.04), (X2 + side * 0.6, 7.51))
    _box(ax, X2, 7.2, "LogPoint (end point):\nCRobT, CJointT → CSV", "sub")
    _box(ax, X2, 6.05, "More segments\nin stroke", "decision")
    vlink(X2, 7.2, "sub", 6.05, "decision")
    # "Yes" loops back to the segment decision
    ax.plot([X2 + 1.6, X2 + 2.85, X2 + 2.85], [6.05, 6.05, 10.35], color=INK, lw=0.9)
    _arrow(ax, (X2 + 2.85, 10.35), (X2 + 0.03, 10.35))
    ax.text(X2 + 1.65, 6.15, "Yes", fontsize=7.5)
    _box(ax, X2, 4.75, "PenUp: SetDO doPenDown, 0;\nMoveL 20 mm up (fine)", "process")
    vlink(X2, 6.05, "decision", 4.75, "process", "No")
    _box(ax, X2, 3.9, "Return", "terminal")
    vlink(X2, 4.75, "process", 3.9, "terminal")
    ax.text(X2, 2.25, "(b) Stroke routine (DrawJ, Draw3)", ha="center", fontsize=9, fontweight="bold")
    fig.savefig(OUT / "fig_flowchart.png")
    plt.close(fig)


if __name__ == "__main__":
    fig_planned_path()
    fig_error_bars()
    fig_error_vectors()
    fig_cycle_time()
    fig_flowchart()
    print("Figures written to", OUT)
