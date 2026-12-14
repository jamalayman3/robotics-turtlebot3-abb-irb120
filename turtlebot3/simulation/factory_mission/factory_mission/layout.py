"""Factory layout in the factory frame (= navigation map frame), shared by mission, boxes and GUI."""
import math

START = (-14.0, 0.0, 0.0)                     # loading yard, west of entrance E2
RACK_X = {'1': -5.0, '2': -1.0}               # rack columns
RACK_Y = {'A': 5.0, 'B': 2.5, 'C': 0.0, 'D': -2.5, 'E': -5.0}   # rack rows
SHELF_Z = {1: 0.3, 2: 0.8, 3: 1.3}            # shelf heights [m] (shelf board centre)
SHELF_THICKNESS = 0.03
BOX_SIZE = (0.3, 0.3, 0.25)                   # cargo box [m]
ENTRANCE_Y = {'E1': 5.0, 'E2': 0.0, 'E3': -5.0}  # west wall, x = -12
EXIT_Y = {'X1': 3.0, 'X2': -1.0, 'X3': -5.0}     # east wall, x = +12
DROPOFF = (9.0, 3.9, math.pi / 2)             # robot pose in front of the assembly unit
UNIT_TOP_Z = 1.5                              # assembly unit height
DELIVERY_Y, DELIVERY_X0, DELIVERY_DX = 5.35, 7.0, 0.45   # delivered boxes along the unit's front edge
PICK_OFFSET = 0.9                             # Nav2 stops this far south of the rack centre
LEG_LINE = 0.275                              # front legs are this far south of the rack centre
ALIGN_STANDOFF = 0.45                         # aligner stops this far from the front-leg line


def racks():
    return [r + c for r in RACK_Y for c in RACK_X]


def parse_order(text):
    """'B2:3,A1:1' -> [('B2', 3), ('A1', 1)]"""
    out = []
    for item in text.replace(' ', '').split(','):
        if ':' in item:
            rack, shelf = item.split(':')
            out.append((rack.upper(), int(shelf)))
    return out


def box_name(rack, shelf):
    return f'box_{rack.upper()}_L{int(shelf)}'


def box_shelf_pose(rack, shelf):
    row, col = rack[0].upper(), rack[1]
    return (RACK_X[col], RACK_Y[row], SHELF_Z[int(shelf)] + SHELF_THICKNESS / 2 + BOX_SIZE[2] / 2)


def delivery_pose(k):
    row, col = divmod(k, 10)
    return (DELIVERY_X0 + DELIVERY_DX * col, DELIVERY_Y + 0.4 * row, UNIT_TOP_Z + BOX_SIZE[2] / 2)


def entrance_gate(entrance):
    return (-11.0, ENTRANCE_Y[entrance], 0.0)


def rack_pick_pose(rack):
    row, col = rack[0].upper(), rack[1]
    return (RACK_X[col], RACK_Y[row] - PICK_OFFSET, math.pi / 2)


def rack_aligned_pose(rack):
    row, col = rack[0].upper(), rack[1]
    return (RACK_X[col], RACK_Y[row] - LEG_LINE - ALIGN_STANDOFF, math.pi / 2)


def goto(name, pose, free_yaw=False):
    return {'name': name, 'type': 'goto', 'pose': pose, 'free_yaw': free_yaw}


def wait(name, seconds):
    return {'name': name, 'type': 'wait', 'seconds': seconds}


def build_mission(order, entrance, exit_, pick_time=5.0, drop_time=5.0, start=START, align=True, boxes=True,
                  carried=0, from_yard=True, return_only=False):
    """order: list of (rack, shelf) in visiting order. Batch picking: collect all, then deliver.
    carried: boxes already on the robot (delivered too). from_yard: enter through the chosen entrance
    (robot in the west loading yard); otherwise drive straight to the first rack from where it is.
    return_only: just drive back to the start."""
    home = goto('Return to start', (start[0], start[1], math.pi), free_yaw=True)   # finish facing the arrival direction
    if return_only:
        return [home]
    ey, xy = ENTRANCE_Y[entrance], EXIT_Y[exit_]
    steps = []
    if from_yard:
        outside = (-13.5, ey, 0.0)
        if math.hypot(outside[0] - start[0], outside[1] - start[1]) > 1.0:
            steps.append(goto(f'Approach entrance {entrance}', outside, free_yaw=True))
        steps.append(goto(f'Enter via {entrance}', entrance_gate(entrance), free_yaw=True))
    for rack, shelf in order:
        steps.append(goto(f'Go to rack {rack}', rack_pick_pose(rack)))
        if align:
            steps.append({'name': f'Align at rack {rack}', 'type': 'align', 'rack': rack})
        if boxes:
            steps.append({'name': f'Pick box from {rack} shelf {shelf}', 'type': 'box', 'action': 'pick',
                          'rack': rack, 'shelf': shelf, 'seconds': pick_time})
        else:
            steps.append(wait(f'Pick-up at rack {rack}', pick_time))
    n = (len(order) + carried) if boxes else (1 if order else 0)
    if n:
        steps.append(goto('Go to drop-off', DROPOFF))
        for k in range(n):
            name = 'Place box on assembly unit' if n == 1 else f'Place box {k + 1}/{n} on assembly unit'
            if boxes:
                steps.append({'name': name, 'type': 'box', 'action': 'place',
                              'seconds': drop_time if k == 0 else 2.0})
            else:
                steps.append(wait('Drop-off at assembly unit', drop_time))
    steps += [goto(f'Exit gate {exit_}', (11.0, xy, 0.0), free_yaw=True),
              goto(f'Leave via {exit_}', (13.5, xy, 0.0), free_yaw=True), home]
    return steps
