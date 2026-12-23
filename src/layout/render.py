"""Escher rendering: markers, cofactor stubs, orthogonal routing, labels
(layout_algorithm.md S5 and S7).

This module owns everything between "primary metabolites have coordinates" and
"a file Escher will open". It also fixes the v1 schema defects: Escher accepts
only `metabolite`, `multimarker` and `midmarker` node types, a reaction is a
marker chain rather than a node, and arrowheads are derived from *signed*
stoichiometry, which v1 discarded.
"""

import json
import math
import zlib
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Callable, Mapping, Optional

from . import compound, heads, identity, textmetrics
from .compound import strip_compartment

# NEVER_PRIMARY and SUPPRESSED are read as compound.X at call time, not
# imported by name. A name import binds the set this module saw at import:
# a caller that rebinds compound.NEVER_PRIMARY for one map changed the
# main-pair choice (compound reads its own global) but not this module,
# which went on demoting the same nodes to stubs.

# All distances are Escher canvas pixels.
# Cofactor distance from the reaction axis. At 160 a fan reached the lines of
# the reactions beside it: of the crossings on the twelve maps compared with
# Escher's hand-drawn ones, six in ten had a cofactor curve on one side. At 120
# the six single-drawing maps among them lose a sixth of their crossings
# (122 -> 102) with no text collision gained. 110 loses a quarter, but sets
# PDH's CoA under malic enzyme's NADH curve on e_coli_core, and from there
# down more labels have to shrink to fit (21 at 160, 31 at 120, 33 at 110).
STUB_RADIUS = 120.0
MARKER_OFFSET = 36.0       # multimarker distance from the midmarker
STUB_SPREAD = math.radians(24.0)
STUB_ANGLE = math.radians(72.0)     # mostly perpendicular: stubs must not crowd the axis
STUB_LEAD = 0.45           # least share of a stub's span its curve runs along the axis
PARALLEL_GAP = 150.0       # lateral offset between opposed reactions
LANE_GAP = 110.0           # between the lanes of reactions joining one metabolite pair
LANE_FAN = 60.0            # how much further along its axis each inner lane steps out
LABEL_DX = 24.0
LABEL_DY = -12.0


def _unit(dx, dy):
    length = math.hypot(dx, dy)
    if length < 1e-9:
        return 0.0, -1.0, 0.0
    return dx / length, dy / length, length


def _rotate(vx, vy, angle):
    c, s = math.cos(angle), math.sin(angle)
    return vx * c - vy * s, vx * s + vy * c


def _orthogonal_path(p0, p1):
    """Vertical-horizontal-vertical route; a single segment when x already
    matches, which is the case for every backbone edge Brandes-Koepf aligned."""
    (x0, y0), (x1, y1) = p0, p1
    if abs(x0 - x1) < 1.0:
        return [(x0, y0), (x1, y1)]
    if abs(y0 - y1) < 1.0:
        return [(x0, y0), (x1, y1)]
    ym = (y0 + y1) / 2.0
    return [(x0, y0), (x0, ym), (x1, ym), (x1, y1)]


def _offset_channel(path, shift):
    """Re-route a path down a parallel channel `shift` to one side.

    Used for opposed reaction pairs. It stays orthogonal: nudging the midpoint
    sideways and drawing three straight-line legs, which is the obvious thing
    to do, produces two diagonals and breaks the one property the whole layered
    pass exists to deliver.
    """
    start, end = path[0], path[-1]
    dx, dy = end[0] - start[0], end[1] - start[1]

    if abs(dy) >= abs(dx):
        inset = min(70.0, abs(dy) / 4.0) if dy else 70.0
        y_a = start[1] + math.copysign(inset, dy or 1.0)
        y_b = end[1] - math.copysign(inset, dy or 1.0)
        lane = start[0] + shift
        return [start, (start[0], y_a), (lane, y_a), (lane, y_b), (end[0], y_b), end]

    inset = min(70.0, abs(dx) / 4.0) if dx else 70.0
    x_a = start[0] + math.copysign(inset, dx or 1.0)
    x_b = end[0] - math.copysign(inset, dx or 1.0)
    lane = start[1] + shift
    return [start, (x_a, start[1]), (x_a, lane), (x_b, lane), (x_b, end[1]), end]


def _arc_controls(start, end, centre):
    """Cubic controls approximating the circular arc start -> end about centre.

    Standard circular-arc-to-Bezier: controls sit on the tangents at each end,
    at distance 4/3 * tan(theta/4) * r.
    """
    ax, ay = start[0] - centre[0], start[1] - centre[1]
    bx, by = end[0] - centre[0], end[1] - centre[1]
    radius = (math.hypot(ax, ay) + math.hypot(bx, by)) / 2.0
    if radius < 1e-6:
        return None, None

    theta = math.atan2(ax * by - ay * bx, ax * bx + ay * by)
    if abs(theta) < 1e-6:
        return None, None
    k = 4.0 / 3.0 * math.tan(theta / 4.0)

    return ({"x": start[0] - k * ay, "y": start[1] + k * ax},
            {"x": end[0] + k * by, "y": end[1] - k * bx})


def _arc_points(start, end, centre, along=0.0):
    """Marker positions and local tangent on the circular arc start -> end."""
    cx, cy = centre
    r0 = math.hypot(start[0] - cx, start[1] - cy)
    r1 = math.hypot(end[0] - cx, end[1] - cy)
    radius = (r0 + r1) / 2.0
    if radius < 1e-6:
        return None

    a0 = math.atan2(start[1] - cy, start[0] - cx)
    a1 = math.atan2(end[1] - cy, end[0] - cx)
    sweep = (a1 - a0 + math.pi) % (2.0 * math.pi) - math.pi
    if abs(sweep) < 1e-6:
        return None

    span = abs(sweep) * radius
    shift = max(-0.25, min(0.25, along / span)) if span > 1e-6 else 0.0
    delta = min(MARKER_OFFSET / span, 0.2) if span > 1e-6 else 0.1

    def at(t):
        angle = a0 + sweep * t
        return (cx + radius * math.cos(angle), cy + radius * math.sin(angle))

    def tangent(t):
        angle = a0 + sweep * t
        sign = 1.0 if sweep > 0 else -1.0
        return (-math.sin(angle) * sign, math.cos(angle) * sign)

    mid_t = 0.5 + shift
    return at(mid_t - delta), at(mid_t), at(mid_t + delta), tangent(mid_t)


def _bow_centre(start, end, sagitta):
    """Centre of the circle through `start` and `end` whose arc bulges
    `sagitta` units to the left of start -> end (negative: to the right)."""
    ux, uy, length = _unit(end[0] - start[0], end[1] - start[1])
    if length < 1e-6 or abs(sagitta) < 1e-6:
        return None
    nx, ny = -uy, ux
    radius = (length * length / 4.0 + sagitta * sagitta) / (2.0 * abs(sagitta))
    mx, my = (start[0] + end[0]) / 2.0, (start[1] + end[1]) / 2.0
    back = sagitta - math.copysign(radius, sagitta)
    return (mx + nx * back, my + ny * back)


def _signed_sagitta(start, end, centre):
    """How far the arc about `centre` from start to end bulges left of the chord."""
    ux, uy, length = _unit(end[0] - start[0], end[1] - start[1])
    nx, ny = -uy, ux
    mx, my = (start[0] + end[0]) / 2.0, (start[1] + end[1]) / 2.0
    radius = (math.hypot(start[0] - centre[0], start[1] - centre[1])
              + math.hypot(end[0] - centre[0], end[1] - centre[1])) / 2.0
    towards = (mx - centre[0]) * nx + (my - centre[1]) * ny
    # The short arc lies on the side of the chord away from the centre.
    return math.copysign(radius - abs(towards), towards) if towards else radius


def _offset_polyline(path, shift, rank=0):
    """The orthogonal polyline `path` moved `shift` units to its left.

    Its two ends stay on the metabolites they join, so every lane needs a
    step sideways into its track, and no two steps may share a line. The
    outermost lane on each side (`rank` 0) -- every lane when two or three
    reactions join the pair, by far the common case -- steps out at a right
    angle at the metabolite. Inner lanes fan out diagonally, each `LANE_FAN`
    further along than the lane outside it, so their angles all differ.

    Fanning every lane out diagonally kept lanes apart but cost a fifth of the
    maps their orthogonality; following the axis before stepping out kept it
    orthogonal but put both inner lanes on the same stretch of axis.
    """
    normals, units, lengths = [], [], []
    for i in range(len(path) - 1):
        ux, uy, length = _unit(path[i + 1][0] - path[i][0], path[i + 1][1] - path[i][1])
        normals.append((-uy, ux))
        units.append((ux, uy))
        lengths.append(length)

    def stepped(point, unit, normal, inset, sign):
        # The outermost lane steps out at a right angle at the metabolite.
        # An inner lane cannot do the same without running along its outer
        # neighbour's step, and cannot follow the axis first either: the
        # inner lane on the other side would follow the same stretch of axis.
        # So inner lanes, which only exist with four or more reactions between
        # one pair, fan out at their own angle instead.
        lane = (point[0] + sign * unit[0] * inset + shift * normal[0],
                point[1] + sign * unit[1] * inset + shift * normal[1])
        return [lane]

    head_inset = min(rank * LANE_FAN, lengths[0] / 3.0)
    tail_inset = min(rank * LANE_FAN, lengths[-1] / 3.0)
    out = [path[0]] + stepped(path[0], units[0], normals[0], head_inset, 1.0)
    for i in range(1, len(path) - 1):
        n1, n2 = normals[i - 1], normals[i]
        if abs(n1[0] - n2[0]) < 1e-6 and abs(n1[1] - n2[1]) < 1e-6:
            continue
        out.append((path[i][0] + shift * (n1[0] + n2[0]), path[i][1] + shift * (n1[1] + n2[1])))
    out += list(reversed(stepped(path[-1], units[-1], normals[-1], tail_inset, -1.0)))
    out.append(path[-1])
    return out


def _route_polyline(points):
    """Orthogonalise a routed polyline leg by leg, dropping repeated points."""
    out = []
    for i in range(len(points) - 1):
        for point in _orthogonal_path(points[i], points[i + 1]):
            if not out or math.hypot(point[0] - out[-1][0], point[1] - out[-1][1]) > 1.0:
                out.append(point)
    return out or list(points)


def _walk(path, distance):
    """Point and local direction at `distance` along a polyline."""
    remaining = distance
    for i in range(len(path) - 1):
        (x0, y0), (x1, y1) = path[i], path[i + 1]
        ux, uy, length = _unit(x1 - x0, y1 - y0)
        if remaining <= length or i == len(path) - 2:
            t = max(0.0, min(length, remaining))
            return (x0 + ux * t, y0 + uy * t), (ux, uy)
        remaining -= length
    return path[-1], (0.0, 1.0)


def _path_length(path):
    return sum(math.hypot(path[i + 1][0] - path[i][0], path[i + 1][1] - path[i][1])
               for i in range(len(path) - 1))


class EscherBuilder:
    def __init__(self, author="AutoLayout"):
        self.nodes = {}
        self.reactions = {}
        self.text_labels = {}
        self.author = author
        self._counter = 0

    def _new_id(self):
        self._counter += 1
        return str(self._counter)

    def add_metabolite(self, bigg_id, name, x, y, primary=True):
        node_id = self._new_id()
        self.nodes[node_id] = {
            "node_type": "metabolite",
            "x": float(x),
            "y": float(y),
            "bigg_id": bigg_id,
            "name": name or bigg_id,
            "label_x": float(x) + LABEL_DX,
            "label_y": float(y) + LABEL_DY,
            "node_is_primary": bool(primary),
        }
        return node_id

    def add_marker(self, kind, x, y):
        node_id = self._new_id()
        self.nodes[node_id] = {"node_type": kind, "x": float(x), "y": float(y)}
        return node_id

    def to_escher(self, map_name, description, canvas):
        return [
            {
                "map_name": map_name,
                "map_id": map_name.replace(" ", "_"),
                "map_description": description,
                "homepage": "https://escher.github.io",
                "schema": "https://escher.github.io/escher/jsonschema/1-0-0#",
            },
            {
                "reactions": self.reactions,
                "nodes": self.nodes,
                "text_labels": self.text_labels,
                "canvas": canvas,
            },
        ]


STUB_CLASH = 3             # what a cofactor set down on something costs, in neighbours
STUB_ROOM = 60.0           # a node this close to where a cofactor would go is under it
LEG_ROOM = 45.0            # likewise a leg of the reaction's own route


def _stub_clashes(anchor, stub, direction, forward, occupied, path, big=False, margin=0.0):
    """How many things a cofactor placed at `stub` would be drawn on.

    Three kinds: a node already there, a leg of the reaction's own route, and
    either end of the reaction lying under the curve that reaches the stub.
    `big` is a side product that is a main compound elsewhere on the map and
    will be drawn at full size (`_unify_primary`), so needs that much more room.
    """
    extra = margin + (PRIMARY_RADIUS - SECONDARY_RADIUS if big else 0.0)
    clashes = sum(1 for ox, oy in occupied
                  if (ox - stub[0]) ** 2 + (oy - stub[1]) ** 2 < (STUB_ROOM + extra) ** 2)
    if len(path) >= 2:
        if _point_to_polyline(stub[0], stub[1], path)[0] < LEG_ROOM + extra:
            clashes += 1
        clashes += _curve_through_ends(anchor, stub, direction, forward, path, margin)
    return clashes


def _curve_through_ends(anchor, stub, direction, forward, path, margin=0.0):
    """How many of the reaction's two ends the curve to `stub` is drawn through."""
    if len(path) < 2:
        return 0
    b1, b2 = _bezier_to_stub(anchor, stub, direction, forward)
    curve = _segment_points({"x": anchor[0], "y": anchor[1]},
                            {"x": stub[0], "y": stub[1]}, {"b1": b1, "b2": b2})
    return sum(1 for end in (path[0], path[-1])
               if min(math.hypot(x - end[0], y - end[1]) for x, y in curve)
               < PRIMARY_RADIUS + 6.0 + margin)


def _cofactor_side(axis_point, direction, occupied):
    """Put the cofactor fan on the emptier side of the reaction axis.

    Curated maps keep cofactors on a consistent side so the eye can ignore
    them; the only reason to flip is a neighbour already sitting there.
    """
    scores = _side_crowding(axis_point, direction, occupied)
    return 1 if scores[1] <= scores[-1] else -1


def _side_crowding(axis_point, direction, occupied):
    """{side: nodes already near where that side's cofactors would go}."""
    px, py = -direction[1], direction[0]
    scores = {}
    for side in (1, -1):
        probe = (axis_point[0] + side * px * STUB_RADIUS,
                 axis_point[1] + side * py * STUB_RADIUS)
        scores[side] = sum(
            1 for ox, oy in occupied
            if (ox - probe[0]) ** 2 + (oy - probe[1]) ** 2 < (1.4 * STUB_RADIUS) ** 2
        )
    return scores


DEPARTURE_MARGIN = 18.0    # extra room a fan must have to leave the usual arrangement


def _upright_angle(count):
    """The steepest a fan of `count` stands without leaning back over the arrow."""
    return max(STUB_ANGLE, math.pi / 2.0 - (count - 1) * STUB_SPREAD / 2.0)


def _fan_layout(axis_point, direction, occupied, fans, path):
    """[(side, angle)] for the substrate fan and the product fan of one reaction.

    The convention -- both fans on the emptier bank, leaning outwards at
    `STUB_ANGLE` so a cofactor pair reads as one curved arrow -- is kept
    wherever it fits. Emptiness is judged at one probe beside the midmarker,
    though, which knows nothing of where the route goes next, and a reaction
    drawn as a short run between two corners had its cofactors set down on the
    very legs it leaves by, or on the metabolite it ends at, with the curve to
    them drawn through that node: NADH on pyruvate for lactate dehydrogenase,
    NAD through acetaldehyde for ACALD. So the bank is first chosen with
    those clashes counted (`_stub_clashes`, each worth `STUB_CLASH` loose
    neighbours), and where neither bank holds an outward-leaning fan two
    departures are allowed, only if they clear everything: the fans stand
    square to the axis, which keeps them inside the run, or they take
    opposite banks, each on the outside of its own corner.

    `fans` is [(marker point, [big?] per cofactor, forward)].
    """
    if not any(bigs for _, bigs, _ in fans):
        return [(1, STUB_ANGLE)] * len(fans)
    crowding = _side_crowding(axis_point, direction, occupied)

    def clashes(sides, upright, margin=0.0):
        total, placed = 0, []
        for (anchor, bigs, forward), side in zip(fans, sides):
            angle = _upright_angle(len(bigs)) if upright else STUB_ANGLE
            stubs = _stub_positions(anchor, direction, side, len(bigs), forward, angle)
            total += sum(_stub_clashes(anchor, stub, direction, forward, occupied, path,
                                       big, margin)
                         for stub, big in zip(stubs, bigs))
            placed.append((side, angle))
        return total, placed

    # The convention: one bank, leaning out. The emptier one, unless the
    # other has fewer cofactors actually drawn on something.
    usual = []
    for side in (1, -1):
        count, placed = clashes((side, side), False)
        usual.append((crowding[side] + STUB_CLASH * count, count, placed))
    usual.sort(key=lambda option: option[0])        # stable: side 1 on a tie
    if usual[0][1] == 0:
        return usual[0][2]

    # A departure has to clear everything, and with room to spare: one that
    # only just fits is pushed back onto a line by `_separate_nodes`, and the
    # reaction has then lost the convention and kept the clash.
    both = all(bigs for _, bigs, _ in fans)
    for sides, upright in (((1, 1), True), ((-1, -1), True),
                           ((1, -1), False), ((-1, 1), False),
                           ((1, -1), True), ((-1, 1), True)):
        if sides[0] != sides[1] and not both:
            continue
        count, placed = clashes(sides, upright, DEPARTURE_MARGIN)
        if count == 0:
            return placed
    return usual[0][2]


def _stub_positions(anchor, direction, side, count, forward, angle=STUB_ANGLE):
    """Fan `count` cofactors off one multimarker, all on the same side."""
    if count == 0:
        return []
    ux, uy = direction
    # The perpendicular must come from the *unflipped* axis: deriving it after
    # negating the direction flips the side too, which would scatter ATP and
    # ADP onto opposite banks instead of pairing them into the curved double
    # arrow every curated map uses.
    px, py = -uy, ux
    if not forward:
        ux, uy = -ux, -uy
    base_x = ux * math.cos(angle) + side * px * math.sin(angle)
    base_y = uy * math.cos(angle) + side * py * math.sin(angle)

    out = []
    for j in range(count):
        offset = (j - (count - 1) / 2.0) * STUB_SPREAD
        dx, dy = _rotate(base_x, base_y, offset)
        out.append((anchor[0] + dx * STUB_RADIUS, anchor[1] + dy * STUB_RADIUS))
    return out


# --------------------------------------------------------------------------
# reactions that need a box of their own
# --------------------------------------------------------------------------

RACK_MIN = 3               # reactions between one pair from which they are racked
FAN_LIMIT = 6              # cofactors on one side the ordinary fan has room for
BOX_LANE = 120.0           # width of a lane that carries no cofactor
BOX_FAN = 230.0            # ... and of one that does: its fan, and their labels
RUNG_PITCH = 64.0          # between the rungs of a ladder
RUNG_REACH = 110.0         # how far a rung stands off the axis
RUNG_RISE = 40.0           # ... and how far it leans away from the midmarker
LADDER_HALF = 235.0        # half a ladder's width, labels included


def _fan_reach(count):
    """Extent of `count` cofactors along the reaction axis, from the midmarker."""
    if not count:
        return MARKER_OFFSET + 24.0
    if count > FAN_LIMIT:
        return MARKER_OFFSET + ((count + 1) // 2 - 1) * RUNG_PITCH + RUNG_RISE + 40.0
    steepest = max(0.0, STUB_ANGLE - (count - 1) * STUB_SPREAD / 2.0)
    return MARKER_OFFSET + STUB_RADIUS * math.cos(steepest) + 30.0


def edge_box(cgraph, u, v):
    """The room the reactions joining `u` and `v` need, or None for the usual.

    The layered pass knows metabolites, not what is drawn between them. That
    is harmless for one reaction with a few cofactors, and was not for two
    cases. Thirty antiporters between one pair were bowed into lanes 110 apart
    across whatever stood beside them, each lane's cofactors reaching over the
    next; three such maps of iCHOv1 held 45% of all crossings on 204 maps. And
    a biomass reaction's fifty precursors, fanned at 24 degrees on one circle,
    wrapped round it three times. Both now get a box the layered pass places
    like a node. Lanes in it do not reach into each other, and a fan past
    `FAN_LIMIT` becomes a ladder: rungs to the left and right of the axis,
    parallel to one another, so that no number of cofactors can cross.

    Returns (width, height, {rid: (lane x from the box centre, reach of the
    substrates along the axis, reach of the products)}).
    """
    canonical = (u, v) if str(u) <= str(v) else (v, u)
    rids = []
    for a, b in (canonical, canonical[::-1]):
        if cgraph.D.has_edge(a, b):
            rids.extend(r for r in cgraph.D.edges[a, b]["rxns"]
                        if r not in rids and r in cgraph.reactions)
    fans = {}
    for r in rids:
        rec = cgraph.reactions[r]
        fans[r] = tuple(map(len, compound.drawn_sides(
            rec.stoichiometry, rec.consumed, rec.produced)))
    largest = max((max(f) for f in fans.values()), default=0)
    if largest <= FAN_LIMIT and (len(rids) < RACK_MIN or not largest):
        return None

    lanes, cursor, height = {}, 0.0, 0.0
    for rid in rids:
        consumed, produced = fans[rid]
        if max(consumed, produced) > FAN_LIMIT:
            left = right = LADDER_HALF
        elif consumed or produced:
            left, right = 40.0, BOX_FAN - 40.0
        else:
            left = right = BOX_LANE / 2.0
        reaches = _fan_reach(consumed), _fan_reach(produced)
        lanes[rid] = (cursor + left,) + reaches
        cursor += left + right
        height = max(height, sum(reaches))
    return cursor, height, {r: (lane[0] - cursor / 2.0,) + lane[1:]
                            for r, lane in lanes.items()}


def _bezier_to_stub(anchor, stub, direction, forward):
    """Cubic control points for an arc that leaves the axis tangentially.

    Modelled as a quadratic whose control point sits straight back along the
    reaction axis, then raised to a cubic -- that is the shape Escher itself
    draws for cofactor pairs, and it reads as "this leaves the arrow" rather
    than as another backbone edge.

    The control point sits level with the stub (or `STUB_LEAD` of the span out,
    for a stub almost square to the axis), so the curve turns off the axis at
    the marker and arrives at the cofactor without doubling back. It used to
    sit 0.85 of the span out, which is further along the axis than the
    metabolite the reaction ends on: the curve rode the backbone into that
    node and hooked back, so NAD and Pi were drawn leaving glyceraldehyde
    3-phosphate rather than joining GAPD, and the second product of a split
    (aldolase's G3P) left DHAP instead of the reaction.
    """
    ux, uy = direction
    if not forward:
        ux, uy = -ux, -uy
    span = math.hypot(stub[0] - anchor[0], stub[1] - anchor[1])
    level = (stub[0] - anchor[0]) * ux + (stub[1] - anchor[1]) * uy
    reach = min(max(level, STUB_LEAD * span), 0.85 * span)
    qx = anchor[0] + ux * reach
    qy = anchor[1] + uy * reach
    b1 = {"x": anchor[0] + (2.0 / 3.0) * (qx - anchor[0]),
          "y": anchor[1] + (2.0 / 3.0) * (qy - anchor[1])}
    b2 = {"x": stub[0] + (2.0 / 3.0) * (qx - stub[0]),
          "y": stub[1] + (2.0 / 3.0) * (qy - stub[1])}
    return b1, b2


def _draw_all(cgraph, pos, routes, rings=(), author="AutoLayout"):
    """Every metabolite and reaction in place, before anything is tidied."""
    builder = EscherBuilder(author=author)
    metabolite_nodes = {}
    occupied = [pos[n] for n in pos]

    # Sorted, not in `pos` order. Node ids come from a counter, so they follow
    # insertion order, and `pos` inherits its order from the layered pass --
    # which passes through a set somewhere upstream and therefore varies with
    # PYTHONHASHSEED between processes. The drawing was identical either way
    # (same coordinates, same pairs, same metrics) but the emitted JSON was not
    # byte-identical across runs, which is weaker than the determinism this
    # project claims. Sorting here pins the numbering wherever the upstream
    # order came from.
    for met_id, (x, y) in sorted(pos.items()):
        info = cgraph.metabolites.get(met_id, {})
        node_id = builder.add_metabolite(
            met_id, info.get("name", met_id), x, y, primary=True
        )
        # Placed by the layered pass, which already guaranteed its separation.
        builder.nodes[node_id]["_anchored"] = True
        metabolite_nodes[met_id] = node_id

    # Ring members say which ring they are on. A ring's middle is empty by
    # design -- a curated TCA cycle is a circle with nothing inside -- and
    # `metrics.blank_space` reads this to count that middle as drawing rather
    # than as a hole in the page. Outside the Escher schema, like label_text.
    for index, ring in enumerate(rings):
        for met_id in ring:
            if met_id in metabolite_nodes:
                builder.nodes[metabolite_nodes[met_id]]["ring"] = f"ring{index}"

    for rid, rec in cgraph.reactions.items():
        sub, prod = rec.main_sub, rec.main_prod
        if sub not in pos and prod not in pos:
            continue
        _draw_reaction(builder, cgraph, rec, pos, metabolite_nodes, occupied,
                       routes.get(rid))
    return builder


def draft(cgraph, pos, routes):
    """The body of a map as first drawn, without tidying or labels: what
    `engine` compares candidate placements on, at a fortieth of the time."""
    builder = _draw_all(cgraph, pos, routes)
    return {"nodes": builder.nodes, "reactions": builder.reactions}


def _prune_bends(builder):
    """Remove the bends of a route that do not bend it.

    A bend on the spot of its neighbour, or on the straight line between the
    two beside it. Nudging makes them: it shifts a run by putting a bend at
    each end, and a run shifted back and forth over several passes collected
    up to nineteen on one spot. The first marker on either side of a
    midmarker stays, being where the cofactors join.
    """
    nodes = builder.nodes
    for reaction in builder.reactions.values():
        segments = reaction["segments"]
        incident = {}
        for sid, segment in segments.items():
            for end in (segment["from_node_id"], segment["to_node_id"]):
                incident.setdefault(end, []).append(sid)
        for bend in list(incident):
            if nodes[bend]["node_type"] != "multimarker" or len(incident[bend]) != 2:
                continue
            into, onward = incident[bend]
            if segments[into]["to_node_id"] != bend:
                into, onward = onward, into
            first, second = segments[into], segments[onward]
            if (first["to_node_id"] != bend or second["from_node_id"] != bend
                    or first["b1"] or first["b2"] or second["b1"] or second["b2"]):
                continue
            a, c = first["from_node_id"], second["to_node_id"]
            if "midmarker" in (nodes[a]["node_type"], nodes[c]["node_type"]) or a == c:
                continue
            p, q, s = ((nodes[n]["x"], nodes[n]["y"]) for n in (a, bend, c))
            before = (q[0] - p[0], q[1] - p[1])
            after = (s[0] - q[0], s[1] - q[1])
            l1, l2 = math.hypot(*before), math.hypot(*after)
            straight = (l1 < 1.0 or l2 < 1.0
                        or (abs(before[0] * after[1] - before[1] * after[0]) < 1e-3 * l1 * l2
                            and before[0] * after[0] + before[1] * after[1] > 0))
            if not straight:
                continue
            first["to_node_id"] = c
            del segments[onward]
            incident[c] = [into if sid == onward else sid for sid in incident[c]]
            del incident[bend]
            del nodes[bend]


def build_escher_map(cgraph, pos, map_name, author="AutoLayout", description="",
                     routes=None, rings=(), label_options=None):
    with globals()["label_options"](label_options):
        return _build_escher_map(cgraph, pos, map_name, author, description,
                                 routes, rings)


def _build_escher_map(cgraph, pos, map_name, author="AutoLayout", description="",
                      routes=None, rings=()):
    """Turn primary-metabolite coordinates into a complete Escher map.

    `routes` maps a reaction id to {"points": [...], "orthogonal": bool}: the
    polyline the layered pass computed for that edge, so multi-layer edges
    follow their dummy chain instead of cutting across intervening rows, and
    ring arcs stay as straight chords instead of being turned into staircases.
    """
    builder = _draw_all(cgraph, pos, routes or {}, rings, author)

    _nudge_overlaps(builder)
    _slide_markers(builder)
    _unify_primary(builder)
    _enforce_secondary(builder)
    _separate_nodes(builder)
    # Again, now that every node is final. Separation moves cofactor stubs,
    # and promoted duplicates, onto lines the first pass had already cleared;
    # over four models this second pass takes edges through unrelated
    # metabolites from 41 to 37 per thousand reactions, through unrelated
    # cofactors from 61 to 49.
    _nudge_overlaps(builder)
    _part_corners(builder)
    _slide_markers(builder)
    _uncross_runs(builder)
    _lead_out(builder)
    _prune_bends(builder)
    # Freed by the cofactors that moved, a run may find a better track, and the
    # cofactors after it.
    _reseat_fans(builder)
    _uncross_runs(builder)
    _reseat_fans(builder)
    _prune_bends(builder)
    apply_display_labels(builder)
    _place_labels(builder)
    canvas = _canvas(builder)
    _title(builder, canvas, map_name)
    _attribution(builder, canvas, author)
    canvas = _canvas(builder)          # title and credit need room too
    for node in builder.nodes.values():
        node.pop("_anchored", None)
    return builder.to_escher(map_name, description or f"Generated by {author}", canvas)


NUDGE = 30.0               # spacing between edges pulled off a shared line
NUDGE_PASSES = 8
NODE_CLEARANCE = 14.0      # gap kept between an edge and an unrelated node
CORNER_GAP = 12.0          # unrelated routes may not turn on one spot
CORNER_SHIFTS = (14.0, -14.0, 20.0, -20.0, 28.0, -28.0)


def _runs(builder):
    """Every reaction's straight edges merged into maximal collinear runs.

    A run is the unit an edge moves by: shifting one segment of a straight
    stretch alone would leave its neighbour diagonal, while shifting the whole
    stretch only lengthens or shortens the perpendicular legs at its ends.
    Returns [(rid, orientation, coordinate, lo, hi, node ids)].
    """
    nodes = builder.nodes
    out = []
    for rid, reaction in builder.reactions.items():
        adjacency = {}
        for segment in reaction["segments"].values():
            if segment.get("b1") or segment.get("b2"):
                continue
            a, b = segment["from_node_id"], segment["to_node_id"]
            na, nb = nodes[a], nodes[b]
            if abs(na["y"] - nb["y"]) < 1.0 and abs(na["x"] - nb["x"]) >= 1.0:
                orient = "h"
            elif abs(na["x"] - nb["x"]) < 1.0 and abs(na["y"] - nb["y"]) >= 1.0:
                orient = "v"
            else:
                continue
            adjacency.setdefault((a, orient), []).append(b)
            adjacency.setdefault((b, orient), []).append(a)
        seen = set()
        for (start, orient), _ in adjacency.items():
            if (start, orient) in seen:
                continue
            # Walk the connected same-orientation chain through `start`.
            chain, stack = set(), [start]
            while stack:
                node = stack.pop()
                if node in chain:
                    continue
                chain.add(node)
                seen.add((node, orient))
                stack.extend(adjacency.get((node, orient), ()))
            coord = nodes[start]["y"] if orient == "h" else nodes[start]["x"]
            along = [nodes[n]["x"] if orient == "h" else nodes[n]["y"] for n in chain]
            out.append((rid, orient, coord, min(along), max(along), chain))
    return out


def _movable(builder, chain):
    return all(builder.nodes[n]["node_type"] != "metabolite" for n in chain)


def _shift_run(builder, rid, orient, chain, shift, moved):
    """Move a run `shift` across its own line; return False if it cannot.

    A run that ends on a metabolite gets a new bend a short way out from it,
    so the metabolite stays put and the rest of the run takes the new track.
    """
    nodes = builder.nodes
    fixed = [n for n in chain if nodes[n]["node_type"] == "metabolite"]
    if len(fixed) > 1:
        return False
    if fixed:
        # The metabolite stays put; the run leaves it through a right-angle
        # step at the metabolite itself, then takes its new track.
        m = fixed[0]
        reaction = builder.reactions[rid]
        for sid, segment in list(reaction["segments"].items()):
            if segment.get("b1") or segment.get("b2"):
                continue
            a, b = segment["from_node_id"], segment["to_node_id"]
            if m not in (a, b):
                continue
            other = b if a == m else a
            if other not in chain:
                continue
            mx, my = nodes[m]["x"], nodes[m]["y"]
            jog = builder.add_marker("multimarker", mx, my)
            del reaction["segments"][sid]
            pairs = ((a, jog), (jog, b))
            for k, (p, q) in enumerate(pairs):
                reaction["segments"][f"{sid}_n{k}"] = {
                    "from_node_id": p, "to_node_id": q, "b1": None, "b2": None}
            chain = (chain - {m}) | {jog}
            break
    for node_id in chain:
        dx, dy = (0.0, shift) if orient == "h" else (shift, 0.0)
        nodes[node_id]["x"] += dx
        nodes[node_id]["y"] += dy
        moved[node_id] = (moved.get(node_id, (0.0, 0.0))[0] + dx,
                          moved.get(node_id, (0.0, 0.0))[1] + dy)
    return True


def _nudge_overlaps(builder):
    """Pull apart edges of unrelated reactions drawn on top of each other.

    Orthogonal routing sends long edges down shared channels, so two
    reactions with nothing in common can end up on one line, or one edge can
    run straight through another reaction's markers or metabolite and appear
    to join it. The remedy from orthogonal connector routing is nudging: move
    each offending straight run a little to the side.

      collinear  unrelated runs sharing a stretch of one line each get a
                 track of their own, NUDGE apart;
      through    a run passing over an unrelated node, or over any other
                 reaction's midmarker, moves clear of it.

    Reactions that share a metabolite are left on one track. Edges converging
    on the compound they share are how the sharing is drawn, and they still
    read as two edges because they part where the sharing ends; splitting
    them cost a tenth of the drawing's orthogonality for nothing.
    """
    nodes = builder.nodes
    touches, owners = {}, {}
    for rid, reaction in builder.reactions.items():
        for segment in reaction["segments"].values():
            for end in (segment["from_node_id"], segment["to_node_id"]):
                owners.setdefault(end, set()).add(rid)
                if nodes[end]["node_type"] == "metabolite":
                    touches.setdefault(rid, set()).add(end)

    def related(r1, r2):
        return r1 == r2 or bool(touches.get(r1, set()) & touches.get(r2, set()))

    def radius(node):
        if node["node_type"] == "metabolite":
            return PRIMARY_RADIUS if node.get("node_is_primary", True) else SECONDARY_RADIUS
        return 11.0 if node["node_type"] == "midmarker" else 6.0

    for _ in range(NUDGE_PASSES):
        moved = {}
        runs = _runs(builder)

        # Collinear: group runs on one line whose spans overlap.
        lines = {}
        for run in runs:
            rid, orient, coord, lo, hi, chain = run
            lines.setdefault((orient, round(coord / 4.0)), []).append(run)
        for spans in lines.values():
            spans.sort(key=lambda r: r[3])
            groups, current, reach = [], [], None
            for run in spans:
                if current and run[3] < reach - 12.0:
                    current.append(run)
                    reach = max(reach, run[4])
                else:
                    if current:
                        groups.append(current)
                    current, reach = [run], run[4]
            if current:
                groups.append(current)
            for group in groups:
                # One track per set of mutually related reactions.
                tracks = []
                for run in sorted(group, key=lambda r: r[0]):
                    for track in tracks:
                        if any(related(run[0], other[0]) for other in track):
                            track.append(run)
                            break
                    else:
                        tracks.append([run])
                if len(tracks) < 2:
                    continue
                for k, track in enumerate(tracks):
                    shift = (k - (len(tracks) - 1) / 2.0) * NUDGE
                    if not shift:
                        continue
                    for rid, orient, _, _, _, chain in track:
                        if not any(n in moved for n in chain):
                            _shift_run(builder, rid, orient, chain, shift, moved)

        # Through: a run passing over a node of an unrelated reaction.
        cell = 120.0
        grid = {}
        for node_id, node in nodes.items():
            grid.setdefault((int(node["x"] // cell), int(node["y"] // cell)), []).append(node_id)
        for rid, orient, coord, lo, hi, chain in _runs(builder):
            if any(n in moved for n in chain):
                continue
            worst = None
            steps = int((hi - lo) // cell) + 2
            for s in range(steps + 1):
                t = lo + (hi - lo) * min(1.0, s / steps)
                px, py = (t, coord) if orient == "h" else (coord, t)
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        for other in grid.get((int(px // cell) + dx, int(py // cell) + dy), ()):
                            if other in chain:
                                continue
                            node = nodes[other]
                            # A midmarker is where a reaction is read -- its
                            # arrow, its label. Another reaction's line over it,
                            # or its bend on it, reads as one reaction even when
                            # the two do share a metabolite.
                            mid = node["node_type"] == "midmarker"
                            if mid:
                                if rid in owners.get(other, ()):
                                    continue
                            elif any(related(rid, r) for r in owners.get(other, ())):
                                continue
                            along = node["x"] if orient == "h" else node["y"]
                            across = node["y"] if orient == "h" else node["x"]
                            need = radius(node) + NODE_CLEARANCE
                            # Past the ends too: a metabolite or midmarker on
                            # a run's corner is as much an overlap as one
                            # halfway along. Two bends touching is not; the
                            # few on one spot are left to _part_corners.
                            margin = need if mid or node["node_type"] == "metabolite" else 0.0
                            if not lo - margin < along < hi + margin:
                                continue
                            if abs(across - coord) < need:
                                side = 1.0 if coord >= across else -1.0
                                shift = across + side * need - coord
                                if worst is None or abs(shift) > abs(worst):
                                    worst = shift
            if worst:
                _shift_run(builder, rid, orient, chain, worst, moved)

        if not moved:
            return
        # Curves anchored on a moved marker keep their shape.
        for reaction in builder.reactions.values():
            for segment in reaction["segments"].values():
                for end, control in (("from_node_id", "b1"), ("to_node_id", "b2")):
                    point = segment.get(control)
                    move = moved.get(segment[end])
                    if point and move:
                        point["x"] += move[0]
                        point["y"] += move[1]


def _part_corners(builder):
    """Move apart two unrelated routes that turn on one spot.

    There the lines read as one line that branches. Nudging leaves the case
    alone: most of them it resolves on the way, and moving a run for each one
    met pushed other lines together. The few still there when it has settled
    are taken one at a time, and a run moves only where that adds no contact
    and no crossing.
    """
    nodes = builder.nodes
    bends, owners, touches = {}, {}, {}
    for rid, reaction in builder.reactions.items():
        for segment in reaction["segments"].values():
            for end in (segment["from_node_id"], segment["to_node_id"]):
                owners.setdefault(end, set()).add(rid)
                if nodes[end]["node_type"] == "metabolite":
                    touches.setdefault(rid, set()).add(end)
    for node_id, node in nodes.items():
        if node["node_type"] == "multimarker" and len(owners.get(node_id, ())) == 1:
            key = (int(node["x"] // CORNER_GAP), int(node["y"] // CORNER_GAP))
            bends.setdefault(key, []).append(node_id)

    def gap(a, b):
        return math.hypot(nodes[a]["x"] - nodes[b]["x"], nodes[a]["y"] - nodes[b]["y"])

    def owner(node_id):
        return next(iter(owners[node_id]))

    pairs = []
    for (cx, cy), here in bends.items():
        near = [b for dx in (-1, 0, 1) for dy in (-1, 0, 1)
                for b in bends.get((cx + dx, cy + dy), ())]
        for a in here:
            for b in near:
                r1, r2 = owner(a), owner(b)
                if r1 < r2 and gap(a, b) < CORNER_GAP and not (
                        touches.get(r1, set()) & touches.get(r2, set())):
                    pairs.append((r1, r2, a, b))
    if not pairs:
        return

    def ends(segment):
        a, b = nodes[segment["from_node_id"]], nodes[segment["to_node_id"]]
        return (a["x"], a["y"], b["x"], b["y"])

    def trouble(rid):
        """Contacts and crossings of one reaction's straight lines."""
        mine = builder.reactions[rid]["segments"].values()
        own = {end for q in mine for end in (q["from_node_id"], q["to_node_id"])}
        lines = [ends(q) for q in mine if not (q.get("b1") or q.get("b2"))]
        count = 0
        for node_id, node in nodes.items():
            if node_id in own:
                continue
            reach = _node_reach(node) + (6.0 if node["node_type"] == "multimarker" else 11.0)
            count += any(_point_to_polyline(node["x"], node["y"],
                                            [(x1, y1), (x2, y2)])[0] < reach
                         for x1, y1, x2, y2 in lines
                         if min(x1, x2) - reach < node["x"] < max(x1, x2) + reach
                         and min(y1, y2) - reach < node["y"] < max(y1, y2) + reach)
        for other, reaction in builder.reactions.items():
            if other == rid:
                continue
            for segment in reaction["segments"].values():
                x3, y3, x4, y4 = ends(segment)
                for x1, y1, x2, y2 in lines:
                    if (max(x1, x2) + 6.0 < min(x3, x4) or max(x3, x4) + 6.0 < min(x1, x2)
                            or max(y1, y2) + 6.0 < min(y3, y4)
                            or max(y3, y4) + 6.0 < min(y1, y2)):
                        continue
                    count += 1          # boxes meet: a crossing or a shared stretch
        return count

    for r1, r2, a, b in sorted(pairs):
        if gap(a, b) >= CORNER_GAP:
            continue                    # parted with an earlier pair
        best = None
        for rid, bend in ((r1, a), (r2, b)):
            before = trouble(rid)
            for run in _runs(builder):
                if run[0] != rid or bend not in run[5] or not _movable(builder, run[5]):
                    continue
                axis = "y" if run[1] == "h" else "x"
                for shift in CORNER_SHIFTS:
                    for node_id in run[5]:
                        nodes[node_id][axis] += shift
                    after = trouble(rid) if gap(a, b) >= CORNER_GAP else before
                    for node_id in run[5]:
                        nodes[node_id][axis] -= shift
                    if after < before and (best is None or after - before < best[0]):
                        best = (after - before, run[5], axis, shift)
        if best is None:
            continue
        _, chain, axis, shift = best
        for reaction in builder.reactions.values():
            for segment in reaction["segments"].values():
                for end, control in (("from_node_id", "b1"), ("to_node_id", "b2")):
                    if segment.get(control) and segment[end] in chain:
                        segment[control][axis] += shift
        for node_id in chain:
            nodes[node_id][axis] += shift


LEAD_OUT = (92.0, 118.0, 70.0, 52.0, 40.0)     # how far from a metabolite a route may turn


def _lead_out(builder):
    """Give every route a visible line where it reaches its metabolite.

    A run nudged aside leaves its metabolite through a step at the metabolite
    itself. The turn is then under the disc, and an arrowhead there has no line
    behind it: it points at the compound from nowhere. The turn is moved along
    the route until it is clear of the head, so the route comes in at a slant;
    where there is no length for that the turn is dropped. Neither is done if
    the new lines would meet something the old ones did not.
    """
    nodes = builder.nodes
    at = {}
    for rid, reaction in builder.reactions.items():
        for sid, segment in reaction["segments"].items():
            for end in (segment["from_node_id"], segment["to_node_id"]):
                at.setdefault(end, []).append((rid, sid))

    def point(node_id):
        return nodes[node_id]["x"], nodes[node_id]["y"]

    def meets(lines, metabolite, skip, own):
        """What these lines run into: other nodes, and other lines."""
        left = min(min(p[0], q[0]) for p, q in lines) - 40.0
        right = max(max(p[0], q[0]) for p, q in lines) + 40.0
        top = min(min(p[1], q[1]) for p, q in lines) - 40.0
        bottom = max(max(p[1], q[1]) for p, q in lines) + 40.0
        count = 0
        for node_id, node in nodes.items():
            if node_id in own or not (left < node["x"] < right and top < node["y"] < bottom):
                continue
            reach = _node_reach(node) + 5.0
            count += any(_point_to_polyline(node["x"], node["y"], [p, q])[0] < reach
                         for p, q in lines)
        for rid, reaction in builder.reactions.items():
            for sid, segment in reaction["segments"].items():
                ends = (segment["from_node_id"], segment["to_node_id"])
                if (rid, sid) in skip or metabolite in ends:
                    continue
                a, b = point(ends[0]), point(ends[1])
                if (max(a[0], b[0]) < left or min(a[0], b[0]) > right
                        or max(a[1], b[1]) < top or min(a[1], b[1]) > bottom):
                    continue
                if own & set(ends):
                    continue
                path = [a] + _segment_points(nodes[ends[0]], nodes[ends[1]], segment) + [b]
                count += sum(1 for p, q in lines for c, d in zip(path, path[1:])
                             if _cross(p, q, c, d))
        return count

    for m in sorted(k for k, node in nodes.items() if node["node_type"] == "metabolite"):
        reach = _node_reach(nodes[m]) + 4.0
        for rid, sid in list(at.get(m, ())):
            segments = builder.reactions[rid]["segments"]
            while True:
                segment = segments.get(sid)
                if segment is None or segment.get("b1") or segment.get("b2"):
                    break
                ends = (segment["from_node_id"], segment["to_node_id"])
                turn = ends[1] if ends[0] == m else ends[0]
                if (nodes[turn]["node_type"] != "multimarker" or len(at[turn]) != 2
                        or math.hypot(point(turn)[0] - point(m)[0],
                                      point(turn)[1] - point(m)[1]) >= reach):
                    break
                other = next(o for o in at[turn] if o != (rid, sid))
                after = builder.reactions[other[0]]["segments"].get(other[1])
                if other[0] != rid or after is None or after.get("b1") or after.get("b2"):
                    break
                far = (after["to_node_id"] if after["from_node_id"] == turn
                       else after["from_node_id"])
                if far == m:
                    break
                (mx, my), (tx, ty), (fx, fy) = point(m), point(turn), point(far)
                length = math.hypot(fx - tx, fy - ty)
                own, skip = {m, turn, far}, {(rid, sid), other}
                allowed = meets([((mx, my), (tx, ty)), ((tx, ty), (fx, fy))], m, skip, own)
                straight = abs((tx - mx) * (fy - ty) - (ty - my) * (fx - tx)) < 1.0 * max(length, 1.0)
                moved = False
                for lead in () if straight else LEAD_OUT:
                    if length < lead + 8.0:
                        continue
                    x, y = tx + (fx - tx) * lead / length, ty + (fy - ty) * lead / length
                    if meets([((mx, my), (x, y)), ((x, y), (fx, fy))], m, skip, own) <= allowed:
                        nodes[turn]["x"], nodes[turn]["y"] = x, y
                        moved = True
                        break
                # The marker beside a midmarker stays: its cofactors join there.
                if (moved or nodes[far]["node_type"] == "midmarker"
                        or meets([((mx, my), (fx, fy))], m, skip, own) > allowed):
                    break
                # Drop the turn: the segment at the metabolite takes over the next one.
                key = "to_node_id" if segment["to_node_id"] == turn else "from_node_id"
                segment[key] = far
                del segments[other[1]]
                at[far] = [(rid, sid) if o == other else o for o in at[far]]
                del at[turn], nodes[turn]


def _cross(p, q, a, b):
    """Do two straight strokes pass through each other?"""
    def side(o, u, v):
        return (u[0] - o[0]) * (v[1] - o[1]) - (u[1] - o[1]) * (v[0] - o[0])
    return (side(p, q, a) * side(p, q, b) < 0.0) and (side(a, b, p) * side(a, b, q) < 0.0)


SLIDE_STEP = 12.0
SLIDE_GAP = 4.0            # clearance between a moved marker and anything else


def _node_reach(node):
    if node["node_type"] == "metabolite":
        return PRIMARY_RADIUS if node.get("node_is_primary", True) else SECONDARY_RADIUS
    return 11.0 if node["node_type"] == "midmarker" else 6.0


def _slide_markers(builder):
    """Move a reaction's arrow off any node that is not its own.

    Nudging moves straight runs sideways, which cannot help a reaction drawn
    as one diagonal or curved stroke -- an inner sibling lane, a transport
    step between two columns -- whose midmarker happens to land on another
    reaction's metabolite. The reaction then reads as passing through that
    compound. Sliding the arrow (midmarker, its two multimarkers, and the
    cofactor fan hanging off them) along its own straight axis changes
    nothing else about the drawing and clears it.
    """
    nodes = builder.nodes
    owners, members = {}, {}
    for rid, reaction in builder.reactions.items():
        for segment in reaction["segments"].values():
            for end in (segment["from_node_id"], segment["to_node_id"]):
                owners.setdefault(end, set()).add(rid)
                members.setdefault(rid, set()).add(end)
    cell = 120.0
    grid = {}
    for node_id, node in nodes.items():
        grid.setdefault((int(node["x"] // cell), int(node["y"] // cell)), []).append(node_id)

    def clashes(rid, points, own):
        for (x, y), reach in points:
            cx, cy = int(x // cell), int(y // cell)
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for other in grid.get((cx + dx, cy + dy), ()):
                        if other in own:
                            continue
                        node = nodes[other]
                        if math.hypot(node["x"] - x, node["y"] - y) < reach + _node_reach(node) + SLIDE_GAP:
                            return True
        return False

    for rid, reaction in builder.reactions.items():
        segments = list(reaction["segments"].values())
        mid = next((n for s in segments for n in (s["from_node_id"], s["to_node_id"])
                    if nodes[n]["node_type"] == "midmarker"), None)
        if mid is None:
            continue
        straight = {}
        for segment in segments:
            a, b = segment["from_node_id"], segment["to_node_id"]
            if not (segment.get("b1") or segment.get("b2")):
                straight.setdefault(a, []).append(b)
                straight.setdefault(b, []).append(a)
        flank = [n for n in straight.get(mid, ()) if nodes[n]["node_type"] == "multimarker"]
        if len(flank) != 2:
            continue
        outer = []
        for marker in flank:
            beyond = [n for n in straight.get(marker, ()) if n != mid]
            if len(beyond) != 1:
                break
            outer.append(beyond[0])
        if len(outer) != 2:
            continue
        p, q = nodes[outer[0]], nodes[outer[1]]
        ux, uy, length = _unit(q["x"] - p["x"], q["y"] - p["y"])
        if length < 1.0:
            continue
        body = [mid] + flank
        # The axis has to be straight through all five points to slide along it.
        if any(abs((nodes[n]["x"] - p["x"]) * uy - (nodes[n]["y"] - p["y"]) * ux) > 1.0 for n in body):
            continue
        # Cofactor stubs hang off the two multimarkers and move with them.
        stubs = sorted({s["from_node_id"] if s["to_node_id"] in flank else s["to_node_id"]
                        for s in segments
                        if (s["from_node_id"] in flank) != (s["to_node_id"] in flank)})
        stubs = [n for n in stubs if owners.get(n) == {rid}
                 and nodes[n]["node_type"] == "metabolite"
                 and not nodes[n].get("node_is_primary", True)]
        moving = body + stubs
        mine = members[rid]

        def placed(t):
            return [((nodes[n]["x"] + ux * t, nodes[n]["y"] + uy * t), _node_reach(nodes[n]))
                    for n in moving]

        if not clashes(rid, placed(0.0), mine):
            continue
        along = [(nodes[n]["x"] - p["x"]) * ux + (nodes[n]["y"] - p["y"]) * uy for n in body]
        keep = 24.0
        low, high = keep - min(along), (length - keep) - max(along)
        steps = sorted((k * SLIDE_STEP for k in range(int(low // SLIDE_STEP), int(high // SLIDE_STEP) + 1)),
                       key=abs)
        for t in steps:
            if t and not clashes(rid, placed(t), mine):
                for n in moving:
                    old = (nodes[n]["x"], nodes[n]["y"])
                    grid[(int(old[0] // cell), int(old[1] // cell))].remove(n)
                    nodes[n]["x"] += ux * t
                    nodes[n]["y"] += uy * t
                    grid.setdefault((int(nodes[n]["x"] // cell), int(nodes[n]["y"] // cell)), []).append(n)
                for segment in segments:
                    for end, control in (("from_node_id", "b1"), ("to_node_id", "b2")):
                        point = segment.get(control)
                        if point and segment[end] in moving:
                            point["x"] += ux * t
                            point["y"] += uy * t
                reaction["label_x"] += ux * t
                reaction["label_y"] += uy * t
                break


class _Drawn:
    """The strokes and nodes of a drawing by grid cell, kept up as it changes."""

    CELL = 100.0

    def __init__(self, builder, steps):
        self.nodes, self.reactions, self.steps = builder.nodes, builder.reactions, steps
        self.lines, self.dots = {}, {}
        for rid in self.reactions:
            self.ink(rid, True)
        for node_id in self.nodes:
            self.dot(node_id, True)

    def cells(self, p, q, pad=0.0):
        """Every cell the box around two points touches."""
        cell = self.CELL
        for cx in range(int((min(p[0], q[0]) - pad) // cell),
                        int((max(p[0], q[0]) + pad) // cell) + 1):
            for cy in range(int((min(p[1], q[1]) - pad) // cell),
                            int((max(p[1], q[1]) + pad) // cell) + 1):
                yield cx, cy

    def ink(self, rid, add):
        """Put down, or lift, (reaction, segment, stroke) for all of a reaction."""
        for sid, segment in self.reactions[rid]["segments"].items():
            points = _segment_points(self.nodes[segment["from_node_id"]],
                                     self.nodes[segment["to_node_id"]], segment, self.steps)
            for piece in zip(points, points[1:]):
                for key in self.cells(*piece):
                    if add:
                        self.lines.setdefault(key, []).append((rid, sid, piece))
                    else:
                        self.lines[key].remove((rid, sid, piece))

    def dot(self, node_id, add):
        node = self.nodes[node_id]
        key = (int(node["x"] // self.CELL), int(node["y"] // self.CELL))
        if add:
            self.dots.setdefault(key, []).append(node_id)
        else:
            self.dots[key].remove(node_id)


TRACK_STEP = 15.0          # how finely tracks for a run are tried
TRACK_REACH = 9            # ... and how many of them on either side
TRACK_AIR = 12.0           # least distance between two lines running together


def _uncross_runs(builder):
    """Give every straight run between two bends the track it crosses least on.

    A route's crossing run is put halfway between two layers and pulled aside
    where it covers something, so which of two routes runs above the other is
    an accident, and the wrong order draws two crossings where none is needed.
    Each run is tried on the tracks beside its own and takes the nearest of
    those with strictly fewer crossings, if it touches no node and runs along
    no line there that it did not before. What hangs off the run goes with it.
    """
    nodes, reactions = builder.nodes, builder.reactions
    drawn = _Drawn(builder, steps=6)
    lines, dots, cells, ink, dot = drawn.lines, drawn.dots, drawn.cells, drawn.ink, drawn.dot

    def judge(rid, strokes, spots, own, moving):
        """(nodes hit, nodes nearly hit, lines run along, lines crossed)."""
        met, over, along, struck = set(), set(), set(), set()
        for index, (p, q) in enumerate(strokes):
            flat = abs(p[1] - q[1]) < 1.0
            for key in cells(p, q, pad=TRACK_AIR):
                for other, sid, (a, b) in lines.get(key, ()):
                    if other == rid:
                        continue
                    if _cross(p, q, a, b):
                        met.add((other, sid, a, index))
                    elif index == 0:             # the run itself, beside another line
                        if flat:
                            near = abs(a[1] - b[1]) < 1.0 and abs(a[1] - p[1]) < TRACK_AIR
                            shared = min(max(p[0], q[0]), max(a[0], b[0])) - max(min(p[0], q[0]), min(a[0], b[0]))
                        else:
                            near = abs(a[0] - b[0]) < 1.0 and abs(a[0] - p[0]) < TRACK_AIR
                            shared = min(max(p[1], q[1]), max(a[1], b[1])) - max(min(p[1], q[1]), min(a[1], b[1]))
                        if near and shared > TRACK_AIR:
                            along.add((other, sid))
            for key in cells(p, q, pad=PRIMARY_RADIUS + NODE_CLEARANCE):
                for other in dots.get(key, ()):
                    if other not in own and other not in struck:
                        node = nodes[other]
                        gap = _point_to_polyline(node["x"], node["y"], (p, q))[0] - _node_reach(node)
                        if gap < 8.0:
                            over.add(other)
                        if gap < 2.0 and node["node_type"] != "multimarker":
                            struck.add(other)
        for (x, y), reach, mine in spots:
            for key in cells((x, y), (x, y), pad=reach + PRIMARY_RADIUS + SLIDE_GAP):
                for other in dots.get(key, ()):
                    if other not in own and math.hypot(nodes[other]["x"] - x, nodes[other]["y"] - y) \
                            < reach + _node_reach(nodes[other]) + SLIDE_GAP:
                        over.add((mine, other))
                for other, sid, piece in lines.get(key, ()):
                    if other != rid and _point_to_polyline(x, y, piece)[0] < reach + 4.0:
                        over.add((mine, other, sid))
            for other in own - moving:           # the reaction's own ends and bends
                if math.hypot(nodes[other]["x"] - x, nodes[other]["y"] - y) \
                        < reach + _node_reach(nodes[other]) + SLIDE_GAP:
                    over.add((mine, other))
        # Bends are counted with the lines: one of them may be traded for
        # another, but not for a compound or an arrow.
        bends = sum(1 for o in over if isinstance(o, str) and nodes[o]["node_type"] == "multimarker"
                    or isinstance(o, tuple) and len(o) == 2
                    and nodes[o[1]]["node_type"] == "multimarker")
        return len(struck), len(over) - bends, len(along) + bends, len(met)

    def shift(rid, orient, chain):
        segments = reactions[rid]["segments"]
        if any(nodes[n]["node_type"] == "metabolite" for n in chain):
            return False
        inside, legs, hanging = [], [], []
        for sid, segment in segments.items():
            a, b = segment["from_node_id"], segment["to_node_id"]
            ends = (a in chain) + (b in chain)
            if not ends:
                continue
            if segment.get("b1") or segment.get("b2"):
                stub = b if a in chain else a
                if ends == 2 or nodes[stub]["node_type"] != "metabolite" or nodes[stub].get("_anchored"):
                    return False
                hanging.append((sid, stub))
            elif ends == 2:
                inside.append(sid)
            else:
                legs.append((a, b) if a in chain else (b, a))
        if len(legs) != 2 or not inside:
            return False
        axis = 1 if orient == "h" else 0
        for near, far in legs:                       # both legs square to the run
            if abs((nodes[near]["x"], nodes[near]["y"])[1 - axis]
                   - (nodes[far]["x"], nodes[far]["y"])[1 - axis]) > 1.0:
                return False
        moving = list(chain) + [n for _s, n in hanging]
        own = {n for s in segments.values() for n in (s["from_node_id"], s["to_node_id"])}

        def at(n, d):
            return (nodes[n]["x"], nodes[n]["y"] + d) if axis else (nodes[n]["x"] + d, nodes[n]["y"])

        level = at(legs[0][0], 0.0)[axis]
        rooms = [at(far, 0.0)[axis] - level for _near, far in legs]

        def look(d):
            strokes = [(at(legs[0][0], d), at(legs[1][0], d))]
            strokes += [(at(near, d), at(far, 0.0)) for near, far in legs]
            spots = [(at(n, d), _node_reach(nodes[n]), n) for n in moving
                     if nodes[n]["node_type"] != "multimarker"]
            for sid, _stub in hanging:
                segment = segments[sid]
                points = _segment_points(nodes[segment["from_node_id"]],
                                         nodes[segment["to_node_id"]], segment, steps=6)
                moved = [(x, y + d) if axis else (x + d, y) for x, y in points]
                strokes += list(zip(moved, moved[1:]))
            return judge(rid, strokes, spots, own, set(moving))

        now = look(0.0)
        if not now[-1]:
            return False
        best = None
        for k in sorted(range(-TRACK_REACH, TRACK_REACH + 1), key=abs):
            d = k * TRACK_STEP
            # A leg keeps its direction, and room for an arrowhead at a metabolite.
            if not k or any(room * (room - d) <= 0.0
                            or abs(room - d) < (RESEAT_HEAD if nodes[far]["node_type"] == "metabolite"
                                                else TRACK_AIR)
                            and abs(room - d) < abs(room)
                            for room, (_near, far) in zip(rooms, legs)):
                continue
            found = look(d)
            if (all(a <= b for a, b in zip(found[:-1], now))
                    and found[-1] < (best[0] if best else now[-1])):
                best = (found[-1], d)
        if best is None:
            return False
        d = best[1]
        ink(rid, False)
        for n in moving:
            dot(n, False)
            nodes[n]["x"], nodes[n]["y"] = at(n, d)
            dot(n, True)
        for sid, _stub in hanging:
            for control in ("b1", "b2"):
                segments[sid][control]["y" if axis else "x"] += d
        ink(rid, True)
        if any(nodes[n]["node_type"] == "midmarker" for n in chain):
            x, y = reactions[rid]["_anchor"]
            reactions[rid]["_anchor"] = (x, y + d) if axis else (x + d, y)
            reactions[rid]["label_y" if axis else "label_x"] += d
        return True

    for _ in range(3):
        changed = 0
        for rid, orient, _coord, _lo, _hi, chain in sorted(
                _runs(builder), key=lambda r: r[:4]):
            changed += shift(rid, orient, chain)
        if not changed:
            break


RESEAT_STEP = 30.0         # how finely places along a route are tried
RESEAT_ROOM = 36.0         # least length of line left beyond the markers at a bend
RESEAT_HEAD = 74.0         # ... and at a metabolite, where the arrowhead goes
RESEAT_PASSES = 2
RESEAT_AIR = 10.0          # clearance a moved cofactor keeps from other ink


def _reseat_fans(builder):
    """Let every reaction choose, on the finished drawing, where along its route
    its arrow stands and which way its cofactors go.

    That choice is first made while the drawing is being made, before most of
    the lines it has to avoid exist, and half of all crossings on the finished
    maps were a cofactor's curve over another reaction's line. Here everything
    else is final. The arrow (midmarker, the two markers beside it and the
    cofactors hanging off them) is tried at places along every straight leg of
    its own route, with the arrangements `_fan_layout` allows, and moves only
    where that leaves strictly fewer things drawn across one another. The route
    itself, and so everything any other reaction was placed against, stays.
    """
    nodes, reactions = builder.nodes, builder.reactions
    owners = {}
    for rid, reaction in reactions.items():
        for segment in reaction["segments"].values():
            for end in (segment["from_node_id"], segment["to_node_id"]):
                owners.setdefault(end, set()).add(rid)

    drawn = _Drawn(builder, steps=8)
    lines, dots, cells, ink, dot = drawn.lines, drawn.dots, drawn.cells, drawn.ink, drawn.dot

    def cost(rid, spots, curves, own_nodes, route, corners):
        """What the arrow and its cofactors run into, standing here.

        `spots` is [(x, y, reach, kind)], `curves` [[points]], both as they
        would be drawn; `route` the reaction's own line.
        Returned as (things on a compound or a marker, all of it)."""
        total = hard = 0.0
        fixed = [(*xy, _node_reach(nodes[n])) for xy, n in zip(route, corners)
                 if n is not None]
        for i, (x, y, reach, kind) in enumerate(spots):
            if kind == "stub":
                for ox, oy, other in fixed + [spot[:3] for spot in spots[:i]]:
                    hard += math.hypot(ox - x, oy - y) < reach + other + SLIDE_GAP
            near = set()
            for key in cells((x, y), (x, y), pad=reach + PRIMARY_RADIUS + RESEAT_AIR):
                for other in dots.get(key, ()):
                    if other in own_nodes or other in near:
                        continue
                    near.add(other)
                    node = nodes[other]
                    gap = math.hypot(node["x"] - x, node["y"] - y) - reach - _node_reach(node)
                    if gap < (RESEAT_AIR if kind == "stub" else SLIDE_GAP):
                        if node["node_type"] == "multimarker":
                            total += 1.0
                        else:
                            hard += 1.0
            hit = set()
            for key in cells((x, y), (x, y), pad=reach + RESEAT_AIR):
                for other, sid, (p, q) in lines.get(key, ()):
                    if other == rid or (other, sid) in hit:
                        continue
                    if _point_to_polyline(x, y, (p, q))[0] < reach + 4.0:
                        hit.add((other, sid))
                        if kind == "stub":
                            hard += 1.0
                        else:
                            total += 1.0
            if kind == "stub" and _point_to_polyline(x, y, route)[0] < reach + 4.0:
                hard += 1.0
        for points in curves:
            met, over = set(), set()
            for p, q in zip(points, points[1:]):
                for key in cells(p, q):
                    for other, sid, (a, b) in lines.get(key, ()):
                        if other != rid and (other, sid, a) not in met and _cross(p, q, a, b):
                            met.add((other, sid, a))
                for key in cells(p, q, pad=PRIMARY_RADIUS):
                    for other in dots.get(key, ()):
                        if other in own_nodes or other in over:
                            continue
                        node = nodes[other]
                        if _point_to_polyline(node["x"], node["y"], (p, q))[0] < _node_reach(node) + 2.0:
                            over.add(other)
            total += len(met)
            bends = sum(nodes[o]["node_type"] == "multimarker" for o in over)
            hard += len(over) - bends
            total += bends
            # Its own line, other than the marker it leaves from.
            total += sum(1.0 for p, q in list(zip(points, points[1:]))
                         for a, b in zip(route, route[1:]) if _cross(p, q, a, b))
        return hard, total + 2.0 * hard

    def anatomy(rid):
        """(route node ids, their segment ids, index of the midmarker, cofactors),
        or None where the reaction is not one plain orthogonal route."""
        segments = reactions[rid]["segments"]
        straight, curved = {}, []
        for sid, segment in segments.items():
            if segment.get("b1") or segment.get("b2"):
                curved.append(sid)
            else:
                straight.setdefault(segment["from_node_id"], []).append((sid, 1))
                straight.setdefault(segment["to_node_id"], []).append((sid, -1))
        mid = next((n for n in straight if nodes[n]["node_type"] == "midmarker"), None)
        if mid is None or not curved or any(len(v) > 2 for v in straight.values()):
            return None
        first = mid
        chain, used = [], []
        seen = set()
        while True:                                  # back to where the route starts
            back = next(((sid, s) for sid, s in straight[first] if s < 0 and sid not in seen), None)
            if back is None:
                break
            seen.add(back[0])
            first = segments[back[0]]["from_node_id"]
        chain.append(first)
        while True:
            onward = next((sid for sid, s in straight[chain[-1]] if s > 0 and sid not in used), None)
            if onward is None:
                break
            used.append(onward)
            chain.append(segments[onward]["to_node_id"])
        if len(used) != len(segments) - len(curved) or len(set(chain)) != len(chain):
            return None
        k = chain.index(mid)
        if k < 2 or k > len(chain) - 3:
            return None
        before, after = chain[k - 1], chain[k + 1]
        if any(nodes[n]["node_type"] != "multimarker" for n in chain[1:k] + chain[k + 1:-1]):
            return None
        fans = {before: [], after: []}
        for sid in curved:
            segment = segments[sid]
            anchor, stub = segment["to_node_id"], segment["from_node_id"]
            if anchor not in fans:
                anchor, stub = stub, anchor
            if (anchor not in fans or nodes[stub]["node_type"] != "metabolite"
                    or owners[stub] != {rid} or nodes[stub].get("_anchored")):
                return None
            fans[anchor].append((sid, stub))
        if any(len(f) > FAN_LIMIT for f in fans.values()):
            return None
        return chain, used, k, fans[before], fans[after]

    def reseat(rid):
        found = anatomy(rid)
        if found is None:
            return False
        chain, used, k, taking, giving = found
        segments = reactions[rid]["segments"]
        at = {n: (nodes[n]["x"], nodes[n]["y"]) for n in chain}
        stubs = [n for _sid, n in taking + giving]
        own = set(chain) | set(stubs)
        body = (chain[k - 1], chain[k], chain[k + 1])
        # A marker may be standing on a bend of the route. The bend stays when
        # the marker leaves: None is one that has yet to be made.
        corners, route = [], []
        for i, n in enumerate(chain):
            if k - 1 <= i <= k + 1:
                (ax, ay), (bx, by), (cx, cy) = at[chain[i - 1]], at[n], at[chain[i + 1]]
                if abs((bx - ax) * (cy - by) - (by - ay) * (cx - bx)) \
                        <= 1.0 * max(math.dist((ax, ay), (cx, cy)), 1.0):
                    continue
                n = None
            corners.append(n)
            route.append(at[chain[i]])
        now = cost(rid,
                   [(*at[n], _node_reach(nodes[n]), "mark") for n in body]
                   + [(nodes[n]["x"], nodes[n]["y"], _node_reach(nodes[n]), "stub") for n in stubs],
                   [_segment_points(nodes[segments[sid]["from_node_id"]],
                                    nodes[segments[sid]["to_node_id"]], segments[sid], steps=8)
                    for sid, _n in taking + giving], own, route, corners)
        if now[1] < 1.0:
            return False
        half = max(min(math.dist(at[body[0]], at[body[1]]), math.dist(at[body[1]], at[body[2]])), 30.0)
        home = at[chain[k]]
        best = None
        for leg in range(len(corners) - 1):
            p, q = route[leg], route[leg + 1]
            ux, uy, length = _unit(q[0] - p[0], q[1] - p[1])
            low = half + (RESEAT_HEAD if leg == 0 else RESEAT_ROOM)
            high = length - half - (RESEAT_HEAD if leg == len(corners) - 2 else RESEAT_ROOM)
            if high < low:
                continue
            count = int((high - low) // RESEAT_STEP)
            places = [low + (high - low) * i / max(count, 1) for i in range(count + 1)]
            t = (home[0] - p[0]) * ux + (home[1] - p[1]) * uy
            if abs((home[0] - p[0]) * uy - (home[1] - p[1]) * ux) < 1.0:
                if low - 1.0 <= t <= high + 1.0:     # where it stands already
                    places.append(t)
            for t in places:
                spot = [(p[0] + ux * (t + d), p[1] + uy * (t + d)) for d in (-half, 0.0, half)]
                away = math.dist(spot[1], home)
                marks = [(*xy, _node_reach(nodes[n]), "mark") for xy, n in zip(spot, body)]
                for rank, (sides, upright) in enumerate((
                        ((1, 1), False), ((-1, -1), False), ((1, 1), True), ((-1, -1), True),
                        ((1, -1), False), ((-1, 1), False), ((1, -1), True), ((-1, 1), True))):
                    if sides[0] != sides[1] and not (taking and giving):
                        continue
                    places_of, curves = [], []
                    for fan, side, anchor, forward in ((taking, sides[0], spot[0], False),
                                                       (giving, sides[1], spot[2], True)):
                        angle = _upright_angle(len(fan)) if upright else STUB_ANGLE
                        for (sid, n), xy in zip(fan, _stub_positions(anchor, (ux, uy), side,
                                                                     len(fan), forward, angle)):
                            b1, b2 = _bezier_to_stub(anchor, xy, (ux, uy), forward)
                            places_of.append((sid, n, xy, b1, b2, forward))
                            curves.append(_segment_points(
                                {"x": anchor[0], "y": anchor[1]}, {"x": xy[0], "y": xy[1]},
                                {"b1": b1, "b2": b2}, steps=8))
                    found = cost(rid, marks + [(*xy, _node_reach(nodes[n]), "stub")
                                               for _s, n, xy, _1, _2, _f in places_of],
                                 curves, own, route, corners)
                    key = (found[1], rank > 1, rank > 3, away)
                    if (found[0] <= now[0] and found[1] <= now[1] - 1.0
                            and (best is None or key < best[0])):
                        best = (key, leg, spot, places_of)
        if best is None:
            return False
        _key, leg, spot, places_of = best
        ink(rid, False)
        for n in list(body) + stubs:
            dot(n, False)
        for i, n in enumerate(corners):
            if n is None:
                corners[i] = builder.add_marker("multimarker", *route[i])
                dot(corners[i], True)
                used.append(f"{rid}_r{corners[i]}")
        order = corners[:leg + 1] + list(body) + corners[leg + 1:]
        for sid, a, b in zip(used, order, order[1:]):
            segments[sid] = {"from_node_id": a, "to_node_id": b, "b1": None, "b2": None}
        for n, (x, y) in zip(body, spot):
            nodes[n]["x"], nodes[n]["y"] = x, y
        for sid, n, (x, y), b1, b2, forward in places_of:
            nodes[n]["x"], nodes[n]["y"] = x, y
            segments[sid]["b1"], segments[sid]["b2"] = (b1, b2) if forward else (b2, b1)
        ink(rid, True)
        for n in list(body) + stubs:
            dot(n, True)
        reaction = reactions[rid]
        reaction["_anchor"] = spot[1]
        reaction["label_x"], reaction["label_y"] = spot[1][0] + LABEL_DX, spot[1][1] + LABEL_DY
        return True

    for _ in range(RESEAT_PASSES):
        if not sum(reseat(rid) for rid in sorted(reactions)):
            break


def _draw_reaction(builder, cgraph, rec, pos, metabolite_nodes, occupied, route=None):
    sub, prod = rec.main_sub, rec.main_prod

    arc_centre = route.get("arc_centre") if route else None
    boxed = route.get("box_mid") if route else None
    if route is not None:
        points = route["points"]
        path = _route_polyline(points) if route.get("orthogonal", True) else list(points)
        start_node = metabolite_nodes[sub]
        end_node = metabolite_nodes[prod]
    elif sub in pos and prod in pos:
        path = _orthogonal_path(pos[sub], pos[prod])
        start_node = metabolite_nodes[sub]
        end_node = metabolite_nodes[prod]
    else:
        # Boundary exchange: a short stub leaving the drawing.
        anchored = sub if sub in pos else prod
        x, y = pos[anchored]
        outward = 1.0 if anchored == sub else -1.0
        path = [(x, y), (x, y + outward * 150.0)]
        start_node = metabolite_nodes[anchored]
        end_node = None

    # Reactions joining the same two metabolites -- an opposed pair such as
    # PFK/FBP, or two enzymes for one conversion such as NADH16 and CYTBD --
    # each get a lane of their own, bowed apart.
    #
    # They used to share one axis, each midmarker offset along it, because
    # two parallel *straight* channels draw a closed rectangle with no nodes at
    # its corners, which reads as a cycle (SUCDi/FRD7 drew a false ring beside
    # the real TCA ring). Sharing the axis was worse in a different way: the
    # two reactions are drawn on top of each other, and Q8 -> NADH16 -> CYTBD
    # -> Q8H2 reads as a two-step chain through an intermediate that does not
    # exist. Bowed lanes are a lens, which no one reads as a cycle, and every
    # reaction has a line of its own.
    #
    # Lanes are shared out over the *unordered* pair. Reactions drawn in
    # opposite directions sit on the two opposite edges, and laning each edge
    # on its own put them on the same tracks -- a left lane drawn backwards is
    # the other edge's right lane -- so four iron transporters still drew as
    # two lines.
    siblings = []
    canonical = (sub, prod) if str(sub) <= str(prod) else (prod, sub)
    if sub in pos and prod in pos and boxed is None:
        for u, v in (canonical, canonical[::-1]):
            if cgraph.D.has_edge(u, v):
                siblings.extend(r for r in cgraph.D.edges[u, v]["rxns"] if r not in siblings)
    along = 0.0
    lane = 0.0
    if len(siblings) > 1 and rec.rid in siblings and end_node is not None:
        index = siblings.index(rec.rid)
        lane = (index - (len(siblings) - 1) / 2.0) * LANE_GAP
        if (sub, prod) != canonical:
            lane = -lane
    # A step of a ring keeps the ring's middle empty: the first of its
    # reactions rides the circle, any others bow further *out*, and every
    # cofactor faces away from the centre. Lanes centred on the circle, as
    # between two ordinary metabolites, put one paralog inside the ring with
    # its cofactors fanned across the middle -- isocitrate dehydrogenase's
    # NADP, succinyl-CoA synthetase's ATP and ADP, fumarate reductase's
    # quinones -- in every model with two enzymes for one step.
    ring_centre = arc_centre if len(path) == 2 else None
    if ring_centre is not None:
        chord = _signed_sagitta(path[0], path[1], ring_centre)
        # Not read off `lane`, which is zero for the middle one of three and
        # left malate dehydrogenase's NADP form on top of its NAD form.
        outward = siblings.index(rec.rid) * LANE_GAP if rec.rid in siblings else 0.0
        if outward:
            arc_centre = _bow_centre(path[0], path[1], chord + math.copysign(outward, chord))
    elif lane:
        if len(path) == 2:
            chord = _signed_sagitta(path[0], path[1], arc_centre) if arc_centre else 0.0
            arc_centre = _bow_centre(path[0], path[1], chord + lane)
        else:
            lanes = [(k - (len(siblings) - 1) / 2.0) * LANE_GAP for k in range(len(siblings))]
            rank = sum(1 for other in lanes
                       if other * lane > 0 and abs(other) > abs(lane) + 1e-6)
            path = _offset_polyline(path, lane, rank)

    total = _path_length(path)
    centre = min(max(total / 2.0 + along, total * 0.25), total * 0.75)
    if boxed is not None:
        centre = boxed         # the middle of its lane, not of its whole route
    midpoint, direction = _walk(path, centre)
    offset = min(MARKER_OFFSET, total / 5.0)
    p_in, _ = _walk(path, centre - offset)
    p_out, _ = _walk(path, centre + offset)

    arc_mid = arc_in = arc_out = None
    if arc_centre is not None and len(path) == 2:
        arc = _arc_points(path[0], path[1], arc_centre, along)
        if arc is not None:
            arc_in, arc_mid, arc_out, direction = arc
            midpoint, p_in, p_out = arc_mid, arc_in, arc_out
        else:
            arc_centre = None

    mid_id = builder.add_marker("midmarker", *midpoint)
    in_id = builder.add_marker("multimarker", *p_in)
    out_id = builder.add_marker("multimarker", *p_out)

    segments = {}
    seq = [0]

    def segment(a, b, b1=None, b2=None):
        seq[0] += 1
        segments[f"{rec.rid}_s{seq[0]}"] = {
            "from_node_id": a, "to_node_id": b, "b1": b1, "b2": b2,
        }

    # Backbone chain, with routing bends as multimarkers. Bends have to be
    # split by arc length around the midmarker: emitting them all before it
    # would chain a bend that lies past the midpoint back to the start, which
    # draws the edge as a diagonal across the layers it was routed around.
    arc = [0.0]
    for i in range(len(path) - 1):
        arc.append(arc[-1] + math.hypot(path[i + 1][0] - path[i][0],
                                        path[i + 1][1] - path[i][1]))
    interior = list(zip(path[1:-1], arc[1:-1]))
    # Rungs of a ladder: (distance along the path, (side, rung)) for each.
    consumed, produced = compound.drawn_sides(rec.stoichiometry, rec.consumed, rec.produced)
    stops = [(d, p, None) for p, d in interior]
    for end, mets, sign in (("in", consumed, -1.0), ("out", produced, 1.0)):
        if boxed is not None and len(mets) > FAN_LIMIT:
            for k in range(1, (len(mets) + 1) // 2):
                d = centre + sign * (offset + k * RUNG_PITCH)
                stops.append((d, _walk(path, d)[0], (end, k)))
    stops.sort(key=lambda stop: stop[0])
    before = [(p, rung) for d, p, rung in stops if d < centre - offset]
    after = [(p, rung) for d, p, rung in stops if d > centre + offset]
    rungs = {("in", 0): (in_id, p_in), ("out", 0): (out_id, p_out)}

    if arc_centre is not None and end_node is not None and len(path) == 2:
        # Markers ride the arc, not the chord. Walking the two-point path puts
        # them on the straight line between the two ring members, i.e. inside
        # the circle, and the four chain segments then draw three diagonal
        # chords per arc -- which is both wrong and what was dragging the
        # orthogonality metric down on every ring.
        for marker_id, point in ((mid_id, arc_mid), (in_id, arc_in), (out_id, arc_out)):
            builder.nodes[marker_id]["x"], builder.nodes[marker_id]["y"] = point
        chain = ((start_node, in_id, path[0], arc_in),
                 (in_id, mid_id, arc_in, arc_mid),
                 (mid_id, out_id, arc_mid, arc_out),
                 (out_id, end_node, arc_out, path[1]))
        for a_id, b_id, a_pt, b_pt in chain:
            b1, b2 = _arc_controls(a_pt, b_pt, arc_centre)
            segment(a_id, b_id, b1, b2)
    else:
        upstream = start_node
        for point, rung in before:
            bend = builder.add_marker("multimarker", *point)
            rungs[rung] = (bend, point)
            segment(upstream, bend)
            upstream = bend
        segment(upstream, in_id)
        segment(in_id, mid_id)
        segment(mid_id, out_id)

        if end_node is not None:
            downstream = out_id
            for point, rung in after:
                bend = builder.add_marker("multimarker", *point)
                rungs[rung] = (bend, point)
                segment(downstream, bend)
                downstream = bend
            segment(downstream, end_node)

    # Cofactor fans, both sides of the axis chosen once per reaction.
    fans = [(consumed, False, in_id, p_in), (produced, True, out_id, p_out)]
    if ring_centre is not None:
        left = (-direction[1], direction[0])
        away = ((midpoint[0] - ring_centre[0]) * left[0]
                + (midpoint[1] - ring_centre[1]) * left[1])
        layout = [(1 if away > 0 else -1, STUB_ANGLE)] * 2
    elif boxed is not None:
        # Every lane of a box has its cofactors to its right on the page.
        layout = [(1 if direction[1] < 0 else -1, STUB_ANGLE)] * 2
    elif lane:
        # Outward from the pair, so one lane's cofactors never cross the other.
        layout = [(1 if lane > 0 else -1, STUB_ANGLE)] * 2
    else:
        # A side product that is a main compound of this map is drawn full size.
        layout = _fan_layout(midpoint, direction, occupied,
                             [(anchor_pt, [m in pos for m in mets], forward)
                              for mets, forward, _, anchor_pt in fans], path)
    metabolite_entries = []

    for met_id, forward, anchor_id, anchor_pt in fans:
        if boxed is None or len(met_id) <= FAN_LIMIT:
            continue
        for j, met in enumerate(met_id):
            rung_id, (x, y) = rungs["out" if forward else "in", j // 2]
            sign = 1.0 if forward else -1.0
            side = 1.0 if j % 2 else -1.0
            point = (x + side * RUNG_REACH * abs(direction[1]) + sign * RUNG_RISE * direction[0],
                     y + side * RUNG_REACH * abs(direction[0]) + sign * RUNG_RISE * direction[1])
            info = cgraph.metabolites.get(met, {})
            node_id = builder.add_metabolite(
                met, info.get("name", met), point[0], point[1], primary=False)
            occupied.append(point)
            b1, b2 = _bezier_to_stub((x, y), point, direction, forward)
            if forward:
                segment(rung_id, node_id, b1, b2)
            else:
                segment(node_id, rung_id, b2, b1)

    for (met_id, forward, anchor_id, anchor_pt), (side, angle) in zip(fans, layout):
        if boxed is not None and len(met_id) > FAN_LIMIT:
            continue               # drawn as a ladder above
        stubs = _stub_positions(anchor_pt, direction, side, len(met_id), forward, angle)
        # Where no arrangement of the fan fits, one fault is still not left
        # in: a curve drawn through the metabolite the reaction ends on, which
        # reads as the cofactor coming out of that compound. That one stub
        # stands square to the axis instead, short of the node.
        steep = _upright_angle(len(met_id))
        if steep > angle + 1e-9:
            upright = _stub_positions(anchor_pt, direction, side, len(met_id), forward, steep)
            stubs = [alt if (_curve_through_ends(anchor_pt, point, direction, forward, path)
                             and not _curve_through_ends(anchor_pt, alt, direction, forward, path))
                     else point
                     for point, alt in zip(stubs, upright)]
        for met, point in zip(met_id, stubs):
            info = cgraph.metabolites.get(met, {})
            node_id = builder.add_metabolite(
                met, info.get("name", met), point[0], point[1], primary=False
            )
            occupied.append(point)
            b1, b2 = _bezier_to_stub(anchor_pt, point, direction, forward)
            if forward:
                segment(anchor_id, node_id, b1, b2)
            else:
                # Escher's b1 is the control beside from_node. A substrate stub
                # is the from_node here, so the pair swaps; passed through
                # unswapped, the curve kinked back past the anchor.
                segment(node_id, anchor_id, b2, b1)

    for met, coefficient in rec.stoichiometry.items():
        metabolite_entries.append({"bigg_id": met, "coefficient": float(coefficient)})

    builder.reactions[rec.rid] = {
        "name": rec.name,
        "bigg_id": rec.rid,
        "reversibility": bool(rec.reversible),
        "label_x": float(midpoint[0]) + LABEL_DX,
        "label_y": float(midpoint[1]) + LABEL_DY,
        "gene_reaction_rule": rec.genes,
        "genes": [],
        "metabolites": metabolite_entries,
        "segments": segments,
        "_anchor": (float(midpoint[0]), float(midpoint[1])),
    }


# Curated maps do not print database identifiers. They print short
# conventional names, and they do not print the compartment unless the same
# compound appears in two of them. Switching to the model's full `name` field
# instead ("D-Glucose 6-phosphate") is the obvious move and the wrong one: it
# multiplies label width by four and the collision count explodes.
_ABBREVIATIONS = {
    "accoa": "AcCoA", "succoa": "SucCoA", "coa": "CoA", "acon-c": "cis-Acon",
    "glx": "Glyox", "akg": "aKG", "oaa": "OAA", "pep": "PEP", "pyr": "Pyr",
    "cit": "Cit", "icit": "IsoCit", "succ": "Succ", "fum": "Fum",
    "mal-l": "Mal", "asp-l": "Asp", "glu-l": "Glu", "gln-l": "Gln",
    "ala-l": "Ala", "ser-l": "Ser", "thr-l": "Thr", "lac-d": "Lac",
    "glc-d": "Glc", "g6p": "G6P", "f6p": "F6P", "fdp": "FBP", "dhap": "DHAP",
    "g3p": "G3P", "13dpg": "1,3BPG", "3pg": "3PG", "2pg": "2PG",
    "6pgl": "6PGL", "6pgc": "6PGC", "ru5p-d": "Ru5P", "xu5p-d": "Xu5P",
    "r5p": "R5P", "s7p": "S7P", "e4p": "E4P", "etoh": "EtOH", "acald": "AcAld",
    "actp": "AcP", "ac": "Ac", "for": "Form", "q8": "Q8", "q8h2": "Q8H2",
}

_LABEL_LIMIT = 28


def _label_base(identifier):
    """The species part of an id, as a reader should see it, and its key."""
    base = identity.species(identifier)
    if base.startswith("name:") or identity.opaque(base):
        return None, base
    readable = base.replace("__", "-").replace("_", "-")
    return readable, readable.lower()


def display_label(bigg_id, ambiguous=(), name=None):
    """Short, human-facing label for a metabolite id.

    `mal__L_c` -> `Mal`, or `Mal[c]` when malate also appears in another
    compartment on the same map. BiGG's double-underscore escaping never
    reaches the figure. An id that means nothing to a reader -- Human-GEM's
    `MAM01371c`, Yeast-GEM's `s_0434` -- is labelled by the currency key
    (`atp`) or the metabolite's name instead.
    """
    readable, key = _label_base(bigg_id)
    compartment = identity.compartment(bigg_id)
    if readable is None:
        text = identity.currency(bigg_id)
        if not text:
            text = str(name or bigg_id).strip()
            if compartment and text.endswith("_" + compartment):
                text = text[:-len(compartment) - 1]
            text = text.split(" [")[0].strip() or bigg_id
        if len(text) > _LABEL_LIMIT:
            text = text[:_LABEL_LIMIT - 1].rstrip() + "…"
    else:
        text = _ABBREVIATIONS.get(key, readable)
    if key in ambiguous and compartment and len(compartment) <= 3:
        text = f"{text}[{compartment}]"
    return text


def ambiguous_bases(builder):
    """Metabolite bases that appear in more than one compartment on this map."""
    seen = {}
    for node in builder.nodes.values():
        if node["node_type"] != "metabolite":
            continue
        identifier = node["bigg_id"]
        seen.setdefault(_label_base(identifier)[1], set()).add(identity.compartment(identifier))
    return {key for key, comps in seen.items() if len(comps) > 1}


def apply_display_labels(builder):
    ambiguous = ambiguous_bases(builder)
    for node in builder.nodes.values():
        if node["node_type"] == "metabolite":
            node["label_text"] = display_label(node["bigg_id"], ambiguous, node.get("name"))
    for reaction in builder.reactions.values():
        reaction["label_text"] = reaction["bigg_id"]
    if _OPTS.texts is not None:
        _apply_caller_texts(builder)


def _apply_caller_texts(builder):
    """The caller's own text wins, so the box is reserved for what is drawn.

    Without this a node was placed by `display_label`'s abbreviation -- `pimACP`,
    `thissh`, `ncam` -- while a renderer drawing full names wrote `pimeloyl-ACP`,
    `ThiS-SH` and `nicotinamide` into it: two to four times wider than the box
    kept clear of the arrows. Every label struck through on one set of figure
    panels was a metabolite name for exactly this reason.
    """
    texts = _OPTS.texts
    for node in builder.nodes.values():
        if node.get("node_type") == "metabolite":
            key = str(node.get("bigg_id", ""))
            if key in texts:
                node["label_text"] = texts[key]
    for reaction in builder.reactions.values():
        key = str(reaction.get("bigg_id", ""))
        if key in texts:
            reaction["label_text"] = texts[key]


PRIMARY_RADIUS = 30.0
SECONDARY_RADIUS = 16.0


def _tie_angle(identifier):
    """Which way to part two nodes that sit exactly on each other.

    From the id's bytes, not `hash()`: Python salts string hashes per process,
    so the builtin gave the same answer within one run -- which is all the
    determinism test could see -- and a different one in the next. Coincident
    stubs then parted in a different direction each time the model was drawn.
    """
    return (zlib.crc32(str(identifier).encode("utf-8")) % 360) * math.pi / 180.0


def _separate_nodes(builder, passes=14):
    """Guarantee drawn nodes do not overlap.

    `sugiyama._enforce_separation` guarantees this for the layout, but the
    renderer adds nodes the layout never saw -- one cofactor stub per reaction
    participant -- so the guarantee did not reach the figure. Two reactions
    sharing a main pair can be drawn on identical geometry and stack their
    stubs exactly, which is how 41% of Recon3D cluster maps ended up with
    coincident nodes at distance 0.

    Only nodes the renderer itself created are moved. Backbone nodes come from
    the layered pass, which already separated them; if two of those collide it
    is a layout bug and pushing them apart here would hide it.

    Movability keys off where a node came from, not off its primary flag.
    `_unify_primary` promotes a duplicate stub to primary when the compound is
    primary elsewhere on the map, and keying off the flag meant those promoted
    stubs became untouchable -- converting 558 fixable stub overlaps into
    unfixable "primary" ones.
    """
    nodes = [n for n in builder.nodes.values() if n["node_type"] == "metabolite"]
    if len(nodes) < 2:
        return 0
    by_id = [(node_id, n) for node_id, n in builder.nodes.items()
             if n["node_type"] == "metabolite"]
    joined = set()
    for reaction in builder.reactions.values():
        for segment in reaction["segments"].values():
            a, b = segment["from_node_id"], segment["to_node_id"]
            joined.update(((a, b), (b, a)))

    # A stub's curve is anchored on it by one control point, which has to
    # travel with it: left behind, a stub pushed forty units sideways is
    # reached by a curve still aimed at where it used to be, and arrives with
    # a kink. Nudging and sliding already carry their controls along.
    controls = {}
    for reaction in builder.reactions.values():
        for segment in reaction["segments"].values():
            for end, control in (("from_node_id", "b1"), ("to_node_id", "b2")):
                point = segment.get(control)
                if point:
                    controls.setdefault(id(builder.nodes[segment[end]]), []).append(point)

    def shift(node, dx, dy):
        node["x"] += dx
        node["y"] += dy
        for point in controls.get(id(node), ()):
            point["x"] += dx
            point["y"] += dy

    cell = 2.2 * PRIMARY_RADIUS
    moved = 0
    for _ in range(passes):
        # Lines first, nodes after: where a stub has no room to clear both,
        # the later push is the one that holds, and a cofactor touching a
        # line is the lesser fault than two discs drawn on each other.
        collisions = _clear_edges(builder, by_id, shift)

        grid = {}
        for node in nodes:
            grid.setdefault((int(node["x"] // cell), int(node["y"] // cell)), []).append(node)

        for (cx, cy), members in grid.items():
            neighbours = [other
                          for dx in (-1, 0, 1) for dy in (-1, 0, 1)
                          for other in grid.get((cx + dx, cy + dy), ())]
            for node in members:
                for other in neighbours:
                    if node is other:
                        continue
                    r1 = PRIMARY_RADIUS if node.get("node_is_primary", True) else SECONDARY_RADIUS
                    r2 = PRIMARY_RADIUS if other.get("node_is_primary", True) else SECONDARY_RADIUS
                    needed = r1 + r2 + 6.0
                    dx = node["x"] - other["x"]
                    dy = node["y"] - other["y"]
                    distance = math.hypot(dx, dy)
                    if distance >= needed:
                        continue
                    collisions += 1
                    # Deterministic tie-break when exactly coincident, so the
                    # same input always produces the same output.
                    if distance < 1e-6:
                        angle = _tie_angle(node["bigg_id"])
                        dx, dy, distance = math.cos(angle), math.sin(angle), 1.0
                    push = (needed - distance)
                    ux, uy = dx / distance, dy / distance
                    if not node.get("_anchored"):
                        shift(node, ux * push, uy * push)
                        moved += 1
                    elif not other.get("_anchored"):
                        shift(other, -ux * push, -uy * push)
                        moved += 1
        collisions += _clear_markers(builder, by_id, joined, cell, shift)
        collisions += _clear_own_curves(builder, shift)
        if not collisions:
            break
    return moved


MARKER_RADIUS = {"multimarker": 6.0, "midmarker": 11.0}

EDGE_CLEARANCE = 8.0       # gap kept between a cofactor and another reaction's ink
BACKBONE_HALF = 3.0        # half the drawn weight of a backbone line (svgout)
STUB_HALF = 1.5
HEAD_LENGTH = 46.0         # arrowhead on a backbone, as the exports draw it
HEAD_HALF = 16.0


def _point_to_polyline(x, y, points):
    """(distance, nearest point) from (x, y) to a polyline."""
    best, nearest = float("inf"), points[0]
    for (x1, y1), (x2, y2) in zip(points, points[1:]):
        dx, dy = x2 - x1, y2 - y1
        length = dx * dx + dy * dy
        t = 0.0 if length < 1e-9 else max(0.0, min(1.0, ((x - x1) * dx + (y - y1) * dy) / length))
        px, py = x1 + t * dx, y1 + t * dy
        distance = math.hypot(x - px, y - py)
        if distance < best:
            best, nearest = distance, (px, py)
    return best, nearest


def _clear_edges(builder, metabolites, shift):
    """Push movable stubs off the lines and arrowheads of other reactions.

    Separation compared a stub with metabolites and with markers, never with
    the lines between them, so a cofactor could be set down on another
    reaction's edge: in e_coli_core the phosphate of ATP synthase sat on the
    head of cytochrome bd's arrow into ubiquinone, and the CO2 and NADH of
    pyruvate dehydrogenase on the line of the malic enzyme beside it. A line
    through a node reads as that reaction taking part in it. The line belongs
    to the layout and stays; the stub steps off it, to the side it is already
    on, or towards its own reaction when it sits dead centre.

    A reaction's own backbone counts as well. A stub is placed off the axis
    at its marker, and a route that turns a corner a little further on brings
    one of its own legs back under the stub -- the NADH of malic enzyme sat on
    malic enzyme's own line into pyruvate. Only the reaction's own cofactor
    curves are left out: they fan from the same marker and pass close to each
    other where they leave it.
    """
    nodes = builder.nodes
    owners, anchor = {}, {}
    obstacles = []          # (reaction id, polyline, half width of the ink)
    for rid, reaction in builder.reactions.items():
        signed = heads.coefficients(reaction)
        for segment in reaction["segments"].values():
            a_id, b_id = segment["from_node_id"], segment["to_node_id"]
            a, b = nodes[a_id], nodes[b_id]
            owners.setdefault(a_id, set()).add(rid)
            owners.setdefault(b_id, set()).add(rid)
            points = _segment_points(a, b, segment)
            stub = any(n["node_type"] == "metabolite" and not n.get("node_is_primary", True)
                       for n in (a, b))
            obstacles.append((rid, (a_id, b_id), stub, points,
                              STUB_HALF if stub else BACKBONE_HALF))
            for end_id, end, other_id, tail in ((b_id, b, a_id, points[-2]),
                                                (a_id, a, b_id, points[1])):
                if end["node_type"] == "metabolite":
                    anchor.setdefault(end_id, other_id)
                # The widest part of a backbone arrowhead. A stub beside the
                # line is clear of the line and can still sit on its head.
                if stub or not heads.has_head(reaction, end, signed):
                    continue
                ux, uy, length = _unit(end["x"] - tail[0], end["y"] - tail[1])
                if length < 1e-6:
                    continue
                reach = PRIMARY_RADIUS if end.get("node_is_primary", True) else SECONDARY_RADIUS
                base = (end["x"] - ux * (reach + HEAD_LENGTH), end["y"] - uy * (reach + HEAD_LENGTH))
                obstacles.append((rid, (end_id,), False,
                                  [base, (base[0] + ux * 0.45 * HEAD_LENGTH,
                                          base[1] + uy * 0.45 * HEAD_LENGTH)], HEAD_HALF))

    cell = 160.0
    grid = {}
    for index, (_, _, _, points, _) in enumerate(obstacles):
        seen = set()
        for (x1, y1), (x2, y2) in zip(points, points[1:]):
            steps = int(max(abs(x2 - x1), abs(y2 - y1)) // cell) + 1
            for k in range(steps + 1):
                key = (int((x1 + (x2 - x1) * k / steps) // cell),
                       int((y1 + (y2 - y1) * k / steps) // cell))
                if key not in seen:
                    seen.add(key)
                    grid.setdefault(key, []).append(index)

    hits = 0
    for node_id, node in metabolites:
        if node.get("_anchored"):
            continue
        r = PRIMARY_RADIUS if node.get("node_is_primary", True) else SECONDARY_RADIUS
        mine = owners.get(node_id, ())
        cx, cy = int(node["x"] // cell), int(node["y"] // cell)
        candidates = sorted({index for dx in (-1, 0, 1) for dy in (-1, 0, 1)
                             for index in grid.get((cx + dx, cy + dy), ())})
        worst = None
        for index in candidates:
            rid, ends, stub, points, half = obstacles[index]
            if node_id in ends or (stub and rid in mine):
                continue
            distance, nearest = _point_to_polyline(node["x"], node["y"], points)
            short = r + half + EDGE_CLEARANCE - distance
            if short > 0.0 and (worst is None or short > worst[0]):
                worst = (short, distance, nearest)
        if worst is None:
            continue
        hits += 1
        short, distance, nearest = worst
        ux, uy = node["x"] - nearest[0], node["y"] - nearest[1]
        if distance < 1.0:
            home = nodes.get(anchor.get(node_id))
            if home is not None:
                ux, uy = home["x"] - node["x"], home["y"] - node["y"]
            distance = math.hypot(ux, uy)
            if distance < 1e-6:
                angle = _tie_angle(node["bigg_id"])
                ux, uy, distance = math.cos(angle), math.sin(angle), 1.0
        shift(node, ux / distance * short, uy / distance * short)
    return hits


def _clear_own_curves(builder, shift):
    """Take a cofactor's curve off the full-size metabolites of its own reaction.

    `_clear_edges` leaves a reaction's own cofactor curves alone, because they
    fan from one marker and run close together there. Two things it therefore
    never saw. A stub pushed along by its neighbours can end up beyond the
    metabolite its reaction ends at, and its curve then runs through that
    metabolite: the CoA of acetaldehyde dehydrogenase through acetaldehyde.
    And a participant that is a pathway metabolite elsewhere on the map is
    drawn full size among the stubs (`_unify_primary`), where its neighbours'
    curves were spaced for something half as wide: the biomass reaction's
    NADH and NADP+ ran through its fructose 6-phosphate.

    Whichever of the two can move steps aside -- the full-size participant if
    the renderer placed it, otherwise the stub whose curve it is.
    """
    nodes = builder.nodes
    hits = 0
    for reaction in builder.reactions.values():
        big, curves = {}, []
        for segment in reaction["segments"].values():
            a_id, b_id = segment["from_node_id"], segment["to_node_id"]
            a, b = nodes[a_id], nodes[b_id]
            stub = None
            for node_id, node in ((a_id, a), (b_id, b)):
                if node["node_type"] != "metabolite":
                    continue
                if node.get("node_is_primary", True):
                    big[node_id] = node
                else:
                    stub = (node_id, node)
            if segment.get("b1") and segment.get("b2"):
                ends = {a_id, b_id}
                own = stub or next(((i, n) for i, n in ((a_id, a), (b_id, b))
                                    if n["node_type"] == "metabolite"), None)
                if own is not None:
                    curves.append((ends, own, a, b, segment))
        if not big or not curves:
            continue
        need = PRIMARY_RADIUS + STUB_HALF + EDGE_CLEARANCE
        for ends, (own_id, own), a, b, segment in curves:
            points = _segment_points(a, b, segment)
            for node_id, node in sorted(big.items()):
                if node_id in ends:
                    continue
                distance, nearest = _point_to_polyline(node["x"], node["y"], points)
                short = need - distance
                if short <= 0.0:
                    continue
                ux, uy = nearest[0] - node["x"], nearest[1] - node["y"]
                length = math.hypot(ux, uy)
                if length < 1e-6:
                    angle = _tie_angle(own["bigg_id"])
                    ux, uy, length = math.cos(angle), math.sin(angle), 1.0
                ux, uy = ux / length, uy / length
                if not node.get("_anchored"):
                    shift(node, -ux * short, -uy * short)
                elif not own.get("_anchored"):
                    shift(own, ux * short, uy * short)
                else:
                    continue
                hits += 1
                points = _segment_points(a, b, segment)
    return hits


def _clear_markers(builder, metabolites, joined, cell, shift):
    """Push movable stubs off the markers of reactions they are not joined to.

    Separation used to compare metabolites only with metabolites, so a
    cofactor stub could sit on another reaction's arrow: in e_coli_core the
    CO2 of PEP carboxylase landed on aconitase's midmarker once the
    anaplerotic reactions were drawn beside the TCA ring. Markers belong to
    the layout and stay put; the stub moves.
    """
    grid = {}
    for node_id, node in builder.nodes.items():
        if node["node_type"] in MARKER_RADIUS:
            grid.setdefault((int(node["x"] // cell), int(node["y"] // cell)), []).append(node_id)
    hits = 0
    for node_id, node in metabolites:
        if node.get("_anchored"):
            continue
        r = PRIMARY_RADIUS if node.get("node_is_primary", True) else SECONDARY_RADIUS
        cx, cy = int(node["x"] // cell), int(node["y"] // cell)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for marker_id in grid.get((cx + dx, cy + dy), ()):
                    if (node_id, marker_id) in joined:
                        continue
                    marker = builder.nodes[marker_id]
                    needed = r + MARKER_RADIUS[marker["node_type"]] + 6.0
                    ux, uy = node["x"] - marker["x"], node["y"] - marker["y"]
                    distance = math.hypot(ux, uy)
                    if distance >= needed:
                        continue
                    hits += 1
                    if distance < 1e-6:
                        angle = _tie_angle(node["bigg_id"])
                        ux, uy, distance = math.cos(angle), math.sin(angle), 1.0
                    shift(node, ux / distance * (needed - distance),
                          uy / distance * (needed - distance))
    return hits


def _unify_primary(builder):
    """One compound, one visual code, per figure.

    Primary/secondary is decided per reaction, so acetyl-CoA is the terminal
    intermediate of glycolysis and a grey stub on citrate synthase -- the
    carbon input to the TCA cycle drawn with the same weight as water. If a
    compound is primary anywhere on a map it is primary everywhere on it.
    """
    primary = {n["bigg_id"] for n in builder.nodes.values()
               if n["node_type"] == "metabolite" and n.get("node_is_primary")}
    for node in builder.nodes.values():
        if node["node_type"] == "metabolite" and node["bigg_id"] in primary:
            node["node_is_primary"] = True


def _enforce_secondary(builder):
    """Currency is never drawn as a primary node.

    Main-pair selection is per reaction, so ATP can win the pair in one
    reaction and be a side metabolite in the next -- and the same compound then
    appears in one figure as both a large coloured intermediate and a small grey
    stub. A big orange ATP reads as a pathway intermediate. The rule is global
    per figure, with one escape: if demoting everything would leave no primary
    node at all, the map really is about that chemistry (water transport, ion
    exchange) and the demotion is skipped.
    """
    metabolites = [n for n in builder.nodes.values() if n["node_type"] == "metabolite"]
    demote = [n for n in metabolites
              if n.get("node_is_primary")
              and strip_compartment(n["bigg_id"]) in compound.NEVER_PRIMARY]
    if not demote:
        return
    survivors = sum(1 for n in metabolites
                    if n.get("node_is_primary") and n not in demote)
    if survivors == 0:
        return
    for node in demote:
        node["node_is_primary"] = False


# --------------------------------------------------------------------------
# labels
# --------------------------------------------------------------------------

# Label geometry.
#
# Escher renders a label at `font_size_base` (or the global `gene_font_size`,
# default 18) times a per-kind factor set in Draw.js: 1.1 for a metabolite
# label, 1.5 for a reaction label. Emitting `font_size_base` per label is what
# lets the collision model here be truthful -- the box this code reserves is
# the box the renderer actually draws.
ESCHER_DEFAULT_FONT_BASE = 18.0
METABOLITE_FONT_FACTOR = 1.1
REACTION_FONT_FACTOR = 1.5

# Helvetica/Arial lowercase-and-digits averages a little under 0.6 em.
CHAR_WIDTH_RATIO = 0.58
LINE_HEIGHT_RATIO = 1.25


def text_em(text):
    """Width of a line in em, as Escher sets it: bold sans-serif.

    A flat 0.58 em for every character was up to a fifth out either way, and
    labels placed clear of a line by that estimate were drawn on it. Arial's
    bold widths are also those of Helvetica and Liberation Sans, which are what
    a browser uses for `sans-serif` on the common systems.
    """
    return max(textmetrics.width_em(text, "arial_bold"), CHAR_WIDTH_RATIO)



# Shrinking beats exile. A label two node-widths from its node annotates
# nothing, so when the full size does not fit, step down the ladder rather than
# widen the search. 9 is the floor: below that the text stops being legible at
# the zoom level where a whole pathway is on screen.
FONT_LADDER = (18.0, 15.0, 12.5, 10.5, 9.0)
MIN_FONT_BASE = FONT_LADDER[-1]

_PRIMARY_CLEARANCE = 34.0      # node radius 30 plus a hair
_SECONDARY_CLEARANCE = 20.0
_MARKER_CLEARANCE = 13.0
_SEGMENT_CLEARANCE = 13.0
_STUB_CLEARANCE = 7.0
BOUNDARY_MARGIN = 0.5          # see _Obstacles.hits
# Labels may sit closer to each other than to the drawing: two adjacent labels
# read fine with a hairline between them, and the alternative is pushing one of
# them away from the thing it names. Text does not fill its own box -- ascender
# and descender space is mostly empty -- so a few pixels of box overlap is not
# visible overlap. `metrics` applies the same tolerance, otherwise it reports a
# failure for something deliberately allowed here.
LABEL_OVERLAP_TOLERANCE = 3.0


@dataclass
class LabelOptions:
    """How labels are sized and placed, for a caller that knows its renderer.

    Every field defaults to the engine's own behaviour, so a map built without
    options is the map it always was. The fields exist because the label
    model above is tuned for one viewer at one size -- Escher at an 18-unit
    font with 30-unit nodes -- and a caller drawing at a different scale or in
    a different viewer had to reach into this module's constants to make the
    reservation match what it draws. Each field below names a constant that
    was being patched from outside, and why.

    font_base       Place every label at this one font base instead of walking
                    FONT_LADDER. A figure panel fixes its printed type size,
                    so a label that does not fit must move, never shrink.
    metabolite_factor  Replaces METABOLITE_FONT_FACTOR (1.1, against a
                    reaction's 1.5) for a renderer with a different ratio.
    text_width      callable(line, kind) -> width in em, kind 'reaction' or
                    'metabolite'. Default: `text_em`, the bold sans-serif
                    Escher sets. See `textmetrics` for other tables.
    pad_em          Side bearing added to every label box, in em.
    texts           {model id: text} -- the text the caller will DRAW, for
                    nodes and reactions alike. Without it a node is placed by
                    `display_label`'s short form and a reaction by its id; a
                    renderer that draws something else gets boxes reserved for
                    a different string. ``""`` hides a label: it reserves
                    nothing and is marked ``label_hidden``. ``"\n"`` splits a
                    label into lines.
    drawn_radii     (primary, secondary, marker) as the VIEWER draws them. The
                    node clearances assume this module's own radii (30, 16);
                    Escher draws 20, 10 and 5, so labels are kept a ring of
                    ten units further off every node than they need to be.
    gap_em          Minimum gap between two label boxes, in em. The default
                    LABEL_OVERLAP_TOLERANCE shrinks boxes, i.e. permits a few
                    units of overlap; a positive gap_em expands them instead.
    scale_with_font Scale the segment clearances, the candidate rings and the
                    overlap tolerance with font_base / 18. They are absolute
                    map units proportioned against an 18-unit font, so a map
                    drawn at 40 kept labels a third of a line off an arrow
                    while letting them look only 70 units from their anchor --
                    which is where labels thrown far from their reaction came
                    from. At the default font the scale is exactly 1.
    recover         Give labels that were placed far from what they name a
                    second chance once every label is placed (`_recover`).
                    OFF by default, and deliberately: it only ever moves a
                    label strictly closer, but turning it on changes every
                    map the engine emits, and on the e_coli_core canvas it
                    takes the blank share from under the 0.22 the regression
                    suite holds it to, to 0.242 -- labels pulled in leave
                    tiles packed with more white between them. Turning it on
                    for the published collection is a decision to take with
                    the canvas metrics in view, not a side effect of a merge.
    keep_clear      Boxes (x0, y0, x1, y1) in map units that labels must stay
                    off: things the VIEWER draws that the engine did not --
                    a membrane band, a legend inset -- and so cannot see.
    stamp           Record each label's reserved box on the map as label_w,
                    label_h and label_full (map units; outside the Escher
                    schema like label_text), so a renderer can measure what it
                    draws against what was kept clear for it.
    """
    font_base: Optional[float] = None
    metabolite_factor: Optional[float] = None
    text_width: Optional[Callable] = None
    pad_em: float = 0.0
    texts: Optional[Mapping] = None
    drawn_radii: Optional[tuple] = None
    gap_em: Optional[float] = None
    scale_with_font: bool = True
    recover: bool = False
    keep_clear: tuple = ()
    stamp: bool = False


_OPTS = LabelOptions()


@contextmanager
def label_options(options):
    """Use `options` for every label measurement inside the block.

    The label model is read from module state by `label_box`, which several
    modules call, so options are installed for the duration of a build and
    the previous ones restored however the block exits.
    """
    global _OPTS
    previous = _OPTS
    _OPTS = options if options is not None else LabelOptions()
    try:
        yield _OPTS
    finally:
        _OPTS = previous


def _metabolite_factor():
    return _OPTS.metabolite_factor or METABOLITE_FONT_FACTOR


def _ladder():
    return (_OPTS.font_base,) if _OPTS.font_base else FONT_LADDER


def _font_scale():
    """How much larger than the 18-unit font these labels are drawn."""
    if not _OPTS.scale_with_font or not _OPTS.font_base:
        return 1.0
    return _OPTS.font_base / ESCHER_DEFAULT_FONT_BASE


def _clearances():
    """The obstacle clearances in force: (primary, secondary, marker,
    segment, stub, tolerance)."""
    k = _font_scale()
    if _OPTS.drawn_radii:
        rp, rs, rm = _OPTS.drawn_radii
        # the drawn edge plus a hair: these are node radii, not type sizes,
        # so they do not scale with the font
        primary, secondary, marker = rp + 4.0, rs + 4.0, rm + 4.0
    else:
        primary, secondary, marker = (_PRIMARY_CLEARANCE, _SECONDARY_CLEARANCE,
                                      _MARKER_CLEARANCE)
    if _OPTS.gap_em is not None:
        base = _OPTS.font_base or ESCHER_DEFAULT_FONT_BASE
        tolerance = -_OPTS.gap_em * base * REACTION_FONT_FACTOR
    else:
        tolerance = LABEL_OVERLAP_TOLERANCE * k
    return (primary, secondary, marker, _SEGMENT_CLEARANCE * k,
            _STUB_CLEARANCE * k, tolerance)


def label_box(text, font_base, factor):
    """(width, height) of a label as the renderer will draw it.

    Lines are split on newlines and the widest one sets the width. With
    caller-supplied texts in force, an empty text is a hidden label and
    reserves nothing.
    """
    size = font_base * factor
    text = str(text)
    if text == "" and _OPTS.texts is not None:
        return (0.0, 0.0)
    lines = text.split("\n")
    if _OPTS.text_width is None:
        width = max(text_em(line) for line in lines) * size
    else:
        kind = "reaction" if factor == REACTION_FONT_FACTOR else "metabolite"
        width = max(max(_OPTS.text_width(l, kind) for l in lines),
                    CHAR_WIDTH_RATIO) * size
    if _OPTS.pad_em:
        width += _OPTS.pad_em * size
    height = size * LINE_HEIGHT_RATIO
    if len(lines) > 1:
        height *= len(lines)
    return (width, height)


# Candidate label-box centres relative to the anchor, nearest first. The
# candidates ring the anchor on an ellipse inflated by the label's own half
# extent, so every offset puts the box just clear of the anchor whichever way
# it points. Three rings, all inside one layer pitch: past that the label stops
# reading as a caption for this node, and the font ladder is the better lever.
# Sideways placements come first -- a label beside a node reads better than one
# above or below it -- but the ring is dense enough (12 directions) that a
# crowded region still has somewhere to go.
_CANDIDATE_ARMS = 12
_CANDIDATE_RINGS = (0.0, 26.0, 70.0)


def _candidates(h, v, gap):
    out = []
    for ring in (r * _font_scale() for r in _CANDIDATE_RINGS):
        arms = []
        for index in range(_CANDIDATE_ARMS):
            angle = 2.0 * math.pi * index / _CANDIDATE_ARMS
            cos, sin = math.cos(angle), math.sin(angle)
            arms.append((abs(sin), (h + gap + ring) * cos, (v + gap + ring) * sin))
        arms.sort(key=lambda a: a[0])       # horizontal offsets first
        out.extend((dx, dy) for _, dx, dy in arms)
    return out


class _Obstacles:
    """Uniform-grid index over nodes, edges and already-placed labels.

    Label placement is quadratic without it -- a genome-scale map has thousands
    of labels and tens of thousands of segments -- and the whole point of the
    pass is that it can afford to check every obstacle rather than guessing.
    """

    CELL = 220.0

    def __init__(self):
        self.cells = {}

    def _key(self, x, y):
        return (int(x // self.CELL), int(y // self.CELL))

    def _insert(self, x, y, item):
        self.cells.setdefault(self._key(x, y), []).append(item)

    def add_point(self, x, y, clearance):
        self._insert(x, y, ("point", x, y, clearance))

    def add_segment(self, x1, y1, x2, y2, clearance):
        item = ("segment", (x1, y1, x2, y2), clearance)
        steps = max(1, int(math.hypot(x2 - x1, y2 - y1) / self.CELL) + 1)
        seen = set()
        for i in range(steps + 1):
            t = i / steps
            key = self._key(x1 + (x2 - x1) * t, y1 + (y2 - y1) * t)
            if key not in seen:
                seen.add(key)
                self.cells.setdefault(key, []).append(item)

    def add_box(self, left, top, right, bottom):
        item = ("box", left, top, right, bottom)
        for cx in range(int(left // self.CELL), int(right // self.CELL) + 1):
            for cy in range(int(top // self.CELL), int(bottom // self.CELL) + 1):
                self.cells.setdefault((cx, cy), []).append(item)

    def hits(self, left, top, right, bottom):
        checked = set()
        for cx in range(int((left - self.CELL) // self.CELL),
                        int((right + self.CELL) // self.CELL) + 1):
            for cy in range(int((top - self.CELL) // self.CELL),
                            int((bottom + self.CELL) // self.CELL) + 1):
                for item in self.cells.get((cx, cy), ()):
                    if id(item) in checked:
                        continue
                    checked.add(id(item))
                    if item[0] == "point":
                        _, x, y, clearance = item
                        # A hair of margin: a label placed exactly on the
                        # clearance boundary passes or fails on float rounding,
                        # and `metrics` recomputes the box from the stored
                        # left edge and width, so it came out the other way --
                        # one Yeast-GEM label read as sitting on a node.
                        clearance += BOUNDARY_MARGIN
                        if (left - clearance < x < right + clearance
                                and top - clearance < y < bottom + clearance):
                            return True
                    elif item[0] == "segment":
                        _, (x1, y1, x2, y2), clearance = item
                        clearance += BOUNDARY_MARGIN
                        if _segment_hits_box(x1, y1, x2, y2,
                                             left - clearance, top - clearance,
                                             right + clearance, bottom + clearance):
                            return True
                    else:
                        _, bl, bt, br, bb = item
                        if not (right < bl or left > br or bottom < bt or top > bb):
                            return True
        return False


def _segment_hits_box(x1, y1, x2, y2, left, top, right, bottom):
    """Liang-Barsky clip test."""
    if max(x1, x2) < left or min(x1, x2) > right:
        return False
    if max(y1, y2) < top or min(y1, y2) > bottom:
        return False
    dx, dy = x2 - x1, y2 - y1
    t0, t1 = 0.0, 1.0
    for p, q in ((-dx, x1 - left), (dx, right - x1), (-dy, y1 - top), (dy, bottom - y1)):
        if abs(p) < 1e-12:
            if q < 0:
                return False
            continue
        r = q / p
        if p < 0:
            if r > t1:
                return False
            t0 = max(t0, r)
        else:
            if r < t0:
                return False
            t1 = min(t1, r)
    return t0 <= t1


def _segment_points(a, b, segment, steps=10):
    """A segment as a polyline: its two ends, or its Bezier sampled."""
    p0, p3 = (a["x"], a["y"]), (b["x"], b["y"])
    if not (segment.get("b1") and segment.get("b2")):
        return [p0, p3]
    b1 = (segment["b1"]["x"], segment["b1"]["y"])
    b2 = (segment["b2"]["x"], segment["b2"]["y"])
    out = []
    for i in range(steps + 1):
        t = i / steps
        m = 1.0 - t
        out.append((m ** 3 * p0[0] + 3 * m * m * t * b1[0] + 3 * m * t * t * b2[0] + t ** 3 * p3[0],
                    m ** 3 * p0[1] + 3 * m * m * t * b1[1] + 3 * m * t * t * b2[1] + t ** 3 * p3[1]))
    return out


FAR_STEP = 60.0            # ring spacing when a label has to look further out
FAR_LIMIT = 20000.0


def _place_far(obstacles, text, factor, anchor_x, anchor_y):
    """The nearest free place for a label at the smallest size, at any distance."""
    floor = _ladder()[-1]
    width, height = label_box(text, floor, factor)
    half_w, half_v = width / 2.0, height / 2.0
    radius = FAR_STEP * 2
    while radius < FAR_LIMIT:
        arms = max(16, int(2.0 * math.pi * radius / FAR_STEP))
        ring = []
        for index in range(arms):
            angle = 2.0 * math.pi * index / arms
            ring.append((abs(math.sin(angle)), radius * math.cos(angle),
                         radius * math.sin(angle)))
        ring.sort(key=lambda a: a[0])           # beside before above or below
        for _, dx, dy in ring:
            cx, cy = anchor_x + dx, anchor_y + dy
            if not obstacles.hits(cx - half_w, cy - half_v, cx + half_w, cy + half_v):
                return (cx, cy, half_w, half_v, floor)
        radius += FAR_STEP
    return (anchor_x + FAR_LIMIT, anchor_y, half_w, half_v, floor)


def _place_labels(builder):
    """Place every label near the thing it names, shrinking it if it must.

    Nodes and edges are final by this point; labels are the only thing allowed
    to move. `layout_algorithm.md` asks that a label never overlap a node, an edge,
    or another label, and the previous version satisfied that by widening the
    search until something was free -- which left labels hundreds of pixels
    from their node, annotating nothing. So the near search comes first and
    the font ladder absorbs the pressure there; only a label that fits nowhere
    near, even at the minimum size, goes further out (`_place_far`). It never
    overlaps: text on a node or an edge makes both unreadable.

    Longest labels go first: they are both hardest to fit and most damaging
    when they land on something.
    """
    obstacles = _drawing_obstacles(builder)
    tolerance = _clearances()[5]

    targets = []
    for node in builder.nodes.values():
        if node["node_type"] == "metabolite":
            targets.append((node, node.get("label_text", node["bigg_id"]),
                            node["x"], node["y"], _metabolite_factor()))
    # Primaries first: the backbone must be readable, and in a dense cluster
    # there is not room for everything. Within each class, longest first.
    targets.sort(key=lambda t: (not t[0].get("node_is_primary", True), -len(t[1])))
    reaction_targets = []
    anchors = {}
    for key, reaction in builder.reactions.items():
        anchor_x, anchor_y = reaction.pop("_anchor")
        anchors[key] = (anchor_x, anchor_y)
        # By the text that will be drawn. This was the reaction id, and for a
        # reaction `apply_display_labels` sets label_text to that same id, so
        # nothing changes by default -- but a caller drawing its own reaction
        # names was having boxes reserved for the id.
        reaction_targets.append((reaction,
                                 reaction.get("label_text", reaction["bigg_id"]),
                                 anchor_x, anchor_y, REACTION_FONT_FACTOR))
    reaction_targets.sort(key=lambda t: -len(t[1]))
    # Reaction labels rank between primary and secondary metabolites: naming
    # the step matters more than naming its cofactors.
    primaries = [t for t in targets if t[0].get("node_is_primary", True)]
    secondaries = [t for t in targets if not t[0].get("node_is_primary", True)]
    targets = primaries + reaction_targets + secondaries

    crowded = 0
    for holder, text, anchor_x, anchor_y, factor in targets:
        placed = None
        if label_box(text, _ladder()[0], factor)[0] <= 0.0:
            # hidden by the caller: nothing to place, nothing to reserve
            holder["label_x"], holder["label_y"] = anchor_x, anchor_y
            holder["label_hidden"] = True
            continue

        # Nearest placement wins over largest font: a caption that has drifted
        # away from its node is a worse failure than a slightly smaller one.
        for font_base in _ladder():
            width, height = label_box(text, font_base, factor)
            half_w, half_v = width / 2.0, height / 2.0
            gap = max(6.0, 0.35 * height)
            for dx, dy in _candidates(half_w, half_v, gap):
                cx, cy = anchor_x + dx, anchor_y + dy
                if not obstacles.hits(cx - half_w, cy - half_v,
                                      cx + half_w, cy + half_v):
                    placed = (cx, cy, half_w, half_v, font_base)
                    break
            if placed:
                break

        if placed is None:
            # Nothing free close by, even at the smallest size. Text over a
            # node or an edge is never acceptable -- it makes both unreadable --
            # so look further out, ring by ring, until there is room. There
            # always is, eventually, past the edge of the drawing.
            #
            # This used to accept the overlap for backbone and reaction labels
            # and hide cofactor labels instead. Hiding only works in our own
            # renderers: Escher does not know `label_hidden` and drew those
            # labels where they were, on top of whatever was there.
            placed = _place_far(obstacles, text, factor, anchor_x, anchor_y)
            crowded += 1

        cx, cy, half_w, half_v, font_base = placed
        holder["label_x"] = cx - half_w
        holder["label_y"] = cy
        if font_base != ESCHER_DEFAULT_FONT_BASE:
            holder["font_size_base"] = font_base
        holder.pop("label_hidden", None)
        obstacles.add_box(cx - half_w + tolerance,
                          cy - half_v + tolerance,
                          cx + half_w - tolerance,
                          cy + half_v - tolerance)

    if _OPTS.recover:
        _recover(builder, anchors)
    if _OPTS.stamp:
        _stamp(builder)
    return crowded


def _drawing_obstacles(builder, margin=1.0, steps=10):
    """Nodes and segments as obstacles, at the clearances in force.

    `margin` and `steps` exist for the recovery pass, which searches far
    harder than the first sweep and so must not trust the approximations
    the first sweep can get away with.
    """
    primary, secondary, marker, seg, stub_c, _tol = _clearances()
    obstacles = _Obstacles()
    for node in builder.nodes.values():
        if node["node_type"] == "metabolite":
            clearance = (primary if node.get("node_is_primary", True)
                         else secondary)
        else:
            clearance = marker
        obstacles.add_point(node["x"], node["y"], clearance * margin)
    for reaction in builder.reactions.values():
        for segment in reaction["segments"].values():
            a = builder.nodes.get(segment["from_node_id"])
            b = builder.nodes.get(segment["to_node_id"])
            if a is None or b is None:
                continue
            stub = any(n["node_type"] == "metabolite" and not n.get("node_is_primary", True)
                       for n in (a, b))
            clearance = stub_c if stub else seg
            # A curve is an obstacle along the curve. Its chord, which is what
            # this used to add, runs through the empty middle of a bowed lane
            # or a ring and kept labels off exactly the wrong place.
            points = _segment_points(a, b, segment, steps=steps)
            for (x1, y1), (x2, y2) in zip(points, points[1:]):
                obstacles.add_segment(x1, y1, x2, y2, clearance * margin)
    for box in _OPTS.keep_clear or ():
        obstacles.add_box(*box)
    return obstacles


class _BoxGrid:
    """Label boxes that can be taken out again, which `_Obstacles` cannot."""

    CELL = 220.0

    def __init__(self):
        self.cells, self.boxes = {}, {}

    def _keys(self, box):
        x0, y0, x1, y1 = box
        for cx in range(int(x0 // self.CELL), int(x1 // self.CELL) + 1):
            for cy in range(int(y0 // self.CELL), int(y1 // self.CELL) + 1):
                yield (cx, cy)

    def add(self, key, box):
        self.boxes[key] = box
        for k in self._keys(box):
            self.cells.setdefault(k, set()).add(key)

    def remove(self, key):
        box = self.boxes.pop(key, None)
        if box is not None:
            for k in self._keys(box):
                self.cells.get(k, set()).discard(key)

    def hits(self, box):
        x0, y0, x1, y1 = box
        seen = set()
        for k in self._keys(box):
            for other in self.cells.get(k, ()):
                if other in seen:
                    continue
                seen.add(other)
                bx0, by0, bx1, by1 = self.boxes[other]
                if not (x1 < bx0 or x0 > bx1 or y1 < by0 or y0 > by1):
                    return True
        return False


def _box_distance(box, points):
    x0, y0, x1, y1 = box
    best = float("inf")
    for px, py in points:
        dx = max(x0 - px, 0.0, px - x1)
        dy = max(y0 - py, 0.0, py - y1)
        d = math.hypot(dx, dy)
        if d < best:
            best = d
    return best


# The recovery pass. It searches up to 1,920 positions per label against the
# first sweep's 36, which takes it into the places where the obstacle model is
# only approximately right -- a Bezier entered as ten straight pieces cuts the
# inside of every bend -- so it samples curves nearly three times as finely
# and holds every clearance a little wider than the first sweep does.
RECOVER_SWEEPS = 6
RECOVER_TRIGGER_LINES = 1.0
RECOVER_ANGLES = 24
RECOVER_STEP_LINES = 0.25
RECOVER_MAX_RINGS = 80
RECOVER_MARGIN = 1.15
RECOVER_STEPS = 28


def _recover(builder, anchors):
    """A second chance for every label placed far from what it names.

    `_place_labels` is one sweep, longest first, with no backtracking: a label
    placed early becomes an obstacle for every later one and is never
    reconsidered, and a label that finds nothing free near its anchor goes to
    `_place_far`, which takes the nearest free position AT ANY DISTANCE. On a
    crowded map that is outside the drawing -- a reaction name 22 mm from its
    own arrow on a 165 mm figure panel was the case that prompted this.

    Once every label is down, each one further from its anchor than it needs
    to be is lifted out -- its own box removed from the obstacles, which the
    single sweep cannot do -- and the nearest position that collides with
    nothing is searched for. A move is taken only if it is STRICTLY closer, so
    no label ends up further away than it was. The worst go first, because a
    label that moves frees the position that was blocking another, and the
    sweep repeats until nothing moves.
    """
    tolerance = _clearances()[5]
    primary, secondary, _marker, seg, _stub, _tol = _clearances()
    static = _drawing_obstacles(builder, margin=RECOVER_MARGIN,
                                steps=RECOVER_STEPS)

    labels = []           # (key, holder, factor, points, cx0, cy0, minimum)
    for key, node in builder.nodes.items():
        if node.get("node_type") != "metabolite" or "label_x" in node and node.get("label_hidden"):
            continue
        if "label_x" not in node:
            continue
        minimum = (primary if node.get("node_is_primary", True) else secondary)
        labels.append((("n", key), node, _metabolite_factor(),
                       [(node["x"], node["y"])], node["x"], node["y"], minimum))
    for key, reaction in builder.reactions.items():
        if "label_x" not in reaction or reaction.get("label_hidden"):
            continue
        points = []
        for segment in reaction["segments"].values():
            a = builder.nodes.get(segment["from_node_id"])
            b = builder.nodes.get(segment["to_node_id"])
            if a is not None and b is not None:
                points.extend(_segment_points(a, b, segment, steps=RECOVER_STEPS))
        if not points:
            continue
        ax, ay = anchors.get(key, (points[0][0], points[0][1]))
        labels.append((("r", key), reaction, REACTION_FONT_FACTOR, points,
                       ax, ay, seg))

    def box_of(holder, factor):
        text = holder.get("label_text", holder.get("bigg_id", ""))
        base = holder.get("font_size_base", ESCHER_DEFAULT_FONT_BASE)
        w, h = label_box(text, base, factor)
        return (holder["label_x"], holder["label_y"] - h / 2.0,
                holder["label_x"] + w, holder["label_y"] + h / 2.0), w, h

    grid = _BoxGrid()
    for key, holder, factor, _p, _x, _y, _m in labels:
        box, w, _h = box_of(holder, factor)
        if w > 0:
            grid.add(key, (box[0] + tolerance, box[1] + tolerance,
                           box[2] - tolerance, box[3] - tolerance))

    for _sweep in range(RECOVER_SWEEPS):
        order = []
        for item in labels:
            key, holder, factor, points = item[0], item[1], item[2], item[3]
            box, w, h = box_of(holder, factor)
            if w > 0:
                order.append((-_box_distance(box, points), item))
        order.sort(key=lambda t: t[0])
        moved = 0
        for _neg, (key, holder, factor, points, cx0, cy0, minimum) in order:
            box, w, h = box_of(holder, factor)
            now = _box_distance(box, points)
            if (now <= RECOVER_TRIGGER_LINES * h
                    or now <= minimum * RECOVER_MARGIN + 0.25 * h):
                continue
            half_w, half_v = w / 2.0, h / 2.0
            gap = max(6.0, 0.35 * h)
            step = max(1.0, RECOVER_STEP_LINES * h)
            grid.remove(key)
            best = None
            for ring in range(RECOVER_MAX_RINGS):
                radius = gap + ring * step
                if radius > now + half_w + half_v:
                    break
                found = []
                for index in range(RECOVER_ANGLES):
                    angle = 2.0 * math.pi * index / RECOVER_ANGLES
                    cx = cx0 + (half_w + radius) * math.cos(angle)
                    cy = cy0 + (half_v + radius) * math.sin(angle)
                    cand = (cx - half_w, cy - half_v, cx + half_w, cy + half_v)
                    d = _box_distance(cand, points)
                    if d < now:
                        # beside reads better than above or below
                        found.append((abs(math.sin(angle)), d, cand, cx, cy))
                found.sort()
                for _side, d, cand, cx, cy in found:
                    if static.hits(*cand) or grid.hits(cand):
                        continue
                    best = (cx - half_w, cy)
                    break
                if best:
                    break
            if best:
                holder["label_x"], holder["label_y"] = best
                moved += 1
            box, w, h = box_of(holder, factor)
            grid.add(key, (box[0] + tolerance, box[1] + tolerance,
                           box[2] - tolerance, box[3] - tolerance))
        if not moved:
            break


def _stamp(builder):
    """Write each label's reserved box onto the map, in map units."""
    for node in builder.nodes.values():
        if node.get("node_type") != "metabolite" or "label_x" not in node:
            continue
        text = node.get("label_text", node.get("bigg_id", ""))
        base = node.get("font_size_base", ESCHER_DEFAULT_FONT_BASE)
        w, h = label_box(text, base, _metabolite_factor())
        node["label_w"], node["label_h"] = round(w, 2), round(h, 2)
        node["label_full"] = text
    for reaction in builder.reactions.values():
        if "label_x" not in reaction:
            continue
        text = reaction.get("label_text", reaction.get("bigg_id", ""))
        base = reaction.get("font_size_base", ESCHER_DEFAULT_FONT_BASE)
        w, h = label_box(text, base, REACTION_FONT_FACTOR)
        reaction["label_w"], reaction["label_h"] = round(w, 2), round(h, 2)
        reaction["label_full"] = text


def place_labels(escher_map, options=None):
    """Place (or re-place) every label of an already-built Escher map.

    For a map whose nodes were arranged by hand after `build_escher_map` --
    a transport inventory laid across a membrane, say -- the labels the
    engine placed belong to the old geometry and, if the caller draws at a
    different size, to the wrong font as well. This runs the same placement
    and recovery on the map as it now stands, under `options`, and returns
    the number of labels that had to go far.
    """
    body = escher_map[1]

    class _Shim:
        pass

    shim = _Shim()
    shim.nodes = body["nodes"]
    shim.reactions = body["reactions"]
    for reaction in shim.reactions.values():
        marker = None
        for segment in reaction.get("segments", {}).values():
            for end in (segment.get("from_node_id"), segment.get("to_node_id")):
                n = shim.nodes.get(end)
                if n is not None and n.get("node_type") == "midmarker":
                    marker = n
        if marker is not None:
            reaction["_anchor"] = (marker["x"], marker["y"])
        else:
            pts = [(shim.nodes[e]["x"], shim.nodes[e]["y"])
                   for seg in reaction.get("segments", {}).values()
                   for e in (seg.get("from_node_id"), seg.get("to_node_id"))
                   if e in shim.nodes]
            reaction["_anchor"] = (sum(p[0] for p in pts) / len(pts),
                                   sum(p[1] for p in pts) / len(pts)) if pts \
                else (reaction.get("label_x", 0.0), reaction.get("label_y", 0.0))
    with label_options(options):
        if _OPTS.texts is not None:
            _apply_caller_texts(shim)
        return _place_labels(shim)


TEXT_LABEL_FONT_FACTOR = 3.0      # Draw.js scales a free text label by 3


def _canvas(builder, padding=None):
    """Canvas that contains every node and every label.

    Sizing from node coordinates alone clips whatever hangs past them -- which
    is every label, and most visibly the attribution line along the bottom.
    """
    xs, ys = [], []
    for node in builder.nodes.values():
        xs.append(node["x"])
        ys.append(node["y"])
        if "label_x" in node:
            size = node.get("font_size_base", ESCHER_DEFAULT_FONT_BASE) * METABOLITE_FONT_FACTOR
            xs.extend((node["label_x"],
                       node["label_x"]
                       + text_em(node.get("label_text", node["bigg_id"])) * size))
            ys.extend((node["label_y"] - size * LINE_HEIGHT_RATIO / 2.0,
                       node["label_y"] + size * LINE_HEIGHT_RATIO / 2.0))
    for reaction in builder.reactions.values():
        size = reaction.get("font_size_base", ESCHER_DEFAULT_FONT_BASE) * REACTION_FONT_FACTOR
        xs.extend((reaction["label_x"],
                   reaction["label_x"] + text_em(reaction["bigg_id"]) * size))
        ys.extend((reaction["label_y"] - size * LINE_HEIGHT_RATIO / 2.0,
                   reaction["label_y"] + size * LINE_HEIGHT_RATIO / 2.0))
    for label in builder.text_labels.values():
        size = label.get("font_size_base", ESCHER_DEFAULT_FONT_BASE) * TEXT_LABEL_FONT_FACTOR
        xs.extend((label["x"],
                   label["x"] + text_em(label.get("text", "")) * size))
        ys.extend((label["y"] - size * LINE_HEIGHT_RATIO / 2.0,
                   label["y"] + size * LINE_HEIGHT_RATIO / 2.0))

    if not xs:
        return {"x": 0.0, "y": 0.0, "width": 1000.0, "height": 1000.0}
    if padding is None:
        # Proportional, not fixed: a flat 400 on each side is a sensible margin
        # for a pathway map and most of the canvas for a two-node cluster.
        padding = max(150.0, 0.06 * max(max(xs) - min(xs), max(ys) - min(ys)))
    return {
        "x": min(xs) - padding,
        "y": min(ys) - padding,
        "width": (max(xs) - min(xs)) + 2 * padding,
        "height": (max(ys) - min(ys)) + 2 * padding,
    }


TITLE_FONT_BASE = 26.0             # map title
TITLE_MIN_FONT_BASE = 12.0         # still a title, beside 18-point metabolites x 1.1
TITLE_MIN_WIDTH = 900.0            # a single node's map may still carry a title
TITLE_CLEARANCE = 50.0             # title's lower edge to the top row's centres
ATTRIBUTION_FONT_BASE = 8.0        # a credit line, not a title


def _content_top(builder):
    tops = [n["y"] for n in builder.nodes.values()]
    for node in builder.nodes.values():
        if "label_y" in node:
            tops.append(node["label_y"])
    for reaction in builder.reactions.values():
        tops.append(reaction["label_y"])
    return min(tops) if tops else 0.0


def _title(builder, canvas, text):
    """Name the figure.

    Every emitted map previously carried exactly one text label and it was the
    author credit -- a figure with a byline and no title, which is precisely
    backwards. Title, region caption, reaction, metabolite gives the three-level
    size hierarchy a reader needs to enter the figure.
    """
    if not text:
        return
    # Above the content, not inside the canvas padding. Placing it at a fixed
    # offset from the canvas edge put it on top of the network whenever the
    # proportional padding was smaller than the title itself -- free text was
    # 20 of 207 flagged label collisions.
    #
    # No wider than the drawing. A title set at full size across a narrow
    # pathway widens the canvas to fit it, and everything right of the drawing
    # is then empty: a two-pathway column under a 55-character title was half
    # blank. The title shrinks instead, down to a size that still reads as one.
    xs = [n["x"] for n in builder.nodes.values()]
    room = max(max(xs) - min(xs) if xs else 0.0, TITLE_MIN_WIDTH)
    per_point = text_em(text) * TEXT_LABEL_FONT_FACTOR
    font = max(TITLE_MIN_FONT_BASE, min(TITLE_FONT_BASE, room / max(per_point, 1e-9)))
    height = font * TEXT_LABEL_FONT_FACTOR * LINE_HEIGHT_RATIO
    # The gap is measured from the title's lower edge, not its size: offset by
    # its own height, a shrunken title came down onto the top row of nodes.
    builder.text_labels["map_title"] = {
        "x": canvas["x"] + 60.0,
        "y": _content_top(builder) - height / 2.0 - TITLE_CLEARANCE,
        "text": text,
        "font_size_base": round(font, 1),
    }


def _attribution(builder, canvas, author):
    # Free text labels render at 3x their base size, so the default 18 would
    # make a 38-character credit line wider than a single-pathway map and drag
    # the canvas out with it.
    builder.text_labels["attribution"] = {
        "x": canvas["x"] + 60.0,
        "y": canvas["y"] + canvas["height"] - 60.0,
        "text": f"Created by {author}",
        "font_size_base": ATTRIBUTION_FONT_BASE,
    }


def annotate_pathways(escher_map, parts, region=None):
    """Record which pathway each reaction of a map belongs to.

    `parts` is [(pathway name, reactions or reaction ids)]. Written once, in
    the map header, as `pathways`: [{name, region, reactions}] with reaction
    keys as they appear in this map. A viewer uses it to select or move a
    whole pathway at once; nothing in the drawing depends on it.
    """
    present = escher_map[1]["reactions"]
    entries = []
    for name, reactions in parts:
        ids = [getattr(r, "id", r) for r in reactions]
        keys = [i for i in ids if i in present]
        if keys:
            entries.append({"name": name, "region": region, "reactions": keys})
    if entries:
        escher_map[0]["pathways"] = entries
    return escher_map


# Escher sets a label's (label_x, label_y) as the start of its text's
# *baseline* (Draw.js translates the <text> there with no dominant-baseline;
# the viewer fork's labels.js measures a box from y - 0.8 em to y + 0.25 em).
# Everything here -- the label placer, `metrics`, `compose`, the SVG and PDF
# writers -- takes it as the left end of the text's *centre line*. In memory
# that is one consistent convention; in a file it put every label about a
# quarter of an em higher in the viewer than where it was placed, and a label
# placed to just clear a line could land on it: 0.095 collisions per reaction
# on the twelve hand-drawn comparison maps, where the centre reading gives
# none. So a file is written in Escher's convention and read back into ours.
BASELINE_DROP = 0.275      # em from the centre of Escher's text box down to its baseline
LABEL_ANCHOR_KEY = "label_anchor"


def _label_holders(body):
    for node in body.get("nodes", {}).values():
        if node.get("node_type") == "metabolite" and "label_y" in node:
            yield node, "label_y", METABOLITE_FONT_FACTOR
    for reaction in body.get("reactions", {}).values():
        if "label_y" in reaction:
            yield reaction, "label_y", REACTION_FONT_FACTOR
    for label in body.get("text_labels", {}).values():
        if "y" in label:
            yield label, "y", TEXT_LABEL_FONT_FACTOR


def _shift_labels(escher_map, sign):
    import copy
    out = copy.deepcopy(escher_map)
    for holder, key, factor in _label_holders(out[1]):
        size = holder.get("font_size_base", ESCHER_DEFAULT_FONT_BASE) * factor
        holder[key] = holder[key] + sign * BASELINE_DROP * size
    return out


def to_viewer(escher_map):
    """A copy with every label anchor moved to Escher's baseline convention."""
    if escher_map[0].get(LABEL_ANCHOR_KEY) == "baseline":
        return escher_map
    out = _shift_labels(escher_map, +1.0)
    out[0][LABEL_ANCHOR_KEY] = "baseline"
    return out


def from_viewer(escher_map):
    """A map read from a file, with its label anchors back on the text's centre line.

    Only a file this writer marked is moved; a hand-drawn or older map is
    returned as it is, since nothing says which convention it was drawn under.
    """
    if escher_map[0].get(LABEL_ANCHOR_KEY) != "baseline":
        return escher_map
    out = _shift_labels(escher_map, -1.0)
    del out[0][LABEL_ANCHOR_KEY]
    return out


# Escher as it is distributed reads neither `label_text` nor `font_size_base`:
# it writes the BiGG id, a compound's at 20 px, a reaction's at 30, free text at
# 50 (its embedded stylesheet). The viewer in this project's fork reads both.
STOCK_COMPOUND_PX, STOCK_REACTION_PX, STOCK_TEXT_PX = 20.0, 30.0, 50.0


def stock_label_options(reactions):
    """Labels placed for Escher as it is distributed: full ids, fixed sizes."""
    ids = {m.id for r in reactions for m in r.metabolites} | {r.id for r in reactions}
    return LabelOptions(font_base=STOCK_REACTION_PX / REACTION_FONT_FACTOR,
                        metabolite_factor=STOCK_COMPOUND_PX * REACTION_FONT_FACTOR
                        / STOCK_REACTION_PX,
                        texts={i: i for i in ids}, scale_with_font=False)


def as_stock(escher_map):
    """The map with the text and sizes Escher as distributed draws it with."""
    import copy
    out = copy.deepcopy(escher_map)
    for node in out[1]["nodes"].values():
        if node["node_type"] == "metabolite":
            node["label_text"] = node["bigg_id"]
            node["font_size_base"] = STOCK_COMPOUND_PX / METABOLITE_FONT_FACTOR
    for reaction in out[1]["reactions"].values():
        reaction["label_text"] = reaction["bigg_id"]
        reaction["font_size_base"] = STOCK_REACTION_PX / REACTION_FONT_FACTOR
    for label in out[1].get("text_labels", {}).values():
        label["font_size_base"] = STOCK_TEXT_PX / TEXT_LABEL_FONT_FACTOR
    return out


def load(path):
    """Read one Escher map written by `save`, in the in-memory convention."""
    with open(path, encoding="utf-8") as handle:
        return from_viewer(json.load(handle))


def save(escher_map, path):
    """Write one Escher map, compactly, with labels anchored as Escher draws them.

    These files are read by software, not by people -- Escher loads them, and
    the map picker fetches them over HTTP one at a time. Indenting them costs
    43% of the file size for nothing: across the 2623-map BiGG collection that
    is 841 MB against 480 MB, doubling both the clone and every fetch the
    viewer makes.
    """
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(to_viewer(escher_map), handle, separators=(",", ":"))
