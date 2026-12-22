"""Acceptance metrics (layout_algorithm.md S9).

These are what separate the positive templates from the force-directed
negatives numerically, so they double as a regression gate: a change that
improves one pathway by eye but wrecks these on the other hundred models is
not an improvement.

Computed on the emitted Escher map, not on internal state, so they measure
what a reader actually sees.
"""

import math

TARGETS = {
    "axis_aligned": (0.90, None),
    "crossings_per_edge": (None, 0.05),
    "longest_run_ratio": (0.15, None),
    "min_separation_ratio": (1.0, None),
    "label_overlaps": (None, 0),
    "label_on_node": (None, 0),
    "label_on_edge": (None, 0),
    "hairball_index": (None, 3.0),
    "occupancy": (0.10, 0.85),
    "aspect_ratio": (0.35, 3.0),
}

# What curated practice actually measures, from the 117 distinct KEGG pathway
# drawings in `benchmarks/results/kegg_calibration.json` (p10/p90).
#
# This is a *reference band, not a gate*, and the distinction is deliberate.
# TARGETS above are engineering thresholds, and where they differ from curation
# they have been left alone rather than moved to whatever flatters the output:
#
#   crossings_per_edge  our gate 0.05 is STRICTER than the curated p90 of
#                       0.115. Loosening it to match would make our maps pass
#                       more easily, which is not a calibration.
#   hairball_index      our gate 3.0 is LOOSER than the curated p90 of 1.964.
#                       Tightening it would be the honest direction and our
#                       own median of 2.95 would then fail -- which is a real
#                       limitation, recorded here rather than gated away.
#   aspect_ratio        our band is wider than curation at both ends, because
#                       an unbranched pathway legitimately draws as a tall
#                       column and folding it to hit a target would be worse.
#
# An earlier commit was titled "calibrate the acceptance gates against 332
# curated KEGG pathways" and changed no gate at all. Nothing here is calibrated
# against anything; this constant is the measurement that claim implied.
CURATED_REFERENCE = {
    "crossings_per_edge": (0.000, 0.115),
    "hairball_index": (1.000, 1.964),
    "aspect_ratio": (0.703, 2.039),
}

from .render import (CHAR_WIDTH_RATIO, ESCHER_DEFAULT_FONT_BASE,
                     LABEL_OVERLAP_TOLERANCE, LINE_HEIGHT_RATIO,
                     METABOLITE_FONT_FACTOR, REACTION_FONT_FACTOR)


CONNECTOR_PREFIX = "link_"


def _straight_segments(body, include_connectors=True):
    """Segments the crossing and orthogonality measures apply to.

    Curved segments are skipped, because a cofactor stub and a ring arc are
    curved on purpose and charging them with being non-orthogonal measures the
    design rather than a defect.

    Inter-tile connectors are curved too, and skipping them made 68 long links
    spanning a whole poster completely unmeasured -- a blind spot, not a design
    decision, since a connector crossing the network is exactly the kind of
    thing these gates exist to catch. They are identified by their reaction key
    and measured by their chord.
    """
    nodes = body["nodes"]
    out = []
    for key, reaction in body["reactions"].items():
        connector = str(key).startswith(CONNECTOR_PREFIX)
        if connector and not include_connectors:
            continue
        for segment in reaction["segments"].values():
            curved = bool(segment.get("b1") or segment.get("b2"))
            if curved and not connector:
                continue
            a = nodes.get(segment["from_node_id"])
            b = nodes.get(segment["to_node_id"])
            if a is None or b is None:
                continue
            out.append((a["x"], a["y"], b["x"], b["y"]))
    return out


def _ink_segments(body, steps=10):
    """Every segment as straight pieces: lines as they are, Beziers sampled."""
    nodes = body["nodes"]
    out = []
    for reaction in body["reactions"].values():
        for segment in reaction["segments"].values():
            a = nodes.get(segment["from_node_id"])
            b = nodes.get(segment["to_node_id"])
            if a is None or b is None:
                continue
            p0, p3 = (a["x"], a["y"]), (b["x"], b["y"])
            if segment.get("b1") and segment.get("b2"):
                points = list(_bezier_points(p0, (segment["b1"]["x"], segment["b1"]["y"]),
                                             (segment["b2"]["x"], segment["b2"]["y"]), p3, steps))
            else:
                points = [p0, p3]
            out.extend((x1, y1, x2, y2) for (x1, y1), (x2, y2) in zip(points, points[1:]))
    return out


def _segments_cross(s1, s2):
    (x1, y1, x2, y2), (x3, y3, x4, y4) = s1, s2
    if (abs(x1 - x3) < 1e-6 and abs(y1 - y3) < 1e-6) or (abs(x1 - x4) < 1e-6 and abs(y1 - y4) < 1e-6):
        return False
    if (abs(x2 - x3) < 1e-6 and abs(y2 - y3) < 1e-6) or (abs(x2 - x4) < 1e-6 and abs(y2 - y4) < 1e-6):
        return False

    def orient(ax, ay, bx, by, cx, cy):
        v = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
        return 0 if abs(v) < 1e-9 else (1 if v > 0 else -1)

    d1 = orient(x1, y1, x2, y2, x3, y3)
    d2 = orient(x1, y1, x2, y2, x4, y4)
    d3 = orient(x3, y3, x4, y4, x1, y1)
    d4 = orient(x3, y3, x4, y4, x2, y2)
    return d1 != d2 and d3 != d4


def _count_crossings(segments, cell=400.0):
    """Bucketed pair test; exhaustive comparison is quadratic and a
    genome-scale map has tens of thousands of segments."""
    buckets = {}
    for i, (x1, y1, x2, y2) in enumerate(segments):
        steps = max(1, int(math.hypot(x2 - x1, y2 - y1) / cell) + 1)
        for k in range(steps + 1):
            t = k / steps
            key = (int((x1 + (x2 - x1) * t) // cell), int((y1 + (y2 - y1) * t) // cell))
            buckets.setdefault(key, set()).add(i)

    seen, crossings = set(), 0
    for members in buckets.values():
        members = sorted(members)
        for a_index in range(len(members)):
            for b_index in range(a_index + 1, len(members)):
                pair = (members[a_index], members[b_index])
                if pair in seen:
                    continue
                seen.add(pair)
                if _segments_cross(segments[pair[0]], segments[pair[1]]):
                    crossings += 1
    return crossings


def _longest_straight_run(segments, tolerance=1.0):
    """Longest chain of collinear, axis-aligned, touching segments."""
    by_line = {}
    for x1, y1, x2, y2 in segments:
        if abs(x1 - x2) < tolerance:
            by_line.setdefault(("v", round(x1)), []).append((min(y1, y2), max(y1, y2)))
        elif abs(y1 - y2) < tolerance:
            by_line.setdefault(("h", round(y1)), []).append((min(x1, x2), max(x1, x2)))

    best = 0.0
    for spans in by_line.values():
        spans.sort()
        current_start, current_end = spans[0]
        for start, end in spans[1:]:
            if start <= current_end + tolerance:
                current_end = max(current_end, end)
            else:
                best = max(best, current_end - current_start)
                current_start, current_end = start, end
        best = max(best, current_end - current_start)
    return best


def _label_boxes(body):
    """Label rectangles, sized from the font the map actually carries.

    Labels may be emitted at a reduced `font_size_base` when the full size did
    not fit, so measuring every label at one nominal size would both overstate
    crowding and hide the cases where shrinking failed to resolve it.
    """
    boxes = []

    def box(holder, text, factor, anchor=()):
        size = holder.get("font_size_base", ESCHER_DEFAULT_FONT_BASE) * factor
        width = max(len(str(text)), 1) * size * CHAR_WIDTH_RATIO
        height = size * LINE_HEIGHT_RATIO
        left, centre_y = holder["label_x"], holder["label_y"]
        boxes.append((left, centre_y - height / 2.0,
                      left + width, centre_y + height / 2.0, tuple(anchor)))

    for node in body["nodes"].values():
        if node["node_type"] != "metabolite" or node.get("label_hidden"):
            continue
        box(node, node.get("label_text", node["bigg_id"]),
            METABOLITE_FONT_FACTOR, [(node["x"], node["y"])])
    for reaction in body["reactions"].values():
        # A reaction label belongs beside its own marker chain, so those markers
        # are not obstacles for it. Excluding only a single anchor point, as an
        # earlier version did, counted every correctly placed reaction label as
        # sitting on a node -- 162 of 207 flagged labels in a 120-map sample.
        own = []
        for segment in reaction["segments"].values():
            for key in ("from_node_id", "to_node_id"):
                node = body["nodes"].get(segment[key])
                if node is not None and node["node_type"] != "metabolite":
                    own.append((node["x"], node["y"]))
        box(reaction, reaction["bigg_id"], REACTION_FONT_FACTOR, own)

    # Free text labels -- map title, region and cluster captions -- were never
    # measured, so every caption collision on a composed poster was invisible to
    # this metric by construction.
    for label in body.get("text_labels", {}).values():
        size = label.get("font_size_base", ESCHER_DEFAULT_FONT_BASE) * 3.0
        width = max(len(str(label.get("text", ""))), 1) * size * CHAR_WIDTH_RATIO
        height = size * LINE_HEIGHT_RATIO
        boxes.append((label["x"], label["y"] - height / 2.0,
                      label["x"] + width, label["y"] + height / 2.0, ()))
    return boxes


def _label_collisions(body, boxes):
    """(label-label, label-node, label-edge) overlap counts.

    Only counting label-against-label, as an earlier version did, reports zero
    on a map whose captions are sitting on top of the network they annotate.
    """
    # Same tolerance the placer works to: a label box is mostly ascender and
    # descender whitespace, so a few pixels of box overlap is not ink overlap.
    tol = LABEL_OVERLAP_TOLERANCE
    label_label = _count_box_overlaps(
        [(b[0] + tol, b[1] + tol, b[2] - tol, b[3] - tol) for b in boxes]
    )

    cell = 260.0
    node_grid = {}
    for node in body["nodes"].values():
        if node["node_type"] == "metabolite":
            radius = 34.0 if node.get("node_is_primary", True) else 20.0
        else:
            radius = 11.0
        x, y = node["x"], node["y"]
        node_grid.setdefault((int(x // cell), int(y // cell)), []).append((x, y, radius))

    # Every edge a label can sit on, curves included. Testing only straight
    # segments left ring arcs, bowed lanes and cofactor arcs unmeasured, and a
    # label on a curve is as unreadable as one on a line.
    segments = _ink_segments(body)
    segment_grid = {}
    for index, (x1, y1, x2, y2) in enumerate(segments):
        steps = max(1, int(math.hypot(x2 - x1, y2 - y1) / cell) + 1)
        for k in range(steps + 1):
            t = k / steps
            key = (int((x1 + (x2 - x1) * t) // cell), int((y1 + (y2 - y1) * t) // cell))
            segment_grid.setdefault(key, set()).add(index)

    node_hits = edge_hits = 0
    for left, top, right, bottom, anchor in boxes:
        cells = {(cx, cy)
                 for cx in range(int(left // cell), int(right // cell) + 1)
                 for cy in range(int(top // cell), int(bottom // cell) + 1)}

        hit_node = False
        for key in cells:
            for x, y, radius in node_grid.get(key, ()):
                if any(abs(x - ax) < 1e-6 and abs(y - ay) < 1e-6 for ax, ay in anchor):
                    continue          # a label may touch what it names
                if left - radius < x < right + radius and top - radius < y < bottom + radius:
                    hit_node = True
                    break
            if hit_node:
                break
        node_hits += 1 if hit_node else 0

        hit_edge = False
        for key in cells:
            for index in segment_grid.get(key, ()):
                x1, y1, x2, y2 = segments[index]
                if _segment_hits_box(x1, y1, x2, y2, left, top, right, bottom):
                    hit_edge = True
                    break
            if hit_edge:
                break
        edge_hits += 1 if hit_edge else 0

    return label_label, node_hits, edge_hits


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


def _count_box_overlaps(boxes, cell=400.0):
    buckets = {}
    for i, (left, top, right, bottom) in enumerate(boxes):
        for cx in range(int(left // cell), int(right // cell) + 1):
            for cy in range(int(top // cell), int(bottom // cell) + 1):
                buckets.setdefault((cx, cy), set()).add(i)

    seen, overlaps = set(), 0
    for members in buckets.values():
        members = sorted(members)
        for a in range(len(members)):
            for b in range(a + 1, len(members)):
                pair = (members[a], members[b])
                if pair in seen:
                    continue
                seen.add(pair)
                l1, t1, r1, b1 = boxes[pair[0]]
                l2, t2, r2, b2 = boxes[pair[1]]
                if not (r1 <= l2 or l1 >= r2 or b1 <= t2 or t1 >= b2):
                    overlaps += 1
    return overlaps


def _hairball_index(points, bins=20):
    """Peak local node density over mean occupied density.

    A spring layout piles everything into one blob, which shows up here as a
    large ratio; `nt1`/`nt2` score above 15, a curated map below 3.
    """
    if len(points) < 4:
        return 1.0
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    width = max(max(xs) - min(xs), 1e-6)
    height = max(max(ys) - min(ys), 1e-6)

    counts = {}
    for x, y in points:
        key = (min(bins - 1, int((x - min(xs)) / width * bins)),
               min(bins - 1, int((y - min(ys)) / height * bins)))
        counts[key] = counts.get(key, 0) + 1
    mean = sum(counts.values()) / len(counts)
    return max(counts.values()) / mean if mean else 1.0


def score(escher_map, pitch=180.0):
    """Compute the acceptance metrics for one emitted map."""
    body = escher_map[1]
    nodes = body["nodes"]
    segments = _straight_segments(body)
    connectors = len(segments) - len(_straight_segments(body, include_connectors=False))

    aligned = sum(
        1 for x1, y1, x2, y2 in segments
        if abs(x1 - x2) < 1.0 or abs(y1 - y2) < 1.0
    )
    metabolites = [(n["x"], n["y"]) for n in nodes.values()
                   if n["node_type"] == "metabolite"]
    # Separation is measured between *primary* metabolites only. Cofactor stubs
    # sit deliberately close to their reaction axis, so including them would
    # measure the stub radius rather than whether the backbone is crowded.
    primaries = [(n["x"], n["y"]) for n in nodes.values()
                 if n["node_type"] == "metabolite" and n.get("node_is_primary", True)]

    min_separation = math.inf
    cell = pitch
    buckets = {}
    for x, y in primaries:
        buckets.setdefault((int(x // cell), int(y // cell)), []).append((x, y))
    for (cx, cy), members in buckets.items():
        neighbours = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                neighbours.extend(buckets.get((cx + dx, cy + dy), ()))
        for x, y in members:
            for ox, oy in neighbours:
                if (x, y) == (ox, oy):
                    continue
                min_separation = min(min_separation, math.hypot(x - ox, y - oy))
    if min_separation is math.inf:
        min_separation = pitch

    xs = [p[0] for p in metabolites] or [0.0]
    ys = [p[1] for p in metabolites] or [0.0]
    # Clamp to one node footprint. A two-metabolite cluster is a vertical pair
    # with zero measured width, and reporting aspect 0.000 for a drawing that
    # is exactly right is a false alarm that hides the real ones.
    node_extent = 160.0
    content_w = max(max(xs) - min(xs), node_extent)
    content_h = max(max(ys) - min(ys), node_extent)
    canvas = body["canvas"]

    total_length = sum(math.hypot(x2 - x1, y2 - y1) for x1, y1, x2, y2 in segments)
    label_label, label_node, label_edge = _label_collisions(body, _label_boxes(body))
    shrunk = sum(1 for n in nodes.values()
                 if n["node_type"] == "metabolite" and "font_size_base" in n)
    shrunk += sum(1 for r in body["reactions"].values() if "font_size_base" in r)

    return {
        "nodes": len(nodes),
        "reactions": len(body["reactions"]),
        "connectors": connectors,
        "axis_aligned": aligned / len(segments) if segments else 1.0,
        "crossings_per_edge": (_count_crossings(segments) / len(segments)) if segments else 0.0,
        "longest_run_ratio": (_longest_straight_run(segments) / total_length) if total_length else 0.0,
        "min_separation_ratio": min_separation / pitch,
        "label_overlaps": label_label,
        "label_on_node": label_node,
        "label_on_edge": label_edge,
        "label_shrunk": shrunk,
        "hairball_index": _hairball_index(metabolites),
        "occupancy": (content_w * content_h) / max(canvas["width"] * canvas["height"], 1.0),
        "aspect_ratio": content_w / content_h,
    }


_NODE_RADIUS = {"multimarker": 6.0, "midmarker": 11.0}


def _node_radius(node):
    if node["node_type"] == "metabolite":
        return 30.0 if node.get("node_is_primary", True) else 16.0
    return _NODE_RADIUS.get(node["node_type"], 6.0)


def reaction_overlaps(escher_map, collinear_tolerance=4.0, min_shared=12.0):
    """Places where one reaction is drawn on top of another.

    The label measures in `score` cover text against text, nodes and edges;
    nothing measured drawing against drawing. Three ways it happens:

      node_on_node   two nodes that no segment joins, with overlapping discs
      edge_on_node   a segment passing through a node of another reaction
      edge_on_edge   two straight segments of different reactions on the same
                     horizontal or vertical line, sharing more than
                     `min_shared` units of it -- one drawn over the other

    Crossings are not counted here: two edges crossing at a point are legible
    and `crossings_per_edge` already measures them.

    `node_on_node` splits by what the reader sees. `compound_on_node` is a
    metabolite's disc on any other node, `arrow_on_arrow` the midpoints of two
    reactions on one spot. The rest, by far the most, are bends: two routes
    turning at one corner on the way to a metabolite they share, which
    `edge_on_edge` counts where they go on to run together.

    Each count also comes as `*_unrelated`: only the cases where the two
    reactions share no metabolite. Reactions converging on a compound they
    share may run together for a stretch and part where the sharing ends --
    that still reads as two edges. Unrelated reactions drawn together never do.
    """
    body = escher_map[1]
    nodes = body["nodes"]
    joined, owners, touches = set(), {}, {}
    straight = []
    for key, reaction in body["reactions"].items():
        for segment in reaction["segments"].values():
            a_id, b_id = segment["from_node_id"], segment["to_node_id"]
            a, b = nodes.get(a_id), nodes.get(b_id)
            if a is None or b is None:
                continue
            joined.add((a_id, b_id))
            joined.add((b_id, a_id))
            owners.setdefault(a_id, set()).add(key)
            owners.setdefault(b_id, set()).add(key)
            for end_id, end in ((a_id, a), (b_id, b)):
                if end["node_type"] == "metabolite":
                    touches.setdefault(key, set()).add(end_id)
            if not (segment.get("b1") or segment.get("b2")):
                straight.append((key, a_id, b_id, a["x"], a["y"], b["x"], b["y"]))

    def unrelated(keys_a, keys_b):
        return not any(a == b or touches.get(a, set()) & touches.get(b, set())
                       for a in keys_a for b in keys_b)

    cell = 120.0
    grid = {}
    for node_id, node in nodes.items():
        grid.setdefault((int(node["x"] // cell), int(node["y"] // cell)), []).append(node_id)

    node_on_node = node_on_node_unrelated = compound_on_node = arrow_on_arrow = 0
    for node_id, node in nodes.items():
        cx, cy = int(node["x"] // cell), int(node["y"] // cell)
        r = _node_radius(node)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for other in grid.get((cx + dx, cy + dy), ()):
                    if other <= node_id or (node_id, other) in joined:
                        continue
                    o = nodes[other]
                    if math.hypot(o["x"] - node["x"], o["y"] - node["y"]) < r + _node_radius(o):
                        node_on_node += 1
                        kinds = {node["node_type"], o["node_type"]}
                        compound_on_node += "metabolite" in kinds
                        arrow_on_arrow += kinds == {"midmarker"}
                        node_on_node_unrelated += unrelated(owners.get(node_id, ()),
                                                            owners.get(other, ()))

    edge_on_node = edge_on_node_unrelated = 0
    for key, a_id, b_id, x1, y1, x2, y2 in straight:
        length = math.hypot(x2 - x1, y2 - y1)
        if length < 1e-6:
            continue
        seen = set()
        steps = int(length // cell) + 1
        for k in range(steps + 1):
            px = x1 + (x2 - x1) * k / steps
            py = y1 + (y2 - y1) * k / steps
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for other in grid.get((int(px // cell) + dx, int(py // cell) + dy), ()):
                        if other in seen or other in (a_id, b_id) or key in owners.get(other, ()):
                            continue
                        seen.add(other)
                        o = nodes[other]
                        t = ((o["x"] - x1) * (x2 - x1) + (o["y"] - y1) * (y2 - y1)) / (length * length)
                        if not 0.0 < t < 1.0:
                            continue
                        d = abs((x2 - x1) * (y1 - o["y"]) - (x1 - o["x"]) * (y2 - y1)) / length
                        if d < _node_radius(o):
                            edge_on_node += 1
                            edge_on_node_unrelated += unrelated((key,), owners.get(other, ()))

    edge_on_edge = edge_on_edge_unrelated = 0
    lines = {}
    for key, _, _, x1, y1, x2, y2 in straight:
        if abs(y1 - y2) < 1.0:
            lines.setdefault(("h", round(y1 / collinear_tolerance)), []).append(
                (key, min(x1, x2), max(x1, x2)))
        elif abs(x1 - x2) < 1.0:
            lines.setdefault(("v", round(x1 / collinear_tolerance)), []).append(
                (key, min(y1, y2), max(y1, y2)))
    for spans in lines.values():
        spans.sort(key=lambda s: s[1])
        for i, (key, lo, hi) in enumerate(spans):
            for other_key, olo, ohi in spans[i + 1:]:
                if olo >= hi:
                    break
                if other_key != key and min(hi, ohi) - max(lo, olo) > min_shared:
                    edge_on_edge += 1
                    edge_on_edge_unrelated += unrelated((key,), (other_key,))

    return {"node_on_node": node_on_node, "compound_on_node": compound_on_node,
            "arrow_on_arrow": arrow_on_arrow, "edge_on_node": edge_on_node,
            "edge_on_edge": edge_on_edge,
            "node_on_node_unrelated": node_on_node_unrelated,
            "edge_on_node_unrelated": edge_on_node_unrelated,
            "edge_on_edge_unrelated": edge_on_edge_unrelated}


def ink_on_nodes(escher_map, steps=12):
    """Lines and arrowheads drawn across a metabolite they do not belong to.

    `reaction_overlaps` reads straight segments only, and a third of a map's
    ink is curved: ring arcs, the lanes of reactions joining one pair, and
    every cofactor. Nothing counted a cofactor set down on the arc of the
    reaction beside it, a line run through a cofactor, or an arrowhead on a
    node other than the one it points at. This samples the curves and counts:

      line_on_node      a segment of another reaction through a metabolite
                        (`_unrelated`: the two reactions share no metabolite)
      own_line_on_stub  a reaction's own backbone through one of its cofactors
      stub_through_end  a cofactor's curve through a main metabolite of its
                        own reaction, so the cofactor reads as leaving that
                        compound rather than joining the reaction
      head_on_node      an arrowhead over a metabolite it does not point at

    A node counts once per reaction that crosses it.
    """
    from . import heads
    from .svgout import arrow_size

    body = escher_map[1]
    nodes = body["nodes"]
    owners, touches, attached = {}, {}, {}
    lines, arrows = [], []
    for key, reaction in body["reactions"].items():
        signed = heads.coefficients(reaction)
        for segment in reaction["segments"].values():
            a_id, b_id = segment["from_node_id"], segment["to_node_id"]
            a, b = nodes.get(a_id), nodes.get(b_id)
            if a is None or b is None:
                continue
            for end_id, end, other in ((a_id, a, b_id), (b_id, b, a_id)):
                owners.setdefault(end_id, set()).add(key)
                if end["node_type"] == "metabolite":
                    touches.setdefault(key, set()).add(end["bigg_id"])
                    attached.setdefault(end_id, set()).add(other)
            if segment.get("b1") and segment.get("b2"):
                points = list(_bezier_points(
                    (a["x"], a["y"]), (segment["b1"]["x"], segment["b1"]["y"]),
                    (segment["b2"]["x"], segment["b2"]["y"]), (b["x"], b["y"]), steps))
            else:
                points = [(a["x"], a["y"]), (b["x"], b["y"])]
            stub = any(n["node_type"] == "metabolite" and not n.get("node_is_primary", True)
                       for n in (a, b))
            lines.append((key, a_id, b_id, stub, points))
            at_a, at_b = heads.segment_heads(reaction, segment, nodes, signed)
            for wanted, end_id, end, tail in ((at_b, b_id, b, points[-2]),
                                              (at_a, a_id, a, points[1])):
                dx, dy = end["x"] - tail[0], end["y"] - tail[1]
                length = math.hypot(dx, dy)
                if not wanted or length < 1e-6:
                    continue
                long, half = arrow_size(stub)
                reach = _node_radius(end)
                tip = (end["x"] - dx / length * reach, end["y"] - dy / length * reach)
                base = (tip[0] - dx / length * long, tip[1] - dy / length * long)
                arrows.append((key, end_id, tip, base, half))

    def distance(px, py, points):
        best = float("inf")
        for (x1, y1), (x2, y2) in zip(points, points[1:]):
            dx, dy = x2 - x1, y2 - y1
            length = dx * dx + dy * dy
            t = 0.0 if length < 1e-9 else max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / length))
            best = min(best, math.hypot(px - x1 - t * dx, py - y1 - t * dy))
        return best

    cell = 200.0
    grid = {}

    def index(kind, number, points):
        seen = set()
        for (x1, y1), (x2, y2) in zip(points, points[1:]):
            count = int(max(abs(x2 - x1), abs(y2 - y1)) // cell) + 1
            for k in range(count + 1):
                spot = (int((x1 + (x2 - x1) * k / count) // cell),
                        int((y1 + (y2 - y1) * k / count) // cell))
                if spot not in seen:
                    seen.add(spot)
                    grid.setdefault(spot, []).append((kind, number))

    for number, line in enumerate(lines):
        index("line", number, line[4])
    for number, arrow in enumerate(arrows):
        index("head", number, [arrow[2], arrow[3]])

    out = {"line_on_node": 0, "line_on_node_unrelated": 0, "own_line_on_stub": 0,
           "stub_through_end": 0, "head_on_node": 0}
    for node_id, node in nodes.items():
        if node["node_type"] != "metabolite":
            continue
        radius = _node_radius(node)
        mine = owners.get(node_id, set())
        primary = node.get("node_is_primary", True)
        cx, cy = int(node["x"] // cell), int(node["y"] // cell)
        nearby = sorted({entry for dx in (-1, 0, 1) for dy in (-1, 0, 1)
                         for entry in grid.get((cx + dx, cy + dy), ())})
        counted = set()
        for kind, number in nearby:
            if kind == "head":
                key, target, tip, base, half = arrows[number]
                # The widest half of the head; its point is inside the reach
                # of the node it belongs to.
                middle = ((tip[0] + base[0]) / 2.0, (tip[1] + base[1]) / 2.0)
                if (target != node_id and ("head", key) not in counted
                        and distance(node["x"], node["y"], [middle, base]) < radius + half * 0.75):
                    counted.add(("head", key))
                    out["head_on_node"] += 1
                continue
            key, a_id, b_id, stub, points = lines[number]
            if node_id in (a_id, b_id):
                continue
            if distance(node["x"], node["y"], points) >= radius:
                continue
            if key not in mine:
                if ("line", key) in counted:
                    continue
                counted.add(("line", key))
                out["line_on_node"] += 1
                if not any(touches.get(key, set()) & touches.get(other, set()) for other in mine):
                    out["line_on_node_unrelated"] += 1
            elif stub and primary:
                if ("end", key) not in counted:
                    counted.add(("end", key))
                    out["stub_through_end"] += 1
            elif not stub and not primary:
                # Not the two segments its own marker sits on.
                if not ({a_id, b_id} & attached.get(node_id, set())) and ("own", key) not in counted:
                    counted.add(("own", key))
                    out["own_line_on_stub"] += 1
    return out


def _bezier_points(p0, b1, b2, p3, steps):
    for i in range(steps + 1):
        t = i / steps
        m = 1.0 - t
        yield (m ** 3 * p0[0] + 3 * m * m * t * b1[0] + 3 * m * t * t * b2[0] + t ** 3 * p3[0],
               m ** 3 * p0[1] + 3 * m * m * t * b1[1] + 3 * m * t * t * b2[1] + t ** 3 * p3[1])


def blank_space(escher_map, cell=120.0, reach=240.0):
    """How much of the drawing is empty, and how big the largest hole is.

    `occupancy` above is the content's bounding box over the canvas, so a
    poster of tiles with wide empty gutters between them scores as full. This
    rasterises what is actually drawn -- nodes, edges, labels, captions -- and
    calls a cell blank when nothing is drawn within `reach` of it. `reach` is
    about one node spacing (a layer is 180 apart, a node 160 wide), so the air
    inside a pathway is not counted; a gutter or an empty corner is.

    Returns the blank share of the content area and the largest blank square,
    as a share of the content area and as its side in map units. The second is
    the one a reader notices: a hundred small gaps read as spacing, one hole a
    fifth of the poster wide reads as a hole.
    """
    import numpy as np

    body = escher_map[1]
    nodes = body["nodes"]
    if not nodes:
        return {"blank_share": 0.0, "largest_blank_share": 0.0, "largest_blank": 0.0}

    points, rects = [], []
    for node in nodes.values():
        points.append((node["x"], node["y"]))
    for reaction in body["reactions"].values():
        for segment in reaction["segments"].values():
            a = nodes.get(segment["from_node_id"])
            b = nodes.get(segment["to_node_id"])
            if a is None or b is None:
                continue
            p0, p3 = (a["x"], a["y"]), (b["x"], b["y"])
            steps = max(1, int(math.hypot(p3[0] - p0[0], p3[1] - p0[1]) / (cell / 2.0)))
            if segment.get("b1") and segment.get("b2"):
                b1 = (segment["b1"]["x"], segment["b1"]["y"])
                b2 = (segment["b2"]["x"], segment["b2"]["y"])
                points.extend(_bezier_points(p0, b1, b2, p3, steps))
            else:
                points.extend((p0[0] + (p3[0] - p0[0]) * i / steps,
                               p0[1] + (p3[1] - p0[1]) * i / steps)
                              for i in range(steps + 1))
    for left, top, right, bottom, _ in _label_boxes(body):
        rects.append((left, top, right, bottom))

    xs = [p[0] for p in points] + [r[0] for r in rects] + [r[2] for r in rects]
    ys = [p[1] for p in points] + [r[1] for r in rects] + [r[3] for r in rects]
    x0, y0 = min(xs), min(ys)
    cols = int((max(xs) - x0) // cell) + 1
    rows = int((max(ys) - y0) // cell) + 1
    ink = np.zeros((rows, cols), dtype=bool)
    pts = np.array(points)
    ink[((pts[:, 1] - y0) // cell).astype(int), ((pts[:, 0] - x0) // cell).astype(int)] = True
    for left, top, right, bottom in rects:
        ink[int((top - y0) // cell):int((bottom - y0) // cell) + 1,
            int((left - x0) // cell):int((right - x0) // cell) + 1] = True

    # A ring's middle is part of the drawing, not a hole: the TCA cycle is
    # drawn as a circle with nothing inside, as every curated map draws it.
    # Only the disc inside the ring is excused; space around it still counts.
    rings = {}
    for node in nodes.values():
        if node.get("ring"):
            rings.setdefault(node["ring"], []).append((node["x"], node["y"]))
    for members in rings.values():
        if len(members) < 3:
            continue
        cx = sum(x for x, _ in members) / len(members)
        cy = sum(y for _, y in members) / len(members)
        radius = max(math.hypot(x - cx, y - cy) for x, y in members)
        r0, r1 = int((cy - radius - y0) // cell), int((cy + radius - y0) // cell)
        c0, c1 = int((cx - radius - x0) // cell), int((cx + radius - x0) // cell)
        for r in range(max(r0, 0), min(r1, rows - 1) + 1):
            for c in range(max(c0, 0), min(c1, cols - 1) + 1):
                if math.hypot(x0 + (c + 0.5) * cell - cx, y0 + (r + 0.5) * cell - cy) <= radius:
                    ink[r, c] = True

    # Near ink: any ink within `reach`, by a box filter over prefix sums.
    k = max(0, int(round(reach / cell)))
    padded = np.pad(ink.astype(np.int32), k)
    summed = padded.cumsum(0).cumsum(1)
    summed = np.pad(summed, ((1, 0), (1, 0)))
    size = 2 * k + 1
    window = (summed[size:, size:] - summed[:-size, size:]
              - summed[size:, :-size] + summed[:-size, :-size])
    blank = window == 0

    total = rows * cols
    share = float(blank.sum()) / total

    # Largest all-blank square, by bisection on its side: a square of side s
    # exists iff some s-by-s window of the blank grid sums to s*s.
    b = np.pad(blank.astype(np.int32).cumsum(0).cumsum(1), ((1, 0), (1, 0)))

    def exists(s):
        if s > rows or s > cols:
            return False
        win = b[s:, s:] - b[:-s, s:] - b[s:, :-s] + b[:-s, :-s]
        return bool((win == s * s).any())

    low, high = 0, min(rows, cols)
    while low < high:
        mid = (low + high + 1) // 2
        if exists(mid):
            low = mid
        else:
            high = mid - 1
    return {
        "blank_share": share,
        "largest_blank_share": (low * low) / total,
        "largest_blank": low * cell,
        # A square undercounts a long empty band -- the gap between a title
        # and a region that starts low, a strip beside a tall column -- which
        # is exactly what reads as white space at fit-to-screen. The largest
        # empty rectangle sees it.
        "largest_blank_rect_share": _largest_rectangle(blank) / total,
    }


def _largest_rectangle(grid):
    """Cells in the largest all-True axis-aligned rectangle of a boolean grid."""
    rows, cols = grid.shape
    heights = [0] * cols
    best = 0
    for r in range(rows):
        row = grid[r]
        for c in range(cols):
            heights[c] = heights[c] + 1 if row[c] else 0
        stack = []
        for c in range(cols + 1):
            h = heights[c] if c < cols else 0
            start = c
            while stack and stack[-1][1] >= h:
                start, top = stack.pop()
                best = max(best, top * (c - start))
            stack.append((start, h))
    return best


def format_report(values):
    lines = []
    for key, value in values.items():
        low, high = TARGETS.get(key, (None, None))
        flag = " "
        if low is not None and value < low:
            flag = "!"
        if high is not None and value > high:
            flag = "!"
        rendered = f"{value:.3f}" if isinstance(value, float) else str(value)
        lines.append(f"  {flag} {key:22} {rendered}")
    return "\n".join(lines)
