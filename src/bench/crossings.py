"""Count where the ink of two reactions meets, fast enough for a whole corpus.

`endtoend._crossings` and `handdrawn._lines_meeting` each walked every pair of
line pieces in Python. On a map fCoSE draws -- long straight edges, each
sharing a grid cell with hundreds of others -- that is tens of millions of
pair tests per map, and one model of the nine took over an hour. This does the
same tests with numpy, after a sweep on x that discards pairs which cannot
meet, and returns every count from one pass:

  between          two reactions, by `metrics._segments_cross` (any contact
                   that is not a shared end point) -- what `_crossings` counted
  within           the same, two segments of one reaction
  cross            two reactions whose pieces pass through each other: each
                   has its ends strictly on opposite sides of the other
  cross_unrelated  ... and the reactions share no metabolite
  junction         two reactions where one piece ends on the other's line,
                   away from a point they both end at

`tests/test_regressions.py::test_fast_crossing_counts_agree_with_the_slow_ones`
holds the two implementations to the same numbers.
"""

import math

import numpy as np

from src.layout import metrics

_BLOCK = 4_000_000        # pair tests per numpy batch


def pieces(body, steps=10):
    """(x1, y1, x2, y2), reaction index, segment index, {reaction index: metabolites}."""
    nodes = body["nodes"]
    coords, owner, part, touches = [], [], [], {}
    seg = 0
    for r, (key, reaction) in enumerate(body["reactions"].items()):
        mine = touches.setdefault(r, set())
        for segment in reaction["segments"].values():
            a, b = nodes.get(segment["from_node_id"]), nodes.get(segment["to_node_id"])
            if a is None or b is None:
                continue
            for node in (a, b):
                if node["node_type"] == "metabolite":
                    mine.add(node["bigg_id"])
            p0, p3 = (a["x"], a["y"]), (b["x"], b["y"])
            if segment.get("b1") and segment.get("b2"):
                points = list(metrics._bezier_points(
                    p0, (segment["b1"]["x"], segment["b1"]["y"]),
                    (segment["b2"]["x"], segment["b2"]["y"]), p3, steps))
            else:
                points = [p0, p3]
            for (x1, y1), (x2, y2) in zip(points, points[1:]):
                coords.append((x1, y1, x2, y2))
                owner.append(r)
                part.append(seg)
            seg += 1
    return (np.array(coords, dtype=float).reshape(-1, 4), np.array(owner, dtype=np.int64),
            np.array(part, dtype=np.int64), touches)


def meetings(body, steps=10):
    out = {"between": 0, "within": 0, "cross": 0, "cross_unrelated": 0, "junction": 0}
    xy, owner, part, touches = pieces(body, steps)
    n = len(xy)
    if n < 2:
        return out
    length = np.hypot(xy[:, 2] - xy[:, 0], xy[:, 3] - xy[:, 1])
    order = np.argsort(np.minimum(xy[:, 0], xy[:, 2]), kind="stable")
    xy, owner, part, length = xy[order], owner[order], part[order], length[order]
    x1, y1, x2, y2 = xy[:, 0], xy[:, 1], xy[:, 2], xy[:, 3]
    lo_x, hi_x = np.minimum(x1, x2), np.maximum(x1, x2)
    lo_y, hi_y = np.minimum(y1, y2), np.maximum(y1, y2)
    # Sorted on lo_x: piece j > i can meet piece i only while lo_x[j] <= hi_x[i].
    stop = np.searchsorted(lo_x, hi_x, side="right")
    span = np.maximum(stop - np.arange(n) - 1, 0)

    related = {}

    def unrelated(a, b):
        key = (a, b) if a < b else (b, a)
        if key not in related:
            related[key] = not (touches.get(key[0], set()) & touches.get(key[1], set()))
        return related[key]

    start = 0
    while start < n:
        end, total = start, 0
        while end < n and (total == 0 or total + span[end] <= _BLOCK):
            total += span[end]
            end += 1
        if total:
            rows = np.arange(start, end)
            i = np.repeat(rows, span[start:end])
            offsets = np.arange(total) - np.repeat(np.cumsum(span[start:end]) - span[start:end],
                                                   span[start:end])
            j = i + 1 + offsets
            keep = (hi_y[i] >= lo_y[j]) & (hi_y[j] >= lo_y[i]) & (part[i] != part[j])
            i, j = i[keep], j[keep]
            if len(i):
                ax, ay, bx, by = x1[i], y1[i], x2[i], y2[i]
                cx, cy, dx, dy = x1[j], y1[j], x2[j], y2[j]
                v1 = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
                v2 = (bx - ax) * (dy - ay) - (by - ay) * (dx - ax)
                v3 = (dx - cx) * (ay - cy) - (dy - cy) * (ax - cx)
                v4 = (dx - cx) * (by - cy) - (dy - cy) * (bx - cx)

                def close(px, py, qx, qy):
                    return (np.abs(px - qx) < 1e-6) & (np.abs(py - qy) < 1e-6)

                shared = (close(ax, ay, cx, cy) | close(ax, ay, dx, dy)
                          | close(bx, by, cx, cy) | close(bx, by, dx, dy))
                same = owner[i] == owner[j]

                # `metrics._segments_cross`: signs with an absolute tolerance.
                s1, s2, s3, s4 = (np.where(np.abs(v) < 1e-9, 0, np.sign(v)) for v in (v1, v2, v3, v4))
                loose = (s1 != s2) & (s3 != s4) & ~shared
                out["between"] += int(np.count_nonzero(loose & ~same))
                out["within"] += int(np.count_nonzero(loose & same))

                # Passing through: signs with a tolerance relative to the piece,
                # and pieces of no length left out.
                tol_i = 1e-6 * (1.0 + np.abs(bx - ax) + np.abs(by - ay))
                tol_j = 1e-6 * (1.0 + np.abs(dx - cx) + np.abs(dy - cy))
                t1 = np.where(np.abs(v1) < tol_i, 0, np.sign(v1))
                t2 = np.where(np.abs(v2) < tol_i, 0, np.sign(v2))
                t3 = np.where(np.abs(v3) < tol_j, 0, np.sign(v3))
                t4 = np.where(np.abs(v4) < tol_j, 0, np.sign(v4))
                real = (length[i] > 1e-6) & (length[j] > 1e-6) & ~same
                strict = real & (t1 * t2 < 0) & (t3 * t4 < 0)
                out["cross"] += int(np.count_nonzero(strict))
                for a, b in zip(owner[i][strict].tolist(), owner[j][strict].tolist()):
                    out["cross_unrelated"] += unrelated(a, b)
                touching = real & ~strict & (t1 != t2) & (t3 != t4) & ~shared
                out["junction"] += int(np.count_nonzero(touching))
        start = end
    return out


def slow_meetings(body, steps=10):
    """The same counts by the original pairwise loops, for the test."""
    from src.bench import endtoend, handdrawn
    between, within = endtoend._crossings_slow(body, steps)
    rest = handdrawn._lines_meeting_slow(body, steps)
    return {"between": between, "within": within, "cross": rest["cross"],
            "cross_unrelated": rest["cross_unrelated"], "junction": rest["junction"]}
