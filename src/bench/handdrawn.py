"""A curator's Escher map and MetaCarto's, of the same reactions, on one ruler.

    python -m src.bench.handdrawn
    python -m src.bench.handdrawn --save-maps data/handdrawn_maps

The twelve maps published with Escher were drawn by hand, reaction by reaction.
MetaCarto draws the same reactions with nobody choosing anything. This script
takes each hand-drawn map's reaction list, draws it the way `diy_map.py` would
(one connected drawing up to 80 reactions, a canvas of pathway tiles beyond),
and measures both maps with the same code:

  crossings            between two reactions, over all ink, per reaction: lines
                       that pass through each other. A line that ends on
                       another -- two reactions joining one trunk into the
                       metabolite they share -- is a junction, counted apart
                       (`junctions`), and so are crossings between reactions
                       that share no metabolite (`crossings_unrelated`)
  lines on metabolites a line through a metabolite it does not belong to
  node overlaps        two nodes drawn on one another; `_unrelated` where
                       their reactions share no metabolite (the others are
                       mostly the bend markers of reactions on a shared trunk)
  text collisions      a label on a label, a node or a line -- under both
                       readings of where a label's anchor is (see `_texts`)
  orthogonal ink       share of backbone ink within 2 degrees of an axis
  straight continuation, flow agreement
                       from where each reaction's main pair sits; the pair is
                       the one the *curator* drew, for both maps
  ring                 is the TCA cycle a ring: members in cyclic order around
                       their centroid, and how even their radius is
  duplication          drawn nodes per distinct primary metabolite
  label size           metabolite labels in points when the map is fitted to
                       a 180 mm column

and what only one of the two has: the seconds it took.

`escherpairs.py` asks whether the two agree about which pair a reaction is
drawn along. This asks whether the drawings are of the same quality.
"""

import argparse
import copy
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

import networkx as nx                                             # noqa: E402

import diy_map                                                    # noqa: E402
from scripts.iterate import label_pt                              # noqa: E402
from src.bench import endtoend, escherpairs                       # noqa: E402
from src.layout import metrics, render                            # noqa: E402

AXIS_WITHIN = math.radians(2.0)
TCA = ("oaa", "cit", "acon_C", "icit", "akg", "succoa", "succ", "fum", "mal__L")
_SUFFIX = re.compile(r"_[a-z]$")

LOWER_IS_BETTER = ("crossings_per_reaction", "crossings_unrelated_per_reaction",
                   "lines_on_metabolites_per_reaction",
                   "compound_overlaps_per_reaction", "arrow_overlaps_per_reaction",
                   "node_overlaps_per_reaction", "node_overlaps_unrelated_per_reaction",
                   "text_collisions_per_reaction",
                   "text_collisions_baseline_per_reaction", "primary_nodes_per_metabolite")
HIGHER_IS_BETTER = ("orthogonal_ink", "straight_continuation", "flow_agreement",
                    "label_pt_at_180mm")


def curated_pairs(escher_map):
    """{reaction id: (substrate, product)} where the map draws exactly one pair."""
    out, seen = {}, {}
    for rid, subs, prods in escherpairs.drawn_reactions(escher_map):
        if len(subs) == 1 and len(prods) == 1:
            pair = (subs[0], prods[0])
            if seen.setdefault(rid, pair) == pair:
                out[rid] = pair
            else:
                out.pop(rid, None)
    return out


def _lines_meeting(body, steps=10):
    """{'cross' | 'cross_unrelated' | 'junction': count} between two reactions."""
    from src.bench import crossings
    found = crossings.meetings(body, steps)
    return {key: found[key] for key in ("cross", "cross_unrelated", "junction")}


def _lines_meeting_slow(body, steps=10, cell=400.0):
    """The same by a pairwise loop over grid buckets, as first written.

    Two pieces cross when each has its ends strictly on opposite sides of the
    other. Where one only reaches the other's line it is a junction: orthogonal
    routes that merge into a shared trunk meet this way by design, and a test
    that counts touching as crossing (`endtoend._crossings`) counts every merge.
    """
    nodes, pieces, touches = body["nodes"], [], {}
    for key, reaction in body["reactions"].items():
        mine = touches.setdefault(key, set())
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
                if math.hypot(x2 - x1, y2 - y1) > 1e-6:
                    pieces.append((key, (x1, y1, x2, y2)))

    def side(ax, ay, bx, by, cx, cy):
        value = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
        if abs(value) < 1e-6 * (1.0 + abs(bx - ax) + abs(by - ay)):
            return 0
        return 1 if value > 0 else -1

    buckets = {}
    for i, (_, (x1, y1, x2, y2)) in enumerate(pieces):
        count = max(1, int(math.hypot(x2 - x1, y2 - y1) / cell) + 1)
        for k in range(count + 1):
            t = k / count
            spot = (int((x1 + (x2 - x1) * t) // cell), int((y1 + (y2 - y1) * t) // cell))
            buckets.setdefault(spot, set()).add(i)
    out, seen = {"cross": 0, "cross_unrelated": 0, "junction": 0}, set()
    for members in buckets.values():
        members = sorted(members)
        for x in range(len(members)):
            for y in range(x + 1, len(members)):
                pair = (members[x], members[y])
                if pair in seen:
                    continue
                seen.add(pair)
                (ka, (x1, y1, x2, y2)), (kb, (x3, y3, x4, y4)) = pieces[pair[0]], pieces[pair[1]]
                if ka == kb:
                    continue
                d1, d2 = side(x1, y1, x2, y2, x3, y3), side(x1, y1, x2, y2, x4, y4)
                d3, d4 = side(x3, y3, x4, y4, x1, y1), side(x3, y3, x4, y4, x2, y2)
                if d1 * d2 < 0 and d3 * d4 < 0:
                    out["cross"] += 1
                    out["cross_unrelated"] += not (touches[ka] & touches[kb])
                elif d1 != d2 and d3 != d4:
                    # Reaching the other's line somewhere along it, not at a
                    # metabolite the two end on together.
                    shared_end = min(math.hypot(px - qx, py - qy)
                                     for px, py in ((x1, y1), (x2, y2))
                                     for qx, qy in ((x3, y3), (x4, y4))) < 1e-6
                    out["junction"] += not shared_end
    return out


def _orthogonal(body, steps=10):
    """Share of backbone ink that runs along an axis. Cofactor arcs are curved
    on purpose in both kinds of map and are left out."""
    nodes, total, aligned = body["nodes"], 0.0, 0.0
    for reaction in body["reactions"].values():
        for segment in reaction["segments"].values():
            a, b = nodes.get(segment["from_node_id"]), nodes.get(segment["to_node_id"])
            if a is None or b is None:
                continue
            if any(n["node_type"] == "metabolite" and not n.get("node_is_primary")
                   for n in (a, b)):
                continue
            p0, p3 = (a["x"], a["y"]), (b["x"], b["y"])
            if segment.get("b1") and segment.get("b2"):
                points = list(metrics._bezier_points(
                    p0, (segment["b1"]["x"], segment["b1"]["y"]),
                    (segment["b2"]["x"], segment["b2"]["y"]), p3, steps))
            else:
                points = [p0, p3]
            for (x1, y1), (x2, y2) in zip(points, points[1:]):
                length = math.hypot(x2 - x1, y2 - y1)
                if length < 1e-6:
                    continue
                angle = abs(math.atan2(y2 - y1, x2 - x1)) % (math.pi / 2.0)
                total += length
                if min(angle, math.pi / 2.0 - angle) <= AXIS_WITHIN:
                    aligned += length
    return aligned / total if total else None


def _texts(escher_map):
    """Text collisions, the label anchor read as its centre and as its baseline.

    MetaCarto's placer and `metrics` take (label_x, label_y) as the left end of
    the text's centre line. Escher's own renderer sets it as the baseline. A
    hand-drawn map was arranged by eye under the second reading, so both are
    reported for both maps. A MetaCarto map is passed here as `render.save`
    writes it (`render.to_viewer`), so its baseline reading is what Escher shows.
    """
    def collisions(item):
        values = metrics.score(item)
        return values["label_overlaps"] + values["label_on_node"] + values["label_on_edge"]

    lifted = copy.deepcopy(escher_map)
    body = lifted[1]
    for holder, factor in ([(n, render.METABOLITE_FONT_FACTOR) for n in body["nodes"].values()
                            if n["node_type"] == "metabolite"]
                           + [(r, render.REACTION_FONT_FACTOR) for r in body["reactions"].values()]):
        size = holder.get("font_size_base", render.ESCHER_DEFAULT_FONT_BASE) * factor
        holder["label_y"] = holder["label_y"] - size * render.BASELINE_DROP
    return collisions(escher_map), collisions(lifted)


def ring(escher_map):
    """The TCA cycle as drawn: members found, cyclic order kept, evenness of radius."""
    body = escher_map[1]
    nodes = body["nodes"]
    graph = nx.Graph()
    for reaction in body["reactions"].values():
        coefficient = {m["bigg_id"]: m["coefficient"] for m in reaction["metabolites"]}
        ends = {}
        for segment in reaction["segments"].values():
            for end in (segment["from_node_id"], segment["to_node_id"]):
                node = nodes.get(str(end))
                if (node and node["node_type"] == "metabolite" and node.get("node_is_primary")
                        and _SUFFIX.sub("", node["bigg_id"]) in TCA):
                    ends[str(end)] = coefficient.get(node["bigg_id"], 0)
        for a, ca in ends.items():
            for b, cb in ends.items():
                if a < b and ca * cb < 0:
                    graph.add_edge(a, b)
    best = []
    for cycle in nx.cycle_basis(graph):
        species = {_SUFFIX.sub("", nodes[n]["bigg_id"]) for n in cycle}
        if len(species) == len(cycle) and len(cycle) > len(best):
            best = cycle
    if len(best) < 6:
        return {"members": len(best), "drawn_as_ring": False, "roundness": None}
    points = [(nodes[n]["x"], nodes[n]["y"]) for n in best]
    cx = sum(p[0] for p in points) / len(points)
    cy = sum(p[1] for p in points) / len(points)
    radii = [math.hypot(x - cx, y - cy) for x, y in points]
    angles = [math.atan2(y - cy, x - cx) for x, y in points]
    # In cyclic order around the centroid: walking the cycle turns one way only.
    turns = [(b - a + math.pi) % (2.0 * math.pi) - math.pi
             for a, b in zip(angles, angles[1:] + angles[:1])]
    one_way = all(t > 0 for t in turns) or all(t < 0 for t in turns)
    mean = sum(radii) / len(radii)
    return {"members": len(best), "drawn_as_ring": bool(one_way),
            "roundness": 1.0 - statistics.pstdev(radii) / mean if mean else None}


def measure(escher_map, pairs, ours=False):
    body = escher_map[1]
    drawn = max(len(body["reactions"]), 1)
    overlaps = metrics.reaction_overlaps(escher_map)
    ink = metrics.ink_on_nodes(escher_map)
    meeting = _lines_meeting(body)
    flow, straight = endtoend._readability(body, pairs)
    centre, baseline = _texts(escher_map)
    if ours:                     # as the file is written, and so as Escher draws it
        _, baseline = _texts(render.to_viewer(escher_map))
    primaries = [n["bigg_id"] for n in body["nodes"].values()
                 if n["node_type"] == "metabolite" and n.get("node_is_primary")]
    return {
        "reaction_drawings": len(body["reactions"]),
        "distinct_reactions": len({r["bigg_id"] for r in body["reactions"].values()}),
        "crossings_per_reaction": meeting["cross"] / drawn,
        "crossings_unrelated_per_reaction": meeting["cross_unrelated"] / drawn,
        "junctions_per_reaction": meeting["junction"] / drawn,
        "lines_on_metabolites_per_reaction": (ink["line_on_node"] + ink["own_line_on_stub"]
                                              + ink["stub_through_end"]) / drawn,
        "node_overlaps_per_reaction": overlaps["node_on_node"] / drawn,
        "compound_overlaps_per_reaction": overlaps["compound_on_node"] / drawn,
        "arrow_overlaps_per_reaction": overlaps["arrow_on_arrow"] / drawn,
        "node_overlaps_unrelated_per_reaction": overlaps["node_on_node_unrelated"] / drawn,
        "text_collisions_per_reaction": centre / drawn,
        "text_collisions_baseline_per_reaction": baseline / drawn,
        "orthogonal_ink": _orthogonal(body),
        "straight_continuation": straight,
        "flow_agreement": flow,
        "primary_nodes_per_metabolite": (len(primaries) / len(set(primaries))
                                         if primaries else None),
        "label_pt_at_180mm": label_pt(body, 180.0),
        "ring": ring(escher_map),
    }


def _median(values):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--maps", default=os.path.join("data", "escher_maps"))
    parser.add_argument("--only", default=None, help="map names containing this text")
    parser.add_argument("--save-maps", default=None, help="folder for MetaCarto's drawings")
    parser.add_argument("--out", default=os.path.join("benchmarks", "results"))
    args = parser.parse_args(argv)

    by_model = {}
    for _, name in escherpairs.MAPS:
        if args.only and args.only not in name:
            continue
        by_model.setdefault(name.split(".", 1)[0], []).append(name)

    rows = {}
    for model_id, names in by_model.items():
        model = diy_map.load_model(diy_map.resolve_model(model_id))
        catalogue = diy_map.Catalogue(model)
        known = {r.id: r for r in model.reactions}
        for name in names:
            with open(os.path.join(args.maps, name + ".json"), encoding="utf-8") as handle:
                hand = json.load(handle)
            wanted = []
            for reaction in hand[1]["reactions"].values():
                rid = reaction["bigg_id"]
                if rid in known and known[rid] not in wanted:
                    wanted.append(known[rid])
            started = time.perf_counter()
            parts, single = diy_map.plan(catalogue, wanted, diy_map.SINGLE_MAX)
            auto, _, _ = diy_map.draw(catalogue, name, parts, single, verbose=False)
            seconds = time.perf_counter() - started
            if auto is None:
                print("%-48s FAILED: nothing drawable" % name)
                continue
            if args.save_maps:
                os.makedirs(args.save_maps, exist_ok=True)
                render.save(auto, os.path.join(args.save_maps, name + ".json"))
            pairs = curated_pairs(hand)
            row = {"model": model_id, "reactions_in_model": len(model.reactions),
                   "reactions_asked": len(wanted),
                   "metacarto_layout": "one drawing" if single else "canvas of %d tiles" % len(parts),
                   "metacarto_seconds": seconds,
                   "hand": measure(hand, pairs), "metacarto": measure(auto, pairs, ours=True)}
            rows[name] = row
            h, m = row["hand"], row["metacarto"]
            print("%-46s %3d rxn %5.1fs | crossings %.2f/%.2f  on-metabolite %.2f/%.2f  "
                  "orthogonal %.2f/%.2f  straight %s/%s  (hand/MetaCarto)"
                  % (name[:46], len(wanted), seconds,
                     h["crossings_per_reaction"], m["crossings_per_reaction"],
                     h["lines_on_metabolites_per_reaction"], m["lines_on_metabolites_per_reaction"],
                     h["orthogonal_ink"] or 0.0, m["orthogonal_ink"] or 0.0,
                     "n/a" if h["straight_continuation"] is None else "%.2f" % h["straight_continuation"],
                     "n/a" if m["straight_continuation"] is None else "%.2f" % m["straight_continuation"]),
                  flush=True)

    summary = {}
    for key in LOWER_IS_BETTER + HIGHER_IS_BETTER:
        hand = [r["hand"][key] for r in rows.values()]
        auto = [r["metacarto"][key] for r in rows.values()]
        both = [(h, a) for h, a in zip(hand, auto) if h is not None and a is not None]
        better = (lambda h, a: a < h) if key in LOWER_IS_BETTER else (lambda h, a: a > h)
        summary[key] = {
            "hand_median": _median(hand), "metacarto_median": _median(auto),
            "maps": len(both),
            "metacarto_better": sum(1 for h, a in both if better(h, a)),
            "equal": sum(1 for h, a in both if a == h),
            "hand_better": sum(1 for h, a in both if better(a, h)),
        }
    summary["ring"] = {
        "maps_where_the_curator_drew_a_ring": sum(1 for r in rows.values() if r["hand"]["ring"]["drawn_as_ring"]),
        "of_those_metacarto_drew_a_ring": sum(1 for r in rows.values()
                                              if r["hand"]["ring"]["drawn_as_ring"]
                                              and r["metacarto"]["ring"]["drawn_as_ring"]),
    }
    summary["metacarto_seconds_total"] = sum(r["metacarto_seconds"] for r in rows.values())
    summary["reactions_total"] = sum(r["reactions_asked"] for r in rows.values())

    print("\n%-40s %10s %10s   MetaCarto better / equal / hand better" % ("median over the maps", "hand", "MetaCarto"))
    for key in LOWER_IS_BETTER + HIGHER_IS_BETTER:
        s = summary[key]
        print("%-40s %10.3f %10.3f   %d / %d / %d of %d"
              % (key, s["hand_median"] or 0.0, s["metacarto_median"] or 0.0,
                 s["metacarto_better"], s["equal"], s["hand_better"], s["maps"]))
    for name, row in rows.items():
        h, m = row["hand"]["ring"], row["metacarto"]["ring"]
        if h["members"] or m["members"]:
            print("ring %-42s hand %d members %s %s | MetaCarto %d members %s %s"
                  % (name[:42], h["members"], "ring" if h["drawn_as_ring"] else "no ring",
                     "" if h["roundness"] is None else "%.2f" % h["roundness"],
                     m["members"], "ring" if m["drawn_as_ring"] else "no ring",
                     "" if m["roundness"] is None else "%.2f" % m["roundness"]))
    print("MetaCarto drew %d reactions over %d maps in %.0f s, nothing chosen by hand"
          % (summary["reactions_total"], len(rows), summary["metacarto_seconds_total"]))

    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                      stderr=subprocess.DEVNULL).decode().strip()
    except Exception:                                             # noqa: BLE001
        sha = "unknown"
    os.makedirs(args.out, exist_ok=True)
    target = os.path.join(args.out, "handdrawn.json")
    with open(target, "w", encoding="utf-8") as handle:
        json.dump({"commit": sha, "source": escherpairs.BASE_URL, "summary": summary,
                   "per_map": rows}, handle, indent=2)
    print("wrote %s (commit %s)" % (target, sha))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
