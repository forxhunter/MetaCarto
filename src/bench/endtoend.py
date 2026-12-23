"""MetaCarto against fCoSE, end to end: each drawing as a reader would get it.

    python -m src.bench.endtoend --model iJO1366
    python -m src.bench.endtoend --model e_coli_core --seeds 5

`compare.py` hands every method MetaCarto's reduced graph and scores where the
nodes went. That isolates coordinate assignment, and it gives every competitor
the step that makes a pathway drawable. This script asks the question a user
has: given a model, what does each route put on the page?

Arms
----
  metacarto         the shipped pipeline: reduction, orientation, rings,
                    layered placement, routing, cofactor geometry, labels.
  fcose_bipartite   fCoSE on the network as the model states it: a node per
                    metabolite and per reaction, an edge per participation.
                    This is "use a constrained layout directly"; with no
                    constraints, because none exist until someone writes them.
  fcose_cloned      the same, after the customary clean-up of giving every
                    currency metabolite its own copy per reaction. Which
                    metabolites count as currency is taken from MetaCarto.
  fcose_reduced     fCoSE as the placement stage inside MetaCarto: it receives
                    the reduced, oriented graph and its coordinates go through
                    MetaCarto's router, cofactor geometry and label placement.
  fcose_flow        fcose_reduced plus "u above v" for every flow edge.
  fcose_flow_align  fcose_flow plus vertical alignment along unbranched runs.

The last three are fCoSE given progressively more of what MetaCarto computes.
Nominal lengths are MetaCarto's own (`engine.LAYER_GAP` between two compounds,
half that between a compound and its reaction marker) and nothing is rescaled
afterwards: fCoSE takes node sizes and an ideal edge length as input.

Measures, all on the finished map and per reaction so that arms with different
segment counts compare.

Whether the pathway can be read, from where each reaction's main substrate and
main product were put (the pair is MetaCarto's, the same for every arm; the
measures are unchanged by rotating or mirroring a drawing):

  flow_agreement         length of the mean of the unit vectors substrate ->
                         product: 1 when every reaction runs the same way, 0
                         when directions cancel.
  straight_continuation  of the places where one reaction's product is the
                         next one's substrate, the share where the pathway
                         carries on within 30 degrees.

And the usual ones: crossings between the lines of two different reactions,
over all ink (curves sampled -- `metrics.score` counts straight segments only,
which would leave MetaCarto's cofactor curves out and count fCoSE's straight
ones); a reaction's lines crossing each other; text collisions; lines through
metabolites (`metrics.ink_on_nodes`); node overlaps; axis-aligned share;
longest straight run. `--seeds N` redraws the fCoSE arms N times and reports
how far the crossing count moves; MetaCarto has no seed.
"""

import argparse
import json
import math
import os
import contextlib
import statistics
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

from src.bench import adapters                                    # noqa: E402
from src.layout import compound, identity, metrics, render        # noqa: E402
from src.layout.compound import build_compound_graph, strip_compartment  # noqa: E402
from src.layout.direction import orient_compound_graph            # noqa: E402
from src.layout.engine import LAYER_GAP, layout_reactions         # noqa: E402
from src.layout.render import build_escher_map                    # noqa: E402

ARMS = ("metacarto", "fcose_bipartite", "fcose_cloned", "fcose_sides",
        "fcose_sides_flow", "fcose_sides_flow_align", "fcose_sides_flow_align_rings",
        "fcose_reduced", "fcose_flow", "fcose_flow_align")
PACK_GAP = 420.0           # between components: what engine._pack_components leaves
METABOLITE_SIZE = 60.0     # a primary metabolite's drawn diameter
STUB_SIZE = 32.0           # a cofactor's
MARKER_SIZE = 22.0         # a reaction midmarker's
CURRENCY_CUTOFF = 0.5      # cofactor score at which a metabolite is cloned

REPORTED = ("flow_agreement", "straight_continuation",
            "crossings_per_reaction", "self_crossings_per_reaction",
            "text_collisions_per_reaction", "lines_on_metabolites_per_reaction",
            "node_overlaps_per_reaction", "axis_aligned", "longest_run_ratio")
# Kept in the result file beside those, not in the printed table.
ALSO = ("area_per_reaction", "backbone_crossings_per_reaction", "passing_crossings_per_reaction",
        "compound_overlaps_per_reaction", "arrow_overlaps_per_reaction",
        "lines_together_per_reaction", "node_overlaps_unrelated_per_reaction",
        "backbone_crossings", "passing_crossings",
        # `crossings` is any contact between two reactions' ink away from a
        # shared end. Orthogonal routes that merge into a trunk touch that way
        # by design (one ends on the other: a junction), and two routes leaving
        # one metabolite may cross beside it. So each count is also split:
        # proper crossings (the lines pass through each other), those between
        # reactions that share no metabolite, and junctions.
        "passing_unrelated", "junctions",
        "backbone_passing", "backbone_passing_unrelated", "backbone_junctions")
STRAIGHT_WITHIN = math.radians(30.0)
FCOSE_OPTIONS = {}         # --fcose-repulsion, --fcose-gravity
ROUTE_FCOSE = False        # --route-fcose: pass fCoSE's coordinates through MetaCarto's router


def _pack(boxes, gap=PACK_GAP):
    """Shelf-pack rectangles (w, h), tallest first; returns their top-left corners."""
    order = sorted(range(len(boxes)), key=lambda k: (-boxes[k][1], -boxes[k][0], k))
    area = sum((w + gap) * (h + gap) for w, h in boxes)
    limit = max(math.sqrt(area) * 1.3, max(w for w, _ in boxes) + gap)
    corner, x, y, shelf = {}, 0.0, 0.0, 0.0
    for k in order:
        w, h = boxes[k]
        if x > 0.0 and x + w > limit:
            x, y, shelf = 0.0, y + shelf + gap, 0.0
        corner[k] = (x, y)
        x += w + gap
        shelf = max(shelf, h)
    return [corner[k] for k in range(len(boxes))]


def _fcose_positions(nodes, edges, sizes, ideal, seed, relative=(), chains=()):
    """fCoSE on each connected component, the components then packed apart.

    fCoSE packs disconnected components only through the layout-utilities
    extension, and switches packing off whenever a constraint is set
    (cytoscape-fcose 2.2.0, src/fcose/index.js), so on a disconnected map --
    26 of iJO1366's 27 are -- one run lays the pieces over one another and the
    crossings between them are counted against it. MetaCarto packs its own
    components. Here every arm gets the best case instead: each component is
    its own fCoSE run and the bounding boxes are shelf-packed with the gap
    MetaCarto leaves, so no line of one component can cross another's.
    """
    import networkx as nx
    graph = nx.Graph()
    graph.add_nodes_from(nodes)
    graph.add_edges_from((u, v) for u, v in edges if u != v)
    order = {node: i for i, node in enumerate(nodes)}
    parts = sorted((sorted(c, key=order.get) for c in nx.connected_components(graph)),
                   key=lambda c: order[c[0]])
    jobs, backs, placed = [], [], []
    for part in parts:
        if len(part) == 1:
            placed.append({part[0]: (0.0, 0.0)})
            continue
        inside = set(part)
        index = {node: "n%d" % i for i, node in enumerate(part)}
        jobs.append({
            "nodes": list(index.values()),
            "edges": sorted({(index[u], index[v]) for u, v in edges
                             if u != v and u in inside and v in inside}),
            "sizes": {index[n]: sizes[n] for n in part},
            "seed": seed, "idealEdgeLength": ideal,
            # --fcose-repulsion / --fcose-gravity: library defaults unless set
            # The library's nodeRepulsion (4500) is tuned to its default ideal edge
            # length of 50; repulsion balances spring force over length squared,
            # so it is scaled with the edge length used here unless set.
            "nodeRepulsion": FCOSE_OPTIONS.get("nodeRepulsion", 4500.0 * (ideal / 50.0) ** 2),
            "gravity": FCOSE_OPTIONS.get("gravity"),
            "relative": [{"top": index[c["top"]], "bottom": index[c["bottom"]],
                          "gap": c["gap"]} for c in relative
                         if c["top"] in inside and c["bottom"] in inside],
            "alignVertical": [[index[n] for n in chain] for chain in chains
                              if all(n in inside for n in chain)]})
        backs.append({v: k for k, v in index.items()})
        placed.append(None)
    results = adapters.fcose_jobs(jobs) if jobs else []
    done = iter(zip(results, backs))
    for k, part in enumerate(placed):
        if part is None:
            result, back = next(done)
            adapters.VERSIONS.update(result.get("versions", {}))
            placed[k] = {back[key]: (float(x), float(y))
                         for key, (x, y) in result["positions"].items()}
    if len(placed) == 1:
        return placed[0]
    boxes, origins = [], []
    for part in placed:
        left = min(x - sizes[n] / 2.0 for n, (x, y) in part.items())
        top = min(y - sizes[n] / 2.0 for n, (x, y) in part.items())
        right = max(x + sizes[n] / 2.0 for n, (x, y) in part.items())
        bottom = max(y + sizes[n] / 2.0 for n, (x, y) in part.items())
        boxes.append((right - left, bottom - top))
        origins.append((left, top))
    out = {}
    for part, (left, top), (x0, y0) in zip(placed, origins, _pack(boxes)):
        for node, (x, y) in part.items():
            out[node] = (x - left + x0, y - top + y0)
    return out


def _bipartite_constraints(model, reactions, node_of, align, free_rings=False):
    """Flow constraints for the bipartite graph, from MetaCarto's skeleton.

    The reduced arms let fCoSE place the main compounds only; every cofactor is
    then added by MetaCarto's renderer, at offsets made for a layered grid, and
    the crossings of that ink are counted against a layout fCoSE never saw. In
    this arm fCoSE places everything it is scored on. For each main connection
    MetaCarto draws (after its orientation and cycle breaking) the substrate is
    constrained above the reaction and the reaction above the product; with
    `align`, every unbranched chain is aligned vertically, reactions included.
    `node_of(metabolite id, reaction id)` gives the graph node a metabolite has
    in that reaction, which is its own copy if it was cloned. With `free_rings`
    the steps of every cycle MetaCarto draws as a ring carry no constraint, so
    fCoSE is free to draw them round; otherwise each ring is cut at one edge
    and constrained into a column like any other cycle.
    """
    cgraph = build_compound_graph(model, reactions)
    if cgraph.D.number_of_nodes() == 0:
        return [], []
    orient_compound_graph(cgraph, model=model, use_fba=True, verbose=False)
    constrained = cgraph.D
    if free_rings:
        from src.layout.motifs import find_rings
        rings = find_rings(cgraph.D, preferred=getattr(cgraph, "canonical_rings", ()))
        steps = {(a, b) for ring in rings for a, b in zip(ring, ring[1:] + ring[:1])}
        constrained = cgraph.D.copy()
        constrained.remove_edges_from([(u, v) for u, v in cgraph.D.edges
                                       if (u, v) in steps or (v, u) in steps])
    relative, chains = adapters.flow_constraints(constrained, align=align, gap=LAYER_GAP)
    wanted = {r.id for r in reactions}
    out, half = [], LAYER_GAP / 2.0
    for constraint in relative:
        u, v = constraint["top"], constraint["bottom"]
        for rid in cgraph.D.edges[u, v]["rxns"]:
            if rid not in wanted:
                continue
            top, bottom = node_of(u, rid), node_of(v, rid)
            if top is None or bottom is None:
                continue
            out.append({"top": top, "bottom": ("r", rid), "gap": half})
            out.append({"top": ("r", rid), "bottom": bottom, "gap": half})
    lines = []
    for chain in chains:
        line = []
        for u, v in zip(chain, chain[1:]):
            rxns = [r for r in cgraph.D.edges[u, v]["rxns"] if r in wanted]
            top = node_of(u, rxns[0]) if rxns else None
            if top is not None and top not in line:
                line.append(top)
            if len(rxns) == 1:
                line.append(("r", rxns[0]))
        if len(chain) > 1:
            last = [r for r in cgraph.D.edges[chain[-2], chain[-1]]["rxns"] if r in wanted]
            tail = node_of(chain[-1], last[0]) if last else None
            if tail is not None and tail not in line:
                line.append(tail)
        if len(line) >= 3:
            lines.append(line)
    return out, lines


def _bipartite_map(reactions, name, cofactor_score, clone, seed, model=None, flow=None,
                   free_rings=False):
    """fCoSE on metabolites and reactions as nodes; returns an Escher map.

    `clone` is False, "carriers" (each carrier metabolite gets a node per
    reaction, the usual preprocessing) or "sides" (every participant that is
    not on the reaction's main pair does, which is the set MetaCarto itself
    draws once per reaction: with carriers alone, 512 of iJO1366's 3,266 side
    participants stayed shared between reactions in fCoSE's graph and were
    duplicated in MetaCarto's, so the two arms were not drawing one graph).
    `flow` is None, "flow" or "flow_align": constraints from MetaCarto's skeleton.
    """
    pairs = main_pairs(model, reactions) if clone == "sides" else {}
    nodes, edges, sizes, kind = [], [], {}, {}
    for reaction in reactions:
        rnode = ("r", reaction.id)
        nodes.append(rnode)
        sizes[rnode] = MARKER_SIZE
        drawn = set(compound.drawn_sides({m.id: c for m, c in reaction.metabolites.items()},
                                         [m.id for m in reaction.metabolites])[0])
        for met in reaction.metabolites:
            # The same protons and water as MetaCarto: those that cross a membrane.
            if met.id not in drawn:
                continue
            if clone == "sides":
                currency = reaction.id in pairs and met.id not in pairs[reaction.id]
            else:
                currency = bool(clone) and cofactor_score.get(met.id, 0.0) >= CURRENCY_CUTOFF
            mnode = ("m", met.id, reaction.id) if currency else ("m", met.id)
            if mnode not in sizes:
                nodes.append(mnode)
                sizes[mnode] = STUB_SIZE if currency else METABOLITE_SIZE
                kind[mnode] = (met, not currency)
            edges.append((mnode, rnode))
    if not edges:
        return None
    relative, chains = [], []
    if flow:
        def node_of(met_id, rid):
            for node in (("m", met_id, rid), ("m", met_id)):
                if node in sizes:
                    return node
            return None
        relative, chains = _bipartite_constraints(model, reactions, node_of,
                                                  align=(flow == "flow_align"),
                                                  free_rings=free_rings)
    pos = _fcose_positions(nodes, edges, sizes, LAYER_GAP / 2.0, seed, relative, chains)

    builder = render.EscherBuilder()
    ids = {}
    for node in nodes:
        x, y = pos[node]
        if node[0] == "m":
            met, primary = kind[node]
            ids[node] = builder.add_metabolite(met.id, met.name, x, y, primary=primary)
        else:
            ids[node] = builder.add_marker("midmarker", x, y)
    for reaction in reactions:
        rnode = ("r", reaction.id)
        segments, entries = {}, []
        for k, (met, coefficient) in enumerate(reaction.metabolites.items()):
            entries.append({"bigg_id": met.id, "coefficient": float(coefficient)})
            mnode = ("m", met.id, reaction.id) if ("m", met.id, reaction.id) in ids else ("m", met.id)
            if mnode not in ids:
                continue
            a, b = (ids[mnode], ids[rnode]) if coefficient < 0 else (ids[rnode], ids[mnode])
            segments["%s_s%d" % (reaction.id, k)] = {
                "from_node_id": a, "to_node_id": b, "b1": None, "b2": None}
        x, y = pos[rnode]
        builder.reactions[reaction.id] = {
            "name": reaction.name, "bigg_id": reaction.id,
            "reversibility": bool(reaction.reversibility),
            "label_x": x + render.LABEL_DX, "label_y": y + render.LABEL_DY,
            "gene_reaction_rule": "", "genes": [],
            "metabolites": entries, "segments": segments,
            "_anchor": (x, y),
        }
    # Labels stay where they start. Placing them is most of the time a large
    # map takes (minutes on one with a biomass reaction), and text is not
    # compared between the arms: `measure(labels=False)` leaves it out.
    render.apply_display_labels(builder)
    return builder.to_escher(name, "fCoSE on the bipartite graph", render._canvas(builder))


def _reduced_map(model, reactions, name, arm, seed):
    """fCoSE placing MetaCarto's reduced graph; MetaCarto renders it."""
    cgraph = build_compound_graph(model, reactions)
    if cgraph.D.number_of_nodes() == 0:
        return None
    orient_compound_graph(cgraph, model=model, use_fba=True, verbose=False)
    nodes = list(cgraph.D.nodes)
    relative, chains = ([], [])
    if arm != "fcose_reduced":
        relative, chains = adapters.flow_constraints(
            cgraph.D, align=(arm == "fcose_flow_align"), gap=LAYER_GAP)
    pos = _fcose_positions(nodes, list(cgraph.D.edges),
                           {n: METABOLITE_SIZE for n in nodes}, LAYER_GAP, seed,
                           relative, chains)
    if ROUTE_FCOSE:
        with _labels_left():
            return build_escher_map(cgraph, pos, name)
    # Straight edges, which is what fCoSE draws. MetaCarto's router turns any
    # edge whose ends are not already in line into a three-leg dogleg, and on
    # coordinates that were never meant for a grid those legs cross everything:
    # the drawing scored would be the router's, not fCoSE's.
    from src.bench.compare import straight_edges
    with straight_edges(), _labels_left():
        return build_escher_map(cgraph, pos, name)


@contextlib.contextmanager
def _labels_left():
    """Build a map without placing its labels (see `_bipartite_map`)."""
    kept = render._place_labels
    render._place_labels = lambda *args, **kwargs: None
    try:
        yield
    finally:
        render._place_labels = kept


def main_pairs(model, reactions):
    """{reaction id: (substrate, product)} as MetaCarto draws each reaction."""
    cgraph = build_compound_graph(model, reactions)
    if cgraph.D.number_of_nodes():
        orient_compound_graph(cgraph, model=model, use_fba=True, verbose=False)
    return {rid: (rec.main_sub, rec.main_prod) for rid, rec in cgraph.reactions.items()
            if rec.main_sub is not None and rec.main_prod is not None}


def draw(model, reactions, name, arm, cofactor_score, seed=0):
    if arm == "metacarto":
        result = layout_reactions(model, reactions, name)
        return None if result is None else result.escher_map
    if arm in ("fcose_bipartite", "fcose_cloned"):
        return _bipartite_map(reactions, name, cofactor_score,
                              clone=("carriers" if arm == "fcose_cloned" else False), seed=seed)
    if arm.startswith("fcose_sides"):
        flow = {"fcose_sides": None, "fcose_sides_flow": "flow"}.get(arm, "flow_align")
        return _bipartite_map(reactions, name, cofactor_score, clone="sides", seed=seed,
                              model=model, flow=flow, free_rings=arm.endswith("_rings"))
    return _reduced_map(model, reactions, name, arm, seed)


def _crossings(body, steps=10):
    """(between two reactions, within one reaction) over all ink."""
    from src.bench import crossings
    found = crossings.meetings(body, steps)
    return found["between"], found["within"]


def _crossings_slow(body, steps=10, cell=400.0):
    """The same by a pairwise loop over grid buckets, as first written.

    Kept for the test. It samples a piece every `cell` units to decide which
    buckets it is in, so two long diagonal pieces that cross between samples
    can be missed; `crossings.meetings` tests every pair that can meet.
    """
    nodes, pieces = body["nodes"], []
    for key, reaction in body["reactions"].items():
        for sid, segment in reaction["segments"].items():
            a, b = nodes.get(segment["from_node_id"]), nodes.get(segment["to_node_id"])
            if a is None or b is None:
                continue
            p0, p3 = (a["x"], a["y"]), (b["x"], b["y"])
            if segment.get("b1") and segment.get("b2"):
                points = list(metrics._bezier_points(
                    p0, (segment["b1"]["x"], segment["b1"]["y"]),
                    (segment["b2"]["x"], segment["b2"]["y"]), p3, steps))
            else:
                points = [p0, p3]
            for (x1, y1), (x2, y2) in zip(points, points[1:]):
                pieces.append((key, sid, (x1, y1, x2, y2)))
    buckets = {}
    for i, (_, _, (x1, y1, x2, y2)) in enumerate(pieces):
        count = max(1, int(math.hypot(x2 - x1, y2 - y1) / cell) + 1)
        for k in range(count + 1):
            t = k / count
            spot = (int((x1 + (x2 - x1) * t) // cell), int((y1 + (y2 - y1) * t) // cell))
            buckets.setdefault(spot, set()).add(i)
    seen, between, within = set(), 0, 0
    for members in buckets.values():
        members = sorted(members)
        for x in range(len(members)):
            for y in range(x + 1, len(members)):
                pair = (members[x], members[y])
                if pair in seen:
                    continue
                seen.add(pair)
                (ka, sa, a), (kb, sb, b) = pieces[pair[0]], pieces[pair[1]]
                if (ka, sa) == (kb, sb) or not metrics._segments_cross(a, b):
                    continue
                if ka == kb:
                    within += 1
                else:
                    between += 1
    return between, within


def _backbone(body, pairs):
    """`body` with only the ink of each reaction's main connection.

    A segment is kept unless it touches a metabolite that is not one of the
    reaction's main pair -- that is, every cofactor and side product is
    dropped, whoever placed it. What is left is the part of a drawing the
    layout algorithm itself is responsible for in every arm.
    """
    nodes = body["nodes"]
    reactions = {}
    for key, reaction in body["reactions"].items():
        pair = pairs.get(reaction["bigg_id"])
        if pair is None:
            continue
        kept = {}
        for sid, segment in reaction["segments"].items():
            ends = [nodes.get(segment["from_node_id"]), nodes.get(segment["to_node_id"])]
            if any(n is None for n in ends):
                continue
            if any(n["node_type"] == "metabolite" and n["bigg_id"] not in pair for n in ends):
                continue
            kept[sid] = segment
        reactions[key] = dict(reaction, segments=kept)
    return dict(body, reactions=reactions)


def _readability(body, pairs):
    """(flow agreement, straight continuation) from where the main pairs sit."""
    nodes = body["nodes"]
    vectors, arriving, leaving = {}, {}, {}
    for reaction in body["reactions"].values():
        pair = pairs.get(reaction["bigg_id"])
        if pair is None:
            continue
        ends = {}
        for segment in reaction["segments"].values():
            for end in (segment["from_node_id"], segment["to_node_id"]):
                node = nodes.get(end)
                if node is not None and node.get("node_type") == "metabolite":
                    ends.setdefault(node["bigg_id"], end)
        if pair[0] not in ends or pair[1] not in ends:
            continue
        a, b = nodes[ends[pair[0]]], nodes[ends[pair[1]]]
        dx, dy = b["x"] - a["x"], b["y"] - a["y"]
        length = math.hypot(dx, dy)
        if length < 1e-6:
            continue
        vector = (dx / length, dy / length)
        vectors[reaction["bigg_id"]] = vector
        leaving.setdefault(ends[pair[0]], []).append(vector)
        arriving.setdefault(ends[pair[1]], []).append(vector)
    if not vectors:
        return None, None
    flow = math.hypot(sum(v[0] for v in vectors.values()),
                      sum(v[1] for v in vectors.values())) / len(vectors)
    straight = total = 0
    for node_id, incoming in arriving.items():
        for u in incoming:
            for v in leaving.get(node_id, ()):
                total += 1
                straight += (u[0] * v[0] + u[1] * v[1]) >= math.cos(STRAIGHT_WITHIN)
    return flow, (straight / total if total else None)


def measure(escher_map, pairs, labels=True):
    body = escher_map[1]
    reactions = max(len(body["reactions"]), 1)
    values = metrics.score(escher_map)
    overlaps = metrics.reaction_overlaps(escher_map)
    ink = metrics.ink_on_nodes(escher_map)
    from src.bench import crossings as _fast
    met = _fast.meetings(body)
    spine = _fast.meetings(_backbone(body, pairs))
    crossings, self_crossings = met["between"], met["within"]
    backbone, passing = spine["between"], met["cross"]
    flow, straight = _readability(body, pairs)
    xs = [n["x"] for n in body["nodes"].values()]
    ys = [n["y"] for n in body["nodes"].values()]
    area = (max(xs) - min(xs)) * (max(ys) - min(ys))
    return {
        "reactions": len(body["reactions"]),
        # Room taken: any drawing has fewer crossings if it is spread out, and
        # smaller type once it is fitted to a page.
        "area_per_reaction": area / reactions,
        "crossings": crossings,
        "backbone_crossings": backbone,
        "passing_crossings": passing,
        "passing_unrelated": met["cross_unrelated"],
        "junctions": met["junction"],
        "backbone_passing": spine["cross"],
        "backbone_passing_unrelated": spine["cross_unrelated"],
        "backbone_junctions": spine["junction"],
        "backbone_crossings_per_reaction": backbone / reactions,
        "passing_crossings_per_reaction": passing / reactions,
        "lines_together_per_reaction": overlaps["edge_on_edge"] / reactions,
        "node_overlaps_unrelated_per_reaction": overlaps["node_on_node_unrelated"] / reactions,
        "flow_agreement": flow,
        "straight_continuation": straight,
        "crossings_per_reaction": crossings / reactions,
        "self_crossings_per_reaction": self_crossings / reactions,
        "text_collisions_per_reaction": ((values["label_overlaps"] + values["label_on_node"]
                                          + values["label_on_edge"]) / reactions
                                         if labels else None),
        "lines_on_metabolites_per_reaction": (ink["line_on_node"] + ink["own_line_on_stub"]
                                              + ink["stub_through_end"]) / reactions,
        "node_overlaps_per_reaction": overlaps["node_on_node"] / reactions,
        "compound_overlaps_per_reaction": overlaps["compound_on_node"] / reactions,
        "arrow_overlaps_per_reaction": overlaps["arrow_on_arrow"] / reactions,
        "axis_aligned": values["axis_aligned"],
        "longest_run_ratio": values["longest_run_ratio"],
    }


_STATE = {}


def _load(path, max_cluster, group_function):
    """Model, cofactor scores and the released decomposition; once per process."""
    import layout_v2
    from src.layout.compound import compute_cofactor_scores
    from src.layout.decompose import clusters
    model = layout_v2.load_model(path)
    cofactor_score = compute_cofactor_scores(model)
    limits = {"max_size": max_cluster} if max_cluster else {}
    groups = clusters(model, cofactor_score, **limits)
    if group_function:
        groups = layout_v2.merge_by_function(groups, max_size=max_cluster)
    _STATE.update(model=model, score=cofactor_score, groups=groups,
                  model_id=layout_v2.model_stem(path))


def _start(path, max_cluster, group_function, route, options=None):
    global ROUTE_FCOSE
    ROUTE_FCOSE = route
    FCOSE_OPTIONS.update(options or {})
    _load(path, max_cluster, group_function)


def _one_map(task):
    """Every arm on one map: ({arm: row}, lines to print)."""
    name, arms, n_seeds, save_maps = task
    import layout_v2
    model, groups, cofactor_score = _STATE["model"], _STATE["groups"], _STATE["score"]
    pairs = main_pairs(model, groups[name])
    out, said = {}, []
    for arm in arms:
        seeds = [0] if arm == "metacarto" else list(range(n_seeds))
        per_seed, seconds = [], 0.0
        for seed in seeds:
            start = time.perf_counter()
            try:
                chart = draw(model, groups[name], name, arm, cofactor_score, seed)
            except Exception as exc:                          # noqa: BLE001
                said.append("  %-18s %-40s FAILED %s" % (arm, name[:40], exc))
                chart = None
            seconds += time.perf_counter() - start
            if chart is None:
                continue
            per_seed.append(measure(chart, pairs, labels=(arm == "metacarto")))
            if save_maps:                 # every seed, so a measure can be added without a rerun
                folder = os.path.join(save_maps, _STATE["model_id"], arm)
                os.makedirs(folder, exist_ok=True)
                render.save(chart, os.path.join(
                    folder, "%s.seed%d.json" % (layout_v2.file_stem(name), seed)))
        if not per_seed:
            continue
        # The median over the seeds, measure by measure. (This reported
        # seed 0 until a reader of the code noticed the text said median.)
        row = {}
        for key in per_seed[0]:
            values = [r[key] for r in per_seed if r[key] is not None]
            row[key] = statistics.median(values) if values else None
        row["cluster"] = name
        row["seconds"] = seconds / len(seeds)
        counts = [r["crossings"] for r in per_seed]
        row["crossings_min"], row["crossings_max"] = min(counts), max(counts)
        out[arm] = row
    return name, out, said


def _median(values):
    """Median over the maps where the measure exists (a map of exchange
    reactions has no place where one reaction continues another)."""
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else float("nan")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="e_coli_core")
    parser.add_argument("--max-cluster", type=int, default=None)
    parser.add_argument("--group-function", action="store_true")
    parser.add_argument("--arms", default=",".join(ARMS))
    parser.add_argument("--seeds", type=int, default=1,
                        help="draw each fCoSE arm this many times, seeds 0..N-1")
    parser.add_argument("--limit", type=int, default=0,
                        help="a seeded random sample of this many maps (0 = all)")
    parser.add_argument("--out", default=os.path.join("benchmarks", "results"))
    parser.add_argument("--route-fcose", action="store_true",
                        help="route the fcose_reduced/flow arms orthogonally instead "
                             "of drawing their edges straight")
    parser.add_argument("--fcose-repulsion", type=float, default=None,
                        help="fCoSE nodeRepulsion (library default 4500)")
    parser.add_argument("--fcose-gravity", type=float, default=None,
                        help="fCoSE gravity (library default 0.25)")
    parser.add_argument("--name", default=None, help="result file name (default endtoend_<model>)")
    parser.add_argument("--jobs", type=int, default=1,
                        help="worker processes, one map each at a time")
    parser.add_argument("--save-maps", default=None,
                        help="also write each drawing as Escher JSON under this folder")
    args = parser.parse_args(argv)
    global ROUTE_FCOSE
    ROUTE_FCOSE = args.route_fcose
    for key, value in (("nodeRepulsion", args.fcose_repulsion), ("gravity", args.fcose_gravity)):
        if value is not None:
            FCOSE_OPTIONS[key] = value

    import layout_v2

    # The model file the released collection is drawn from: BiGG's JSON export,
    # which carries the subsystems, so the maps compared are the maps published.
    path = args.model
    if not os.path.exists(path):
        found = [os.path.join(layout_v2.MODEL_DIR, args.model + ext)
                 for ext in layout_v2.MODEL_EXTENSIONS]
        found = [p for p in found if os.path.exists(p)]
        if not found:
            parser.error("model not found: %s" % args.model)
        path = found[0]
    _load(path, args.max_cluster, args.group_function)
    model_id, groups = _STATE["model_id"], _STATE["groups"]
    names = sorted(groups)
    if args.limit and args.limit < len(names):
        import random
        names = sorted(random.Random(0).sample(names, args.limit))
    arms = [a for a in args.arms.split(",") if a]
    print("%s: %d maps, arms %s, %d seed(s)" % (model_id, len(names), ", ".join(arms), args.seeds),
          flush=True)

    rows = {arm: [] for arm in arms}
    tasks = [(name, arms, args.seeds, args.save_maps) for name in names]
    if args.jobs > 1:
        import multiprocessing
        # Largest maps first, so one of them is not what the pool ends on.
        tasks.sort(key=lambda t: -len(groups[t[0]]))
        pool = multiprocessing.Pool(min(args.jobs, len(tasks)), _start,
                                    (path, args.max_cluster, args.group_function, ROUTE_FCOSE,
                                     dict(FCOSE_OPTIONS)))
        results = pool.imap_unordered(_one_map, tasks)
    else:
        pool, results = None, map(_one_map, tasks)
    done = {}
    for i, (name, out, said) in enumerate(results, 1):
        done[name] = out
        for line in said:
            print(line)
        print("  [%d/%d] %s" % (i, len(names), name[:60]), flush=True)
    if pool is not None:
        pool.close()
        pool.join()
    for name in names:                      # in name order, whatever order they finished in
        for arm in arms:
            if arm in done[name]:
                rows[arm].append(done[name][arm])

    # Only maps every arm drew, so the medians are over the same pathways.
    shared = None
    for arm in arms:
        drawn = {r["cluster"] for r in rows[arm]}
        shared = drawn if shared is None else shared & drawn
    shared = shared or set()
    print("\n%d maps drawn by every arm" % len(shared))
    short = {"flow_agreement": "flow", "straight_continuation": "straight",
             "crossings_per_reaction": "cross/rxn", "self_crossings_per_reaction": "self-x/rxn",
             "text_collisions_per_reaction": "text/rxn",
             "lines_on_metabolites_per_reaction": "on-met/rxn",
             "node_overlaps_per_reaction": "node-x/rxn", "axis_aligned": "axis",
             "longest_run_ratio": "run"}
    header = "%-18s" % "arm" + "".join("%11s" % short[k] for k in REPORTED)
    print(header + "%14s%9s" % ("seed spread", "sec/map"))
    print("-" * (len(header) + 23))
    summary = {}
    for arm in arms:
        kept = [r for r in rows[arm] if r["cluster"] in shared]
        if not kept:
            continue
        reactions = sum(r["reactions"] for r in kept)
        pooled = {
            "maps": len(kept), "reactions": reactions,
            "crossings_per_reaction_pooled": sum(r["crossings"] for r in kept) / max(reactions, 1),
            "backbone_crossings_per_reaction_pooled":
                sum(r["backbone_crossings"] for r in kept) / max(reactions, 1),
            "passing_crossings_per_reaction_pooled":
                sum(r["passing_crossings"] for r in kept) / max(reactions, 1),
            "worst_map_crossings_per_reaction": max(r["crossings_per_reaction"] for r in kept),
            "median_also": {k: _median(r[k] for r in kept) for k in ALSO},
            "median": {k: _median(r[k] for r in kept) for k in REPORTED},
            "median_seconds": statistics.median(r["seconds"] for r in kept),
            # Maps whose crossing count is not the same under every seed.
            "maps_changing_with_seed": sum(1 for r in kept if r["crossings_min"] != r["crossings_max"]),
            "per_map": [{k: r[k] for k in ("cluster", "reactions", "crossings", "crossings_min",
                                           "crossings_max", "seconds") + REPORTED + ALSO}
                        for r in kept],
        }
        summary[arm] = pooled
        spread = ("-" if arm == "metacarto" or args.seeds < 2
                  else "%d/%d maps" % (pooled["maps_changing_with_seed"], len(kept)))
        print("%-18s" % arm + "".join("%11.3f" % pooled["median"][k] for k in REPORTED)
              + "%14s%9.2f" % (spread, pooled["median_seconds"]))

    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                      stderr=subprocess.DEVNULL).decode().strip()
    except Exception:                                             # noqa: BLE001
        sha = "unknown"
    os.makedirs(args.out, exist_ok=True)
    target = os.path.join(args.out, (args.name or "endtoend_%s" % model_id) + ".json")
    with open(target, "w", encoding="utf-8") as handle:
        json.dump({"commit": sha, "model": model_id, "maps_in_model": len(groups),
                   "maps_compared": len(shared), "seeds": args.seeds,
                   "group_function": bool(args.group_function), "max_cluster": args.max_cluster,
                   "fcose_edges": "routed" if ROUTE_FCOSE else "straight",
                   "fcose_options": dict(FCOSE_OPTIONS),
                   "versions": dict(adapters.VERSIONS), "arms": summary}, handle, indent=2)
    print("\nwrote %s (commit %s)" % (target, sha))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
