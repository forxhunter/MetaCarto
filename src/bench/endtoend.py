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

ARMS = ("metacarto", "fcose_bipartite", "fcose_cloned",
        "fcose_reduced", "fcose_flow", "fcose_flow_align")
METABOLITE_SIZE = 60.0     # a primary metabolite's drawn diameter
STUB_SIZE = 32.0           # a cofactor's
MARKER_SIZE = 22.0         # a reaction midmarker's
CURRENCY_CUTOFF = 0.5      # cofactor score at which a metabolite is cloned

REPORTED = ("flow_agreement", "straight_continuation",
            "crossings_per_reaction", "self_crossings_per_reaction",
            "text_collisions_per_reaction", "lines_on_metabolites_per_reaction",
            "node_overlaps_per_reaction", "axis_aligned", "longest_run_ratio")
STRAIGHT_WITHIN = math.radians(30.0)
ROUTE_FCOSE = False        # --route-fcose: pass fCoSE's coordinates through MetaCarto's router


def _fcose_positions(nodes, edges, sizes, ideal, seed, relative=(), chains=()):
    index = {node: "n%d" % i for i, node in enumerate(nodes)}
    job = {"nodes": list(index.values()),
           "edges": sorted({(index[u], index[v]) for u, v in edges if u != v}),
           "sizes": {index[n]: sizes[n] for n in nodes},
           "seed": seed, "idealEdgeLength": ideal,
           "relative": [{"top": index[c["top"]], "bottom": index[c["bottom"]],
                         "gap": c["gap"]} for c in relative],
           "alignVertical": [[index[n] for n in chain] for chain in chains]}
    result = adapters.fcose_jobs([job])[0]
    adapters.VERSIONS.update(result.get("versions", {}))
    back = {v: k for k, v in index.items()}
    return {back[k]: (float(x), float(y)) for k, (x, y) in result["positions"].items()}


def _bipartite_map(reactions, name, cofactor_score, clone, seed):
    """fCoSE on metabolites and reactions as nodes; returns an Escher map."""
    nodes, edges, sizes, kind = [], [], {}, {}
    for reaction in reactions:
        rnode = ("r", reaction.id)
        nodes.append(rnode)
        sizes[rnode] = MARKER_SIZE
        for met in reaction.metabolites:
            # Protons and water are never drawn by MetaCarto either.
            if strip_compartment(met.id) in compound.SUPPRESSED:
                continue
            currency = clone and cofactor_score.get(met.id, 0.0) >= CURRENCY_CUTOFF
            mnode = ("m", met.id, reaction.id) if currency else ("m", met.id)
            if mnode not in sizes:
                nodes.append(mnode)
                sizes[mnode] = STUB_SIZE if currency else METABOLITE_SIZE
                kind[mnode] = (met, not currency)
            edges.append((mnode, rnode))
    if not edges:
        return None
    pos = _fcose_positions(nodes, edges, sizes, LAYER_GAP / 2.0, seed)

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
    # The same label placement MetaCarto's own maps get.
    render.apply_display_labels(builder)
    render._place_labels(builder)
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
        return build_escher_map(cgraph, pos, name)
    # Straight edges, which is what fCoSE draws. MetaCarto's router turns any
    # edge whose ends are not already in line into a three-leg dogleg, and on
    # coordinates that were never meant for a grid those legs cross everything:
    # the drawing scored would be the router's, not fCoSE's.
    from src.bench.compare import straight_edges
    with straight_edges():
        return build_escher_map(cgraph, pos, name)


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
                              clone=(arm == "fcose_cloned"), seed=seed)
    return _reduced_map(model, reactions, name, arm, seed)


def _crossings(body, steps=10, cell=400.0):
    """(between two reactions, within one reaction) over all ink."""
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


def measure(escher_map, pairs):
    body = escher_map[1]
    reactions = max(len(body["reactions"]), 1)
    values = metrics.score(escher_map)
    overlaps = metrics.reaction_overlaps(escher_map)
    ink = metrics.ink_on_nodes(escher_map)
    crossings, self_crossings = _crossings(body)
    flow, straight = _readability(body, pairs)
    return {
        "reactions": len(body["reactions"]),
        "crossings": crossings,
        "flow_agreement": flow,
        "straight_continuation": straight,
        "crossings_per_reaction": crossings / reactions,
        "self_crossings_per_reaction": self_crossings / reactions,
        "text_collisions_per_reaction": (values["label_overlaps"] + values["label_on_node"]
                                         + values["label_on_edge"]) / reactions,
        "lines_on_metabolites_per_reaction": (ink["line_on_node"] + ink["own_line_on_stub"]
                                              + ink["stub_through_end"]) / reactions,
        "node_overlaps_per_reaction": overlaps["node_on_node"] / reactions,
        "axis_aligned": values["axis_aligned"],
        "longest_run_ratio": values["longest_run_ratio"],
    }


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
    parser.add_argument("--save-maps", default=None,
                        help="also write each drawing as Escher JSON under this folder")
    args = parser.parse_args(argv)
    global ROUTE_FCOSE
    ROUTE_FCOSE = args.route_fcose

    import layout_v2
    from src.layout.compound import compute_cofactor_scores
    from src.layout.decompose import clusters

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
    model = layout_v2.load_model(path)
    model_id = layout_v2.model_stem(path)
    cofactor_score = compute_cofactor_scores(model)
    limits = {"max_size": args.max_cluster} if args.max_cluster else {}
    groups = clusters(model, cofactor_score, **limits)
    if args.group_function:
        groups = layout_v2.merge_by_function(groups, max_size=args.max_cluster)
    names = sorted(groups)
    if args.limit and args.limit < len(names):
        import random
        names = sorted(random.Random(0).sample(names, args.limit))
    arms = [a for a in args.arms.split(",") if a]
    print("%s: %d maps, arms %s, %d seed(s)" % (model_id, len(names), ", ".join(arms), args.seeds))

    rows = {arm: [] for arm in arms}
    for i, name in enumerate(names, 1):
        pairs = main_pairs(model, groups[name])
        for arm in arms:
            seeds = [0] if arm == "metacarto" else list(range(args.seeds))
            per_seed, seconds = [], 0.0
            for seed in seeds:
                start = time.perf_counter()
                try:
                    chart = draw(model, groups[name], name, arm, cofactor_score, seed)
                except Exception as exc:                          # noqa: BLE001
                    print("  %-18s %-40s FAILED %s" % (arm, name[:40], exc))
                    chart = None
                seconds += time.perf_counter() - start
                if chart is None:
                    continue
                per_seed.append(measure(chart, pairs))
                if args.save_maps and seed == 0:
                    folder = os.path.join(args.save_maps, model_id, arm)
                    os.makedirs(folder, exist_ok=True)
                    render.save(chart, os.path.join(folder, layout_v2.file_stem(name) + ".json"))
            if not per_seed:
                continue
            row = dict(per_seed[0])
            row["cluster"] = name
            row["seconds"] = seconds / len(seeds)
            counts = [r["crossings"] for r in per_seed]
            row["crossings_min"], row["crossings_max"] = min(counts), max(counts)
            rows[arm].append(row)
        print("  [%d/%d] %s" % (i, len(names), name[:60]))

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
            "median": {k: _median(r[k] for r in kept) for k in REPORTED},
            "median_seconds": statistics.median(r["seconds"] for r in kept),
            # Maps whose crossing count is not the same under every seed.
            "maps_changing_with_seed": sum(1 for r in kept if r["crossings_min"] != r["crossings_max"]),
            "per_map": [{k: r[k] for k in ("cluster", "reactions", "crossings", "crossings_min",
                                           "crossings_max", "seconds") + REPORTED} for r in kept],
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
    target = os.path.join(args.out, "endtoend_%s.json" % model_id)
    with open(target, "w", encoding="utf-8") as handle:
        json.dump({"commit": sha, "model": model_id, "maps_in_model": len(groups),
                   "maps_compared": len(shared), "seeds": args.seeds,
                   "group_function": bool(args.group_function), "max_cluster": args.max_cluster,
                   "fcose_edges": "routed" if ROUTE_FCOSE else "straight",
                   "versions": dict(adapters.VERSIONS), "arms": summary}, handle, indent=2)
    print("\nwrote %s (commit %s)" % (target, sha))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
