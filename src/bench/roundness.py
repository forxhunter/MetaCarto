"""Are the cycles drawn round? Measured on the drawings `endtoend --save-maps` kept.

    python -m src.bench.roundness --maps <folder given to --save-maps>

For every cycle MetaCarto draws as a ring on a map (the same cycles in every
arm: they are found on MetaCarto's oriented graph), on each arm's drawing:

  spread   coefficient of variation of the members' distances from their
           centroid; 0 is a circle
  ordered  whether the members stand around the centroid in the order of the
           cycle, so that its steps do not cross one another

A ring counts as drawn round when it is ordered and its spread is at most 0.15.
A metabolite drawn more than once on a map is taken at the copy that gives the
roundest ring, which can only flatter an arm.
"""

import argparse
import glob
import itertools
import json
import math
import os
import statistics
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

from src.bench import endtoend                                    # noqa: E402

ROUND_SPREAD = 0.15


def rings_of(model, reactions):
    from src.layout.compound import build_compound_graph
    from src.layout.direction import orient_compound_graph
    from src.layout.motifs import find_rings
    cgraph = build_compound_graph(model, reactions)
    if cgraph.D.number_of_nodes() == 0:
        return []
    orient_compound_graph(cgraph, model=model, use_fba=True, verbose=False)
    return [list(r) for r in find_rings(cgraph.D, preferred=getattr(cgraph, "canonical_rings", ()))]


def shape(points):
    """(spread, ordered) of points given in cycle order."""
    cx = sum(x for x, _ in points) / len(points)
    cy = sum(y for _, y in points) / len(points)
    radii = [math.hypot(x - cx, y - cy) for x, y in points]
    mean = sum(radii) / len(radii)
    if mean <= 0:
        return float("inf"), False
    spread = statistics.pstdev(radii) / mean
    angles = [math.atan2(y - cy, x - cx) for x, y in points]
    turns = [(b - a) % (2 * math.pi) for a, b in zip(angles, angles[1:] + angles[:1])]
    ordered = (abs(sum(turns) - 2 * math.pi) < 1e-6
               or abs(sum(2 * math.pi - t for t in turns) - 2 * math.pi) < 1e-6)
    return spread, ordered


def measure(body, ring):
    where = {}
    for node in body["nodes"].values():
        if node["node_type"] == "metabolite" and node.get("node_is_primary"):
            where.setdefault(node["bigg_id"], []).append((node["x"], node["y"]))
    if any(m not in where for m in ring):
        return None
    choices = [where[m] for m in ring]
    combos = 1
    for c in choices:
        combos *= len(c)
    if combos > 4096:                       # greedy: the copy nearest the single-copy members
        fixed = [c[0] for c in choices if len(c) == 1] or [choices[0][0]]
        cx = sum(x for x, _ in fixed) / len(fixed)
        cy = sum(y for _, y in fixed) / len(fixed)
        choices = [[min(c, key=lambda p: math.hypot(p[0] - cx, p[1] - cy))] for c in choices]
    best = None
    for points in itertools.product(*choices):
        spread, ordered = shape(points)
        key = (not ordered, spread)
        if best is None or key < best[0]:
            best = (key, spread, ordered)
    return {"spread": best[1], "ordered": best[2],
            "round": bool(best[2] and best[1] <= ROUND_SPREAD)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--maps", required=True)
    parser.add_argument("--max-cluster", type=int, default=120)
    parser.add_argument("--out", default=os.path.join("benchmarks", "results"))
    args = parser.parse_args(argv)
    import layout_v2

    rows, per_model = {}, {}
    for folder in sorted(glob.glob(os.path.join(args.maps, "*"))):
        model_id = os.path.basename(folder)
        path = next((os.path.join(layout_v2.MODEL_DIR, model_id + ext)
                     for ext in (".json", ".xml")
                     if os.path.exists(os.path.join(layout_v2.MODEL_DIR, model_id + ext))), None)
        if path is None:
            continue
        endtoend._load(path, args.max_cluster, True)
        model, groups = endtoend._STATE["model"], endtoend._STATE["groups"]
        count = 0
        for name in sorted(groups):
            rings = rings_of(model, groups[name])
            if not rings:
                continue
            stem = layout_v2.file_stem(name)
            for arm in endtoend.ARMS:
                files = sorted(glob.glob(os.path.join(folder, arm, stem + ".seed*.json")))
                for k, ring in enumerate(rings):
                    seeds = []
                    for file in files:
                        with open(file, encoding="utf-8") as handle:
                            got = measure(json.load(handle)[1], ring)
                        if got is not None:
                            seeds.append(got)
                    if not seeds:
                        continue
                    rows.setdefault(arm, []).append({
                        "model": model_id, "map": name, "ring": k, "members": len(ring),
                        "spread": statistics.median(s["spread"] for s in seeds),
                        "ordered": sum(s["ordered"] for s in seeds) / len(seeds),
                        "round": sum(s["round"] for s in seeds) / len(seeds)})
            count += len(rings)
        per_model[model_id] = count
        print("%-12s %3d rings" % (model_id, count), flush=True)

    summary = {}
    print("\n%-30s %6s %14s %12s %12s" % ("arm", "rings", "median spread", "ordered", "drawn round"))
    for arm in endtoend.ARMS:
        got = rows.get(arm, [])
        if not got:
            continue
        summary[arm] = {
            "rings": len(got),
            "spread_median": statistics.median(r["spread"] for r in got),
            "ordered": sum(r["ordered"] for r in got) / len(got),
            "round": sum(r["round"] for r in got) / len(got)}
        s = summary[arm]
        print("%-30s %6d %14.3f %11.1f%% %11.1f%%" % (arm, s["rings"], s["spread_median"],
                                                    100 * s["ordered"], 100 * s["round"]))
    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                      stderr=subprocess.DEVNULL).decode().strip()
    except Exception:                                             # noqa: BLE001
        sha = "unknown"
    os.makedirs(args.out, exist_ok=True)
    target = os.path.join(args.out, "roundness.json")
    with open(target, "w", encoding="utf-8") as handle:
        json.dump({"commit": sha, "round_spread": ROUND_SPREAD, "rings_per_model": per_model,
                   "summary": summary, "rings": rows}, handle, indent=1)
    print("wrote %s (commit %s)" % (target, sha))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
