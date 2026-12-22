"""How large is the type on the released maps, and how much of it was shrunk?

    python -m src.bench.labels --all --jobs 8

A map is fitted to a 180 mm column and its metabolite labels measured in
points (`scripts.iterate.label_pt`), which assumes every label at full size.
The label placer does not leave them all at full size: a label that fits
nowhere is set one step down a ladder of sizes (`render.FONT_LADDER`, 18 down
to 9 units) until it does, which is part of how no label ends up on anything.
So this counts, per map of the released decomposition, how many labels there
are, how many are below full size and by how much, and reports the share of
maps at or above 4 pt and 5 pt both for full-size labels and for the smallest
label on the map.
"""

import argparse
import json
import os
import statistics
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

from scripts.iterate import label_pt                              # noqa: E402
from src.bench import correctness_all                             # noqa: E402
from src.layout import render                                     # noqa: E402

FIGURE_MM = 180.0
FULL = render.FONT_LADDER[0]


def census(task):
    model_id, path, max_cluster = task
    import layout_v2
    from src.layout.compound import compute_cofactor_scores
    from src.layout.decompose import clusters
    from src.layout.engine import layout_reactions
    model = layout_v2.load_model(path)
    groups = clusters(model, compute_cofactor_scores(model), max_size=max_cluster)
    groups = layout_v2.merge_by_function(groups, max_size=max_cluster)
    maps = {}
    for name in sorted(groups):
        result = layout_reactions(model, groups[name], name)
        if result is None:
            continue
        body = result.escher_map[1]
        sizes = [n.get("font_size_base", FULL) for n in body["nodes"].values()
                 if n["node_type"] == "metabolite"]
        sizes += [r.get("font_size_base", FULL) for r in body["reactions"].values()]
        steps = {}
        for size in sizes:
            steps["%g" % size] = steps.get("%g" % size, 0) + 1
        full = label_pt(body, FIGURE_MM)
        maps[name] = {"reactions": len(body["reactions"]), "labels": len(sizes),
                      "shrunk": sum(1 for s in sizes if s < FULL), "by_size": steps,
                      "label_pt": full,
                      "smallest_label_pt": full * min(sizes) / FULL if sizes else None}
    return model_id, maps


def summarise(maps):
    points = [m["label_pt"] for m in maps]
    small = [m["smallest_label_pt"] for m in maps if m["smallest_label_pt"] is not None]
    labels = sum(m["labels"] for m in maps)
    steps = {}
    for m in maps:
        for size, n in m["by_size"].items():
            steps[size] = steps.get(size, 0) + n
    return {
        "maps": len(maps), "labels": labels,
        "labels_shrunk": sum(m["shrunk"] for m in maps),
        "labels_shrunk_share": sum(m["shrunk"] for m in maps) / max(labels, 1),
        "labels_by_size": dict(sorted(steps.items(), key=lambda kv: -float(kv[0]))),
        "maps_with_a_shrunk_label": sum(1 for m in maps if m["shrunk"]),
        "label_pt_median": statistics.median(points) if points else None,
        "maps_at_4pt": sum(1 for p in points if p >= 4.0) / max(len(points), 1),
        "maps_at_5pt": sum(1 for p in points if p >= 5.0) / max(len(points), 1),
        "smallest_label_pt_median": statistics.median(small) if small else None,
        "maps_smallest_label_at_4pt": sum(1 for p in small if p >= 4.0) / max(len(small), 1),
        "maps_smallest_label_at_5pt": sum(1 for p in small if p >= 5.0) / max(len(small), 1),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", default="e_coli_core")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--model-dir", default=os.path.join("data", "bigg", "models"))
    parser.add_argument("--max-cluster", type=int, default=120)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--out", default=os.path.join("benchmarks", "results"))
    args = parser.parse_args(argv)
    paths = correctness_all.released_paths(args.model_dir, None if args.all else args.models)
    tasks = [(model_id, path, args.max_cluster) for model_id, path in sorted(paths.items())]
    if args.jobs > 1:
        import multiprocessing
        pool = multiprocessing.Pool(min(args.jobs, len(tasks)))
        results = pool.imap_unordered(census, tasks)
    else:
        pool, results = None, map(census, tasks)
    rows = {}
    for model_id, maps in results:
        rows[model_id] = dict(summarise(list(maps.values())), per_map=maps)
        r = rows[model_id]
        print("%-16s %3d maps | label %.2f pt, %3.0f%% >= 4 pt, %3.0f%% >= 5 pt | %6d labels, "
              "%4.1f%% shrunk | smallest label >= 4 pt on %3.0f%%"
              % (model_id, r["maps"], r["label_pt_median"] or 0.0, 100 * r["maps_at_4pt"],
                 100 * r["maps_at_5pt"], r["labels"], 100 * r["labels_shrunk_share"],
                 100 * r["maps_smallest_label_at_4pt"]), flush=True)
    if pool is not None:
        pool.close()
        pool.join()
    rows = dict(sorted(rows.items()))
    pooled = summarise([m for r in rows.values() for m in r["per_map"].values()])
    pooled["models"] = len(rows)
    print("\n%d models, %d maps: median label %.2f pt at %g mm; %.1f%% of maps >= 4 pt, %.1f%% >= 5 pt"
          % (pooled["models"], pooled["maps"], pooled["label_pt_median"] or 0.0, FIGURE_MM,
             100 * pooled["maps_at_4pt"], 100 * pooled["maps_at_5pt"]))
    print("%d labels, %d below full size (%.1f%%), by size %s; %d maps hold one"
          % (pooled["labels"], pooled["labels_shrunk"], 100 * pooled["labels_shrunk_share"],
             pooled["labels_by_size"], pooled["maps_with_a_shrunk_label"]))
    print("smallest label on a map: median %.2f pt; >= 4 pt on %.1f%% of maps, >= 5 pt on %.1f%%"
          % (pooled["smallest_label_pt_median"] or 0.0, 100 * pooled["maps_smallest_label_at_4pt"],
             100 * pooled["maps_smallest_label_at_5pt"]))
    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                      stderr=subprocess.DEVNULL).decode().strip()
    except Exception:                                             # noqa: BLE001
        sha = "unknown"
    os.makedirs(args.out, exist_ok=True)
    target = os.path.join(args.out, "labels.json" if args.all
                          else "labels_%s.json" % "_".join(sorted(rows)))
    with open(target, "w", encoding="utf-8") as handle:
        json.dump({"commit": sha, "max_cluster": args.max_cluster, "figure_mm": FIGURE_MM,
                   "pooled": pooled, "per_model": rows}, handle, indent=1)
    print("wrote %s (commit %s)" % (target, sha))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
