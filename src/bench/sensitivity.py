"""What the map-size limits buy: the same models cut at other sizes.

    python -m src.bench.sensitivity --models iJO1366,iMM904
    python -m src.bench.sensitivity --models iJO1366 --max 40,60,80,120,160 --min 3,6,10

A map holds at most `max` reactions and at least `min`; the collection is
published at 120 and 6. Those numbers are choices, and this shows what moves
when they move. Each model is decomposed and drawn at every `max` (with `min`
at its published value) and at every `min` (with `max` at its published value),
and each setting reports:

  maps, and reactions on the median and the largest map
  label size when the map is fitted to a 180 mm column (median, and the share
      of maps at 4 pt or more) -- what a larger map costs
  crossings per reaction over all ink, flow agreement, straight continuation
      -- what a smaller map buys or loses
  text collisions

Which pair a reaction is drawn along does not depend on the cut (it is chosen
on the whole model), so agreement with KEGG is not repeated here.
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

from scripts.iterate import label_pt                              # noqa: E402
from src.bench import endtoend                                    # noqa: E402
from src.layout.compound import compute_cofactor_scores           # noqa: E402
from src.layout.decompose import MAX_CLUSTER, MIN_CLUSTER, clusters   # noqa: E402
from src.layout.engine import layout_reactions                    # noqa: E402

FIGURE_MM = 180.0
PUBLISHED_MAX = 120
LEGIBLE_PT = 4.0


def _median(values):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def run(model, scores, max_size, min_size):
    import layout_v2
    groups = clusters(model, scores, max_size=max_size, min_size=min_size)
    groups = layout_v2.merge_by_function(groups, max_size=max_size)
    rows, started = [], time.perf_counter()
    for name in sorted(groups):
        result = layout_reactions(model, groups[name], name)
        if result is None:
            continue
        values = endtoend.measure(result.escher_map, endtoend.main_pairs(model, groups[name]))
        values["label_pt"] = label_pt(result.escher_map[1], FIGURE_MM)
        rows.append(values)
    sizes = [r["reactions"] for r in rows]
    points = [r["label_pt"] for r in rows if r["label_pt"] is not None]
    return {
        "max": max_size, "min": min_size, "maps": len(rows),
        "reactions_drawn": sum(sizes),
        "median_map": _median(sizes), "largest_map": max(sizes) if sizes else None,
        "label_pt_median": _median(points),
        "maps_legible": (sum(1 for p in points if p >= LEGIBLE_PT) / len(points)) if points else None,
        "crossings_per_reaction_pooled": sum(r["crossings"] for r in rows) / max(sum(sizes), 1),
        "crossings_per_reaction_median": _median([r["crossings_per_reaction"] for r in rows]),
        "flow_agreement_median": _median([r["flow_agreement"] for r in rows]),
        "straight_continuation_median": _median([r["straight_continuation"] for r in rows]),
        "text_collisions": sum(r["text_collisions_per_reaction"] * r["reactions"] for r in rows),
        "seconds": time.perf_counter() - started,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", default="iJO1366")
    parser.add_argument("--max", default="40,60,80,120,160")
    parser.add_argument("--min", default="3,6,10")
    parser.add_argument("--out", default=os.path.join("benchmarks", "results"))
    args = parser.parse_args(argv)

    import layout_v2
    maxima = [int(v) for v in args.max.split(",") if v]
    minima = [int(v) for v in args.min.split(",") if v]
    settings = [(m, MIN_CLUSTER) for m in maxima]
    settings += [(PUBLISHED_MAX, m) for m in minima if (PUBLISHED_MAX, m) not in settings]

    out = {}
    for model_id in [m for m in args.models.split(",") if m]:
        path = model_id
        if not os.path.exists(path):
            found = [os.path.join(layout_v2.MODEL_DIR, model_id + ext)
                     for ext in layout_v2.MODEL_EXTENSIONS]
            path = next(p for p in found if os.path.exists(p))
        model = layout_v2.load_model(path)
        scores = compute_cofactor_scores(model)
        print("%s (%d reactions)" % (model_id, len(model.reactions)))
        print("  max min  maps  median largest | label pt  >=%.0fpt | cross/rxn pooled median |"
              "  flow straight | text" % LEGIBLE_PT)
        rows = []
        for max_size, min_size in settings:
            row = run(model, scores, max_size, min_size)
            rows.append(row)
            print("  %3d %3d  %4d  %6.0f %7d | %8.2f  %5.0f%% | %16.2f %6.2f | %5.2f %8.2f | %4.0f"
                  % (max_size, min_size, row["maps"], row["median_map"] or 0,
                     row["largest_map"] or 0, row["label_pt_median"] or 0.0,
                     100.0 * (row["maps_legible"] or 0.0), row["crossings_per_reaction_pooled"],
                     row["crossings_per_reaction_median"] or 0.0,
                     row["flow_agreement_median"] or 0.0,
                     row["straight_continuation_median"] or 0.0, row["text_collisions"]),
                  flush=True)
        out[model_id] = rows

    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                      stderr=subprocess.DEVNULL).decode().strip()
    except Exception:                                             # noqa: BLE001
        sha = "unknown"
    os.makedirs(args.out, exist_ok=True)
    target = os.path.join(args.out, "sensitivity_%s.json" % "_".join(sorted(out)))
    with open(target, "w", encoding="utf-8") as handle:
        json.dump({"commit": sha, "figure_mm": FIGURE_MM, "published": [PUBLISHED_MAX, MIN_CLUSTER],
                   "defaults_in_code": [MAX_CLUSTER, MIN_CLUSTER], "per_model": out},
                  handle, indent=1)
    print("wrote %s (commit %s)" % (target, sha))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
