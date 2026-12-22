"""Is every reaction of a model drawn, and is anything drawn on top of anything?

    python -m src.bench.occlusion --models e_coli_core,iJO1366
    python -m src.bench.occlusion --all

A map of a constraint-based model is read with data on it: fluxes on the
reactions, concentrations on the metabolites. That needs two things of the
drawing before anything else -- every reaction of the model is on a map under
its own identifier, and nothing hides anything. This counts both over the maps
the collection publishes (`--group-function --max-cluster 120`):

  coverage    reactions on a map, out of reactions in the model
  text        a label on another label, on a node, or on a line
  nodes       two nodes drawn on one another whose reactions share no
              metabolite (reactions that share one may run together into it)
  lines       a line or an arrowhead across a metabolite of an unrelated
              reaction; a straight segment of one reaction along one of an
              unrelated reaction

Each is reported as a total and as the share of maps on which it is zero.
"""

import argparse
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

from src.bench import correctness_all                             # noqa: E402
from src.layout import metrics                                    # noqa: E402
from src.layout.compound import compute_cofactor_scores           # noqa: E402
from src.layout.decompose import clusters                         # noqa: E402
from src.layout.engine import layout_reactions                    # noqa: E402

COUNTS = ("text_on_text", "text_on_node", "text_on_line", "nodes_unrelated",
          "line_on_metabolite_unrelated", "head_on_metabolite", "lines_together_unrelated")


def measure(escher_map):
    values = metrics.score(escher_map)
    overlaps = metrics.reaction_overlaps(escher_map)
    ink = metrics.ink_on_nodes(escher_map)
    return {
        "text_on_text": values["label_overlaps"],
        "text_on_node": values["label_on_node"],
        "text_on_line": values["label_on_edge"],
        "nodes_unrelated": overlaps["node_on_node_unrelated"],
        "line_on_metabolite_unrelated": ink["line_on_node_unrelated"],
        "head_on_metabolite": ink["head_on_node"],
        "lines_together_unrelated": overlaps["edge_on_edge_unrelated"],
        "labels_shrunk": values["label_shrunk"],
    }


def run(path, max_cluster):
    import layout_v2
    model = layout_v2.load_model(path)
    groups = clusters(model, compute_cofactor_scores(model), max_size=max_cluster)
    groups = layout_v2.merge_by_function(groups, max_size=max_cluster)
    known = {r.id for r in model.reactions}
    drawn, maps, started = set(), {}, time.perf_counter()
    for name in sorted(groups):
        result = layout_reactions(model, groups[name], name)
        if result is None:
            continue
        body = result.escher_map[1]
        drawn |= {r["bigg_id"] for r in body["reactions"].values()}
        row = measure(result.escher_map)
        row["reactions"] = len(body["reactions"])
        maps[name] = row
    total = {key: sum(m[key] for m in maps.values()) for key in COUNTS + ("labels_shrunk",)}
    return {
        "reactions": len(known), "reactions_on_a_map": len(drawn & known),
        "maps": len(maps),
        "maps_with_no_text_collision": sum(
            1 for m in maps.values()
            if not (m["text_on_text"] + m["text_on_node"] + m["text_on_line"])),
        "maps_with_nothing_on_anything": sum(1 for m in maps.values()
                                             if not sum(m[key] for key in COUNTS)),
        **total, "seconds": time.perf_counter() - started, "per_map": maps,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", default="e_coli_core")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--model-dir", default=os.path.join("data", "bigg", "models"))
    parser.add_argument("--max-cluster", type=int, default=120)
    parser.add_argument("--out", default=os.path.join("benchmarks", "results"))
    args = parser.parse_args(argv)

    paths = correctness_all.released_paths(args.model_dir, None if args.all else args.models)
    rows = {}
    for model_id, path in sorted(paths.items()):
        try:
            row = run(path, args.max_cluster)
        except Exception as exc:                                  # noqa: BLE001
            print("%-16s FAILED %r" % (model_id, exc), flush=True)
            continue
        rows[model_id] = row
        print("%-16s %5d/%5d reactions on %3d maps | text %d  nodes %d  lines %d+%d+%d | "
              "clean maps %d | %.0f s"
              % (model_id, row["reactions_on_a_map"], row["reactions"], row["maps"],
                 row["text_on_text"] + row["text_on_node"] + row["text_on_line"],
                 row["nodes_unrelated"], row["line_on_metabolite_unrelated"],
                 row["head_on_metabolite"], row["lines_together_unrelated"],
                 row["maps_with_nothing_on_anything"], row["seconds"]), flush=True)

    summary = {}
    if rows:
        def add(key):
            return sum(r[key] for r in rows.values())
        summary = {
            "models": len(rows), "maps": add("maps"),
            "reactions": add("reactions"), "reactions_on_a_map": add("reactions_on_a_map"),
            "models_fully_covered": sum(1 for r in rows.values()
                                        if r["reactions_on_a_map"] == r["reactions"]),
            "maps_with_no_text_collision": add("maps_with_no_text_collision"),
            "maps_with_nothing_on_anything": add("maps_with_nothing_on_anything"),
            **{key: add(key) for key in COUNTS + ("labels_shrunk",)},
        }
        print("\n%d models, %d maps: %d of %d reactions on a map (%.2f%%); %d models complete"
              % (summary["models"], summary["maps"], summary["reactions_on_a_map"],
                 summary["reactions"],
                 100.0 * summary["reactions_on_a_map"] / max(summary["reactions"], 1),
                 summary["models_fully_covered"]))
        print("text collisions %d (on text %d, on a node %d, on a line %d); maps with none %d"
              % (summary["text_on_text"] + summary["text_on_node"] + summary["text_on_line"],
                 summary["text_on_text"], summary["text_on_node"], summary["text_on_line"],
                 summary["maps_with_no_text_collision"]))
        print("unrelated: node on node %d, line on metabolite %d, head on metabolite %d, "
              "lines together %d; maps with nothing on anything %d"
              % (summary["nodes_unrelated"], summary["line_on_metabolite_unrelated"],
                 summary["head_on_metabolite"], summary["lines_together_unrelated"],
                 summary["maps_with_nothing_on_anything"]))

    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                      stderr=subprocess.DEVNULL).decode().strip()
    except Exception:                                             # noqa: BLE001
        sha = "unknown"
    os.makedirs(args.out, exist_ok=True)
    target = os.path.join(args.out, "occlusion.json" if args.all
                          else "occlusion_%s.json" % "_".join(sorted(rows)))
    with open(target, "w", encoding="utf-8") as handle:
        json.dump({"commit": sha, "max_cluster": args.max_cluster, "summary": summary,
                   "per_model": rows}, handle, indent=1)
    print("wrote %s (commit %s)" % (target, sha))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
