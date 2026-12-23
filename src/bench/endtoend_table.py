"""One table from the per-model fCoSE comparisons, every aggregation side by side.

    python -m src.bench.endtoend_table

Reads benchmarks/results/endtoend_*.json (written by `src.bench.endtoend`) and
writes endtoend_summary.json. A reviewer asked which aggregation the headline
figure used, and whether another would say something else, so each crossing
count is given four ways: pooled over all maps (crossings / reactions), the
median map, per-model range, and map by map against MetaCarto (fewer / equal /
more, with a paired Wilcoxon test, Holm-adjusted over everything tested here).

Crossings are counted twice over: on all the ink an arm draws, and on the
backbone alone -- the segments of each reaction that join its main pair --
which is the part every arm draws from the same information.
"""

import argparse
import glob
import json
import math
import os
import statistics

from .summarise import holm, rank_biserial, wilcoxon

ARMS = (
    ("metacarto", "MetaCarto"),
    ("fcose_bipartite", "fCoSE, network as it is"),
    ("fcose_cloned", "fCoSE, carriers cloned"),
    ("fcose_sides", "fCoSE, side compounds cloned as MetaCarto draws them"),
    ("fcose_sides_flow", "fCoSE, side compounds cloned + flow constraints"),
    ("fcose_sides_flow_align", "fCoSE, side compounds cloned + flow + alignment"),
    ("fcose_sides_flow_align_rings", "fCoSE, the same with ring steps unconstrained"),
    ("fcose_reduced", "fCoSE, reduced graph"),
    ("fcose_flow", "fCoSE, reduced graph + flow constraints"),
    ("fcose_flow_align", "fCoSE, reduced graph + flow + alignment"),
)
# (key in a per-map record, label, lower is better)
PAIRED = (
    ("crossings_per_reaction", "contacts, all ink", True),
    ("passing_per_reaction", "proper crossings, all ink", True),
    ("passing_unrelated_per_reaction", "  between unrelated reactions", True),
    ("backbone_crossings_per_reaction", "contacts, backbone", True),
    ("backbone_passing_per_reaction", "proper crossings, backbone", True),
    ("backbone_passing_unrelated_per_reaction", "  between unrelated reactions", True),
    ("flow_agreement", "flow agreement", False),
    ("straight_continuation", "straight continuation", False),
    ("area_per_reaction", "area taken", True),
)
# The same two arms at the node repulsion that suits each best, found by a sweep
# on two models (results/fcose_repulsion): (folder suffix, arm, name, label).
TUNED = (
    ("tuned_free", "fcose_sides", "fcose_sides_tuned",
     "fCoSE, side compounds cloned, repulsion 320,000"),
    ("tuned", "fcose_sides_flow_align", "fcose_sides_flow_align_tuned",
     "fCoSE, side compounds cloned + flow + alignment, repulsion 5,120,000"),
)
# counts stored per map, pooled here as count / reactions
COUNTS = ("crossings", "passing_crossings", "passing_unrelated", "junctions",
          "backbone_crossings", "backbone_passing", "backbone_passing_unrelated",
          "backbone_junctions")
RATE_OF = {"passing_per_reaction": "passing_crossings",
           "passing_unrelated_per_reaction": "passing_unrelated",
           "backbone_passing_per_reaction": "backbone_passing",
           "backbone_passing_unrelated_per_reaction": "backbone_passing_unrelated"}
PER_MAP = ("flow_agreement", "straight_continuation", "crossings_per_reaction",
           "backbone_crossings_per_reaction", "lines_together_per_reaction",
           "node_overlaps_unrelated_per_reaction", "text_collisions_per_reaction",
           "passing_per_reaction", "passing_unrelated_per_reaction",
           "backbone_passing_per_reaction", "backbone_passing_unrelated_per_reaction",
           "area_per_reaction")


def load(results):
    runs = {}
    for path in sorted(glob.glob(os.path.join(results, "endtoend_*.json"))):
        if path.endswith("endtoend_summary.json"):
            continue
        with open(path) as handle:
            run = json.load(handle)
        if all(arm in run["arms"] for arm, _ in ARMS):
            runs[run["model"]] = run
    return runs


def add_tuned(runs, results):
    """Put the tuned arms beside the others, so one correction covers them all."""
    global ARMS
    stem = "fcose_" if os.path.basename(os.path.normpath(results)) == "results" else \
        os.path.normpath(results) + "_"
    for suffix, arm, name, label in TUNED:
        folder = stem + suffix if os.path.dirname(stem) else os.path.join(results, stem + suffix)
        for model, run in runs.items():
            with open(os.path.join(folder, "endtoend_%s.json" % model)) as handle:
                other = json.load(handle)
            count = lambda r: {m["cluster"]: m["passing_crossings"]
                               for m in r["arms"]["metacarto"]["per_map"]}
            if count(other) != count(run):
                raise SystemExit("%s: %s was run on another layout" % (folder, model))
            run["arms"][name] = other["arms"][arm]
        ARMS = tuple(ARMS) + ((name, label),)


def sign_test(better, n):
    """Two-sided, over models: maps of one model are not independent."""
    tail = sum(math.comb(n, k) for k in range(max(better, n - better), n + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def median(values):
    """Median of what was measured; a map with nothing to measure reports None."""
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def by_cluster(run, arm):
    out = {}
    for m in run["arms"][arm]["per_map"]:
        m = dict(m)
        for rate, count in RATE_OF.items():
            m[rate] = m[count] / max(m["reactions"], 1)
        out[m["cluster"]] = m
    return out


def summarise(runs):
    out = {"models": sorted(runs), "commits": sorted({r["commit"] for r in runs.values()}),
           "seeds": sorted({r["seeds"] for r in runs.values()}), "arms": {}, "paired": {}}
    shared = {}
    for model, run in runs.items():
        names = None
        for arm, _ in ARMS:
            got = set(by_cluster(run, arm))
            names = got if names is None else names & got
        shared[model] = sorted(names)
    out["maps"] = sum(len(v) for v in shared.values())
    out["reactions"] = sum(by_cluster(run, "metacarto")[c]["reactions"]
                           for model, run in runs.items() for c in shared[model])
    tests = []
    for arm, label in ARMS:
        maps = [by_cluster(runs[m], arm)[c] for m in shared for c in shared[m]]
        reactions = sum(x["reactions"] for x in maps)
        row = {"label": label, "maps": len(maps), "reactions": reactions,
               "crossings_pooled": sum(x["crossings"] for x in maps) / reactions,
               "backbone_crossings_pooled": sum(x["backbone_crossings"] for x in maps) / reactions,
               "pooled": {k: sum(x[k] for x in maps) / reactions for k in COUNTS},
               "worst_map_crossings_per_reaction": max(x["crossings_per_reaction"] for x in maps),
               "maps_changing_with_seed": sum(1 for x in maps if x["crossings_min"] != x["crossings_max"]),
               "median_map": {k: median(x[k] for x in maps) for k in PER_MAP},
               "per_model": {}}
        for model in shared:
            own = [by_cluster(runs[model], arm)[c] for c in shared[model]]
            n = sum(x["reactions"] for x in own)
            row["per_model"][model] = {
                **{k: sum(x[k] for x in own) / n for k in COUNTS},
                "crossings_pooled": sum(x["crossings"] for x in own) / n,
                "backbone_crossings_pooled": sum(x["backbone_crossings"] for x in own) / n,
                "flow_agreement": median(x["flow_agreement"] for x in own),
                "area_per_reaction": median(x["area_per_reaction"] for x in own),
                "straight_continuation": median(x["straight_continuation"] for x in own)}
        for key in ("crossings_pooled", "backbone_crossings_pooled", "flow_agreement",
                    "straight_continuation"):
            values = [v[key] for v in row["per_model"].values() if v[key] is not None]
            row["range_" + key] = [min(values), max(values)]
        out["arms"][arm] = row
        if arm == "metacarto":
            continue
        out["paired"][arm] = {}
        for key, name, lower in PAIRED:
            pairs = []
            for model in shared:
                ours, theirs = by_cluster(runs[model], "metacarto"), by_cluster(runs[model], arm)
                pairs += [(ours[c][key], theirs[c][key]) for c in shared[model]
                          if ours[c][key] is not None and theirs[c][key] is not None]
            better = sum(1 for a, b in pairs if (a < b if lower else a > b))
            equal = sum(1 for a, b in pairs if a == b)
            models_better = 0
            for model in shared:
                a = out["arms"]["metacarto"]["per_model"][model]
                b = row["per_model"][model]
                field = {"crossings_per_reaction": "crossings",
                         "backbone_crossings_per_reaction": "backbone_crossings"}.get(
                             key, RATE_OF.get(key, key))
                if a.get(field) is None or b.get(field) is None:
                    continue
                models_better += (a[field] < b[field]) if lower else (a[field] > b[field])
            p, used = wilcoxon(pairs)
            record = {"maps": len(pairs), "metacarto_better": better, "equal": equal,
                      "metacarto_worse": len(pairs) - better - equal,
                      "models_metacarto_better": models_better, "models": len(shared),
                      "p_over_models": sign_test(models_better, len(shared)),
                      "p": p, "pairs_tested": used,
                      "rank_biserial": rank_biserial(pairs) * (1 if lower else -1)}
            out["paired"][arm][key] = record
            tests.append(record)
    for record, adjusted in zip(tests, holm([r["p"] for r in tests])):
        record["p_holm"] = adjusted
    return out


def show(out):
    print("%d models, %d maps, %d reactions; commits %s; seeds %s" % (
        len(out["models"]), out["maps"], out["reactions"], out["commits"], out["seeds"]))
    print("per reaction, pooled over all maps: contacts = proper crossings + junctions (+ overlaps)")
    print("%-52s %5s %5s | %-26s | %-26s | %6s %5s" % (
        "arm", "flow", "strt", "all ink: cont prop unrel", "backbone: cont prop unrel",
        "medmap", "seed"))
    for arm, label in ARMS:
        r = out["arms"][arm]
        m, p = r["median_map"], r["pooled"]
        print("%-52s %5.2f %5.2f | %8.2f %5.2f %5.2f %5s | %8.2f %5.2f %5.2f %5s | %6.2f %5d" % (
            label, m["flow_agreement"], m["straight_continuation"],
            p["crossings"], p["passing_crossings"], p["passing_unrelated"], "",
            p["backbone_crossings"], p["backbone_passing"], p["backbone_passing_unrelated"], "",
            m["crossings_per_reaction"], r["maps_changing_with_seed"]))
    print()
    print("MetaCarto against each arm, map by map (better / equal / worse; models better; Holm p; effect)")
    for arm, label in ARMS[1:]:
        print(label)
        for key, name, _ in PAIRED:
            r = out["paired"][arm][key]
            print("   %-30s %3d / %3d / %3d   models %d/%d   p %s   r %+.2f" % (
                name, r["metacarto_better"], r["equal"], r["metacarto_worse"],
                r["models_metacarto_better"], r["models"],
                "n/a" if r["p_holm"] is None else "%.1e" % r["p_holm"], r["rank_biserial"]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default=os.path.join("benchmarks", "results"))
    parser.add_argument("--arms", default=None,
                        help="summarise these arms only, for runs that did not draw all of them")
    parser.add_argument("--tuned", action="store_true",
                        help="add fCoSE at its best repulsion, from the runs beside this folder")
    args = parser.parse_args(argv)
    global ARMS
    if args.arms:
        ARMS = [(arm, label) for arm, label in ARMS if arm in args.arms.split(",")]
    runs = load(args.results)
    if args.tuned:
        add_tuned(runs, args.results)
    out = summarise(runs)
    show(out)
    path = os.path.join(args.results, "endtoend_summary.json")
    with open(path, "w") as handle:
        json.dump(out, handle, indent=1)
    print("wrote", path)


if __name__ == "__main__":
    main()
