"""The same pipeline on reconstructions that are not BiGG's.

    python -m src.bench.nonbigg
    python -m src.bench.nonbigg --models data/other_models/yeast-GEM.xml

BiGG models spell a metabolite `atp_c` and carry a subsystem on every reaction.
Yeast-GEM (`s_0434`, compartment only in the name), Human-GEM (`MAM01371c`) and
MitoMammal do not, and nothing in the method may depend on the spelling. For
each model, drawn the way the collection is (`--group-function --max-cluster
120`), this reports what a reader needs to judge that:

  input        what the file provides: formulae, KEGG cross-references,
               subsystems, an objective pFBA can use
  coverage     maps drawn, and reactions on a map out of reactions in the model
  correctness  agreement of the chosen pair with the pair KEGG drew, where the
               model's own annotation reaches KEGG; canonical cycles found and
               drawn as rings
  drawing      text collisions, node-on-node overlaps between unrelated
               reactions, crossings per reaction, seconds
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

from src.bench import census, correctness, endtoend               # noqa: E402
from src.layout import direction, metrics                         # noqa: E402
from src.layout.compound import compute_cofactor_scores           # noqa: E402
from src.layout.decompose import clusters                         # noqa: E402
from src.layout.engine import layout_reactions                    # noqa: E402

DEFAULT = (os.path.join("data", "other_models", "yeast-GEM.xml"),
           os.path.join("data", "other_models", "Human-GEM.xml"),
           os.path.join("data", "other_models", "MitoMammal.json"))


def describe(model):
    reactions, metabolites = list(model.reactions), list(model.metabolites)

    def share(items, test):
        return sum(1 for item in items if test(item)) / max(len(items), 1)

    return {
        "reactions": len(reactions), "metabolites": len(metabolites),
        "with_formula": share(metabolites, lambda m: bool(m.formula)),
        "with_kegg_compound": share(metabolites,
                                    lambda m: bool(correctness._annotation(m, "kegg.compound"))),
        "with_kegg_reaction": share(reactions,
                                    lambda r: bool(correctness._annotation(r, "kegg.reaction"))),
        "with_subsystem": share(reactions, lambda r: bool(getattr(r, "subsystem", ""))),
    }


def run(path, kegg_drawn, max_cluster):
    import layout_v2
    model = layout_v2.load_model(path)
    row = {"input": describe(model)}
    state, carrying = census.flux_state(model)
    row["pfba"] = {"state": state, "reactions_with_flux": carrying}
    row["kegg"] = correctness.evaluate_detail(model, kegg_drawn, "full")

    groups = clusters(model, compute_cofactor_scores(model), max_size=max_cluster)
    groups = layout_v2.merge_by_function(groups, max_size=max_cluster)
    signs = direction._flux_cache[id(model)]
    drawn, maps, started = set(), [], time.perf_counter()
    canonical, canonical_drawn, canonical_round = set(), 0, set()
    totals = {"text": 0, "node_on_node_unrelated": 0, "crossings": 0, "reactions": 0}
    for name in sorted(groups):
        result = layout_reactions(model, groups[name], name)
        if result is None:
            continue
        body = result.escher_map[1]
        on_map = {r["bigg_id"] for r in body["reactions"].values()}
        drawn |= on_map
        values = metrics.score(result.escher_map)
        overlaps = metrics.reaction_overlaps(result.escher_map)
        crossings, _ = endtoend._crossings(body)
        cycles = census.census_map(model, groups[name], signs)
        canonical |= set(cycles["canonical"])
        canonical_round |= set(cycles.get("canonical_drawn_round", ()))
        canonical_drawn += cycles.get("canonical_drawn", 0)
        text = values["label_overlaps"] + values["label_on_node"] + values["label_on_edge"]
        totals["text"] += text
        totals["node_on_node_unrelated"] += overlaps["node_on_node_unrelated"]
        totals["crossings"] += crossings
        totals["reactions"] += len(on_map)
        maps.append({"name": name, "reactions": len(on_map), "text": text,
                     "node_on_node_unrelated": overlaps["node_on_node_unrelated"],
                     "crossings": crossings,
                     "crossings_per_reaction": crossings / max(len(on_map), 1)})
    known = {r.id for r in model.reactions}
    row.update({
        "maps": len(maps),
        "reactions_on_a_map": len(drawn & known),
        "coverage": len(drawn & known) / max(len(known), 1),
        "text_collisions": totals["text"],
        "node_on_node_unrelated": totals["node_on_node_unrelated"],
        "crossings_per_reaction_pooled": totals["crossings"] / max(totals["reactions"], 1),
        "crossings_per_reaction_median": (statistics.median(m["crossings_per_reaction"] for m in maps)
                                          if maps else None),
        "canonical_cycles": sorted(canonical), "canonical_cycles_drawn_round": canonical_drawn,
        "canonical_cycles_round": sorted(canonical_round),
        "seconds": time.perf_counter() - started, "per_map": maps,
    })
    return row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", default=",".join(DEFAULT))
    parser.add_argument("--kegg", default=os.path.join("data", "kegg"))
    parser.add_argument("--max-cluster", type=int, default=120)
    parser.add_argument("--out", default=os.path.join("benchmarks", "results"))
    args = parser.parse_args(argv)

    kegg_drawn = correctness.kegg_drawn_pairs(args.kegg)
    rows = {}
    for path in [p for p in args.models.split(",") if p]:
        name = os.path.basename(path).split(".")[0]
        try:
            row = run(path, kegg_drawn, args.max_cluster)
        except Exception as exc:                                  # noqa: BLE001
            print("%-12s FAILED %r" % (name, exc), flush=True)
            continue
        rows[name] = row
        i, k = row["input"], row["kegg"]
        print("%-12s %5d reactions | formula %3.0f%% KEGG compound %3.0f%% KEGG reaction %3.0f%% "
              "subsystem %3.0f%% | pFBA %s (%d)"
              % (name, i["reactions"], 100 * i["with_formula"], 100 * i["with_kegg_compound"],
                 100 * i["with_kegg_reaction"], 100 * i["with_subsystem"],
                 row["pfba"]["state"], row["pfba"]["reactions_with_flux"]))
        print("             %d maps, %d reactions on a map (%.1f%%) | KEGG pair %s of %d | "
              "cycles %s, %d drawn round"
              % (row["maps"], row["reactions_on_a_map"], 100 * row["coverage"],
                 "n/a" if k["rate"] is None else "%.1f%% (%.1f%% of the %d where a pair can match)"
                 % (100 * k["rate"], 100 * (k["rate_reachable"] or 0.0), k["reachable"]),
                 k["considered"],
                 ", ".join(row["canonical_cycles"]) or "none", row["canonical_cycles_drawn_round"]))
        print("             drawn round: %s | cannot match KEGG: %d with a participant lacking a "
              "KEGG id, %d with every participant annotated"
              % (", ".join(row["canonical_cycles_round"]) or "none",
                 k["cannot_match_missing_id"], k["cannot_match_all_annotated"]))
        print("             text collisions %d, unrelated node overlaps %d, crossings/reaction "
              "%.2f pooled %.2f median, %.0f s"
              % (row["text_collisions"], row["node_on_node_unrelated"],
                 row["crossings_per_reaction_pooled"], row["crossings_per_reaction_median"] or 0.0,
                 row["seconds"]), flush=True)

    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                      stderr=subprocess.DEVNULL).decode().strip()
    except Exception:                                             # noqa: BLE001
        sha = "unknown"
    os.makedirs(args.out, exist_ok=True)
    target = os.path.join(args.out, "nonbigg.json")
    with open(target, "w", encoding="utf-8") as handle:
        json.dump({"commit": sha, "max_cluster": args.max_cluster, "per_model": rows},
                  handle, indent=1)
    print("wrote %s (commit %s)" % (target, sha))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
