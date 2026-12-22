"""What decides a reaction's direction, and what becomes of the cycles: a census.

    python -m src.bench.census --models e_coli_core,iJO1366,RECON1
    python -m src.bench.census --all

Two questions a reader of the method is owed numbers for, over the maps the
collection publishes (`--group-function --max-cluster 120`, no layout run):

  direction   Each drawn connection is oriented by one of three things: the
              sign of its pFBA flux; its own irreversibility; or, where it is
              reversible and carries no flux, by carrying direction along from
              what is known (`direction._follow_through`). How many of each,
              and how many models give pFBA nothing to work with -- no
              objective, an infeasible problem, or an optimum of zero.

  cycles      `motifs.find_rings` draws node-disjoint cycles as rings. How many
              directed cycles does a map hold, how many are drawn round, how
              many share a metabolite with one that was (and so are drawn as a
              chord or a return edge instead), and how often the enumeration
              reaches its cap. Canonical cycles (TCA, urea, methionine) are
              counted by name.
"""

import argparse
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

import networkx as nx                                             # noqa: E402

from src.bench import correctness_all                             # noqa: E402
from src.layout import direction, motifs                          # noqa: E402
from src.layout.compound import build_compound_graph, compute_cofactor_scores  # noqa: E402
from src.layout.decompose import clusters                         # noqa: E402


def flux_state(model):
    """(what pFBA gave, reactions carrying flux), from the call the layout makes.

    'flux'; 'flux, optimum relaxed' (solved only a hair below the optimum);
    'flux, no objective' (nothing to optimise, but bounds force some reactions);
    'no objective'; 'optimum is zero'; 'failed'.
    """
    signs = direction.flux_directions(model)
    status = direction._flux_status.get(id(model), "failed")
    objective = any(r.objective_coefficient for r in model.reactions)
    if status.startswith("failed"):
        state = "failed"
    elif signs:
        state = ("flux" if status == "solved" else "flux, optimum relaxed") if objective \
            else "flux, no objective"
    else:
        state = "optimum is zero" if objective else "no objective"
    return state, len(signs)


def census_map(model, reactions, signs):
    cgraph = build_compound_graph(model, reactions)
    D = cgraph.D
    row = {"reactions": len(reactions), "connections": D.number_of_edges(),
           "by_flux": 0, "by_flux_reversible": 0, "by_irreversibility": 0, "carried_along": 0}
    for u, v, data in D.edges(data=True):
        decided = {signs.get(r, 0) for r in data["rxns"]} - {0}
        if len(decided) == 1:
            row["by_flux"] += 1
            # Only for these does the flux decide anything its bounds did not.
            row["by_flux_reversible"] += any(cgraph.reactions[r].reversible
                                             for r in data["rxns"])
        elif any(cgraph.reactions[r].reversible for r in data["rxns"]):
            row["carried_along"] += 1
        else:
            row["by_irreversibility"] += 1
    if not D.number_of_nodes():
        return dict(row, cycles=0, capped=False, rings=0, ring_sizes=[], canonical=[],
                    canonical_drawn_round=[],
                    cycles_not_drawn_round=0, dead_ends=0)
    direction.orient_compound_graph(cgraph, model=model, use_fba=True, verbose=False)
    D = cgraph.D
    cycles, capped = 0, False
    for cycle in nx.simple_cycles(D, length_bound=motifs.MAX_RING):
        if len(cycle) >= motifs.MIN_RING:
            cycles += 1
        if cycles >= motifs._CYCLE_ENUMERATION_CAP:
            capped = True
            break
    rings = motifs.find_rings(D, preferred=cgraph.canonical_rings)
    found = motifs.canonical_cycles(cgraph)
    canonical = [name for name, _ in found]
    round_ones = [name for name, cycle in found
                  if any(set(ring) == set(cycle) for ring in rings)]
    row.update({
        "cycles": cycles, "capped": capped, "rings": len(rings),
        "ring_sizes": sorted(len(r) for r in rings),
        "cycles_not_drawn_round": max(cycles - len(rings), 0),
        "canonical": canonical, "canonical_drawn_round": round_ones,
        "canonical_drawn": sum(1 for ring in rings
                               if any(set(ring) == set(c) for c in cgraph.canonical_rings)),
        "dead_ends": sum(1 for n in D if D.degree(n) >= 2
                         and (D.in_degree(n) == 0 or D.out_degree(n) == 0)),
    })
    return row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", default="e_coli_core")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--model-dir", default=os.path.join("data", "bigg", "models"))
    parser.add_argument("--max-cluster", type=int, default=120)
    parser.add_argument("--out", default=os.path.join("benchmarks", "results"))
    args = parser.parse_args(argv)

    import layout_v2
    paths = correctness_all.released_paths(args.model_dir, None if args.all else args.models)
    rows = {}
    for model_id, path in sorted(paths.items()):
        try:
            model = layout_v2.load_model(path)
            state, carrying = flux_state(model)
            signs = direction._flux_cache[id(model)]
            groups = clusters(model, compute_cofactor_scores(model), max_size=args.max_cluster)
            groups = layout_v2.merge_by_function(groups, max_size=args.max_cluster)
            maps = {name: census_map(model, groups[name], signs) for name in sorted(groups)}
        except Exception as exc:                                  # noqa: BLE001
            print("%-16s FAILED %r" % (model_id, exc), flush=True)
            continue
        total = {key: sum(m[key] for m in maps.values())
                 for key in ("connections", "by_flux", "by_flux_reversible", "by_irreversibility",
                             "carried_along",
                             "cycles", "rings", "cycles_not_drawn_round", "dead_ends")}
        names = sorted({n for m in maps.values() for n in m["canonical"]})
        drawn_round = sorted({n for m in maps.values() for n in m["canonical_drawn_round"]})
        rows[model_id] = {"pfba": state, "reactions": len(model.reactions),
                          "reactions_with_flux": carrying, "maps": len(maps),
                          "maps_with_a_cycle": sum(1 for m in maps.values() if m["cycles"]),
                          "maps_capped": sum(1 for m in maps.values() if m["capped"]),
                          "canonical": names, "canonical_drawn_round": drawn_round,
                          "fluxes_near_zero": direction._flux_near_zero.get(id(model), 0),
                          **total, "per_map": maps}
        print("%-16s pFBA %-12s %5d/%5d flux | connections %5d: flux %4.1f%% irreversible %4.1f%% "
              "carried %4.1f%% | cycles %6d rings %3d capped %d | %s"
              % (model_id, state, carrying, len(model.reactions), total["connections"],
                 100.0 * total["by_flux"] / max(total["connections"], 1),
                 100.0 * total["by_irreversibility"] / max(total["connections"], 1),
                 100.0 * total["carried_along"] / max(total["connections"], 1),
                 total["cycles"], total["rings"], rows[model_id]["maps_capped"],
                 ", ".join(names)), flush=True)

    summary = {}
    if rows:
        def add(key):
            return sum(r[key] for r in rows.values())
        connections = max(add("connections"), 1)
        states = {}
        for row in rows.values():
            states[row["pfba"]] = states.get(row["pfba"], 0) + 1
        canonical, canonical_round = {}, {}
        for row in rows.values():
            for name in row["canonical"]:
                canonical[name] = canonical.get(name, 0) + 1
            for name in row["canonical_drawn_round"]:
                canonical_round[name] = canonical_round.get(name, 0) + 1
        summary = {
            "models": len(rows), "pfba": states, "maps": add("maps"),
            "connections": add("connections"),
            "by_flux": add("by_flux") / connections,
            "by_flux_reversible": add("by_flux_reversible") / connections,
            "by_irreversibility": add("by_irreversibility") / connections,
            "carried_along": add("carried_along") / connections,
            "maps_with_a_cycle": add("maps_with_a_cycle"),
            "maps_capped": add("maps_capped"),
            "cycles": add("cycles"), "rings": add("rings"),
            "cycles_not_drawn_round": add("cycles_not_drawn_round"),
            "dead_ends": add("dead_ends"),
            "models_with_canonical_cycle": canonical,
            "models_with_canonical_cycle_drawn_round": canonical_round,
            "fluxes_near_zero": add("fluxes_near_zero"),
            "reactions_with_flux": add("reactions_with_flux"),
        }
        print("\n%d models; pFBA: %s" % (len(rows), states))
        print("connections %d: by flux %.1f%% (%.1f%% reversible reactions), by irreversibility "
              "%.1f%%, carried along %.1f%%"
              % (summary["connections"], 100 * summary["by_flux"],
                 100 * summary["by_flux_reversible"],
                 100 * summary["by_irreversibility"], 100 * summary["carried_along"]))
        print("maps %d, with a directed cycle %d, enumeration capped on %d"
              % (summary["maps"], summary["maps_with_a_cycle"], summary["maps_capped"]))
        print("cycles %d, drawn as rings %d; models with each canonical cycle: %s; drawn round: %s"
              % (summary["cycles"], summary["rings"], canonical, canonical_round))
        print("fluxes between %g and %g: %d of %d that carry flux"
              % (direction.FLUX_TOLERANCE, direction.NEAR_ZERO, summary["fluxes_near_zero"],
                 summary["reactions_with_flux"]))

    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                      stderr=subprocess.DEVNULL).decode().strip()
    except Exception:                                             # noqa: BLE001
        sha = "unknown"
    os.makedirs(args.out, exist_ok=True)
    target = os.path.join(args.out, "census.json" if args.all
                          else "census_%s.json" % "_".join(sorted(rows)))
    with open(target, "w", encoding="utf-8") as handle:
        json.dump({"commit": sha, "max_cluster": args.max_cluster, "summary": summary,
                   "per_model": rows}, handle, indent=1)
    print("wrote %s (commit %s)" % (target, sha))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
