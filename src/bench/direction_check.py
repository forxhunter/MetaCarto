"""Does a reaction run the way KEGG draws it? Direction checked against KGML.

    python -m src.bench.direction_check --all --jobs 8

The pair a reaction is drawn along is checked against curated maps elsewhere
(`pair_audit`); this checks the direction it is drawn in. KGML marks each
reaction element reversible or irreversible and lists substrates before
products. Where KEGG draws a reaction as irreversible, the direction is
curated: so for every scored reaction whose drawn pair is a pair KEGG drew as
irreversible, in the same orientation in every file, this asks whether the map
draws it substrate -> product as KEGG does.

Split by how much the model itself says: a reaction irreversible in the model
can only be drawn one way, so the informative set is the reactions the model
leaves reversible, where flux, propagation or the canonical cycles chose.
"""

import argparse
import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

from src.bench import correctness, correctness_all                 # noqa: E402

_KEGG = {}


def kegg_irreversible(directory):
    """{R number: {(substrate C, product C)}} for pairs only ever drawn irreversible, one way."""
    seen, reversible = {}, set()
    for name in sorted(os.listdir(directory)):
        if not name.endswith(".xml"):
            continue
        try:
            root = ET.parse(os.path.join(directory, name)).getroot()
        except ET.ParseError:
            continue
        compound = {e.get("id"): (e.get("name") or "").replace("cpd:", "")
                    for e in root.findall("entry") if e.get("type") == "compound"}
        for reaction in root.findall("reaction"):
            names = (reaction.get("name") or "").replace("rn:", "").split()
            subs = [compound.get(s.get("id")) for s in reaction.findall("substrate")]
            prods = [compound.get(p.get("id")) for p in reaction.findall("product")]
            for rid in names:
                for s in filter(None, subs):
                    for p in filter(None, prods):
                        key = (rid, frozenset((s, p)))
                        if reaction.get("type") != "irreversible":
                            reversible.add(key)
                        else:
                            seen.setdefault(key, set()).add((s, p))
    out = {}
    for (rid, pair), directions in seen.items():
        if (rid, pair) in reversible or len(directions) != 1:
            continue
        out.setdefault(rid, set()).add(next(iter(directions)))
    return out


def _start(kegg):
    _KEGG["irr"] = kegg_irreversible(kegg)


def check(task):
    model_id, path, max_cluster = task
    import layout_v2
    from src.layout.compound import build_compound_graph, compute_cofactor_scores
    from src.layout.decompose import clusters
    from src.layout.direction import orient_compound_graph
    model = layout_v2.load_model(path)
    compound_of = {m.id: set(correctness._annotation(m, "kegg.compound")) for m in model.metabolites}
    groups = clusters(model, compute_cofactor_scores(model), max_size=max_cluster)
    groups = layout_v2.merge_by_function(groups, max_size=max_cluster)
    drawn, arranged = {}, {}
    for name in sorted(groups):
        cgraph = build_compound_graph(model, groups[name])
        if cgraph.D.number_of_nodes() == 0:
            continue
        orient_compound_graph(cgraph, model=model, use_fba=True, verbose=False)
        for key, n in getattr(cgraph, "orientation_counts", {}).items():
            arranged[key] = arranged.get(key, 0) + n
        for u, v, data in cgraph.D.edges(data=True):
            for rid in data.get("rxns", ()):
                drawn.setdefault(rid, (u, v))
    row = {k: 0 for k in ("checked", "agree", "checked_model_reversible", "agree_model_reversible",
                          "checked_model_irreversible", "agree_model_irreversible")}
    # irreversible steps with no flux, as the linear arrangement left or turned them
    row["no_flux_irreversible_kept"] = arranged.get("irreversible_kept", 0)
    row["no_flux_irreversible_turned"] = arranged.get("irreversible_turned", 0)
    # reactions whose bounds allow only the reverse of how they are written, or nothing
    row["reverse_only"] = sum(1 for r in model.reactions if r.lower_bound < 0 and r.upper_bound <= 0
                              and not (r.lower_bound == 0 and r.upper_bound == 0))
    row["blocked"] = sum(1 for r in model.reactions if r.lower_bound == 0 and r.upper_bound == 0)
    for rxn in model.reactions:
        pair = drawn.get(rxn.id)
        if pair is None:
            continue
        target = set()
        for number in correctness._annotation(rxn, "kegg.reaction"):
            target |= _KEGG["irr"].get(number, set())
        if not target:
            continue
        a, b = compound_of.get(pair[0], set()), compound_of.get(pair[1], set())
        forward = any((x, y) in target for x in a for y in b)
        backward = any((y, x) in target for x in a for y in b)
        if forward == backward:              # pair not drawn by KEGG as irreversible, or ambiguous
            continue
        kind = "reversible" if rxn.lower_bound < 0 < rxn.upper_bound else "irreversible"
        row["checked"] += 1
        row["agree"] += forward
        row["checked_model_" + kind] += 1
        row["agree_model_" + kind] += forward
    return model_id, row


def _pct(a, n):
    return "  n/a" if not n else "%5.1f" % (100.0 * a / n)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", default="iJO1366")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--model-dir", default=os.path.join("data", "bigg", "models"))
    parser.add_argument("--kegg", default=os.path.join("data", "kegg"))
    parser.add_argument("--max-cluster", type=int, default=120)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--out", default=os.path.join("benchmarks", "results"))
    args = parser.parse_args(argv)
    paths = correctness_all.released_paths(args.model_dir, None if args.all else args.models)
    tasks = [(m, p, args.max_cluster) for m, p in sorted(paths.items())]
    if args.jobs > 1:
        import multiprocessing
        pool = multiprocessing.Pool(min(args.jobs, len(tasks)), _start, (args.kegg,))
        results = pool.imap_unordered(check, tasks)
    else:
        _start(args.kegg)
        pool, results = None, map(check, tasks)
    rows = {}
    for model_id, row in results:
        rows[model_id] = row
        print("%-16s checked %4d agree %s | model-reversible %4d agree %s"
              % (model_id, row["checked"], _pct(row["agree"], row["checked"]),
                 row["checked_model_reversible"],
                 _pct(row["agree_model_reversible"], row["checked_model_reversible"])), flush=True)
    if pool is not None:
        pool.close()
        pool.join()
    rows = dict(sorted(rows.items()))
    pooled = {k: sum(r[k] for r in rows.values()) for k in next(iter(rows.values()))}
    pooled["models"] = len(rows)
    print("no-flux irreversible steps: kept %d, turned against their bounds %d; reverse-only reactions %d, "
          "blocked %d" % (pooled["no_flux_irreversible_kept"], pooled["no_flux_irreversible_turned"],
                          pooled["reverse_only"], pooled["blocked"]))
    print("\n%d models: direction as KEGG draws it for %s%% of %d reactions KEGG draws as irreversible;"
          " %s%% of the %d the model leaves reversible, %s%% of the %d it does not"
          % (len(rows), _pct(pooled["agree"], pooled["checked"]), pooled["checked"],
             _pct(pooled["agree_model_reversible"], pooled["checked_model_reversible"]),
             pooled["checked_model_reversible"],
             _pct(pooled["agree_model_irreversible"], pooled["checked_model_irreversible"]),
             pooled["checked_model_irreversible"]))
    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                      stderr=subprocess.DEVNULL).decode().strip()
    except Exception:                                             # noqa: BLE001
        sha = "unknown"
    os.makedirs(args.out, exist_ok=True)
    target = os.path.join(args.out, "direction_check.json" if args.all else
                          "direction_check_%s.json" % "_".join(sorted(rows)))
    with open(target, "w", encoding="utf-8") as handle:
        json.dump({"commit": sha, "pooled": pooled, "per_model": rows}, handle, indent=1)
    print("wrote", target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
