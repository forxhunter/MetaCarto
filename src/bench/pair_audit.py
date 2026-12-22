"""Agreement with KEGG of the pairs that are drawn, under every reference.

    python -m src.bench.pair_audit --all --jobs 12

`fidelity_table` scores the pair chosen with the whole model in one graph. The
maps choose again, map by map (`engine.layout_reactions` builds the compound
graph from the map's own reactions, so the network tie-break sees only those,
and a canonical cycle then claims its arcs), and a reviewer found 31 reactions
of iJO1366 drawn along a different pair from the one scored. This scores both,
side by side, for every model:

    whole   the pair chosen from the whole model (what `fidelity_table` reports)
    drawn   the pair on the released map: the model decomposed as the collection
            is (`--group-function --max-cluster 120`), each map built and
            oriented as `layout_reactions` does

and under each reference of `correctness_sensitivity`, not the union alone:

    union         every pair from every KGML file
    majority      pairs drawn in more than half of the files that hold R
    intersection  pairs drawn in every file that holds R
    single_r      only elements naming one R number
    one_to_one    only elements with exactly one substrate and one product

`--outcomes FILE` writes, per model and reaction, whether each choice agrees
with the union reference, so that two code states can be compared reaction by
reaction (`--compare OTHER --escher data/escher_maps` does that, and splits the
change by whether the reaction is on one of the hand-drawn Escher maps).
"""

import argparse
import glob
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

from src.bench import correctness, correctness_all, correctness_sensitivity  # noqa: E402

VARIANTS = correctness_sensitivity.VARIANTS
CHOICES = ("whole", "drawn", "escher_rule", "no_tiebreak")
_REFERENCES = {}


def _start(kegg):
    per_file, singles, one_one = correctness_sensitivity.per_file_pairs(kegg)
    for variant in VARIANTS:
        _REFERENCES[variant] = correctness_sensitivity.build_reference(
            per_file, singles, one_one, variant)


def drawn_pairs(model, max_cluster):
    """{reaction id: (substrate, product)} as the released maps draw them."""
    import layout_v2
    from src.layout.compound import build_compound_graph, compute_cofactor_scores
    from src.layout.decompose import clusters
    from src.layout.direction import orient_compound_graph
    groups = clusters(model, compute_cofactor_scores(model), max_size=max_cluster)
    groups = layout_v2.merge_by_function(groups, max_size=max_cluster)
    out = {}
    for name in sorted(groups):
        cgraph = build_compound_graph(model, groups[name])
        if cgraph.D.number_of_nodes() == 0:
            continue
        orient_compound_graph(cgraph, model=model, use_fba=True, verbose=False)
        for rid, rec in cgraph.reactions.items():
            if rec.main_sub is not None and rec.main_prod is not None:
                out[rid] = (rec.main_sub, rec.main_prod)
    return out, len(groups)


def audit(task):
    model_id, path, max_cluster = task
    import layout_v2
    model = layout_v2.load_model(path)
    compound_of = {}
    for met in model.metabolites:
        ids = correctness._annotation(met, "kegg.compound")
        if ids:
            compound_of[met.id] = set(ids)
    drawn, maps = drawn_pairs(model, max_cluster)
    from src.bench.escherpairs import escher_default
    from src.layout import compound as _compound
    rule = {}
    for rxn in model.reactions:
        s_, p_ = escher_default(rxn)
        if s_ and p_:
            rule[rxn.id] = (s_, p_)
    kept = _compound._ALTERNATE_TOLERANCE
    _compound._ALTERNATE_TOLERANCE = float("inf")      # no near-tie is re-decided by the network
    try:
        plain = correctness.chosen_pairs(model, list(model.reactions), "full")
    finally:
        _compound._ALTERNATE_TOLERANCE = kept
    chosen = {"whole": correctness.chosen_pairs(model, list(model.reactions), "full"),
              "drawn": drawn,
              # Escher's own default: the non-cofactor with most carbons on each side
              "escher_rule": rule,
              # MetaCarto's scoring alone, without the network tie-break
              "no_tiebreak": plain}

    def hit(pair, target):
        return any(frozenset((x, y)) in target
                   for x in compound_of.get(pair[0], ()) for y in compound_of.get(pair[1], ()))

    row = {"reactions": len(model.reactions), "maps": maps,
           "drawn_differently": 0, "two_sided": 0}
    for rxn in model.reactions:
        a, b = chosen["whole"].get(rxn.id), chosen["drawn"].get(rxn.id)
        if a is not None and b is not None:
            row["two_sided"] += 1
            row["drawn_differently"] += frozenset(a) != frozenset(b)
    outcomes = {}
    for variant in VARIANTS:
        reference = _REFERENCES[variant]
        for choice in CHOICES:
            considered = agree = 0
            for rxn in model.reactions:
                target = set()
                for number in correctness._annotation(rxn, "kegg.reaction"):
                    target |= reference.get(number, set())
                pair = chosen[choice].get(rxn.id)
                if not target or pair is None:
                    continue
                if not compound_of.get(pair[0]) or not compound_of.get(pair[1]):
                    continue
                considered += 1
                ok = hit(pair, target)
                agree += ok
                if variant == "union":
                    outcomes.setdefault(rxn.id, {})[choice] = bool(ok)
            row["%s_%s" % (variant, choice)] = {"considered": considered, "agree": agree}
    return model_id, row, outcomes


def _rate(cell):
    return cell["agree"] / cell["considered"] if cell["considered"] else None


def _pct(value):
    return "  n/a" if value is None else "%5.1f" % (100.0 * value)


def compare(now, before, escher_dir):
    """Reaction by reaction, the union-reference agreement in two code states."""
    on_escher = set()
    for path in glob.glob(os.path.join(escher_dir, "*.json")):
        with open(path, encoding="utf-8") as handle:
            body = json.load(handle)[1]
        on_escher |= {r["bigg_id"] for r in body["reactions"].values()}
    out = {}
    for choice in CHOICES:
        for label, keep in (("on_an_escher_map", lambda r: r in on_escher),
                            ("on_no_escher_map", lambda r: r not in on_escher),
                            ("all", lambda r: True)):
            n = was = is_now = gained = lost = 0
            better = worse = 0
            for model_id, rows in now.items():
                old = before.get(model_id, {})
                up = down = 0
                for rid, cell in rows.items():
                    if not keep(rid) or choice not in cell or choice not in old.get(rid, {}):
                        continue
                    n += 1
                    a, b = old[rid][choice], cell[choice]
                    was += a
                    is_now += b
                    gained += (b and not a)
                    lost += (a and not b)
                    up += (b and not a)
                    down += (a and not b)
                better += up > down
                worse += down > up
            out["%s_%s" % (choice, label)] = {
                "reactions": n, "agree_before": was, "agree_now": is_now,
                "rate_before": was / n if n else None, "rate_now": is_now / n if n else None,
                "gained": gained, "lost": lost, "models_better": better, "models_worse": worse}
    out["escher_reaction_ids"] = len(on_escher)
    return out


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
    parser.add_argument("--name", default="pair_audit")
    parser.add_argument("--outcomes", default=None)
    parser.add_argument("--compare", default=None,
                        help="an --outcomes file from another code state")
    parser.add_argument("--escher", default=os.path.join("data", "escher_maps"))
    args = parser.parse_args(argv)

    paths = correctness_all.released_paths(args.model_dir, None if args.all else args.models)
    tasks = [(model_id, path, args.max_cluster) for model_id, path in sorted(paths.items())]
    if args.jobs > 1:
        import multiprocessing
        pool = multiprocessing.Pool(min(args.jobs, len(tasks)), _start, (args.kegg,))
        results = pool.imap_unordered(audit, tasks)
    else:
        _start(args.kegg)
        pool, results = None, map(audit, tasks)
    rows, outcomes = {}, {}
    for model_id, row, per_reaction in results:
        rows[model_id], outcomes[model_id] = row, per_reaction
        print("%-16s %5d rxns %3d maps | drawn differently %4d of %5d | union whole %s drawn %s (%d)"
              % (model_id, row["reactions"], row["maps"], row["drawn_differently"],
                 row["two_sided"], _pct(_rate(row["union_whole"])), _pct(_rate(row["union_drawn"])),
                 row["union_drawn"]["considered"]), flush=True)
    if pool is not None:
        pool.close()
        pool.join()
    rows = dict(sorted(rows.items()))
    outcomes = dict(sorted(outcomes.items()))

    pooled = {"models": len(rows), "reactions": sum(r["reactions"] for r in rows.values()),
              "maps": sum(r["maps"] for r in rows.values()),
              "two_sided": sum(r["two_sided"] for r in rows.values()),
              "drawn_differently": sum(r["drawn_differently"] for r in rows.values())}
    print("\n%d models, %d maps; %d of %d two-sided reactions are drawn along another pair "
          "than the whole-model choice" % (pooled["models"], pooled["maps"],
                                           pooled["drawn_differently"], pooled["two_sided"]))
    print("%-14s %22s %22s %s" % ("reference", "whole-model choice", "as drawn", "per model, as drawn"))
    print("(also in the file: escher_rule, no_tiebreak, whole-model choices)")
    for variant in VARIANTS:
        cells = []
        for choice in CHOICES:
            key = "%s_%s" % (variant, choice)
            cell = {"considered": sum(r[key]["considered"] for r in rows.values()),
                    "agree": sum(r[key]["agree"] for r in rows.values())}
            cell["rate"] = _rate(cell)
            per_model = sorted(v for v in (_rate(r[key]) for r in rows.values()
                                           if r[key]["considered"] >= 20) if v is not None)
            if per_model:
                cell["per_model_min"], cell["per_model_max"] = per_model[0], per_model[-1]
                cell["per_model_median"] = per_model[len(per_model) // 2] if len(per_model) % 2 else (
                    (per_model[len(per_model) // 2 - 1] + per_model[len(per_model) // 2]) / 2.0)
            pooled[key] = cell
            cells.append("%s%% of %6d" % (_pct(cell["rate"]), cell["considered"]))
        d = pooled["%s_drawn" % variant]
        print("%-14s %22s %22s median %s range %s-%s" % (
            variant, cells[0], cells[1], _pct(d.get("per_model_median")),
            _pct(d.get("per_model_min")).strip(), _pct(d.get("per_model_max")).strip()))
    distinct = {}
    for per_reaction in outcomes.values():
        for rid, cell in per_reaction.items():
            if "drawn" in cell:
                distinct.setdefault(rid, []).append(cell["drawn"])
    pooled["distinct_reactions_drawn"] = len(distinct)
    pooled["distinct_agree_in_every_model"] = sum(1 for v in distinct.values() if all(v))
    pooled["distinct_agree_in_most_models"] = sum(1 for v in distinct.values() if 2 * sum(v) > len(v))
    pooled["distinct_agree_in_no_model"] = sum(1 for v in distinct.values() if not any(v))
    print("as drawn, distinct reactions %d: agree in every model %d, in most %d, in none %d"
          % (len(distinct), pooled["distinct_agree_in_every_model"],
             pooled["distinct_agree_in_most_models"], pooled["distinct_agree_in_no_model"]))

    result = {"max_cluster": args.max_cluster, "pooled": pooled, "per_model": rows}
    if args.compare:
        with open(args.compare, encoding="utf-8") as handle:
            before = json.load(handle)
        result["against"] = dict(compare(outcomes, before["outcomes"], args.escher),
                                 other_commit=before.get("commit"), other=args.compare)
        for key, cell in result["against"].items():
            if isinstance(cell, dict):
                print("%-28s %6d reactions: %s%% -> %s%% (+%d -%d; models better %d, worse %d)"
                      % (key, cell["reactions"], _pct(cell["rate_before"]), _pct(cell["rate_now"]),
                         cell["gained"], cell["lost"], cell["models_better"], cell["models_worse"]))
    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                      stderr=subprocess.DEVNULL).decode().strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain", "--", "src/layout"],
                                             stderr=subprocess.DEVNULL).decode().strip())
    except Exception:                                             # noqa: BLE001
        sha, dirty = "unknown", None
    result = dict({"commit": sha, "layout_code_modified": dirty}, **result)
    os.makedirs(args.out, exist_ok=True)
    target = os.path.join(args.out, args.name + ".json")
    with open(target, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=1)
    print("wrote %s (commit %s%s)" % (target, sha, ", layout code modified" if dirty else ""))
    if args.outcomes:
        with open(args.outcomes, "w", encoding="utf-8") as handle:
            json.dump({"commit": sha, "layout_code_modified": dirty, "outcomes": outcomes}, handle)
        print("wrote", args.outcomes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
