"""How much of each model KEGG can judge, and how the chosen pair fares there.

    python -m src.bench.fidelity_table --models iJO1366,RECON1
    python -m src.bench.fidelity_table --all

One row a model, so that an agreement figure is never read without what it is
an agreement over:

  reactions            in the model
  with a KEGG id       carrying a kegg.reaction annotation
  drawn by KEGG        whose KEGG reaction appears in a KGML file with a
                       substrate and a product
  scored               ... and whose chosen pair has KEGG compound ids
  can match            ... and at least one of whose own substrate-product
                       pairs is a pair KEGG drew
  agreement            of the chosen pair, over `scored` and over `can match`
  random               what drawing a substrate and a product at random would
                       score, over `scored`
  one pair in KEGG     the stricter reference: reactions for which KEGG drew
                       exactly one pair, and agreement on those

The pooled figures count a reaction once for every model it is in, and the
strain models of one species share most of theirs. So the pool is also given
over distinct reactions (by identifier): how many there are, and for how many
the chosen pair agrees in every model that has it, in most, or in none.
"""

import argparse
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

from src.bench import correctness, correctness_all                # noqa: E402

KEYS = ("reactions", "with_kegg_id", "drawn_by_kegg", "scored", "can_match", "agree",
        "random_expected", "one_pair", "agree_one_pair")


def row(model, drawn, outcomes=None):
    compound_of = {}
    for met in model.metabolites:
        ids = correctness._annotation(met, "kegg.compound")
        if ids:
            compound_of[met.id] = set(ids)
    chosen = correctness.chosen_pairs(model, list(model.reactions), "full")

    def hit(a, b, target):
        return any(frozenset((x, y)) in target
                   for x in compound_of.get(a, ()) for y in compound_of.get(b, ()))

    out = dict.fromkeys(KEYS, 0)
    out["reactions"] = len(model.reactions)
    out["random_expected"] = 0.0
    for rxn in model.reactions:
        numbers = correctness._annotation(rxn, "kegg.reaction")
        if not numbers:
            continue
        out["with_kegg_id"] += 1
        target = set()
        for number in numbers:
            target |= drawn.get(number, set())
        if not target:
            continue
        out["drawn_by_kegg"] += 1
        pair = chosen.get(rxn.id)
        if pair is None or not compound_of.get(pair[0]) or not compound_of.get(pair[1]):
            continue
        out["scored"] += 1
        ok = hit(pair[0], pair[1], target)
        out["agree"] += ok
        if outcomes is not None:
            outcomes.setdefault(rxn.id, []).append(bool(ok))
        subs = [m.id for m, c in rxn.metabolites.items() if c < 0]
        prods = [m.id for m, c in rxn.metabolites.items() if c > 0]
        pairs = [(s, p) for s in subs for p in prods if s != p]
        hits = sum(1 for s, p in pairs if hit(s, p, target))
        out["random_expected"] += hits / len(pairs) if pairs else 0.0
        if ok or hits:
            out["can_match"] += 1
        if len(target) == 1:
            out["one_pair"] += 1
            out["agree_one_pair"] += ok
    return out


def rates(r):
    def over(a, b):
        return r[a] / r[b] if r[b] else None
    return {"agreement": over("agree", "scored"), "agreement_can_match": over("agree", "can_match"),
            "random": over("random_expected", "scored"), "agreement_one_pair": over("agree_one_pair", "one_pair"),
            "scored_share": over("scored", "reactions")}


def _pct(value):
    return "  n/a" if value is None else "%5.1f" % (100.0 * value)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", default="iJO1366")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--model-dir", default=os.path.join("data", "bigg", "models"))
    parser.add_argument("--kegg", default=os.path.join("data", "kegg"))
    parser.add_argument("--out", default=os.path.join("benchmarks", "results"))
    args = parser.parse_args(argv)

    import layout_v2
    drawn = correctness.kegg_drawn_pairs(args.kegg)
    paths = correctness_all.released_paths(args.model_dir, None if args.all else args.models)
    rows, outcomes = {}, {}
    print("%-16s %6s %6s %6s %6s %6s | %6s %6s %6s | %6s %6s"
          % ("model", "rxns", "KEGGid", "drawn", "scored", "match", "agree%", "match%", "rand%",
             "1pair", "agree%"))
    for model_id, path in sorted(paths.items()):
        model = layout_v2.load_model(path)
        r = row(model, drawn, outcomes)
        rows[model_id] = dict(r, **rates(r))
        v = rows[model_id]
        print("%-16s %6d %6d %6d %6d %6d | %s  %s  %s | %6d  %s"
              % (model_id, r["reactions"], r["with_kegg_id"], r["drawn_by_kegg"], r["scored"],
                 r["can_match"], _pct(v["agreement"]), _pct(v["agreement_can_match"]),
                 _pct(v["random"]), r["one_pair"], _pct(v["agreement_one_pair"])), flush=True)

    total = {key: sum(r[key] for r in rows.values()) for key in KEYS}
    pooled = dict(total, **rates(total), models=len(rows))
    pooled["distinct_reactions"] = len(outcomes)
    pooled["distinct_agree_in_every_model"] = sum(1 for v in outcomes.values() if all(v))
    pooled["distinct_agree_in_most_models"] = sum(1 for v in outcomes.values()
                                                  if 2 * sum(v) > len(v))
    pooled["distinct_agree_in_no_model"] = sum(1 for v in outcomes.values() if not any(v))
    print("\npooled over %d models: %d reactions, %d scored (%.1f%%), %d can match"
          % (len(rows), total["reactions"], total["scored"],
             100.0 * total["scored"] / max(total["reactions"], 1), total["can_match"]))
    print("agreement %s%% of scored, %s%% of those that can match; random %s%%; "
          "one pair in KEGG: %d reactions, %s%%"
          % (_pct(pooled["agreement"]), _pct(pooled["agreement_can_match"]),
             _pct(pooled["random"]), total["one_pair"], _pct(pooled["agreement_one_pair"])))

    print("distinct reactions scored: %d; the chosen pair agrees in every model for %d (%.1f%%), "
          "in most for %d (%.1f%%), in none for %d"
          % (len(outcomes), pooled["distinct_agree_in_every_model"],
             100.0 * pooled["distinct_agree_in_every_model"] / max(len(outcomes), 1),
             pooled["distinct_agree_in_most_models"],
             100.0 * pooled["distinct_agree_in_most_models"] / max(len(outcomes), 1),
             pooled["distinct_agree_in_no_model"]))

    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                      stderr=subprocess.DEVNULL).decode().strip()
    except Exception:                                             # noqa: BLE001
        sha = "unknown"
    os.makedirs(args.out, exist_ok=True)
    target = os.path.join(args.out, "fidelity_table.json" if args.all
                          else "fidelity_table_%s.json" % "_".join(sorted(rows)))
    with open(target, "w", encoding="utf-8") as handle:
        json.dump({"commit": sha, "kegg_reactions_drawn": len(drawn), "pooled": pooled,
                   "per_model": rows}, handle, indent=1)
    print("wrote %s (commit %s)" % (target, sha))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
