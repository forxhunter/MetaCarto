"""MetaCarto's one connection per reaction against FindPrimaryPairs' pairs.

    python -m src.bench.primarypairs --models iJO1366,iMM904
    python -m src.bench.primarypairs --all

FindPrimaryPairs (Steffensen et al., PLoS ONE 2018; PSAMM) predicts, from
formulae alone, every reactant/product pair of a reaction that exchanges
elements. It answers "which pairs transfer atoms". A pathway map needs the
answer to a narrower question -- "which one pair is this reaction drawn along"
-- and this script measures the distance between the two, on the reference
`correctness.py` uses: the connection KEGG's curators drew.

Scored for every reaction KEGG draws, with compounds matched through
`kegg.compound` as in `correctness.evaluate`:

  metacarto        the single pair MetaCarto draws.
  fpp_all          every pair FindPrimaryPairs predicts. A reaction counts as
                   recalled when any predicted pair is one KEGG drew; precision
                   is the share of predicted pairs KEGG drew.
  fpp_carbon       the same, keeping only pairs that transfer carbon -- the
                   filter the FindPrimaryPairs paper applies in its own
                   iJO1366 evaluation.
  fpp_top          one pair per reaction taken from FindPrimaryPairs' output:
                   the pair transferring the most carbon, then the most heavy
                   atoms, then by name. This is FindPrimaryPairs made to answer
                   the map's question without a carrier rule.
  fpp_top_no_carrier
                   the same, after setting aside every predicted pair with a
                   carrier in it (MetaCarto's list) where another is left:
                   FindPrimaryPairs' chemistry with MetaCarto's carrier tier,
                   which separates what the tier adds from what the scoring adds.

PSAMM runs in an interpreter of its own (`--psamm-python`, or $PSAMM_PYTHON):

    python -m venv <env> && <env>/Scripts/python -m pip install psamm==1.2.1
"""

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

from src.bench import correctness, correctness_all                # noqa: E402
from src.layout import compound, identity                         # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PSAMM = os.environ.get("PSAMM_PYTHON") or os.path.join(
    os.path.expanduser("~"), "miniconda3", "envs", "psamm-bench", "Scripts", "python.exe")


def find_primary_pairs(model, python, cache=None):
    """{reaction id: [(substrate, product, {element: count})]}, and the skips.

    `cache` is a file the prediction is kept in: FindPrimaryPairs takes from
    seconds to minutes a model, and a run over the corpus that stops at model
    ninety should not have to predict the first eighty-nine again.
    """
    if cache and os.path.exists(cache):
        with open(cache, encoding="utf-8") as handle:
            return json.load(handle)
    export = {
        "reactions": {r.id: {m.id: float(c) for m, c in r.metabolites.items()}
                      for r in model.reactions},
        "formulas": {m.id: (m.formula or None) for m in model.metabolites},
    }
    folder = tempfile.mkdtemp(prefix="fpp_")
    source, target = os.path.join(folder, "model.json"), os.path.join(folder, "pairs.json")
    with open(source, "w", encoding="utf-8") as handle:
        json.dump(export, handle)
    proc = subprocess.run([python, os.path.join(HERE, "fpp_predict.py"), source, target],
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        raise RuntimeError("FindPrimaryPairs failed: %s"
                           % proc.stderr.decode("utf-8", "replace")[-600:])
    with open(target, encoding="utf-8") as handle:
        out = json.load(handle)
    for name in (source, target):
        os.unlink(name)
    os.rmdir(folder)
    if cache:
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        with open(cache, "w", encoding="utf-8") as handle:
            json.dump(out, handle)
    return out


def _carbon(elements):
    return elements.get("C", 0)


def _heavy(elements):
    return sum(count for element, count in elements.items() if element != "H")


def top_pair(pairs):
    """The one pair FindPrimaryPairs' output would be drawn along."""
    if not pairs:
        return None
    best = max(pairs, key=lambda p: (_carbon(p[2]), _heavy(p[2]),
                                     # deterministic last resort, as the paper's
                                     # own tie-break is: by name
                                     tuple(-ord(ch) for ch in (p[0] + "|" + p[1]))))
    return best[0], best[1]


def top_pair_without_carriers(pairs):
    kept = [p for p in pairs or () if not (is_carrier(p[0]) or is_carrier(p[1]))]
    return top_pair(kept or pairs)


def is_carrier(met_id):
    key = identity.canonical(met_id)
    return key in compound.CURATED_COFACTORS or key in compound.NEVER_PRIMARY


def score(model, drawn, predicted):
    compound_of = {}
    for met in model.metabolites:
        ids = correctness._annotation(met, "kegg.compound")
        if ids:
            compound_of[met.id] = set(ids)
    chosen = correctness.chosen_pairs(model, list(model.reactions), "full")
    pairs = predicted["pairs"]

    def hit(a, b, target):
        return any(frozenset((x, y)) in target
                   for x in compound_of[a] for y in compound_of[b])

    def usable(a, b):
        return bool(compound_of.get(a)) and bool(compound_of.get(b))

    sets = {name: {"reactions": 0, "recalled": 0, "pairs": 0, "pairs_right": 0}
            for name in ("fpp_all", "fpp_carbon")}
    single = {name: {"considered": 0, "agree": 0}
              for name in ("metacarto", "fpp_top", "fpp_top_no_carrier")}
    common = {"both": 0, "metacarto_only": 0, "fpp_only": 0, "neither": 0}
    same_pair = different_pair = 0
    carrier_when_fpp_wrong = fpp_wrong_metacarto_right = 0
    examples = []
    kegg_reactions = 0

    for rxn in model.reactions:
        target = set()
        for rid in correctness._annotation(rxn, "kegg.reaction"):
            target |= drawn.get(rid, set())
        if not target:
            continue
        kegg_reactions += 1

        mc = chosen.get(rxn.id)
        mc_ok = None
        if mc is not None and usable(*mc):
            mc_ok = hit(mc[0], mc[1], target)
            single["metacarto"]["considered"] += 1
            single["metacarto"]["agree"] += mc_ok

        predicted_pairs = pairs.get(rxn.id) or []
        for name, keep in (("fpp_all", predicted_pairs),
                           ("fpp_carbon", [p for p in predicted_pairs if _carbon(p[2]) > 0])):
            good = [(a, b) for a, b, _ in keep if usable(a, b)]
            if not good:
                continue
            right = sum(1 for a, b in good if hit(a, b, target))
            sets[name]["reactions"] += 1
            sets[name]["recalled"] += right > 0
            sets[name]["pairs"] += len(good)
            sets[name]["pairs_right"] += right

        top = top_pair(predicted_pairs)
        top_ok = None
        if top is not None and usable(*top):
            top_ok = hit(top[0], top[1], target)
            single["fpp_top"]["considered"] += 1
            single["fpp_top"]["agree"] += top_ok

        tiered = top_pair_without_carriers(predicted_pairs)
        if tiered is not None and usable(*tiered):
            single["fpp_top_no_carrier"]["considered"] += 1
            single["fpp_top_no_carrier"]["agree"] += hit(tiered[0], tiered[1], target)

        if mc_ok is not None and top_ok is not None:
            if frozenset(mc) == frozenset(top):
                same_pair += 1
            else:
                different_pair += 1
            key = ("both" if mc_ok and top_ok else "metacarto_only" if mc_ok
                   else "fpp_only" if top_ok else "neither")
            common[key] += 1
            if mc_ok and not top_ok:
                fpp_wrong_metacarto_right += 1
                carrier = is_carrier(top[0]) or is_carrier(top[1])
                carrier_when_fpp_wrong += carrier
                if len(examples) < 12:
                    examples.append({"reaction": rxn.id,
                                     "metacarto": [identity.species(mc[0]), identity.species(mc[1])],
                                     "fpp_top": [identity.species(top[0]), identity.species(top[1])],
                                     "fpp_top_has_carrier": bool(carrier)})

    for row in sets.values():
        n = row["reactions"]
        row["recall"] = row["recalled"] / n if n else None
        row["precision"] = row["pairs_right"] / row["pairs"] if row["pairs"] else None
        row["pairs_per_reaction"] = row["pairs"] / n if n else None
    for row in single.values():
        row["rate"] = row["agree"] / row["considered"] if row["considered"] else None

    # Exact two-sided McNemar test on the reactions the two disagree about.
    b, c = common["metacarto_only"], common["fpp_only"]
    n = b + c
    p_value = (min(1.0, 2.0 * sum(math.comb(n, k) for k in range(0, min(b, c) + 1)) / 2.0 ** n)
               if n else 1.0)

    every = [len(v) for v in pairs.values()]
    return {
        "reactions_in_model": len(model.reactions),
        "kegg_drawn_reactions": kegg_reactions,
        "fpp_predicted_reactions": len(pairs),
        "fpp_skipped_reactions": len(predicted["skipped"]),
        "fpp_pairs_per_reaction_whole_model": sum(every) / len(every) if every else None,
        "fpp_reactions_with_several_pairs": sum(1 for n_ in every if n_ > 1),
        "single": single, "sets": sets,
        "common": {**common, "reactions": sum(common.values()),
                   "same_pair": same_pair, "different_pair": different_pair,
                   "mcnemar_p": p_value},
        "fpp_top_wrong_metacarto_right": fpp_wrong_metacarto_right,
        "of_which_fpp_top_has_carrier": carrier_when_fpp_wrong,
        "examples": examples,
    }


def _pct(value):
    return "   n/a" if value is None else "%5.1f%%" % (100.0 * value)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", default="iJO1366")
    parser.add_argument("--all", action="store_true", help="every model in --model-dir")
    parser.add_argument("--model-dir", default=os.path.join("data", "bigg", "models"))
    parser.add_argument("--kegg", default=os.path.join("data", "kegg"))
    parser.add_argument("--psamm-python", default=DEFAULT_PSAMM)
    parser.add_argument("--min-reactions", type=int, default=correctness_all.MIN_SCORABLE)
    parser.add_argument("--out", default=os.path.join("benchmarks", "results"))
    parser.add_argument("--cache", default=os.path.join("data", "fpp_cache"),
                        help="folder the per-model predictions are kept in")
    args = parser.parse_args(argv)
    if not os.path.exists(args.psamm_python):
        parser.error("no PSAMM interpreter at %s (see --psamm-python)" % args.psamm_python)

    import cobra
    drawn = correctness.kegg_drawn_pairs(args.kegg)
    paths = correctness_all.released_paths(args.model_dir, None if args.all else args.models)

    rows, version = {}, None
    for model_id, path in sorted(paths.items()):
        model = (cobra.io.load_json_model(path) if path.endswith(".json")
                 else cobra.io.read_sbml_model(path))
        try:
            predicted = find_primary_pairs(
                model, args.psamm_python,
                os.path.join(args.cache, "%s.json" % model_id) if args.cache else None)
        except Exception as exc:                                  # noqa: BLE001
            print("%-16s FAILED %s" % (model_id, exc))
            continue
        version = predicted.get("version", version)
        row = score(model, drawn, predicted)
        rows[model_id] = row
        s, t = row["single"], row["sets"]
        print("%-14s common %5d | MetaCarto %s  FPP top-1 %s | FPP all: recall %s precision %s %.2f pairs/rxn"
              % (model_id, row["common"]["reactions"], _pct(s["metacarto"]["rate"]),
                 _pct(s["fpp_top"]["rate"]), _pct(t["fpp_all"]["recall"]),
                 _pct(t["fpp_all"]["precision"]), t["fpp_all"]["pairs_per_reaction"] or 0.0),
              flush=True)

    usable = {k: v for k, v in rows.items() if v["common"]["reactions"] >= args.min_reactions}
    pooled = {}
    if usable:
        def total(path):
            out = 0
            for row in usable.values():
                value = row
                for key in path:
                    value = value[key]
                out += value
            return out
        pooled = {
            "models": len(usable),
            "metacarto": total(("single", "metacarto", "agree")) / max(total(("single", "metacarto", "considered")), 1),
            "fpp_top": total(("single", "fpp_top", "agree")) / max(total(("single", "fpp_top", "considered")), 1),
            "fpp_top_no_carrier": total(("single", "fpp_top_no_carrier", "agree")) / max(total(("single", "fpp_top_no_carrier", "considered")), 1),
            "fpp_top_no_carrier_reactions": total(("single", "fpp_top_no_carrier", "considered")),
            "metacarto_reactions": total(("single", "metacarto", "considered")),
            "common_reactions": total(("common", "reactions")),
            "common_metacarto": (total(("common", "both")) + total(("common", "metacarto_only"))) / max(total(("common", "reactions")), 1),
            "common_fpp_top": (total(("common", "both")) + total(("common", "fpp_only"))) / max(total(("common", "reactions")), 1),
            "metacarto_only": total(("common", "metacarto_only")),
            "fpp_only": total(("common", "fpp_only")),
            "fpp_top_wrong_metacarto_right": total(("fpp_top_wrong_metacarto_right",)),
            "of_which_fpp_top_has_carrier": total(("of_which_fpp_top_has_carrier",)),
        }
        for name in ("fpp_all", "fpp_carbon"):
            pooled[name] = {
                "recall": total(("sets", name, "recalled")) / max(total(("sets", name, "reactions")), 1),
                "precision": total(("sets", name, "pairs_right")) / max(total(("sets", name, "pairs")), 1),
                "pairs_per_reaction": total(("sets", name, "pairs")) / max(total(("sets", name, "reactions")), 1),
            }
        print("\npooled over %d models with at least %d commonly scored reactions"
              % (len(usable), args.min_reactions))
        print("  on the %d reactions both give one scorable pair for: MetaCarto %s, FindPrimaryPairs top-1 %s"
              % (pooled["common_reactions"], _pct(pooled["common_metacarto"]), _pct(pooled["common_fpp_top"])))
        print("  right where the other is wrong: MetaCarto %d, FindPrimaryPairs top-1 %d"
              % (pooled["metacarto_only"], pooled["fpp_only"]))
        print("  of the %d where only MetaCarto is right, FindPrimaryPairs' top pair has a carrier in %d"
              % (pooled["fpp_top_wrong_metacarto_right"], pooled["of_which_fpp_top_has_carrier"]))
        print("  each over the reactions it can be scored on: MetaCarto %s (%d), FindPrimaryPairs top-1 "
              "%s, with carrier pairs set aside %s (%d)"
              % (_pct(pooled["metacarto"]), pooled["metacarto_reactions"], _pct(pooled["fpp_top"]),
                 _pct(pooled["fpp_top_no_carrier"]), pooled["fpp_top_no_carrier_reactions"]))
        for name in ("fpp_all", "fpp_carbon"):
            print("  %-11s recall %s  precision %s  %.2f pairs per reaction"
                  % (name, _pct(pooled[name]["recall"]), _pct(pooled[name]["precision"]),
                     pooled[name]["pairs_per_reaction"]))

    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                      stderr=subprocess.DEVNULL).decode().strip()
    except Exception:                                             # noqa: BLE001
        sha = "unknown"
    os.makedirs(args.out, exist_ok=True)
    target = os.path.join(args.out, "primarypairs.json" if args.all
                          else "primarypairs_%s.json" % "_".join(sorted(rows)))
    with open(target, "w", encoding="utf-8") as handle:
        json.dump({"commit": sha, "psamm": version, "kegg_reactions_drawn": len(drawn),
                   "min_reactions": args.min_reactions, "pooled": pooled, "per_model": rows},
                  handle, indent=2)
    print("\nwrote %s (commit %s)" % (target, sha))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
