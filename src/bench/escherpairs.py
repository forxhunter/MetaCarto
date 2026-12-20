"""MetaCarto's one connection per reaction against the pair a curator drew in Escher.

    python -m src.bench.escherpairs --fetch
    python -m src.bench.escherpairs

`correctness.py` scores the chosen pair against KEGG. This is the same question
put to a second set of human drawings: the twelve maps published with Escher
(King et al., PLoS Comput Biol 2015) for e_coli_core, iJO1366, iMM904 and
RECON1. Every metabolite node on those maps carries `node_is_primary`, and a
reaction's primary substrate and primary product are the pair it is drawn
along -- the thing MetaCarto has to choose.

What this reference adds to KEGG's, and what it does not:

  + it needs no cross-reference. The maps are written in BiGG ids, so a
    reaction is scored whether or not it has a KEGG number;
  + it covers transport, which KEGG does not draw;
  - it is not untouched by a rule. Escher proposes the primaries when a
    reaction is added (`escher/src/build.js`: the node the curator built from,
    and on the other side the non-cofactor with the most carbons), and the
    curator keeps or changes them. So the script also scores that rule on its
    own, and splits the reference by whether the drawn pair is the rule's
    default on both sides, on one, or on neither. A pair the rule would not
    have proposed on either side is one a curator set by hand.

Scored on every reaction a map draws with a primary on each side:

  metacarto        the single pair MetaCarto draws (and two ablations of it).
  escher_rule      Escher's own default, with no node selected.
  fpp_top          one pair taken from FindPrimaryPairs' output (see
                   `primarypairs.py`); fpp_all / fpp_carbon are its full sets.

and, where a reaction is drawn by both KEGG and Escher, whether the two human
references agree with each other -- the ceiling any method is measured under.
"""

import argparse
import json
import math
import os
import re
import subprocess
import sys
import urllib.parse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

from src.bench import correctness, primarypairs                   # noqa: E402
from src.layout import identity                                   # noqa: E402

BASE_URL = "https://escher.github.io/1-0-0/6/maps/%s/%s.json"
MAPS = (
    ("Escherichia coli", "e_coli_core.Core metabolism"),
    ("Escherichia coli", "iJO1366.Central metabolism"),
    ("Escherichia coli", "iJO1366.Fatty acid beta-oxidation"),
    ("Escherichia coli", "iJO1366.Fatty acid biosynthesis (saturated)"),
    ("Escherichia coli", "iJO1366.Nucleotide and histidine biosynthesis"),
    ("Escherichia coli", "iJO1366.Nucleotide metabolism"),
    ("Saccharomyces cerevisiae", "iMM904.Central carbon metabolism"),
    ("Homo sapiens", "RECON1.Amino acid metabolism (partial)"),
    ("Homo sapiens", "RECON1.Carbohydrate metabolism"),
    ("Homo sapiens", "RECON1.Glycolysis TCA PPP"),
    ("Homo sapiens", "RECON1.Inositol retinol metabolism"),
    ("Homo sapiens", "RECON1.Tryptophan metabolism"),
)

# Escher's defaults, copied from escher/src/Builder.jsx.
ESCHER_COFACTORS = ("atp", "adp", "nad", "nadh", "nadp", "nadph", "gtp", "gdp", "h",
                    "coa", "ump", "h2o", "ppi")
_CARBONS = re.compile(r"C([0-9]+)")              # build.js: a lone "C" does not rank
_COMPARTMENT = re.compile(r"(.*)_([a-z0-9]{1,2})$")   # utils.decompartmentalize

VARIANTS = ("full", "no_cofactor_tiering", "no_cofactor_handling")


def fetch(folder):
    import requests
    os.makedirs(folder, exist_ok=True)
    for organism, name in MAPS:
        target = os.path.join(folder, name + ".json")
        if os.path.exists(target):
            continue
        url = BASE_URL % (urllib.parse.quote(organism), urllib.parse.quote(name))
        reply = requests.get(url, timeout=60)
        reply.raise_for_status()
        data = reply.json()
        if not (isinstance(data, list) and len(data) == 2 and data[1].get("reactions")):
            raise RuntimeError("%s is not an Escher map" % url)
        with open(target, "wb") as handle:
            handle.write(reply.content)
        print("fetched %-52s %7d bytes" % (name, len(reply.content)))


def drawn_reactions(escher_map):
    """[(reaction bigg id, primary substrates, primary products)], one per drawing."""
    body = escher_map[1]
    nodes = body["nodes"]
    out = []
    for rxn in body["reactions"].values():
        coefficient = {m["bigg_id"]: m["coefficient"] for m in rxn["metabolites"]}
        primary = set()
        for segment in rxn["segments"].values():
            for end in (segment["from_node_id"], segment["to_node_id"]):
                node = nodes.get(str(end))
                if (node and node.get("node_type") == "metabolite"
                        and node.get("node_is_primary")):
                    primary.add(node["bigg_id"])
        subs = sorted(m for m in primary if coefficient.get(m, 0) < 0)
        prods = sorted(m for m in primary if coefficient.get(m, 0) > 0)
        out.append((rxn["bigg_id"], subs, prods))
    return out


def escher_default(rxn):
    """(substrate, product) Escher proposes when no node is selected."""
    def best(side):
        chosen, rank = (side[0] if side else None), 0
        for met in side:
            carbons = _CARBONS.search(met.formula or "")
            match = _COMPARTMENT.match(met.id)
            base = match.group(1) if match else met.id
            if carbons and base not in ESCHER_COFACTORS and int(carbons.group(1)) > rank:
                chosen, rank = met, int(carbons.group(1))
        return chosen.id if chosen is not None else None
    subs = [m for m, c in rxn.metabolites.items() if c < 0]
    prods = [m for m, c in rxn.metabolites.items() if c > 0]
    return best(subs), best(prods)


def _mcnemar(b, c):
    n = b + c
    if not n:
        return 1.0
    return min(1.0, 2.0 * sum(math.comb(n, k) for k in range(0, min(b, c) + 1)) / 2.0 ** n)


def _rate(row):
    row["rate"] = row["agree"] / row["considered"] if row["considered"] else None
    return row


def _tally():
    return {"considered": 0, "agree": 0}


def score(model, maps, kegg_drawn, predicted):
    """`maps` is [(map name, escher map)] for this model."""
    identity.register(model)
    reactions = {r.id: r for r in model.reactions}
    chosen = {v: correctness.chosen_pairs(model, list(model.reactions), v) for v in VARIANTS}
    kegg_of = {}
    for met in model.metabolites:
        ids = correctness._annotation(met, "kegg.compound")
        if ids:
            kegg_of[met.id] = set(ids)
    fpp = (predicted or {}).get("pairs", {})

    # One target per reaction: every pair any drawing of it is drawn along.
    target, single, per_map, stale, one_sided, redrawn_differently = {}, {}, {}, set(), set(), set()
    for name, escher_map in maps:
        mine = per_map.setdefault(name, set())
        for rid, subs, prods in drawn_reactions(escher_map):
            rxn = reactions.get(rid)
            if rxn is None:
                stale.add(rid)
                continue
            members = {m.id for m in rxn.metabolites}
            if not subs or not prods:
                one_sided.add(rid)
                continue
            if not (set(subs) | set(prods)) <= members:
                stale.add(rid)
                continue
            pairs = {frozenset((s, p)) for s in subs for p in prods}
            if rid in target and target[rid] != pairs:
                redrawn_differently.add(rid)
            target.setdefault(rid, set()).update(pairs)
            single[rid] = single.get(rid, True) and len(subs) == 1 and len(prods) == 1
            mine.add(rid)
    one_sided -= set(target)
    stale -= set(target)

    names = ("metacarto", "no_cofactor_tiering", "no_cofactor_handling", "escher_rule", "fpp_top",
             "random_pair")
    rates = {n: _tally() for n in names}
    by_kind = {k: {n: _tally() for n in names} for k in ("metabolic", "transport")}
    by_target = {k: {n: _tally() for n in names} for k in ("one_pair", "several_pairs")}
    by_origin = {k: {n: _tally() for n in ("metacarto", "fpp_top", "random_pair")}
                 for k in ("default_both_sides", "default_one_side", "default_neither",
                           "several_primaries")}
    by_map = {name: {n: _tally() for n in names} for name in per_map}
    sets = {n: {"reactions": 0, "recalled": 0, "pairs": 0, "pairs_right": 0}
            for n in ("fpp_all", "fpp_carbon")}
    versus = {n: {"both": 0, "metacarto_only": 0, "other_only": 0, "neither": 0}
              for n in ("no_cofactor_tiering", "no_cofactor_handling", "escher_rule", "fpp_top")}
    references = {"both_draw": 0, "escher_pair_in_kegg": 0,
                  "metacarto_vs_kegg": _tally(), "metacarto_vs_escher": _tally(),
                  "metacarto_when_references_agree": _tally(),
                  "metacarto_when_references_differ": _tally(),
                  "metacarto_with_kegg_when_they_differ": 0}
    without_kegg = {"metabolic": _tally(), "transport": _tally()}
    misses = []

    for rid in sorted(target):
        rxn, want = reactions[rid], target[rid]
        kind = ("transport" if len({identity.compartment(m.id) for m in rxn.metabolites}) > 1
                else "metabolic")
        default = escher_default(rxn)
        if not single[rid] or len(want) != 1:
            origin = "several_primaries"
        else:
            (pair,) = want
            same = sum(1 for d in default if d is not None and d in pair)
            origin = ("default_neither", "default_one_side", "default_both_sides")[same]

        answers = {}
        for variant, key in (("full", "metacarto"), ("no_cofactor_tiering", "no_cofactor_tiering"),
                             ("no_cofactor_handling", "no_cofactor_handling")):
            pair = chosen[variant].get(rid)
            answers[key] = frozenset(pair) if pair is not None else None
        answers["escher_rule"] = frozenset(default) if None not in default else None
        top = primarypairs.top_pair(fpp.get(rid) or [])
        answers["fpp_top"] = frozenset(top) if top is not None else None

        # A substrate and a product drawn at random: the share of this
        # reaction's pairs the curator's drawing would accept.
        n_subs = sum(1 for c in rxn.metabolites.values() if c < 0)
        n_prods = sum(1 for c in rxn.metabolites.values() if c > 0)
        chance = len(want) / float(n_subs * n_prods)
        size = "one_pair" if len(want) == 1 else "several_pairs"

        verdict = {}
        for key, pair in list(answers.items()) + [("random_pair", chance)]:
            if pair is None:
                continue
            verdict[key] = pair if key == "random_pair" else pair in want
            for row in (rates[key], by_kind[kind][key], by_target[size][key]):
                row["considered"] += 1
                row["agree"] += verdict[key]
            for name, members in per_map.items():
                if rid in members:
                    by_map[name][key]["considered"] += 1
                    by_map[name][key]["agree"] += verdict[key]
            if key in by_origin[origin]:
                by_origin[origin][key]["considered"] += 1
                by_origin[origin][key]["agree"] += verdict[key]

        for name, keep in (("fpp_all", fpp.get(rid) or []),
                           ("fpp_carbon", [p for p in fpp.get(rid) or [] if p[2].get("C", 0) > 0])):
            if not keep:
                continue
            right = sum(1 for a, b, _ in keep if frozenset((a, b)) in want)
            sets[name]["reactions"] += 1
            sets[name]["recalled"] += right > 0
            sets[name]["pairs"] += len(keep)
            sets[name]["pairs_right"] += right

        if "metacarto" in verdict:
            for other in versus:
                if other in verdict:
                    a, b = verdict["metacarto"], verdict[other]
                    versus[other]["both" if a and b else "metacarto_only" if a
                                  else "other_only" if b else "neither"] += 1
            if not verdict["metacarto"]:
                misses.append({
                    "reaction": rid, "kind": kind, "origin": origin,
                    "equation": rxn.reaction,
                    "metacarto": sorted(answers["metacarto"]),
                    "escher": sorted(sorted(p) for p in want),
                    "escher_rule_agrees": verdict.get("escher_rule"),
                    "fpp_top_agrees": verdict.get("fpp_top"),
                })

        # The two human references against each other, and MetaCarto against each.
        kegg_target = set()
        for number in correctness._annotation(rxn, "kegg.reaction"):
            kegg_target |= kegg_drawn.get(number, set())

        def in_kegg(pair):
            a, b = tuple(pair)
            return any(frozenset((x, y)) in kegg_target
                       for x in kegg_of.get(a, ()) for y in kegg_of.get(b, ()))

        mapped = [p for p in want if all(kegg_of.get(m) for m in p)]
        mine = answers["metacarto"]
        if kegg_target and mapped and mine is not None and all(kegg_of.get(m) for m in mine):
            agree = any(in_kegg(p) for p in mapped)
            references["both_draw"] += 1
            references["escher_pair_in_kegg"] += agree
            with_kegg, with_escher = in_kegg(mine), mine in want
            for key, value in (("metacarto_vs_kegg", with_kegg), ("metacarto_vs_escher", with_escher)):
                references[key]["considered"] += 1
                references[key]["agree"] += value
            if agree:
                references["metacarto_when_references_agree"]["considered"] += 1
                references["metacarto_when_references_agree"]["agree"] += with_kegg and with_escher
            else:
                references["metacarto_when_references_differ"]["considered"] += 1
                references["metacarto_when_references_differ"]["agree"] += with_escher
                references["metacarto_with_kegg_when_they_differ"] += with_kegg
        elif not kegg_target and "metacarto" in verdict:
            without_kegg[kind]["considered"] += 1
            without_kegg[kind]["agree"] += verdict["metacarto"]

    for row in sets.values():
        n = row["reactions"]
        row["recall"] = row["recalled"] / n if n else None
        row["precision"] = row["pairs_right"] / row["pairs"] if row["pairs"] else None
        row["pairs_per_reaction"] = row["pairs"] / n if n else None
    for group in (rates, without_kegg, *by_kind.values(), *by_origin.values(), *by_map.values(),
                  *by_target.values()):
        for row in (group.values() if "considered" not in group else [group]):
            _rate(row)
    for key in ("metacarto_vs_kegg", "metacarto_vs_escher", "metacarto_when_references_agree",
                "metacarto_when_references_differ"):
        _rate(references[key])
    for row in versus.values():
        row["mcnemar_p"] = _mcnemar(row["metacarto_only"], row["other_only"])

    return {
        "reactions_in_model": len(model.reactions),
        "maps": sorted(per_map),
        "reactions_drawn_with_a_pair": len(target),
        "of_which_one_primary_each_side": sum(1 for v in single.values() if v),
        "drawn_without_a_primary_on_one_side": len(one_sided),
        "drawn_but_not_in_this_model": len(stale),
        "drawn_twice_with_different_pairs": len(redrawn_differently),
        "rates": rates, "by_kind": by_kind, "by_target": by_target, "by_origin": by_origin,
        "by_map": by_map,
        "sets": sets, "versus": versus, "references": references,
        "metacarto_on_reactions_kegg_does_not_draw": without_kegg,
        "misses": misses,
    }


def _pct(value):
    return "   n/a" if value is None else "%5.1f%%" % (100.0 * value)


def _add(total, row):
    for key, value in row.items():
        if isinstance(value, dict):
            _add(total.setdefault(key, {}), value)
        elif isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        elif key not in ("rate", "recall", "precision", "pairs_per_reaction", "mcnemar_p"):
            total[key] = total.get(key, 0) + value


def pool(rows):
    total = {}
    for row in rows.values():
        _add(total, {k: row[k] for k in ("reactions_drawn_with_a_pair",
                                         "of_which_one_primary_each_side", "rates", "by_kind",
                                         "by_target", "by_origin", "sets", "versus", "references",
                                         "metacarto_on_reactions_kegg_does_not_draw")})
    for group in (total["rates"], *total["by_kind"].values(), *total["by_origin"].values(),
                  *total["by_target"].values()):
        for row in group.values():
            _rate(row)
    for row in total["metacarto_on_reactions_kegg_does_not_draw"].values():
        _rate(row)
    for key in ("metacarto_vs_kegg", "metacarto_vs_escher", "metacarto_when_references_agree",
                "metacarto_when_references_differ"):
        _rate(total["references"][key])
    for row in total["sets"].values():
        n = row["reactions"]
        row["recall"] = row["recalled"] / n if n else None
        row["precision"] = row["pairs_right"] / row["pairs"] if row["pairs"] else None
        row["pairs_per_reaction"] = row["pairs"] / n if n else None
    for row in total["versus"].values():
        row["mcnemar_p"] = _mcnemar(row["metacarto_only"], row["other_only"])
    return total


def report(name, row):
    r = row["rates"]
    print("%-12s %4d reactions | MetaCarto %s  no tier %s  no cofactors %s | Escher rule %s  "
          "FPP top-1 %s  random %s"
          % (name, r["metacarto"]["considered"], _pct(r["metacarto"]["rate"]),
             _pct(r["no_cofactor_tiering"]["rate"]), _pct(r["no_cofactor_handling"]["rate"]),
             _pct(r["escher_rule"]["rate"]), _pct(r["fpp_top"]["rate"]),
             _pct(r["random_pair"]["rate"])), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--maps", default=os.path.join("data", "escher_maps"))
    parser.add_argument("--fetch", action="store_true", help="download the maps first")
    parser.add_argument("--model-dir", default=os.path.join("data", "bigg", "models"))
    parser.add_argument("--kegg", default=os.path.join("data", "kegg"))
    parser.add_argument("--psamm-python", default=primarypairs.DEFAULT_PSAMM)
    parser.add_argument("--cache", default=os.path.join("data", "fpp_cache"))
    parser.add_argument("--out", default=os.path.join("benchmarks", "results"))
    args = parser.parse_args(argv)
    if args.fetch:
        fetch(args.maps)

    import cobra
    kegg_drawn = correctness.kegg_drawn_pairs(args.kegg)
    by_model = {}
    for _, name in MAPS:
        path = os.path.join(args.maps, name + ".json")
        if not os.path.exists(path):
            parser.error("%s is missing; run with --fetch" % path)
        with open(path, encoding="utf-8") as handle:
            by_model.setdefault(name.split(".", 1)[0], []).append((name, json.load(handle)))

    rows = {}
    for model_id, maps in by_model.items():
        model = cobra.io.load_json_model(os.path.join(args.model_dir, model_id + ".json"))
        cache = os.path.join(args.cache, model_id + ".json")
        predicted = None
        if os.path.exists(cache) or os.path.exists(args.psamm_python):
            predicted = primarypairs.find_primary_pairs(model, args.psamm_python, cache)
        rows[model_id] = score(model, maps, kegg_drawn, predicted)
        report(model_id, rows[model_id])

    pooled = pool(rows)
    print()
    report("all four", pooled)
    v = pooled["versus"]
    for other, label in (("no_cofactor_tiering", "without the carrier tier"),
                         ("no_cofactor_handling", "without any carrier rule"),
                         ("escher_rule", "Escher's rule"), ("fpp_top", "FindPrimaryPairs top-1")):
        print("  right where the other is wrong: MetaCarto %d, %s %d (McNemar p = %.2g)"
              % (v[other]["metacarto_only"], label, v[other]["other_only"], v[other]["mcnemar_p"]))
    for kind, group in pooled["by_kind"].items():
        print("  %-10s %4d reactions: MetaCarto %s  Escher rule %s  FPP top-1 %s"
              % (kind, group["metacarto"]["considered"], _pct(group["metacarto"]["rate"]),
                 _pct(group["escher_rule"]["rate"]), _pct(group["fpp_top"]["rate"])))
    for size, group in pooled["by_target"].items():
        print("  %-13s %4d reactions: MetaCarto %s  Escher rule %s  FPP top-1 %s  random %s"
              % (size, group["metacarto"]["considered"], _pct(group["metacarto"]["rate"]),
                 _pct(group["escher_rule"]["rate"]), _pct(group["fpp_top"]["rate"]),
                 _pct(group["random_pair"]["rate"])))
    for origin, group in pooled["by_origin"].items():
        print("  %-19s %4d reactions: MetaCarto %s  FPP top-1 %s  random %s"
              % (origin, group["metacarto"]["considered"], _pct(group["metacarto"]["rate"]),
                 _pct(group["fpp_top"]["rate"]), _pct(group["random_pair"]["rate"])))
    for name in ("fpp_all", "fpp_carbon"):
        s = pooled["sets"][name]
        print("  %-11s recall %s  precision %s  %.2f pairs per reaction"
              % (name, _pct(s["recall"]), _pct(s["precision"]), s["pairs_per_reaction"] or 0.0))
    ref = pooled["references"]
    print("  drawn by both KEGG and Escher: %d; Escher's pair is one KEGG drew in %d (%s)"
          % (ref["both_draw"], ref["escher_pair_in_kegg"],
             _pct(ref["escher_pair_in_kegg"] / ref["both_draw"] if ref["both_draw"] else None)))
    print("    on those, MetaCarto agrees with KEGG %s and with Escher %s"
          % (_pct(ref["metacarto_vs_kegg"]["rate"]), _pct(ref["metacarto_vs_escher"]["rate"])))
    print("    where the references differ (%d): MetaCarto draws Escher's pair in %d, KEGG's in %d"
          % (ref["metacarto_when_references_differ"]["considered"],
             ref["metacarto_when_references_differ"]["agree"],
             ref["metacarto_with_kegg_when_they_differ"]))
    for kind, nk in pooled["metacarto_on_reactions_kegg_does_not_draw"].items():
        print("  %s reactions KEGG does not draw: %d, MetaCarto agrees with Escher on %s"
              % (kind, nk["considered"], _pct(nk["rate"])))

    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                      stderr=subprocess.DEVNULL).decode().strip()
    except Exception:                                             # noqa: BLE001
        sha = "unknown"
    os.makedirs(args.out, exist_ok=True)
    target = os.path.join(args.out, "escherpairs.json")
    with open(target, "w", encoding="utf-8") as handle:
        json.dump({"commit": sha, "source": BASE_URL, "maps": [name for _, name in MAPS],
                   "escher_cofactors": list(ESCHER_COFACTORS),
                   "pooled": pooled, "per_model": rows}, handle, indent=2)
    print("\nwrote %s (commit %s)" % (target, sha))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
