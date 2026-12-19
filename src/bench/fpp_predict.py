"""Run FindPrimaryPairs on an exported model. Runs under PSAMM's interpreter.

    <psamm python> src/bench/fpp_predict.py model_export.json predictions.json

FindPrimaryPairs (Steffensen, Dufault-Thompson & Zhang, PLoS ONE 13(2):
e0192891, 2018) through the authors' own implementation in PSAMM, called the
way `psamm-model primarypairs --method=fpp` calls it: default element weights
(C = 1, H = 0, every other element 0.82), default prior (1, 43), the iterated
procedure run to convergence, and the transfers between one compound pair
combined into a single formula. Reactions with a compound whose formula is
missing, unparsable or variable are skipped, as the command skips them.

This file imports nothing from MetaCarto, so that PSAMM can live in an
interpreter of its own: `primarypairs.py` writes the export, starts this, and
reads the predictions back.

    in:  {"reactions": {id: {metabolite: coefficient}},
          "formulas": {metabolite: formula or null}}
    out: {"version": ..., "iterations": n,
          "pairs": {id: [[substrate, product, {element: count}], ...]},
          "skipped": {id: reason}}
"""

import json
import sys
from fractions import Fraction
from functools import reduce
from math import gcd

import psamm
from psamm import findprimarypairs
from psamm.formula import Formula, ParseError
from psamm.reaction import Compound, Direction, Reaction

# A reaction is expanded into one instance per unit of stoichiometry, and the
# greedy matching is cubic in the instances. A biomass equation with
# coefficients such as 0.000223 becomes millions of them, and the averaged
# lipid pseudo-reactions of the yeast models (coefficients of 0.01) several
# hundred each: iND750 has 54, and at a limit of 400 one model had not finished
# in four minutes. PSAMM's documentation has such reactions excluded by hand;
# here anything past 100 instances is, which keeps every reaction with whole
# coefficients (the largest in that model, a fatty-acid oxidation, has 68).
MAX_INSTANCES = 100


def main(argv):
    source, target = argv[1], argv[2]
    with open(source, encoding="utf-8") as handle:
        export = json.load(handle)

    formulas, bad = {}, {}
    for met, text in export["formulas"].items():
        if not text:
            bad[met] = "no formula"
            continue
        try:
            formula = Formula.parse(text).flattened()
        except (ParseError, ValueError, KeyError) as exc:
            bad[met] = "unparsable formula (%s)" % type(exc).__name__
            continue
        if formula.is_variable():
            bad[met] = "variable formula"
            continue
        formulas[met] = formula

    reactions, skipped = [], {}
    for rid, stoichiometry in export["reactions"].items():
        missing = [m for m in stoichiometry if m not in formulas]
        if missing:
            skipped[rid] = bad.get(missing[0], "no formula")
            continue
        values = {m: Fraction(str(c)).limit_denominator(10 ** 6)
                  for m, c in stoichiometry.items() if c}
        scale = reduce(lambda a, b: a * b // gcd(a, b),
                       (v.denominator for v in values.values()), 1)
        whole = {m: int(v * scale) for m, v in values.items()}
        common = reduce(gcd, (abs(v) for v in whole.values()), 0) or 1
        whole = {m: v // common for m, v in whole.items()}
        if sum(abs(v) for v in whole.values()) > MAX_INSTANCES:
            skipped[rid] = "stoichiometry too large to expand"
            continue
        left = [(Compound(m), -v) for m, v in whole.items() if v < 0]
        right = [(Compound(m), v) for m, v in whole.items() if v > 0]
        if not left or not right:
            skipped[rid] = "one-sided"
            continue
        reactions.append((rid, Reaction(Direction.Forward, left, right)))

    prediction, iterations = findprimarypairs.predict_compound_pairs_iterated(
        reactions, formulas, False, element_weight=findprimarypairs.element_weight)

    pairs = {}
    for rid, _ in reactions:
        if rid not in prediction:
            skipped[rid] = "no prediction"
            continue
        transfers, _balance = prediction[rid]
        combined = {}
        for (c1, c2), forms in sorted(transfers.items(), key=lambda kv: (str(kv[0][0]), str(kv[0][1]))):
            for form in forms:
                key = (str(c1.name), str(c2.name))
                combined[key] = combined.get(key, Formula()) | form
        pairs[rid] = [[c1, c2, {str(atom): int(count) for atom, count in form.items()}]
                      for (c1, c2), form in sorted(combined.items())]

    with open(target, "w", encoding="utf-8") as handle:
        json.dump({"version": getattr(psamm, "__version__", "unknown"),
                   "max_instances": MAX_INSTANCES,
                   "iterations": iterations, "pairs": pairs, "skipped": skipped}, handle)
    print("FindPrimaryPairs (PSAMM %s): %d reactions predicted, %d skipped, %s iterations"
          % (getattr(psamm, "__version__", "?"), len(pairs), len(skipped), iterations))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
