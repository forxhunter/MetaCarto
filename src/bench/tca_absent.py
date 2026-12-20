"""Where the TCA cycle is not drawn as a ring, which step does the model lack?

    python -m src.bench.tca_absent
    python -m src.bench.tca_absent --models iAF692,iJN678

`census.py` finds the citric acid cycle in 99 of the 108 BiGG models. This
checks the other nine against the stoichiometry itself, without the ring
finder: for each of the eight steps of the cycle, the reactions that convert
one intermediate into the next (directly, or through one compound in between,
which is how cis-aconitate and the lipoamide-bound steps appear), and whether
any of them can run in the cycle's direction. A model that has every step is a
ring the method missed; a model that lacks one has no cycle to draw.

A step whose only reactions have both bounds at zero is reported apart. The
reaction is in the model and is drawn; a condition-specific reconstruction has
switched it off (iIS312_Amastigote does this to three steps of the cycle).
"""

import argparse
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

from src.layout import identity                                   # noqa: E402
from src.layout.compound import NEVER_PRIMARY, SUPPRESSED         # noqa: E402

CYCLE = ("oaa", "cit", "icit", "akg", "succoa", "succ", "fum", "mal__L")
STEP = {"oaa": "citrate synthase", "cit": "aconitase", "icit": "isocitrate dehydrogenase",
        "akg": "2-oxoglutarate dehydrogenase", "succoa": "succinyl-CoA synthetase",
        "succ": "succinate dehydrogenase", "fum": "fumarase", "mal__L": "malate dehydrogenase"}
DEFAULT = "iAB_RBC_283,iAF692,iCN900,iHN637,iJB785,iJN678,iNF517,iNJ661,iSynCJ816"


def _sides(rxn):
    subs = {m.id for m, c in rxn.metabolites.items() if c < 0}
    prods = {m.id for m, c in rxn.metabolites.items() if c > 0}
    return subs, prods


def conversions(model, source, target):
    """[(reaction ids along the way, 'runs' | 'off' | 'against')]."""

    def off(rxn):
        return rxn.lower_bound == 0 == rxn.upper_bound

    def status(can, *rxns):
        if any(off(r) for r in rxns):
            return "off"
        return "runs" if can else "against"

    currency = NEVER_PRIMARY | SUPPRESSED
    base = lambda met_id: identity.species(met_id)            # noqa: E731
    found = []
    starts = [m for m in model.metabolites if base(m.id) == source]
    for start in starts:
        for rxn in start.reactions:
            subs, prods = _sides(rxn)
            forward = start.id in subs
            others = prods if forward else subs
            can = (rxn.upper_bound > 0) if forward else (rxn.lower_bound < 0)
            for other in others:
                if base(other) == target:
                    found.append(([rxn.id], status(can, rxn)))
                elif identity.canonical(other) not in currency and base(other) not in CYCLE:
                    # one compound in between
                    middle = model.metabolites.get_by_id(other)
                    for second in middle.reactions:
                        if second.id == rxn.id:
                            continue
                        s2, p2 = _sides(second)
                        fwd2 = other in s2
                        can2 = (second.upper_bound > 0) if fwd2 else (second.lower_bound < 0)
                        for last in (p2 if fwd2 else s2):
                            if base(last) == target:
                                found.append(([rxn.id, second.id],
                                              status(can and can2, rxn, second)))
    return found


def check(model):
    identity.register(model)
    present = {a: any(identity.species(m.id) == a for m in model.metabolites) for a in CYCLE}
    steps = {}
    for i, source in enumerate(CYCLE):
        target = CYCLE[(i + 1) % len(CYCLE)]
        ways = conversions(model, source, target)
        def named(kind):
            return sorted({"+".join(ids) for ids, state in ways if state == kind})[:6]
        steps[source] = {"to": target, "enzyme": STEP[source], "can_run": named("runs"),
                         "switched_off": named("off"), "only_against": named("against")}
    missing = [s for s, row in steps.items() if not row["can_run"] and not row["switched_off"]]
    off_only = [s for s, row in steps.items() if not row["can_run"] and row["switched_off"]]
    return {"intermediates_absent": [a for a, ok in present.items() if not ok],
            "steps_missing": missing, "steps_switched_off": off_only, "steps": steps}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", default=DEFAULT)
    parser.add_argument("--model-dir", default=os.path.join("data", "bigg", "models"))
    parser.add_argument("--out", default=os.path.join("benchmarks", "results"))
    args = parser.parse_args(argv)

    import cobra
    rows = {}
    for model_id in [m for m in args.models.split(",") if m]:
        model = cobra.io.load_json_model(os.path.join(args.model_dir, model_id + ".json"))
        row = check(model)
        rows[model_id] = row
        if not row["steps_missing"]:
            note = (" | switched off by bounds: %s" % ", ".join(
                        "%s (%s)" % (STEP[s], ",".join(row["steps"][s]["switched_off"][:2]))
                        for s in row["steps_switched_off"])
                    if row["steps_switched_off"] else "")
            print("%-14s every step present%s" % (model_id, note), flush=True)
            continue
        parts = []
        for source in row["steps_missing"]:
            step = row["steps"][source]
            note = (" (only against the cycle: %s)" % ", ".join(step["only_against"][:3])
                    if step["only_against"] else "")
            parts.append("%s -> %s [%s]%s" % (source, step["to"], step["enzyme"], note))
        absent = (" | no such metabolite: %s" % ", ".join(row["intermediates_absent"])
                  if row["intermediates_absent"] else "")
        print("%-14s lacks %s%s" % (model_id, "; ".join(parts), absent), flush=True)

    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                      stderr=subprocess.DEVNULL).decode().strip()
    except Exception:                                             # noqa: BLE001
        sha = "unknown"
    os.makedirs(args.out, exist_ok=True)
    target = os.path.join(args.out, "tca_absent.json")
    with open(target, "w", encoding="utf-8") as handle:
        json.dump({"commit": sha, "per_model": rows}, handle, indent=1)
    print("wrote %s" % target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
