"""How much does agreement with KEGG depend on each constant of the pair rule?

    python -m src.bench.constants --all --jobs 6

One constant at a time is moved to a lower and a higher value, the pair is
chosen over the whole model (as `pair_audit`'s `whole` column), and agreement
with KEGG under the union reference is pooled over the models. The constants
were set by hand during development; this shows how sensitive the result is to
where they were set, not that they are optimal.
"""

import argparse
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

from src.bench import correctness, correctness_all, correctness_sensitivity  # noqa: E402

# (label, module, attribute, key or None, low, high)
SETTINGS = [
    ("nitrogen weight (0.3)", "formula", "_ELEMENT_WEIGHT", "N", 0.15, 0.6),
    ("phosphorus and sulfur weight (0.12)", "formula", "_ELEMENT_WEIGHT", "PS", 0.06, 0.24),
    ("damping (0.88)", "compound", "_COFACTOR_DAMPING", None, 0.6, 0.97),
    ("alternate tolerance (0.70)", "compound", "_ALTERNATE_TOLERANCE", None, 0.5, 0.9),
]
_REF = {}


def _start(kegg):
    per_file, singles, one_one = correctness_sensitivity.per_file_pairs(kegg)
    _REF["union"] = correctness_sensitivity.build_reference(per_file, singles, one_one, "union")


def _set(module, attr, key, value):
    import importlib
    mod = importlib.import_module("src.layout." + module)
    old = getattr(mod, attr)
    if key is None:
        setattr(mod, attr, value)
    else:
        new = dict(old)
        for k in key:
            new[k] = value
        setattr(mod, attr, new)
    return mod, old


def score(model, compound_of):
    chosen = correctness.chosen_pairs(model, list(model.reactions), "full")
    considered = agree = 0
    for rxn in model.reactions:
        target = set()
        for number in correctness._annotation(rxn, "kegg.reaction"):
            target |= _REF["union"].get(number, set())
        pair = chosen.get(rxn.id)
        if not target or pair is None or not compound_of.get(pair[0]) or not compound_of.get(pair[1]):
            continue
        considered += 1
        agree += any(frozenset((x, y)) in target
                     for x in compound_of[pair[0]] for y in compound_of[pair[1]])
    return considered, agree


def run(task):
    model_id, path = task
    import layout_v2
    model = layout_v2.load_model(path)
    compound_of = {m.id: set(correctness._annotation(m, "kegg.compound")) for m in model.metabolites}
    compound_of = {k: v for k, v in compound_of.items() if v}
    out = {"default": score(model, compound_of)}
    for label, module, attr, key, low, high in SETTINGS:
        for side, value in (("low", low), ("high", high)):
            mod, old = _set(module, attr, key, value)
            try:
                out["%s|%s" % (label, side)] = score(model, compound_of)
            finally:
                setattr(mod, attr, old)
    return model_id, out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", default="iJO1366")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--model-dir", default=os.path.join("data", "bigg", "models"))
    parser.add_argument("--kegg", default=os.path.join("data", "kegg"))
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--out", default=os.path.join("benchmarks", "results"))
    args = parser.parse_args(argv)
    paths = correctness_all.released_paths(args.model_dir, None if args.all else args.models)
    tasks = sorted(paths.items())
    if args.jobs > 1:
        import multiprocessing
        pool = multiprocessing.Pool(min(args.jobs, len(tasks)), _start, (args.kegg,))
        results = list(pool.imap_unordered(run, tasks))
        pool.close()
        pool.join()
    else:
        _start(args.kegg)
        results = [run(t) for t in tasks]
    rows = dict(sorted(results))
    keys = next(iter(rows.values())).keys()
    pooled = {}
    for key in keys:
        n = sum(r[key][0] for r in rows.values())
        a = sum(r[key][1] for r in rows.values())
        pooled[key] = {"considered": n, "agree": a, "rate": a / n if n else None}
    base = pooled["default"]["rate"]
    print("%d models; default %.2f%% of %d" % (len(rows), 100 * base, pooled["default"]["considered"]))
    for label, *_ in SETTINGS:
        lo, hi = pooled[label + "|low"]["rate"], pooled[label + "|high"]["rate"]
        print("  %-40s low %.2f%% (%+.2f)  high %.2f%% (%+.2f)"
              % (label, 100 * lo, 100 * (lo - base), 100 * hi, 100 * (hi - base)))
    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                      stderr=subprocess.DEVNULL).decode().strip()
    except Exception:                                             # noqa: BLE001
        sha = "unknown"
    target = os.path.join(args.out, "constants.json")
    with open(target, "w", encoding="utf-8") as handle:
        json.dump({"commit": sha, "settings": SETTINGS, "pooled": pooled, "per_model": rows},
                  handle, indent=1)
    print("wrote", target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
