"""What each part of the layout contributes to the drawing a reader sees.

    python -m src.bench.components --models iJO1366,RECON1 --jobs 12

`ablate` scores placements with straight edges, which is the way to compare the
Sugiyama stages and says nothing about routing. Here every map of a model is
drawn in full, once as published and once with one part switched off, and
measured as in `endtoend`.
"""

import argparse
import contextlib
import json
import os
import statistics
import subprocess
from concurrent.futures import ProcessPoolExecutor

from src.bench import endtoend
from src.layout import compound, engine, render

def _nothing(builder):
    """Stands in for a pass that is switched off."""


VARIANTS = {
    "full": [],
    "one placement": [(engine, "STARTS", 1)],
    "longest-path layers": [(engine, "LAYERINGS", (False,))],
    "no reserved boxes": [(engine, "BOXES", False)],
    "no finishing passes": [(render, "_uncross_runs", _nothing),
                            (render, "_reseat_fans", _nothing)],
    "no spines or ring feeds": [(engine, "SPINES", False), (engine, "RING_FEEDS", False)],
    "no cofactor couples": [(compound, "USE_COUPLES", False)],
}
COUNTS = ("passing_crossings", "backbone_passing")
RATES = ("self_crossings_per_reaction", "compound_overlaps_per_reaction",
         "lines_on_metabolites_per_reaction", "text_collisions_per_reaction")


@contextlib.contextmanager
def switched(settings):
    saved = [(holder, name, getattr(holder, name)) for holder, name, _ in settings]
    try:
        for holder, name, value in settings:
            setattr(holder, name, value)
        yield
    finally:
        for holder, name, value in saved:
            setattr(holder, name, value)


def one_map(task):
    model_id, max_cluster, index = task
    if endtoend._STATE.get("model_id") != model_id:
        endtoend._load(os.path.join("data", "bigg", "models", model_id + ".json"),
                       max_cluster, True)
    model, groups = endtoend._STATE["model"], endtoend._STATE["groups"]
    names = sorted(groups)
    if index is None:
        return len(names)
    name, out = names[index], {}
    pairs = endtoend.main_pairs(model, groups[name])
    for variant, settings in VARIANTS.items():
        with switched(settings):
            result = engine.layout_reactions(model, groups[name], name)
        if result is None:
            return model_id, name, None
        out[variant] = endtoend.measure(result.escher_map, pairs)
    return model_id, name, out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", default="e_coli_core,iAF692,iSB619,iYO844,iNJ661,"
                                            "iMM904,iJO1366,RECON1,iCHOv1")
    parser.add_argument("--max-cluster", type=int, default=120)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--out", default=os.path.join("benchmarks", "results"))
    args = parser.parse_args(argv)
    models = args.models.split(",")
    rows = []
    with ProcessPoolExecutor(args.jobs) as pool:
        sizes = list(pool.map(one_map, [(m, args.max_cluster, None) for m in models]))
        tasks = [(m, args.max_cluster, i) for m, n in zip(models, sizes) for i in range(n)]
        for model_id, name, out in pool.map(one_map, tasks):
            if out is not None:
                rows.append({"model": model_id, "cluster": name, "variants": out})
    reactions = sum(r["variants"]["full"]["reactions"] for r in rows)
    summary = {}
    for variant in VARIANTS:
        cell = {}
        for key in COUNTS + RATES:
            each = [(r["variants"][variant][key] if key in COUNTS
                     else r["variants"][variant][key] * r["variants"][variant]["reactions"])
                    for r in rows]
            base = [(r["variants"]["full"][key] if key in COUNTS
                     else r["variants"]["full"][key] * r["variants"]["full"]["reactions"])
                    for r in rows]
            cell[key] = {"pooled_per_reaction": sum(each) / reactions,
                         "median_per_reaction": statistics.median(
                             e / r["variants"]["full"]["reactions"] for e, r in zip(each, rows)),
                         "full_better": sum(b < e - 0.5 for b, e in zip(base, each)),
                         "full_worse": sum(b > e + 0.5 for b, e in zip(base, each))}
        summary[variant] = cell
        print("%-26s" % variant, "  ".join("%s %.3f (%d/%d)" % (
            k[:14], c["pooled_per_reaction"], c["full_better"], c["full_worse"])
            for k, c in cell.items()))
    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"]).decode().strip()
    except Exception:
        sha = "unknown"
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "components.json"), "w", encoding="utf-8") as handle:
        json.dump({"commit": sha, "maps": len(rows), "reactions": reactions,
                   "max_cluster": args.max_cluster, "summary": summary, "per_map": rows},
                  handle, indent=1)


if __name__ == "__main__":
    main()
