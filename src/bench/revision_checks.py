"""Four counts asked for in review, made after release v2.1.0.

1. fCoSE with the best of its three seeds, instead of their median, against
   MetaCarto (read from the archived result files).
2. Flow agreement of KEGG's own pathway maps, from their KGML coordinates.
3. Reactions the released maps draw between the two forms of an electron
   carrier that is not on the tier list, although the reaction also has a
   substrate and a product that are no carriers. Reactions whose only other
   connection ends in a listed compound (CO2, ammonium) are not counted.
4. Escher's default rule without the models in which most metabolites have no
   formula, where it has no carbons to count.

    python -m src.bench.revision_checks                  # about ten minutes
    python -m src.bench.revision_checks --cache DIR      # keep the drawn pairs

Writes benchmarks/results/revision_checks.json. Nothing here touches layout.
"""
import argparse
import contextlib
import glob
import io
import json
import math
import os
import re
import statistics
import subprocess
import xml.etree.ElementTree as ET
from multiprocessing import Pool

RESULTS = os.path.join("benchmarks", "results")
MAX_CLUSTER = 120                       # the released decomposition

UNLISTED = re.compile(
    r"ferredoxin|rubredoxin|plastoquino|menaquino|f420|plastocyan|azurin|"
    r"methanophenazine|electron.transfer.flavoprotein|ubiquino|"
    r"phylloquin|pyrroloquinoline|cytochrome|flavodoxin|thioredoxin|"
    r"glutaredoxin|naphthoquin|adrenodoxin|heterodisulfide", re.I)


def _arms(folder, arm):
    out = {}
    for path in sorted(glob.glob(os.path.join(RESULTS, folder, "endtoend_*.json"))):
        if "summary" in path:
            continue
        with open(path, encoding="utf-8") as handle:
            arms = json.load(handle)["arms"]
        if arm in arms:
            out[os.path.basename(path)[9:-5]] = {
                row["cluster"]: row for row in arms[arm]["per_map"]}
    return out


def best_seed(base, folder, arm):
    """Maps on which MetaCarto has fewer / as many / more crossings than the
    best of fCoSE's seeds, and fCoSE's pooled crossings per reaction."""
    ours, theirs = _arms(base, "metacarto"), _arms(folder, arm)
    fewer = same = more = crossings = reactions = 0
    for model, maps in theirs.items():
        for cluster, row in maps.items():
            mine = ours[model][cluster]["passing_crossings_per_reaction"]
            best = row["crossings_min"] / row["reactions"]
            if abs(mine - best) < 1e-9:
                same += 1
            elif mine < best:
                fewer += 1
            else:
                more += 1
            crossings += row["crossings_min"]
            reactions += row["reactions"]
    return {"fewer": fewer, "same": same, "more": more,
            "pooled_fcose": crossings / reactions}


def kegg_flow(kegg=os.path.join("data", "kegg"), least=3):
    """Length of the mean unit vector from substrate to product on each KEGG
    map: for a pathway, the organism's file that draws most connections."""
    best = {}
    for path in sorted(glob.glob(os.path.join(kegg, "*.xml"))):
        number = os.path.basename(path)[-9:-4]
        if number.startswith(("011", "012")):        # global and overview maps
            continue
        root = ET.parse(path).getroot()
        centre = {}
        for entry in root.iter("entry"):
            graphics = entry.find("graphics")
            if graphics is not None and graphics.get("x"):
                centre[entry.get("id")] = (float(graphics.get("x")),
                                           float(graphics.get("y")))
        units = {}
        for reaction in root.iter("reaction"):
            for s in reaction.findall("substrate"):
                for p in reaction.findall("product"):
                    a, b = centre.get(s.get("id")), centre.get(p.get("id"))
                    if a and b and a != b:
                        length = math.dist(a, b)
                        units[s.get("id"), p.get("id")] = (
                            (b[0] - a[0]) / length, (b[1] - a[1]) / length)
        if len(units) >= least and len(units) > len(best.get(number, ())):
            best[number] = units
    flow = [math.hypot(sum(x for x, _ in u.values()), sum(y for _, y in u.values()))
            / len(u) for u in best.values()]
    return {"maps": len(flow), "median": statistics.median(flow)}


def _drawn(task):
    path, cache = task
    model_id = os.path.basename(path)[:-5]
    kept = os.path.join(cache, model_id + ".json") if cache else None
    if kept and os.path.exists(kept):
        with open(kept, encoding="utf-8") as handle:
            return model_id, json.load(handle)["pairs"]
    with contextlib.redirect_stdout(io.StringIO()):
        import layout_v2
        from src.bench.pair_audit import drawn_pairs
        model = layout_v2.load_model(path)
        pairs, maps = drawn_pairs(model, MAX_CLUSTER)
    rows = {r.id: [r.name, pairs[r.id],
                   {m.id: [m.name, m.formula, c] for m, c in r.metabolites.items()}]
            for r in model.reactions if r.id in pairs}
    if kept:
        with open(kept, "w", encoding="utf-8") as handle:
            json.dump({"maps": maps, "pairs": rows}, handle)
    return model_id, rows


def unlisted_carriers(rows):
    from src.layout.compound import NEVER_PRIMARY
    listed = {c.lower() for c in NEVER_PRIMARY}

    def base(met):
        return re.sub(r"_[a-z]\d?$", "", met).lower()

    def carbons(formula):
        found = re.search(r"C(\d*)(?![a-z])", formula or "")
        return found.group(0) if found else None

    out = []
    for rid, (_name, (a, b), mets) in sorted(rows.items()):
        if a not in mets or b not in mets or base(a) == base(b):
            continue
        if base(a) in listed or base(b) in listed:
            continue
        if not (UNLISTED.search(mets[a][0] or "") and UNLISTED.search(mets[b][0] or "")):
            continue
        # The making of a quinone is a pathway step, not a redox couple.
        if carbons(mets[a][1]) and carbons(mets[b][1]) and \
                carbons(mets[a][1]) != carbons(mets[b][1]):
            continue
        if any(base(m) == "amet" for m in mets):
            continue
        sign = mets[a][2]
        other = [m for m in mets if m not in (a, b) and base(m) not in listed
                 and not UNLISTED.search(mets[m][0] or "")]
        if any(mets[m][2] * sign > 0 for m in other) and \
                any(mets[m][2] * sign < 0 for m in other):
            out.append([rid, a, b])
    return out


def escher_default_with_formulae(models, most=0.5):
    """Agreement of Escher's default pair, all models and without those in
    which more than `most` of the metabolites have no formula."""
    with open(os.path.join(RESULTS, "pair_audit.json"), encoding="utf-8") as handle:
        audit = json.load(handle)["per_model"]
    agree = scored = all_agree = all_scored = 0
    left_out = {}
    for model_id, row in audit.items():
        cell = row["union_escher_rule"]
        all_agree += cell["agree"]
        all_scored += cell["considered"]
        with open(os.path.join(models, model_id + ".json"), encoding="utf-8") as handle:
            mets = json.load(handle)["metabolites"]
        missing = sum(1 for m in mets if not m.get("formula")) / len(mets)
        if missing > most:
            left_out[model_id] = missing
            continue
        agree += cell["agree"]
        scored += cell["considered"]
    return {"all_models": all_agree / all_scored, "without": agree / scored,
            "scored": scored, "share_without_formula": left_out}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", default=os.path.join("data", "bigg", "models"))
    parser.add_argument("--cache", help="folder that keeps the drawn pairs")
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args(argv)

    v, free = "fcose_sides_flow_align", "fcose_sides"
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                         capture_output=True, text=True).stdout.strip()
    result = {
        "commit": sha,
        "best_seed": {
            "nine, (v) at equal repulsion": best_seed("", "", v),
            "nine, (v) at its best repulsion": best_seed("", "fcose_tuned", v),
            "nine, (iii) at equal repulsion": best_seed("", "", free),
            "nine, (iii) at its best repulsion": best_seed("", "fcose_tuned_free", free),
            "five, (v) at equal repulsion": best_seed("holdout", "holdout", v),
            "five, (v) at its best repulsion": best_seed("holdout", "holdout_tuned", v),
        },
        "kegg_flow": kegg_flow(),
        "escher_default": escher_default_with_formulae(args.models),
    }
    files = sorted(glob.glob(os.path.join(args.models, "*.json")),
                   key=os.path.getsize, reverse=True)
    found, pairs = {}, 0
    with Pool(args.jobs) as pool:
        for model_id, rows in pool.imap_unordered(
                _drawn, [(path, args.cache) for path in files]):
            pairs += len(rows)
            hits = unlisted_carriers(rows)
            if hits:
                found[model_id] = hits
    result["unlisted_carriers"] = {
        "models_read": len(files), "reactions_with_a_pair": pairs,
        "reactions": sum(map(len, found.values())), "models": len(found),
        "per_model": dict(sorted(found.items()))}
    with open(os.path.join(RESULTS, "revision_checks.json"), "w",
              encoding="utf-8") as handle:
        json.dump(result, handle, indent=1)
    shown = dict(result, unlisted_carriers={
        k: (v if k != "per_model" else {m: len(h) for m, h in v.items()})
        for k, v in result["unlisted_carriers"].items()})
    print(json.dumps(shown, indent=1))


if __name__ == "__main__":
    main()
