"""The revision's tables and in-text numbers, generated from benchmarks/results/.

`make_tables.py` builds the tables of the first submission; this builds the ones
the reviewers asked for, and a file of LaTeX macros so that a number in the text
is the number in the data:

    python scripts/revision_tables.py --out <paper>/tables

writes one bare `tabular` per table and `numbers.tex` (\\nMaps, \\kAgree, ...).
Nothing here is typed by hand except labels.
"""

import argparse
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

RESULTS = os.path.join("benchmarks", "results")


def load(name):
    with open(os.path.join(RESULTS, name + ".json"), encoding="utf-8") as handle:
        return json.load(handle)


def thousands(n):
    return "{:,}".format(int(round(n))).replace(",", r"\,")


def pct(x, digits=1):
    return "%.*f" % (digits, 100 * x)


def tabular(spec, header, body):
    lines = [r"\begin{tabular}{@{}%s@{}}\toprule" % spec,
             " & ".join(header) + r" \\", r"\midrule"]
    lines += [r"\midrule" if row is None else " & ".join(map(str, row)) + r" \\" for row in body]
    return "\n".join(lines + [r"\botrule", r"\end{tabular}"]) + "\n"


# --------------------------------------------------------------------- KEGG

REFERENCES = (("union", "Any pair KEGG draws for the reaction"),
              ("single_r", "Elements naming one reaction only"),
              ("majority", "Pairs in more than half of its maps"),
              ("intersection", "Pairs in every one of its maps"),
              ("one_to_one", "Elements with one substrate, one product"))


def fidelity():
    p = load("pair_audit")["pooled"]
    body = []
    for key, label in REFERENCES:
        d = p[key + "_drawn"]
        body.append([label, thousands(d["considered"]), pct(d["rate"]),
                     "%s--%s" % (pct(d["per_model_min"]), pct(d["per_model_max"]))])
    body.append(None)
    e, r = p["union_escher_rule"], load("fidelity_table")["pooled"]
    body.append(["Escher's default rule, first reference", thousands(e["considered"]),
                 pct(e["rate"]), "%s--%s" % (pct(e["per_model_min"]), pct(e["per_model_max"]))])
    body.append(["Random pair, first reference", thousands(r["scored"]), pct(r["random"]), "--"])
    return tabular("lrrr", ["Reference", "Reactions", r"Agree (\%)", r"Range (\%)"], body)


def fidelity_models():
    audit, table = load("pair_audit")["per_model"], load("fidelity_table")["per_model"]
    body = []
    for model in sorted(audit, key=str.lower):
        a, t = audit[model], table[model]
        rate = lambda k: pct(a[k]["agree"] / a[k]["considered"]) if a[k]["considered"] else "--"
        body.append([model.replace("_", r"\_"), a["reactions"], t["drawn_by_kegg"],
                     a["union_drawn"]["considered"], rate("union_drawn"), pct(t["random"])]
                    + [rate(k + "_drawn") for k, _ in REFERENCES[1:]])
    return body


def primary_pairs():
    p = load("primarypairs")["pooled"]
    n = thousands(p["common_reactions"])
    return tabular("lrr", ["One pair per reaction", "Reactions", r"Agree (\%)"], [
        ["FindPrimaryPairs, most carbon", n, pct(p["common_fpp_top"])],
        ["~~carrier pairs set aside", n, pct(p["fpp_top_no_carrier"])],
        [r"\mytool", n, pct(p["common_metacarto"])]])


# ------------------------------------------------------------------- layout

ARMS = (("metacarto", r"\mytool"),
        ("fcose_bipartite", "(i) network as distributed"),
        ("fcose_cloned", "(ii) carriers cloned"),
        ("fcose_sides", "(iii) side compounds cloned"),
        ("fcose_sides_flow", "(iv) = (iii) + flow"),
        ("fcose_sides_flow_align", "(v) = (iv) + alignment"),
        ("fcose_sides_flow_align_rings", "(vi) = (v), rings free"),
        ("fcose_reduced", "(vii) reduced graph"),
        ("fcose_flow", "(viii) = (vii) + flow"),
        ("fcose_flow_align", "(ix) = (viii) + alignment"),
        ("fcose_sides_tuned", "(iii), repulsion 320\\,000"),
        ("fcose_sides_flow_align_tuned", "(v), repulsion 5\\,120\\,000"))
# Arms run in a folder of their own: name -> (folder, name of the arm there).
ELSEWHERE = {"fcose_sides_tuned": ("fcose_tuned_free", "fcose_sides"),
             "fcose_sides_flow_align_tuned": ("fcose_tuned", "fcose_sides_flow_align")}


def fcose():
    s, rings = load("endtoend_summary"), load("roundness")["summary"]
    for arm, (folder, name) in ELSEWHERE.items():
        rings[arm] = load(folder + "/roundness")["summary"][name]
    room = s["arms"]["metacarto"]["median_map"]["area_per_reaction"]
    body = []
    for arm, label in ARMS:
        a = s["arms"][arm]
        m, p = a["median_map"], a["pooled"]
        wins = "--"
        if arm != "metacarto":
            w = s["paired"][arm]["passing_per_reaction"]
            wins = "%d/%d/%d" % (w["metacarto_better"], w["equal"], w["metacarto_worse"])
        body.append([label, "%.2f" % m["flow_agreement"], "%.2f" % m["straight_continuation"],
                     "%.2f" % m["passing_per_reaction"], "%.2f" % p["passing_crossings"], wins,
                     "%.2f" % p["backbone_passing"],
                     "%.1f" % (m["area_per_reaction"] / room), pct(rings[arm]["round"], 0),
                     a["maps_changing_with_seed"]])
    return tabular("lrrrrrrrrr", ["Layout", "Flow", "Straight", "Cross.\\ (median)",
                                 "Cross.\\ (pooled)", "Fewer/same/more", "Backbone", "Area",
                                 r"Rings round (\%)", "Seed-dep."], body)


def fcose_ink():
    """What touches what, pooled per reaction: everything that favours either side."""
    s = load("endtoend_summary")
    keys = (("compound_overlaps_per_reaction", "Compound on node"),
            ("arrow_overlaps_per_reaction", "Arrow on arrow"),
            ("node_overlaps_per_reaction", "All nodes and bends"),
            ("self_crossings_per_reaction", "Own lines cross"),
            ("lines_together_per_reaction", "Lines together"),
            ("lines_on_metabolites_per_reaction", "Line on metabolite"))
    totals = {}
    for model in s["models"]:
        arms = dict(load("endtoend_" + model)["arms"])
        for arm, (folder, name) in ELSEWHERE.items():
            arms[arm] = load("%s/endtoend_%s" % (folder, model))["arms"][name]
        for arm, rows in arms.items():
            rows = rows["per_map"] if isinstance(rows, dict) else rows
            for row in rows:
                cell = totals.setdefault(arm, {"n": 0})
                cell["n"] += row["reactions"]
                for key, _ in keys:
                    if row.get(key) is not None:
                        cell[key] = cell.get(key, 0) + row[key] * row["reactions"]
    body = [[label] + ["%.3f" % (totals[arm].get(k, 0) / totals[arm]["n"]) for k, _ in keys]
            for arm, label in ARMS]
    return tabular("l" + "r" * len(keys), ["Layout"] + [label for _, label in keys], body)


def components():
    d = load("components")["summary"]
    keys = (("passing_crossings", "Crossings"), ("self_crossings_per_reaction", "Own lines"),
            ("compound_overlaps_per_reaction", "Compound on node"),
            ("lines_on_metabolites_per_reaction", "Line on metab."))
    body = []
    for variant, cell in d.items():
        row = [r"\mytool" if variant == "full" else "~~" + variant]
        for key, _ in keys:
            c = cell[key]
            row += ["%.3f" % c["pooled_per_reaction"],
                    "--" if variant == "full" else "%d/%d" % (c["full_better"], c["full_worse"])]
        body.append(row)
    header = ["Variant"] + [x for _, label in keys for x in (label, "b/w")]
    return tabular("l" + "rr" * len(keys), header, body)


def handdrawn():
    d = load("handdrawn")["summary"]
    body = []
    for key, v in d.items():
        if not isinstance(v, dict) or "hand_median" not in v:
            continue
        body.append([key.replace("_per_reaction", " per reaction").replace("_", " "),
                     "%.2f" % v["hand_median"], "%.2f" % v["metacarto_median"],
                     "%d/%d/%d" % (v["metacarto_better"], v["equal"], v["hand_better"])])
    return tabular("lrrr", ["Measure (median of twelve maps)", "Hand-drawn", r"\mytool",
                            r"\mytool\ better/equal/hand better"], body)


# ----------------------------------------------------------------- settings

def sensitivity():
    d = load("sensitivity_RECON1_iJO1366_iMM904_iYO844")["per_model"]
    body = []
    for i, (model, rows) in enumerate(d.items()):
        if i:
            body.append(None)
        for r in rows:
            body.append([model, r["min"], r["max"], r["maps"], "%.0f" % r["median_map"],
                         "%.1f" % r["label_pt_median"], pct(r["maps_legible"], 0),
                         "%.2f" % r["crossings_per_reaction_median"],
                         "%.2f" % r["flow_agreement_median"], "%.0f" % r["text_collisions"]])
    return tabular("lrrrrrrrrr", ["Model", "Min", "Max", "Maps", "Median map", "Label (pt)",
                                  r"$\geq$4\,pt (\%)", "Line contacts", "Flow", "Text coll."], body)


def constants():
    d = load("constants")
    pooled, body = d["pooled"], []
    for name, _module, _attr, _key, low, high in d["settings"]:
        body.append([name, low, pct(pooled[name + "|low"]["rate"], 2), high,
                     pct(pooled[name + "|high"]["rate"], 2)])
    body.append(None)
    body.append(["default values", "", pct(pooled["default"]["rate"], 2), "", ""])
    return tabular("lrrrr", ["Constant (default)", "Lower", r"Agree (\%)", "Higher",
                             r"Agree (\%)"], body)


def label_size():
    body, models = [], load("labels")["per_model"]
    for lo, hi in ((0, 20), (20, 40), (40, 60), (60, 80), (80, 100), (100, 121)):
        size, small = [], []
        for m in models.values():
            for r in m["per_map"].values():
                if lo < r["reactions"] <= hi:
                    size.append(r["label_pt"])
                    small.append(r["smallest_label_pt"])
        if size:
            body.append(["%d--%d" % (lo + 1, min(hi, 120)), len(size),
                         "%.1f" % statistics.median(size), "%.1f" % statistics.median(small),
                         pct(sum(s >= 5 for s in size) / len(size), 0)])
    return tabular("rrrrr", ["Reactions", "Maps", "Label (pt)", "Smallest (pt)",
                             r"$\geq$5\,pt (\%)"], body)


def packing():
    body = []
    for model, d in load("packing")["per_model"].items():
        row = [model.replace("_", r"\_"), "%d / %d" % (d["pathways"], d["regions"])]
        for arm in ("polyomino", "flow-aware", "metacarto"):
            a = d["arms"][arm]
            cohesion = a["region_cohesion"] if d["regions"] < d["pathways"] else None
            row.append("%.2f / %s / %.2f" % (
                a["blank_share"],
                "--" if cohesion is None else "%.2f" % cohesion,
                a["link_ratio"]))
        body.append(row)
    return tabular("lrrrr", ["Model", "Pathways / classes", "Polyomino", "Single pass", "Canvas"],
                   body)


def nonbigg():
    body = []
    for model, d in load("nonbigg")["per_model"].items():
        k = d["kegg"]
        body.append([model, thousands(d["input"]["reactions"]), d["maps"],
                     pct(d["coverage"]), d["text_collisions"], d["node_on_node_unrelated"],
                     "%.2f" % d["crossings_per_reaction_median"], k["considered"] or "--",
                     pct(k["rate"]) if k["considered"] else "--",
                     pct(k["rate_reachable"]) if k["reachable"] else "--",
                     "%d/%d" % (d["canonical_cycles_drawn_round"], len(d["canonical_cycles"]))])
    return tabular("lrrrrrrrrrr", ["Model", "Reactions", "Maps", r"Drawn (\%)", "Text coll.",
                                   "Nodes", "Contacts", "Scored", r"Agree (\%)",
                                   r"Where possible (\%)", "Cycles round"], body)


# `tca_absent` names a step by the intermediate it starts from.
TCA_STEPS = {"oaa": "oxaloacetate to citrate", "cit": "citrate to isocitrate",
             "icit": "isocitrate to 2-oxoglutarate", "akg": "2-oxoglutarate to succinyl-CoA",
             "succoa": "succinyl-CoA to succinate", "succ": "succinate to fumarate",
             "fum": "fumarate to malate", "mal__L": "malate to oxaloacetate"}


def tca():
    body = [[m.replace("_", r"\_"), "; ".join(TCA_STEPS[s] for s in d["steps_missing"])]
            for m, d in sorted(load("tca_absent")["per_model"].items()) if d["steps_missing"]]
    return tabular("lp{110mm}", ["Model", "Steps the model lacks"], body)


# --------------------------------------------------------------- in the text

def numbers():
    occ, cen = load("occlusion")["summary"], load("census")["summary"]
    audit = load("pair_audit")["pooled"]
    fid = load("fidelity_table")["pooled"]
    end = load("endtoend_summary")
    fpp, esc = load("primarypairs")["pooled"], load("escherpairs")["pooled"]
    ref, dirc = load("kegg_reference"), load("direction_check")["pooled"]
    lab, scale = load("labels")["pooled"], load("scaling")["models"]
    ours, best = end["arms"]["metacarto"], end["arms"]["fcose_sides_flow_align"]
    tuned = end["arms"]["fcose_sides_flow_align_tuned"]
    held = load("holdout/endtoend_summary")["arms"]
    viewer = load("stock_viewer")
    drawn = audit["union_drawn"]
    r3 = scale.get("Recon3D")
    out = {
        "nModels": occ["models"], "nMaps": thousands(occ["maps"]),
        "nReactions": thousands(occ["reactions"]), "nDrawn": thousands(occ["reactions_on_a_map"]),
        "nTextClean": thousands(occ["maps_with_no_text_collision"]),
        "nTextCollisions": occ["text_on_text"] + occ["text_on_node"] + occ["text_on_line"],
        "nNodesUnrelated": thousands(occ["nodes_unrelated"]),
        "kScored": thousands(drawn["considered"]), "kCoverage": pct(fid["scored_share"]),
        "kAgree": pct(drawn["rate"]), "kMedian": pct(drawn["per_model_median"]),
        "kMin": pct(drawn["per_model_min"]), "kMax": pct(drawn["per_model_max"]),
        "kRandom": pct(fid["random"]), "kDefault": pct(audit["union_escher_rule"]["rate"]),
        "kStrictMin": pct(min(audit[k + "_drawn"]["rate"] for k, _ in REFERENCES)),
        "kOnePair": pct(ref["share_one_pair"]), "kOnePairN": thousands(ref["drawn_as_one_pair"]),
        "kDrawnN": thousands(ref["reactions_drawn"]),
        "eReactions": thousands(esc["reactions_drawn_with_a_pair"]),
        "eAgree": pct(esc["rates"]["metacarto"]["rate"]),
        "eDefault": pct(esc["rates"]["escher_rule"]["rate"]),
        "fppTop": pct(fpp["common_fpp_top"]), "fppNoCarrier": pct(fpp["fpp_top_no_carrier"]),
        "fppOurs": pct(fpp["common_metacarto"]), "fppModels": fpp["models"],
        "fppPairs": "%.1f" % fpp["fpp_all"]["pairs_per_reaction"],
        "fMaps": end["maps"], "fReactions": thousands(end["reactions"]),
        "fOursMedian": "%.2f" % ours["median_map"]["passing_per_reaction"],
        "fTheirsMedian": "%.2f" % best["median_map"]["passing_per_reaction"],
        "fOursPooled": "%.2f" % ours["pooled"]["passing_crossings"],
        "fTheirsPooled": "%.2f" % best["pooled"]["passing_crossings"],
        "fTunedMedian": "%.2f" % tuned["median_map"]["passing_per_reaction"],
        "fTunedPooled": "%.2f" % tuned["pooled"]["passing_crossings"],
        "fTunedArea": "%.1f" % (tuned["median_map"]["area_per_reaction"]
                                / ours["median_map"]["area_per_reaction"]),
        "hOursPooled": "%.2f" % held["metacarto"]["pooled"]["passing_crossings"],
        "hTheirsPooled": "%.2f" % held["fcose_sides_flow_align"]["pooled"]["passing_crossings"],
        "hTunedPooled": "%.2f" % held["fcose_sides_flow_align_tuned"]["pooled"]["passing_crossings"],
        "sStockClean": viewer["stock_escher"]["clean_maps"],
        "sStockPlacedClean": thousands(viewer["placed_for_stock_escher"]["clean_maps"]),
        "fRawMedian": "%.2f" % end["arms"]["fcose_bipartite"]["median_map"]["passing_per_reaction"],
        "dFlux": pct(cen["by_flux"]), "dFluxOnly": pct(cen["by_flux_reversible"]),
        "dBounds": pct(cen["by_irreversibility"]), "dCarried": pct(cen["carried_along"]),
        "dIrrev": pct(dirc["agree_model_irreversible"] / dirc["checked_model_irreversible"]),
        "dRev": pct(dirc["agree_model_reversible"] / dirc["checked_model_reversible"]),
        "cMaps": cen["maps_with_a_cycle"], "cCycles": cen["cycles"], "cRings": cen["rings"],
        "cTca": cen["models_with_canonical_cycle_drawn_round"]["citric acid cycle"],
        "lMedian": "%.1f" % lab["label_pt_median"], "lFive": pct(lab["maps_at_5pt"]),
        "lShrunk": pct(lab["labels_shrunk_share"]),
    }
    if r3:
        out["rMaps"] = r3["maps"]
        out["rMinutes"] = "%.0f" % ((r3["load_s"] + r3["decompose_s"] + r3["draw_total_s"]) / 60)
    return "% Generated by scripts/revision_tables.py; do not edit.\n" + "".join(
        "\\newcommand{\\%s}{%s}\n" % (k, v) for k, v in out.items())


def fidelity_per_model():
    head = ["Model", "Reactions", "In KEGG", "Scored", r"Agree", "Random", "One-reaction",
            "Majority", "Every map", "One-to-one"]
    lines = [r"\begin{longtable}{@{}lrrrrrrrrr@{}}\toprule", " & ".join(head) + r" \\ \midrule",
             r"\endhead"]
    lines += [" & ".join(map(str, row)) + r" \\" for row in fidelity_models()]
    return "\n".join(lines + [r"\bottomrule", r"\end{longtable}"]) + "\n"


BUILDERS = {
    "fidelity": fidelity, "fidelity_per_model": fidelity_per_model,
    "primary_pairs": primary_pairs, "fcose": fcose, "fcose_ink": fcose_ink,
    "components": components, "handdrawn": handdrawn, "sensitivity": sensitivity,
    "constants": constants, "label_size": label_size, "packing": packing,
    "nonbigg": nonbigg, "tca_absent": tca, "numbers": numbers,
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--only")
    args = parser.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    failed = 0
    for name, build in BUILDERS.items():
        if args.only and name not in args.only.split(","):
            continue
        try:
            text = build()
        except (KeyError, FileNotFoundError, TypeError, ZeroDivisionError) as exc:
            print("%-20s NOT BUILT: %s %s" % (name, type(exc).__name__, exc))
            failed += 1
            continue
        with open(os.path.join(args.out, name + ".tex"), "w", encoding="utf-8",
                  newline="\n") as handle:
            handle.write(text)
        print("%-20s written" % name)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
