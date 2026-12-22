"""Text collisions of the maps as Escher draws them when it is not this project's fork.

The maps carry short names and per-label sizes (`label_text`, `font_size_base`).
Escher as distributed reads neither and writes the full BiGG id at a fixed size,
so a map whose labels were placed for the one is not automatically clean in the
other. This scores one folder of maps both ways, and with `--placed` a second
folder laid out by `layout_v2.py --stock-labels`, whose labels were placed for it.

    python -m src.bench.stock_viewer --root data/v2_maps_rev3 --placed data/v2_maps_stock
"""
import argparse
import glob
import json
import os

from src.layout import metrics, render

KEYS = ("label_overlaps", "label_on_node", "label_on_edge")


def score(root, stock):
    total, maps, clean, reactions, shrunk = dict.fromkeys(KEYS, 0), 0, 0, 0, 0
    for path in sorted(glob.glob(os.path.join(root, "*", "*.json"))):
        with open(path, encoding="utf-8") as handle:
            raw = json.load(handle)
        if not isinstance(raw, list) or len(raw) != 2 or "nodes" not in raw[1]:
            continue
        # The anchor in the file is the baseline whatever the size, so the text
        # is changed before the anchor is taken back to the centre line.
        escher_map = render.from_viewer(render.as_stock(raw) if stock else raw)
        values = metrics.score(escher_map)
        hits = {k: values[k] for k in KEYS}
        maps += 1
        clean += not any(hits.values())
        reactions += len(raw[1]["reactions"])
        shrunk += values["label_shrunk"]
        for key in KEYS:
            total[key] += hits[key]
    return {**total, "maps": maps, "clean_maps": clean, "reactions": reactions,
            "per_reaction": sum(total.values()) / max(reactions, 1), "shrunk": shrunk}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=os.path.join("data", "v2_maps_rev3"))
    parser.add_argument("--placed", help="maps written with --stock-labels")
    parser.add_argument("--out", default=os.path.join("benchmarks", "results", "stock_viewer.json"))
    args = parser.parse_args(argv)
    result = {"root": args.root,
              "fork_viewer": score(args.root, stock=False),
              "stock_escher": score(args.root, stock=True)}
    if args.placed:
        result["placed_for_stock_escher"] = score(args.placed, stock=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=1)
    for key, value in result.items():
        print(key, value)


if __name__ == "__main__":
    main()
