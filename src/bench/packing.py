"""The canvas against polyomino packing: the same shapes, placed two ways.

    python -m src.bench.packing --models e_coli_core,iJO1366

Freivalds, Dogrusoz and Kikusts (Graph Drawing 2001) pack the disconnected
components of a graph as polyominoes: each component is rasterised to the grid
cells it covers, the polyominoes are taken largest first, and each goes to the
free position nearest the centre under max(|x|, |y| * aspect). MetaCarto's
whole-model canvas is of that family -- pathway drawings rasterised to their
ink, collisions decided on the grid -- so the comparison that isolates what it
adds is one that keeps the shapes and changes only where they go.

Every arm packs the same pathway drawings with the same clearance:

  polyomino    Freivalds' rule as published. Position depends on geometry only.
  flow-aware   MetaCarto's placement rule on its own: one pass, each pathway
               pulled towards the rest of its region and towards the pathways
               it exchanges metabolites with. No membrane, no compaction, no
               variants.
  metacarto    the canvas as shipped: transport and exchange laid as a
               membrane, the result compacted, several packings tried.

Measured on each:

  blank            share of the page that is empty, and the largest empty
                   rectangle (`metrics.blank_space`)
  region cohesion  for each metabolite, whether the nearest metabolite of
                   another pathway belongs to the same superclass
  link ratio       distance between pathways that exchange metabolites over
                   the distance between any two; below 1 when related pathways
                   sit together
  overlaps         pathways drawn on one another (must be 0)
"""

import argparse
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

import numpy as np                                                # noqa: E402

from src.layout import canvas, metrics, render, taxonomy          # noqa: E402
from src.layout.compose import build_meta_graph                   # noqa: E402
from src.layout.compound import compute_cofactor_scores           # noqa: E402
from src.layout.decompose import clusters, load_kegg_mapping      # noqa: E402
from src.layout.engine import layout_reactions                    # noqa: E402


def polyomino_canvas(tiles, labels, map_name, author, aspect=canvas.CANVAS_ASPECT):
    """Freivalds et al.'s placement of MetaCarto's pathway shapes."""
    tiles = [(name, m) for name, m in tiles if m and m[1]["nodes"]]
    drawings = {name: canvas._arrangements(name, tile) for name, tile in tiles}
    packer = canvas.Packer(canvas.PATHWAY_GAP, aspect)
    state = canvas._Placement(packer, drawings, {})
    packer.new_group()
    size = {name: int(drawings[name]["options"][0]["inner"].sum()) for name in drawings}
    first = None
    for name in sorted(drawings, key=lambda n: (-size[n], n)):
        mask = drawings[name]["options"][0]["mask"]
        packer.reserve([mask])
        if first is None:
            _, r, c = packer.evaluate(mask)
            first = (name, mask)
        else:
            # After `reserve`: padding the grid moves every coordinate.
            centre = packer.centre_of(*first)

            def terms(pr, pc, box, contact, centre=centre):
                ir0, ir1, ic0, ic1 = box
                return np.maximum(np.abs(pc + (ic0 + ic1) / 2.0 - centre[1]) / aspect,
                                  np.abs(pr + (ir0 + ir1) / 2.0 - centre[0]))
            _, r, c = packer.evaluate(mask, terms=terms)
        packer.commit(name, mask, r, c)
        state.chosen[name] = 0
    index_of = {name: i for i, (name, _) in enumerate(tiles)}
    return canvas._assemble(tiles, drawings, packer, state, {}, labels, index_of,
                            dict(tiles), map_name, author, "")


def measure(sheet, labels, meta, names):
    blank = metrics.blank_space(sheet)
    order = canvas.organisation(sheet, labels, meta, names)
    body = sheet[1]
    return {"blank_share": blank["blank_share"],
            "largest_blank_rect_share": blank["largest_blank_rect_share"],
            "region_cohesion": order["region_cohesion"], "link_ratio": order["link_ratio"],
            "pathway_overlaps": canvas.cross_overlaps(sheet),
            "width": body["canvas"]["width"], "height": body["canvas"]["height"]}


def run(path, max_cluster):
    import layout_v2
    model = layout_v2.load_model(path)
    scores = compute_cofactor_scores(model)
    groups = clusters(model, scores, max_size=max_cluster)
    groups = layout_v2.merge_by_function(groups, max_size=max_cluster)
    mapping = load_kegg_mapping()
    tiles = []
    for name in sorted(groups):
        result = layout_reactions(model, groups[name], name, author=layout_v2.AUTHOR)
        if result is not None:
            render.annotate_pathways(result.escher_map, [(name, groups[name])])
            tiles.append((name, result.escher_map))
    labels = {name: taxonomy.classify(name, groups[name], mapping) for name, _ in tiles}
    meta = build_meta_graph(groups, scores)
    names = [name for name, _ in tiles]
    title = layout_v2.model_stem(path)

    arms = {}
    for arm, build in (
        ("polyomino", lambda: polyomino_canvas(tiles, labels, title, layout_v2.AUTHOR)),
        ("flow-aware", lambda: canvas.compose_canvas(
            tiles, labels, meta, title, author=layout_v2.AUTHOR, membrane=False, compact=False,
            variants=[(canvas.CANVAS_ASPECT, 0, 0, False, None)])),
        ("metacarto", lambda: canvas.compose_canvas(tiles, labels, meta, title,
                                                    author=layout_v2.AUTHOR)),
    ):
        started = time.perf_counter()
        sheet = build()
        arms[arm] = dict(measure(sheet, labels, meta, names),
                         seconds=time.perf_counter() - started)
    return {"reactions": len(model.reactions), "pathways": len(tiles),
            "regions": len(set(labels.values())), "arms": arms}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", default="e_coli_core")
    parser.add_argument("--max-cluster", type=int, default=120)
    parser.add_argument("--out", default=os.path.join("benchmarks", "results"))
    args = parser.parse_args(argv)

    import layout_v2
    rows = {}
    for model_id in [m for m in args.models.split(",") if m]:
        path = model_id
        if not os.path.exists(path):
            found = [os.path.join(layout_v2.MODEL_DIR, model_id + ext)
                     for ext in layout_v2.MODEL_EXTENSIONS]
            path = next(p for p in found if os.path.exists(p))
        row = run(path, args.max_cluster)
        rows[model_id] = row
        print("%s: %d reactions, %d pathways in %d regions"
              % (model_id, row["reactions"], row["pathways"], row["regions"]))
        for arm, v in row["arms"].items():
            print("  %-11s blank %.3f  largest empty rectangle %.3f | region cohesion %.3f  "
                  "link ratio %.3f | overlaps %d | %.0f s"
                  % (arm, v["blank_share"], v["largest_blank_rect_share"], v["region_cohesion"],
                     v["link_ratio"], v["pathway_overlaps"], v["seconds"]), flush=True)

    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                      stderr=subprocess.DEVNULL).decode().strip()
    except Exception:                                             # noqa: BLE001
        sha = "unknown"
    os.makedirs(args.out, exist_ok=True)
    target = os.path.join(args.out, "packing.json")
    with open(target, "w", encoding="utf-8") as handle:
        json.dump({"commit": sha, "max_cluster": args.max_cluster, "per_model": rows},
                  handle, indent=1)
    print("wrote %s (commit %s)" % (target, sha))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
