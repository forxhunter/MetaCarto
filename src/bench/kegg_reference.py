"""What the KEGG reference is: how many reactions it draws, how, and how big its maps are.

    python -m src.bench.kegg_reference

Two figures the manuscript quotes come from here and nowhere else.

  one pair    of the reactions KEGG draws, the share drawn as a single
              substrate-product connection -- what "a pathway map usually
              emphasises one relationship" amounts to when counted
  map size    reactions on a curated pathway map, which is where the size of a
              MetaCarto map (6 to 60 reactions before merging) is taken from.
              A pathway number is counted once, at its largest organism
              instance; KEGG's global and overview maps (011xx, 012xx) are not
              pathway maps and are left out.
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
import xml.etree.ElementTree as ET

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

from src.bench import correctness                                 # noqa: E402


def map_sizes(directory):
    sizes, files = {}, 0
    for name in sorted(os.listdir(directory)):
        if not name.endswith(".xml"):
            continue
        try:
            root = ET.parse(os.path.join(directory, name)).getroot()
        except ET.ParseError:
            continue
        files += 1
        number = name[-9:-4]
        if number[:3] in ("011", "012"):
            continue
        count = len({r.get("name") for r in root.findall("reaction")})
        if count:
            sizes[number] = max(sizes.get(number, 0), count)
    return files, sorted(sizes.values())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--kegg", default=os.path.join("data", "kegg"))
    parser.add_argument("--out", default=os.path.join("benchmarks", "results"))
    args = parser.parse_args(argv)

    drawn = correctness.kegg_drawn_pairs(args.kegg)
    one = sum(1 for pairs in drawn.values() if len(pairs) == 1)
    files, sizes = map_sizes(args.kegg)

    def quantile(p):
        return sizes[min(len(sizes) - 1, int(p * len(sizes)))]

    out = {
        "kgml_files": files, "reactions_drawn": len(drawn), "drawn_as_one_pair": one,
        "share_one_pair": one / max(len(drawn), 1),
        "pathway_maps": len(sizes),
        "reactions_per_map": {"min": sizes[0], "p10": quantile(0.10), "p25": quantile(0.25),
                              "median": statistics.median(sizes), "p75": quantile(0.75),
                              "p90": quantile(0.90), "max": sizes[-1]},
        "maps_with_at_most_60": sum(1 for s in sizes if s <= 60) / len(sizes),
        "maps_with_6_to_60": sum(1 for s in sizes if 6 <= s <= 60) / len(sizes),
        "maps_with_at_most_120": sum(1 for s in sizes if s <= 120) / len(sizes),
    }
    print("%d KGML files; %d reactions drawn, %d of them (%.1f%%) as one pair"
          % (files, len(drawn), one, 100.0 * out["share_one_pair"]))
    print("%d pathway maps; reactions per map: %s" % (len(sizes), out["reactions_per_map"]))
    print("maps with at most 60 reactions %.1f%%, 6 to 60 %.1f%%, at most 120 %.1f%%"
          % (100 * out["maps_with_at_most_60"], 100 * out["maps_with_6_to_60"],
             100 * out["maps_with_at_most_120"]))
    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                      stderr=subprocess.DEVNULL).decode().strip()
    except Exception:                                             # noqa: BLE001
        sha = "unknown"
    os.makedirs(args.out, exist_ok=True)
    target = os.path.join(args.out, "kegg_reference.json")
    with open(target, "w", encoding="utf-8") as handle:
        json.dump(dict(out, commit=sha), handle, indent=1)
    print("wrote %s" % target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
