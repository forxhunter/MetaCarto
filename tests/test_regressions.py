"""Tests for bugs that actually happened.

Every case here shipped at some point. They are written against the specific
failure, not against a general notion of correctness, because a general test
would not have caught any of them.
"""

import json
import math
import re
import os

import pytest


# --------------------------------------------------------------------------
# Main-pair selection. Shipped wrong: PDH drew nad_c -> nadh_c and ACS drew
# coa_c -> accoa_c, because NEVER_PRIMARY was defined in compound.py and only
# ever read by render.py, while the tier came from a connectivity percentile
# that saturates -- pyruvate and acetyl-CoA both score 1.000, same as NAD.
# --------------------------------------------------------------------------

def _main_pairs(model, reactions):
    from src.layout.compound import build_compound_graph
    cgraph = build_compound_graph(model, reactions)
    out = {}
    for u, v, data in cgraph.D.edges(data=True):
        for rid in data.get("rxns", ()):
            out.setdefault(rid, (u, v))
    return out


def test_pdh_draws_the_carbon_backbone_not_the_cofactor_pair(core_model):
    pairs = _main_pairs(core_model, list(core_model.reactions))
    assert pairs.get("PDH") == ("pyr_c", "accoa_c"), (
        "pyruvate dehydrogenase must be drawn pyruvate -> acetyl-CoA. It "
        "shipped as nad_c -> nadh_c."
    )


def test_carrier_loses_even_when_every_cofactor_score_saturates(core_model):
    """The actual invariant behind the PDH bug, testable on a small model.

    `compute_cofactor_scores` is a connectivity percentile, and it only
    saturates at genome scale: in iJO1366 pyruvate, acetyl-CoA and NAD all
    score 1.000, while in e_coli_core pyruvate scores 0.222 and acetyl-CoA
    0.000. So the bug cannot be reproduced on the small model at all -- a
    suite that only drew e_coli_core passed with the fix reverted, which is
    how this test came to exist.

    Feeding saturated scores directly reproduces the genome-scale condition
    without loading a genome-scale model: every participant at the top
    percentile, so the score tier carries no information and only the curated
    list can separate the carrier pair from the carbon backbone.
    """
    from src.layout.compound import _candidate_pairs
    from src.layout.formula import parse_formula

    rxn = core_model.reactions.get_by_id("PDH")
    formulas = {m.id: parse_formula(m.formula) for m in core_model.metabolites}
    saturated = {m.id: 1.0 for m in rxn.metabolites}
    degrees = {m.id: 100 for m in rxn.metabolites}

    ranked = _candidate_pairs(rxn, formulas, saturated, degrees)
    assert ranked, "no candidate pairs for PDH"
    substrate, product, _score = ranked[0]
    assert (substrate, product) == ("pyr_c", "accoa_c"), (
        "with every cofactor score saturated the carrier pair nad_c -> nadh_c "
        "wins on raw shared chemistry unless NEVER_PRIMARY tiers above it; "
        "got %s -> %s" % (substrate, product))


def test_citrate_synthase_draws_a_pair_kegg_also_draws(core_model):
    """Citrate synthase must produce citrate from one of its real substrates.

    layout_algorithm.md says the backbone-effect re-scoring resolves the
    accoa/oaa near-tie in favour of oaa. That is model-dependent and not what
    happens here: iJO1366 gives oaa_c -> cit_c, e_coli_core gives
    accoa_c -> cit_c. Neither is wrong -- KEGG's own drawing of R00351
    contains both pairs -- but the documentation overstates how determined
    that choice is, so this asserts what is actually required.
    """
    pairs = _main_pairs(core_model, list(core_model.reactions))
    assert pairs.get("CS") in {("oaa_c", "cit_c"), ("accoa_c", "cit_c")}


def test_carriers_are_only_a_backbone_when_nothing_else_is_available(core_model):
    """A carrier pair is allowed only when every participant is a carrier.

    That is the documented fallback -- H2O_e -> H2O_c transport, ion exchange,
    ATPM -- and it is correct. What must never happen is choosing a carrier
    pair while a non-carrier substrate or product was available, which is the
    PDH failure.
    """
    from src.layout.compound import NEVER_PRIMARY, strip_compartment
    pairs = _main_pairs(core_model, list(core_model.reactions))
    by_id = {r.id: r for r in core_model.reactions}

    avoidable = []
    for rid, (a, b) in pairs.items():
        if strip_compartment(a) not in NEVER_PRIMARY:
            continue
        if strip_compartment(b) not in NEVER_PRIMARY:
            continue
        rxn = by_id.get(rid)
        if rxn is None:
            continue
        others = [m.id for m in rxn.metabolites
                  if strip_compartment(m.id) not in NEVER_PRIMARY]
        if others:
            avoidable.append((rid, a, b, others[:3]))
    assert not avoidable, (
        "carrier backbone chosen while non-carriers were available: %s"
        % avoidable[:5])


def test_the_tiering_ablation_actually_disables_tiering(core_model):
    """An ablation that measures nothing must not report that as "no effect".

    `no_cofactor_tiering` patched `_COFACTOR_CUTOFF`, which stopped being read
    when the tier moved to NEVER_PRIMARY membership. The patch was therefore a
    no-op, and the ablation reported agreement with KEGG identical to the full
    method -- to the reaction, on iJO1366 and iYO844 -- which reads as "the
    carrier constraint is worth nothing". Corrected, it is worth 3.9-6.3
    points. Every variant has to be shown to bite before its number means
    anything.
    """
    from src.bench import ablate
    from src.layout.compound import _candidate_pairs
    from src.layout.formula import parse_formula

    rxn = core_model.reactions.get_by_id("PDH")
    formulas = {m.id: parse_formula(m.formula) for m in core_model.metabolites}
    saturated = {m.id: 1.0 for m in rxn.metabolites}
    degrees = {m.id: 100 for m in rxn.metabolites}

    def chosen():
        s, p, _ = _candidate_pairs(rxn, formulas, saturated, degrees)[0]
        return s, p

    assert chosen() == ("pyr_c", "accoa_c")
    with ablate.no_cofactor_tiering():
        assert chosen() == ("nad_c", "nadh_c"), (
            "no_cofactor_tiering left the carrier constraint in force, so the "
            "ablation measures nothing")
    assert chosen() == ("pyr_c", "accoa_c"), "patch was not undone"


# --------------------------------------------------------------------------
# Escher schema. v1 emitted node_type "reaction", null b1/b2 and a hardcoded
# coefficient of 1; Escher will not render any of that.
# --------------------------------------------------------------------------

LEGAL_NODE_TYPES = {"metabolite", "multimarker", "midmarker"}


def test_only_the_three_legal_node_types(core_map):
    kinds = {n["node_type"] for n in core_map[1]["nodes"].values()}
    assert kinds <= LEGAL_NODE_TYPES, "illegal node types: %s" % (
        kinds - LEGAL_NODE_TYPES)


def test_every_segment_endpoint_exists(core_map):
    nodes = core_map[1]["nodes"]
    for rid, reaction in core_map[1]["reactions"].items():
        for sid, seg in reaction["segments"].items():
            assert seg["from_node_id"] in nodes, (rid, sid)
            assert seg["to_node_id"] in nodes, (rid, sid)


def test_stoichiometry_is_signed(core_map):
    # Direction is derived from the sign, so unsigned coefficients silently
    # lose every arrowhead.
    signs = set()
    for reaction in core_map[1]["reactions"].values():
        for met in reaction.get("metabolites", []):
            signs.add(met["coefficient"] < 0)
    assert signs == {True, False}, (
        "expected both consumed and produced metabolites; v1 hardcoded every "
        "coefficient to 1 and lost direction entirely")


def test_reactions_carry_a_midmarker(core_map):
    nodes = core_map[1]["nodes"]
    for rid, reaction in core_map[1]["reactions"].items():
        kinds = set()
        for seg in reaction["segments"].values():
            kinds.add(nodes[seg["from_node_id"]]["node_type"])
            kinds.add(nodes[seg["to_node_id"]]["node_type"])
        assert "midmarker" in kinds, "reaction %s has no midmarker" % rid


# --------------------------------------------------------------------------
# Geometry. Node overlap regressed repeatedly: the Brandes-Koepf balancing
# step takes a per-node median over four runs, which is not a convex
# combination, and the renderer then adds cofactor stubs the layout never saw.
# --------------------------------------------------------------------------

def test_primary_metabolites_do_not_overlap(core_map):
    import math
    nodes = [n for n in core_map[1]["nodes"].values()
             if n["node_type"] == "metabolite" and n.get("node_is_primary", True)]
    worst = None
    for i, a in enumerate(nodes):
        for b in nodes[i + 1:]:
            gap = math.hypot(a["x"] - b["x"], a["y"] - b["y"]) - 60.0
            if worst is None or gap < worst[0]:
                worst = (gap, a.get("bigg_id"), b.get("bigg_id"))
    assert worst is None or worst[0] >= 0, "overlapping primaries: %s" % (worst,)


# --------------------------------------------------------------------------
# Determinism. The method's claim is that it is constructive, not annealed:
# the same model must always give the same map.
# --------------------------------------------------------------------------

def test_layout_is_deterministic(core_model, core_clusters):
    from src.layout.engine import layout_reactions
    name = sorted(core_clusters)[0]
    first = layout_reactions(core_model, core_clusters[name], name)
    second = layout_reactions(core_model, core_clusters[name], name)
    assert json.dumps(first.escher_map, sort_keys=True) == \
           json.dumps(second.escher_map, sort_keys=True)


def test_node_numbering_does_not_depend_on_dict_order(core_model, core_clusters):
    """Determinism has to survive leaving the process, not just the call.

    Node ids come from a counter, so they follow the order metabolites are
    added, and that order used to be `pos`'s -- which inherits from the layered
    pass and passes through a set upstream, so it varied with PYTHONHASHSEED.
    Two runs of `layout_v2.py` in separate processes produced maps that were
    geometrically identical and byte-different, while the in-process test above
    passed. Feeding the same positions in a different order reproduces that
    without spawning an interpreter.
    """
    from src.layout.engine import layout_reactions
    from src.layout.render import build_escher_map

    name = sorted(core_clusters)[0]
    result = layout_reactions(core_model, core_clusters[name], name, render=False)
    assert result is not None and len(result.pos) > 2

    forward = build_escher_map(result.cgraph, dict(result.pos), name)
    reversed_pos = dict(reversed(list(result.pos.items())))
    backward = build_escher_map(result.cgraph, reversed_pos, name)

    assert json.dumps(forward, sort_keys=True) == \
           json.dumps(backward, sort_keys=True), (
        "node numbering follows the order positions arrive in, so the emitted "
        "JSON is not reproducible across processes")


# --------------------------------------------------------------------------
# Rings. find_rings runs after orientation, and the acyclic orientation used
# when there is no flux removes every cycle first -- so --no-fba silently
# turned ring drawing off. Pinned so that coupling cannot change unnoticed.
# --------------------------------------------------------------------------

def test_tca_cycle_is_drawn_as_a_circle(core_model, core_clusters):
    import math
    import statistics
    from src.layout.engine import layout_reactions

    for name in sorted(core_clusters):
        result = layout_reactions(core_model, core_clusters[name], name,
                                  use_fba=True, render=False)
        if result is None:
            continue
        # The rings the layout drew. Re-detecting here without the canonical
        # preference measured the glyoxylate-shunt cycle, a chord of the drawn
        # TCA ring, rather than the ring itself.
        for ring in result.rings:
            points = [result.pos[m] for m in ring if m in result.pos]
            if len(points) < 3:
                continue
            cx = sum(p[0] for p in points) / len(points)
            cy = sum(p[1] for p in points) / len(points)
            radii = [math.hypot(x - cx, y - cy) for x, y in points]
            cv = statistics.pstdev(radii) / (sum(radii) / len(radii))
            assert cv < 0.10, (
                "cycle in %s drawn with radial CV %.3f, i.e. not round" %
                (name, cv))
            return
    pytest.skip("no cycle detected in e_coli_core; nothing to assert")


@pytest.mark.parametrize("use_fba", [True, False])
def test_tca_ring_is_the_whole_cycle_whatever_the_flux(core_model, use_fba):
    """The drawn ring is the textbook TCA cycle, not the glyoxylate shunt.

    Ring detection used to take directed cycles of the flux-oriented graph.
    Recon3D's pFBA runs aconitase backwards, which broke the cycle and drew
    the TCA cycle as a column; without FBA no ring was drawn at all; and in
    e_coli_core the shorter shunt ring won, leaving 2-oxoglutarate and
    succinyl-CoA on a long detour.
    """
    from src.layout.engine import layout_reactions

    result = layout_reactions(core_model, list(core_model.reactions), "core",
                              use_fba=use_fba, render=False)
    tca = {"oaa_c", "cit_c", "icit_c", "akg_c", "succoa_c", "succ_c", "fum_c", "mal__L_c"}
    assert any(tca <= set(ring) for ring in result.rings), result.rings
    cs = result.cgraph.reactions["CS"]
    assert (cs.main_sub, cs.main_prod) == ("oaa_c", "cit_c"), (
        "citrate synthase is drawn on the ring, with acetyl-CoA joining it")


def test_tca_ring_survives_reductive_flux(core_model):
    """A reversible step running against the cycle does not open the ring."""
    from src.layout import direction
    from src.layout.engine import layout_reactions

    fluxes = dict(direction.flux_directions(core_model))
    fluxes["ACONTa"] = fluxes["ACONTb"] = fluxes["ICDHyr"] = -1
    direction._flux_cache[id(core_model)] = fluxes
    try:
        result = layout_reactions(core_model, list(core_model.reactions), "core",
                                  render=False)
    finally:
        direction._flux_cache.pop(id(core_model), None)
    assert any({"cit_c", "icit_c", "akg_c"} <= set(ring) for ring in result.rings)


def test_proton_transport_is_drawn():
    """H+ -> H+ shares no skeleton, which used to drop the reaction entirely."""
    cobra = pytest.importorskip("cobra")
    from src.layout.engine import layout_reactions

    model = cobra.Model("protons")
    h = {c: cobra.Metabolite("h_" + c, formula="H", charge=1, compartment=c)
         for c in "ecm"}
    for rid, a, b in (("Hct", "e", "c"), ("Hmt", "e", "m")):
        r = cobra.Reaction(rid, lower_bound=-1000, upper_bound=1000)
        r.add_metabolites({h[a]: -1, h[b]: 1})
        model.add_reactions([r])
    result = layout_reactions(model, list(model.reactions), "protons", use_fba=False)
    drawn = {r["bigg_id"] for r in result.escher_map[1]["reactions"].values()}
    assert drawn == {"Hct", "Hmt"}


# --------------------------------------------------------------------------
# Publishing. prepare_repo.py used to overwrite the hand-written README with a
# four-line stub on every sync.
# --------------------------------------------------------------------------

def test_prepare_repo_does_not_generate_a_readme():
    source = open(os.path.join("scripts", "prepare_repo.py"),
                  encoding="utf-8").read()
    assert "README" not in source.split('"""')[2] or "left untouched" in source
    assert 'write("# Escher Maps' not in source


# --------------------------------------------------------------------------
# Naming the published maps. A third of the collection shipped as "Other
# metabolism (N)" and nearly every split map as "<superclass> (N)".
# --------------------------------------------------------------------------

class _Met:
    def __init__(self, mid, name="", formula="C6H12O6"):
        self.id, self.name, self.formula = mid, name or mid, formula

    def __hash__(self):
        return hash(self.id)

    def __eq__(self, other):
        return self.id == other.id


class _Rxn:
    def __init__(self, rid, consumed, produced, subsystem="", name=""):
        self.id, self.subsystem, self.name = rid, subsystem, name or rid
        self.annotation = {}
        self.metabolites = {_Met(m): -1.0 for m in consumed}
        self.metabolites.update({_Met(m): 1.0 for m in produced})


def test_bigg_models_are_fetched_with_their_subsystems():
    """BiGG's SBML export drops `subsystem`; its JSON export keeps it. Built
    from SBML, every model but e_coli_core looked unannotated."""
    source = open(os.path.join("scripts", "fetch_bigg.py"), encoding="utf-8").read()
    assert 'default="json"' in source


def test_subsystem_strings_are_cleaned_into_captions():
    from src.layout.decompose import clean_subsystem
    assert clean_subsystem("Lipid &amp; Cell Wall Metabolism") == "Lipid & Cell Wall Metabolism"
    assert clean_subsystem("S_Alternate_Carbon_source") == "Alternate Carbon source"
    assert clean_subsystem("&apos;") == ""
    assert clean_subsystem("Fatty acid synthesis: omega-3") == "Fatty acid synthesis - omega-3"


def test_a_kegg_pathway_starting_with_other_is_still_a_pathway():
    """The structural-name test was an unanchored prefix, so KEGG's "Other
    glycan degradation" was treated as a placeholder and renamed."""
    from src.layout.taxonomy import is_structural, superclass
    assert not is_structural("Other glycan degradation")
    assert superclass("Other glycan degradation") == "Glycan metabolism"
    assert superclass("Other carbon fixation pathways") == "Energy metabolism"
    for placeholder in ("Other", "Other 3", "Unannotated 12 (2)", "UNASSIGNED",
                        "Miscellaneous", "Cluster_8"):
        assert is_structural(placeholder), placeholder


def test_superclass_recognises_its_own_page_titles():
    """"Carbohydrate metabolism (2)" matched no keyword, so on the combined map
    every carbohydrate page was regrouped under Other."""
    from src.layout.taxonomy import LABELS, superclass
    for label in LABELS:
        assert superclass(label) == label
        assert superclass(f"{label} (2)") == label
        assert superclass(f"{label}: Glycolysis; Pentose phosphate") == label


def test_kegg_names_follow_brite_not_the_first_keyword_they_contain():
    from src.layout.taxonomy import superclass
    assert superclass("Mannose type O-glycan biosynthesis") == "Glycan metabolism"
    assert superclass("Keratan sulfate degradation") == "Glycan metabolism"
    assert superclass("Heme degradation") == "Cofactor and vitamin metabolism"
    assert superclass("Phosphatidylinositol phosphate metabolism") == "Lipid metabolism"
    assert superclass("Brassinosteroid biosynthesis") == "Terpenoid and polyketide metabolism"
    assert superclass("Tetrahydrobiopterin metabolism") == "Cofactor and vitamin metabolism"


def test_a_piece_qualifier_does_not_reclassify_the_piece():
    """"Extracellular exchange: amino acids and peptides" matched "amino acid"
    before "exchange" and was filed as amino-acid metabolism."""
    from src.layout.taxonomy import superclass
    assert superclass("Extracellular exchange: amino acids and peptides") == \
        "Transport and exchange"


def test_an_uninformative_name_is_classified_by_its_reactions():
    from src.layout.taxonomy import OTHER, UNASSIGNED, classify
    reactions = [_Rxn(f"R{i}", [f"a{i}"], [f"b{i}"], subsystem="Purine metabolism")
                 for i in range(8)]
    assert classify("Miscellaneous", reactions) == "Nucleotide metabolism"
    assert classify("Hydratase", reactions) == "Nucleotide metabolism"
    # No evidence at all: say so rather than guess.
    blank = [_Rxn(f"R{i}", [f"a{i}"], [f"b{i}"]) for i in range(8)]
    assert classify("Hydratase", blank) == OTHER
    assert classify("Miscellaneous", blank) == UNASSIGNED


def test_one_unplaceable_cluster_does_not_drag_the_others_into_a_pool():
    """merge_small pooled *every* undersized cluster the moment the smallest
    had no partner, then chopped the pool alphabetically by reaction id: a
    third of the annotated corpus was drawn as runs like 10FTHF5GLUtm ..
    CRVNCtr, spanning twenty subsystems."""
    from src.layout.decompose import merge_small
    pathway = [_Rxn(f"P{i}", [f"m{i}"], [f"m{i + 1}"], "Purine metabolism")
               for i in range(10)]
    fragment = [_Rxn("F1", ["m3"], ["x1"], "Purine metabolism"),
                _Rxn("F2", ["x1"], ["x2"], "Purine metabolism")]
    lone_a = [_Rxn("A1", ["q1"], ["q2"], "Thiamine metabolism")]
    lone_b = [_Rxn("B1", ["r1"], ["r2"], "Riboflavin metabolism")]
    groups = {"Purine metabolism": pathway, "Purine metabolism (2)": fragment,
              "Thiamine metabolism": lone_a, "Riboflavin metabolism": lone_b}
    merged = merge_small(groups, {}, min_size=6, max_size=60)
    home = next(name for name, rs in merged.items() if any(r.id == "F1" for r in rs))
    ids = {r.id for r in merged[home]}
    assert "P0" in ids, (
        "the purine fragment shares chemistry with purine metabolism and must "
        "merge into it")
    # The old pool took the fragment *and* the thiamine and riboflavin steps,
    # and the pool -- sharing the fragment's chemistry -- then merged into
    # purine metabolism, putting vitamins on the purine map.
    assert not ids & {"A1", "B1"}, (
        "steps that share no chemistry with purine metabolism ended up on its map")


def test_page_titles_name_their_pathways_and_are_distinct():
    from src.layout.naming import title_pages
    titles = title_pages("Lipid metabolism", [
        [("Glycerophospholipid Metabolism: cardiolipin", 60),
         ("Membrane Lipid Metabolism", 40)],
        [("Glycerophospholipid Metabolism: phosphatidylserine", 100)],
        [("Inorganic Ion Transport and Metabolism", 30)],
    ])
    assert len(set(titles)) == len(titles)
    assert not any(re.search(r"\(\d+\)$", t) for t in titles), titles
    assert "cardiolipin" in titles[0] and "Membrane Lipid" in titles[0]
    assert "phosphatidylserine" in titles[1]
    # "Metabolism" is dropped as redundant, but not where it is half the name.
    assert titles[2].endswith("Inorganic Ion Transport and Metabolism")


def test_split_superclasses_get_titles_not_numbers(core_model, core_clusters):
    import layout_v2
    pages = layout_v2.merge_by_function(core_clusters, max_size=15)
    assert len(pages) > len({n.split(":")[0] for n in pages}), \
        "max_size=15 should split at least one superclass into pages"
    for name in pages:
        assert not re.search(r" \(\d+\)$", name), name
        assert not name.startswith("Other metabolism"), name


def test_map_file_names_stay_short_when_titles_are_long():
    """Page titles became sentences and were used whole as file names, which
    pushed paths past Windows' 260-character limit: maps failed to save with
    "[Errno 2] No such file or directory"."""
    import layout_v2
    long_a = ("Amino acid metabolism: Arginine and Proline; Tyrosine, Tryptophan, "
              "and Phenylalanine; tRNA Charging; +1 more")
    long_b = long_a.replace("+1 more", "+2 more")
    a, b = layout_v2.file_stem(long_a), layout_v2.file_stem(long_b)
    assert len(a) <= layout_v2.MAX_STEM and len(b) <= layout_v2.MAX_STEM
    assert a != b, "truncation must not make two titles share a file"
    assert layout_v2.file_stem("Glycolysis/Gluconeogenesis") == "Glycolysis_Gluconeogenesis"


# --------------------------------------------------------------------------
# The species canvas. Its claims are that pathways never overlap -- by
# construction, not by luck -- and that it is denser than tiling rectangles.
# --------------------------------------------------------------------------

def test_packer_positions_match_a_brute_force_check():
    """Feasibility and contact come from FFT correlation over a window; one
    off-by-one in the padding that lines the kernels up would put shapes on
    top of each other while every metric still looked fine."""
    import numpy as np
    from src.layout.canvas import Packer, _dilate
    rng = np.random.default_rng(1)
    for _ in range(40):
        packer = Packer(gap=int(rng.integers(1, 3)), outer_gap=int(rng.integers(3, 5)))
        packer.done = rng.random((40, 44)) < 0.06
        packer.group = rng.random((40, 44)) < 0.06
        packer.fixed = np.zeros_like(packer.done)
        packer.box = (8, 8, 32, 36)
        mask = rng.random((int(rng.integers(2, 6)), int(rng.integers(2, 6)))) < 0.7
        mask[0, 0] = True
        feasible, _, rows, cols, _ = packer.candidates(mask, window=(10, 25, 10, 30))

        def clear(grid, d, r, c):
            kernel = _dilate(mask, d)
            r0, c0 = r - d, c - d
            for i, j in zip(*np.nonzero(kernel)):
                y, x = r0 + i, c0 + j
                if 0 <= y < grid.shape[0] and 0 <= x < grid.shape[1] and grid[y, x]:
                    return False
            return True

        g_out = max(packer.outer_gap, packer.gap)
        for i in range(feasible.shape[0]):
            for j in range(feasible.shape[1]):
                r, c = int(rows[i, 0]), int(cols[0, j])
                expected = clear(packer.group, packer.gap, r, c) and clear(packer.done, g_out, r, c)
                assert bool(feasible[i, j]) == expected, (r, c)


def test_enclosed_holes_are_never_offered_to_a_neighbour():
    """A TCA ring encloses empty space; nothing else may be packed inside it."""
    import numpy as np
    from src.layout.canvas import _fill_holes
    ring = np.zeros((7, 7), dtype=bool)
    ring[1, 1:6] = ring[5, 1:6] = ring[1:6, 1] = ring[1:6, 5] = True
    filled = _fill_holes(ring)
    assert filled[2:5, 2:5].all()
    assert not filled[0].any() and not filled[:, 0].any()


_CANVAS_CACHE = {}


def _core_canvas(core_model, core_clusters):
    # One packing for the session: e_coli_core is packed 144 ways, which is
    # over a minute, and five tests read the same result without changing it.
    key = (id(core_model), id(core_clusters))
    if key not in _CANVAS_CACHE:
        _CANVAS_CACHE[key] = _build_core_canvas(core_model, core_clusters)
    return _CANVAS_CACHE[key]


def _build_core_canvas(core_model, core_clusters):
    from src.layout import taxonomy
    from src.layout.canvas import compose_canvas
    from src.layout.compose import build_meta_graph
    from src.layout.compound import compute_cofactor_scores
    from src.layout.engine import layout_reactions
    tiles = []
    for name, reactions in sorted(core_clusters.items()):
        result = layout_reactions(core_model, reactions, name)
        if result is not None:
            tiles.append((name, result.escher_map))
    labels = {n: taxonomy.classify(n, core_clusters[n]) for n, _ in tiles}
    meta = build_meta_graph(core_clusters, compute_cofactor_scores(core_model))
    return tiles, compose_canvas(tiles, labels, meta, "e_coli_core")


def test_species_canvas_draws_everything_and_overlaps_nothing(core_model, core_clusters):
    from src.layout.canvas import cross_overlaps
    tiles, canvas = _core_canvas(core_model, core_clusters)
    body = canvas[1]
    assert len(body["nodes"]) == sum(len(t[1]["nodes"]) for _, t in tiles)
    assert len(body["reactions"]) == sum(len(t[1]["reactions"]) for _, t in tiles)
    assert cross_overlaps(canvas) == 0


def test_species_canvas_is_denser_than_tiling_rectangles(core_model, core_clusters):
    """The point of planning on real shapes: the rectangle-packed poster was
    more than half empty."""
    from src.layout import metrics
    from src.layout.compose import build_meta_graph, compose
    from src.layout.compound import compute_cofactor_scores
    tiles, canvas = _core_canvas(core_model, core_clusters)
    meta = build_meta_graph(core_clusters, compute_cofactor_scores(core_model))
    tiled = compose(tiles, meta, "e_coli_core")
    assert (metrics.blank_space(canvas)["blank_share"]
            < 0.75 * metrics.blank_space(tiled)["blank_share"])


# --------------------------------------------------------------------------
# Reactions drawn on top of each other, and text drawn on top of either.
# --------------------------------------------------------------------------

def _core_maps(core_model, core_clusters):
    from src.layout.engine import layout_reactions
    maps = []
    for name, reactions in sorted(core_clusters.items()):
        result = layout_reactions(core_model, reactions, name)
        if result is not None:
            maps.append(result.escher_map)
    return maps


def _collinear_pairs(escher_map, min_shared=12.0):
    """(reaction, reaction) pairs whose straight segments share a stretch of line."""
    body = escher_map[1]
    nodes = body["nodes"]
    lines = {}
    for key, reaction in body["reactions"].items():
        for segment in reaction["segments"].values():
            if segment.get("b1") or segment.get("b2"):
                continue
            a, b = nodes[segment["from_node_id"]], nodes[segment["to_node_id"]]
            if abs(a["y"] - b["y"]) < 1 and abs(a["x"] - b["x"]) >= 1:
                lines.setdefault(("h", round(a["y"] / 4)), []).append(
                    (min(a["x"], b["x"]), max(a["x"], b["x"]), key))
            elif abs(a["x"] - b["x"]) < 1 and abs(a["y"] - b["y"]) >= 1:
                lines.setdefault(("v", round(a["x"] / 4)), []).append(
                    (min(a["y"], b["y"]), max(a["y"], b["y"]), key))
    pairs = set()
    for spans in lines.values():
        spans.sort()
        for i, (lo, hi, key) in enumerate(spans):
            for lo2, hi2, key2 in spans[i + 1:]:
                if lo2 >= hi:
                    break
                if key != key2 and min(hi, hi2) - max(lo, lo2) > min_shared:
                    pairs.add(tuple(sorted((key, key2))))
    return pairs


def _metabolites_of(escher_map):
    body = escher_map[1]
    out = {}
    for key, reaction in body["reactions"].items():
        for segment in reaction["segments"].values():
            for end in (segment["from_node_id"], segment["to_node_id"]):
                node = body["nodes"][end]
                if node["node_type"] == "metabolite":
                    out.setdefault(key, set()).add(end)
    return out


def test_reactions_joining_one_pair_are_not_drawn_as_one_line(core_model, core_clusters):
    """NADH16 and CYTBD both reduce ubiquinone. Drawn on one shared axis they
    read Q8 -> NADH16 -> CYTBD -> Q8H2, a two-step chain through an
    intermediate that does not exist."""
    for escher_map in _core_maps(core_model, core_clusters):
        nodes = escher_map[1]["nodes"]
        primaries = {k: frozenset(m for m in ms if nodes[m].get("node_is_primary", True))
                     for k, ms in _metabolites_of(escher_map).items()}
        for a, b in _collinear_pairs(escher_map):
            assert not (primaries.get(a) and primaries.get(a) == primaries.get(b)), (a, b)


def test_unrelated_reactions_are_not_drawn_on_one_line(core_model, core_clusters):
    for escher_map in _core_maps(core_model, core_clusters):
        touches = _metabolites_of(escher_map)
        for a, b in _collinear_pairs(escher_map):
            assert touches.get(a, set()) & touches.get(b, set()), (
                f"{a} and {b} share no metabolite but are drawn on one line")


def test_no_text_on_a_node_an_edge_or_other_text(core_model, core_clusters):
    """Label-on-edge used to be measured against straight segments only, so
    809 labels on iML1515 sitting on ring arcs and cofactor curves were never
    counted; and labels that could not fit were hidden, which Escher ignores."""
    from src.layout import metrics
    for escher_map in _core_maps(core_model, core_clusters):
        values = metrics.score(escher_map)
        assert values["label_overlaps"] == 0
        assert values["label_on_node"] == 0
        assert values["label_on_edge"] == 0
        assert not any(n.get("label_hidden") for n in escher_map[1]["nodes"].values())


def test_nudging_gives_unrelated_reactions_their_own_track():
    """Two reactions with no metabolite in common, routed down one channel,
    must end up on two lines -- and the legs at each end must stay straight."""
    from src.layout import render
    builder = render.EscherBuilder()
    a = builder.add_metabolite("a_c", "a", 0.0, -200.0)
    b = builder.add_metabolite("b_c", "b", 400.0, 200.0)
    c = builder.add_metabolite("c_c", "c", 100.0, -300.0)
    d = builder.add_metabolite("d_c", "d", 500.0, 300.0)
    m1, m2 = builder.add_marker("multimarker", 0.0, 0.0), builder.add_marker("multimarker", 400.0, 0.0)
    n1, n2 = builder.add_marker("multimarker", 100.0, 0.0), builder.add_marker("multimarker", 500.0, 0.0)

    def chain(*ids):
        return {f"s{i}": {"from_node_id": p, "to_node_id": q, "b1": None, "b2": None}
                for i, (p, q) in enumerate(zip(ids, ids[1:]))}

    builder.reactions["R1"] = {"segments": chain(a, m1, m2, b)}
    builder.reactions["R2"] = {"segments": chain(c, n1, n2, d)}
    render._nudge_overlaps(builder)
    nodes = builder.nodes
    assert abs(nodes[m1]["y"] - nodes[n1]["y"]) >= render.NUDGE * 0.9
    assert nodes[m1]["y"] == nodes[m2]["y"] and nodes[n1]["y"] == nodes[n2]["y"]
    for reaction in builder.reactions.values():
        for segment in reaction["segments"].values():
            p, q = nodes[segment["from_node_id"]], nodes[segment["to_node_id"]]
            if nodes[segment["from_node_id"]]["node_type"] == "metabolite" or \
               nodes[segment["to_node_id"]]["node_type"] == "metabolite":
                continue          # the short stub into a fixed metabolite may slant
            assert abs(p["x"] - q["x"]) < 1e-6 or abs(p["y"] - q["y"]) < 1e-6


# --------------------------------------------------------------------------
# Generality. The pipeline was written against BiGG and read compounds and
# currency off the id: strip `_c` and look the rest up in a list. Human-GEM
# spells ATP `MAM01371c` and Yeast-GEM numbers it `s_0434` per compartment,
# so neither model had a single cofactor recognised -- ATP and NADH competed
# for the backbone and every Yeast-GEM reaction looked like a transport step.
# --------------------------------------------------------------------------

_COMPARTMENT_WORDS = {"c": "cytoplasm", "e": "extracellular", "p": "periplasm"}


def _respelled(core_model, style):
    """e_coli_core with every id rewritten the way another model family writes it.

    'human': MAM00001c / MAR00001, annotations kept (Human-GEM).
    'yeast': s_0001 / r_0001, compartment only in the name, no annotations
             at all, so currency has to be recognised from names (Yeast-GEM).
    """
    model = core_model.copy()
    back = {}
    for n, met in enumerate(sorted(model.metabolites, key=lambda m: m.id)):
        old = met.id
        if style == "human":
            met.id = f"MAM{n:05d}{met.compartment}"
        else:
            met.id = f"s_{n:04d}"
            met.annotation = {}
            met.name = f"{met.name} [{_COMPARTMENT_WORDS.get(met.compartment, met.compartment)}]"
        back[met.id] = old
    reactions = {}
    for n, rxn in enumerate(sorted(model.reactions, key=lambda r: r.id)):
        old = rxn.id
        rxn.id = f"MAR{n:05d}" if style == "human" else f"r_{n:04d}"
        back[f"{rxn.id}__pool"] = f"{old}__pool"      # the node growth ends on
        if style == "yeast":
            rxn.annotation = {}
        reactions[rxn.id] = old
    model.repair()
    return model, back, reactions


@pytest.mark.parametrize("style", ["human", "yeast"])
def test_main_pairs_do_not_depend_on_how_ids_are_spelled(core_model, style):
    expected = _main_pairs(core_model, list(core_model.reactions))
    model, back, reactions = _respelled(core_model, style)
    got = _main_pairs(model, list(model.reactions))
    translated = {reactions[rid]: (back.get(u, u), back.get(v, v)) for rid, (u, v) in got.items()}
    differ = sorted(rid for rid in expected if translated.get(rid) != expected[rid])
    assert not differ, (
        f"{len(differ)} reactions change their main pair when ids are spelled "
        f"the {style} way, e.g. {[(r, expected[r], translated.get(r)) for r in differ[:3]]}"
    )


def test_currency_is_recognised_without_bigg_ids(core_model):
    from src.layout import identity
    for style in ("human", "yeast"):
        model, back, _ = _respelled(core_model, style)
        identity.register(model)
        for met in model.metabolites:
            base = back[met.id].rsplit("_", 1)[0]
            if base in ("atp", "adp", "nad", "nadh", "nadph", "h2o", "h", "co2", "pi", "coa"):
                assert identity.currency(met) == base, (style, back[met.id], met.name)
    identity.register(core_model)


def test_opaque_ids_are_labelled_by_name(core_model, core_clusters):
    from src.layout.engine import layout_reactions
    model, back, reactions = _respelled(core_model, "human")
    forward = {old: new for new, old in reactions.items()}
    name = "Citric Acid Cycle" if "Citric Acid Cycle" in core_clusters else next(iter(core_clusters))
    subset = [model.reactions.get_by_id(forward[r.id]) for r in core_clusters[name]]
    escher_map = layout_reactions(model, subset, name).escher_map
    labels = [n["label_text"] for n in escher_map[1]["nodes"].values()
              if n["node_type"] == "metabolite"]
    assert labels and not [t for t in labels if re.match(r"MAM\d", t)], labels[:10]


# --------------------------------------------------------------------------
# DIY maps. A reader's own cut of a model is held to the published maps'
# rules; a two-pathway map once came out half blank because its title, set at
# full size, was twice as wide as the drawing under it.
# --------------------------------------------------------------------------

def test_diy_map_meets_the_published_criteria(core_model, tmp_path):
    import diy_map
    code = diy_map.main(["--model", "e_coli_core", "--pathway", "Glycolysis",
                         "--pathway", "Pentose*", "--out", str(tmp_path),
                         "--strict", "--quiet", "--name", "Glycolysis and PPP"])
    assert code == 0
    folder = tmp_path / "e_coli_core"
    escher_map = json.loads((folder / "Glycolysis_and_PPP.json").read_text(encoding="utf-8"))
    assert (folder / "Glycolysis_and_PPP.svg").exists()
    chosen = json.loads((folder / "Glycolysis_and_PPP.selection.json").read_text(encoding="utf-8"))
    drawn = {r["bigg_id"] for r in escher_map[1]["reactions"].values()}
    assert set(chosen["reactions"]) == drawn
    assert {"PGI", "PFK", "G6PDH2r", "TKT1"} <= drawn

    from src.layout import metrics
    assert metrics.blank_space(escher_map)["blank_share"] < 0.25, "title widened the canvas"


def test_connect_joins_two_islands(core_model):
    import argparse
    import diy_map
    catalogue = diy_map.Catalogue(core_model)
    args = argparse.Namespace(pathway=None, superclass=None, reaction=["PGI,CS"],
                              from_file=None, metabolite=None, radius=1, search=None,
                              exclude=None, no_boundary=False, connect=4)
    chosen, _ = diy_map.select(catalogue, args)
    ids = {r.id for r in chosen}
    graph = diy_map._reaction_graph(catalogue, chosen)
    import networkx as nx
    assert {"PGI", "CS"} <= ids and nx.is_connected(graph), sorted(ids)


def test_canvas_records_which_pathway_each_reaction_belongs_to(core_model, core_clusters):
    """The viewer selects a whole pathway or region from the map header.

    Without it, the only record of membership was the node-id prefix, which
    says nothing about reactions and nothing about regions.
    """
    _, canvas = _core_canvas(core_model, core_clusters)
    header, body = canvas
    listed = [key for entry in header["pathways"] for key in entry["reactions"]]
    assert sorted(listed) == sorted(body["reactions"]), "every reaction in exactly one pathway"
    for entry in header["pathways"]:
        assert entry["caption"] in body["text_labels"]
        assert entry["region"]
    for label_id in header["regions"].values():
        assert label_id in body["text_labels"]


def test_publishing_v2_leaves_v1_in_place(tmp_path):
    """v1 stays published at the root while v2 is published under v2/."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("prepare_repo", os.path.join("scripts", "prepare_repo.py"))
    prepare_repo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prepare_repo)
    spec = importlib.util.spec_from_file_location("build_map_index", os.path.join("scripts", "build_map_index.py"))
    build_map_index = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build_map_index)

    repo = tmp_path / "repo"
    (repo / "e_coli_core").mkdir(parents=True)
    v1_map = repo / "e_coli_core" / "Old_page.json"
    v1_map.write_text(json.dumps([{"map_name": "Old page"}, {"reactions": {"A": {}}, "nodes": {}}]))
    source = tmp_path / "v2_maps" / "e_coli_core"
    source.mkdir(parents=True)
    (source / "New_page.json").write_text(json.dumps([{"map_name": "New page"}, {"reactions": {"B": {}}, "nodes": {}}]))
    (source / "e_coli_core_Canvas.json").write_text(json.dumps([{"map_name": "Canvas"}, {"reactions": {"B": {}, "C": {}}, "nodes": {}}]))

    prepare_repo.main(["--source", str(tmp_path / "v2_maps"), "--repo", str(repo / "v2")])
    build_map_index.main(["--root", str(repo)])
    build_map_index.main(["--root", str(repo / "v2")])

    assert v1_map.exists(), "a v2 sync removed a v1 map"
    v1_index = json.loads((repo / "map_index.json").read_text())
    assert [m["id"] for m in v1_index["models"]] == ["e_coli_core"], "v2/ listed as a model"
    v2_maps = json.loads((repo / "v2" / "e_coli_core" / "model_index.json").read_text())["maps"]
    assert v2_maps[0]["canvas"] and v2_maps[0]["file"] == "e_coli_core_Canvas.json"
    assert json.loads((repo / "e_coli_core" / "model_index.json").read_text())["maps"][0]["file"] == "Old_page.json"


def test_a_small_model_canvas_is_not_mostly_white(core_model, core_clusters):
    """e_coli_core's canvas once left a quarter of the page empty.

    Greedy growth from central carbon makes a round cluster, and on a
    rectangular page with a handful of large pathways the corners stay empty
    -- the transport region sat far below the title with nothing above it.
    Small models are now packed several ways, including into a frame sized
    up front, and the tightest packing that keeps the regions together wins.
    """
    from src.layout import metrics, taxonomy
    from src.layout.canvas import organisation
    from src.layout.compose import build_meta_graph
    from src.layout.compound import compute_cofactor_scores
    tiles, canvas = _core_canvas(core_model, core_clusters)
    blank = metrics.blank_space(canvas)
    assert blank["blank_share"] < 0.22, blank
    assert blank["largest_blank_rect_share"] < 0.06, blank
    labels = {n: taxonomy.classify(n, core_clusters[n]) for n, _ in tiles}
    meta = build_meta_graph(core_clusters, compute_cofactor_scores(core_model))
    order = organisation(canvas, labels, meta, [n for n, _ in tiles])
    # Three regions -- carbohydrate, energy, transport -- and the energy
    # region is one six-reaction pathway, whose every neighbour is another
    # region's: cohesion cannot approach 1 here however well it is drawn.
    assert order["region_cohesion"] > 0.65, order


def test_energy_metabolism_is_not_filed_as_an_exchange():
    """NADH dehydrogenase, cytochrome oxidase and ATP synthase are pure
    currency on both sides, and the boundary test -- no primary compound on
    *either* side -- filed all of oxidative phosphorylation under "Biomass and
    exchange". A boundary step has currency on exactly one side."""
    import cobra
    from src.layout.decompose import is_boundary_reaction
    model = cobra.io.load_json_model(os.path.join("data", "bigg", "models", "e_coli_core.json"))
    for rid in ("NADH16", "CYTBD", "ATPS4r", "THD2", "PDH", "O2t"):
        assert not is_boundary_reaction(model.reactions.get_by_id(rid), {}), rid
    for rid in ("BIOMASS_Ecoli_core_w_GAM", "ATPM", "EX_glc__D_e"):
        assert is_boundary_reaction(model.reactions.get_by_id(rid), {}), rid


def test_a_small_pathway_merges_into_metabolism_not_transport(core_model):
    """e_coli_core's glutamate metabolism shares glutamate with its
    transporters more than with anything else, merged into them, and was
    drawn and captioned as "Transport, Extracellular"."""
    from src.layout.compound import compute_cofactor_scores
    from src.layout.decompose import clusters
    groups = clusters(core_model, compute_cofactor_scores(core_model))
    home = {r.id: name for name, rs in groups.items() for r in rs}
    for rid in ("GLUDy", "GLNS", "ME1", "PPC"):
        assert "Transport" not in home[rid] and "exchange" not in home[rid], (rid, home[rid])
    assert "Oxidative Phosphorylation" in groups


def test_a_ring_middle_is_not_counted_as_blank():
    """The inside of a drawn ring is the ring, not a hole in the page."""
    import math
    from src.layout import metrics

    def ring_map(tagged):
        nodes = {}
        for i in range(12):
            a = 2 * math.pi * i / 12
            x, y = 2000 * math.cos(a), 2000 * math.sin(a)
            nodes[str(i)] = {"node_type": "metabolite", "x": x, "y": y,
                             "label_x": x + 40, "label_y": y, "bigg_id": f"m{i}",
                             "name": f"m{i}", **({"ring": "ring0"} if tagged else {})}
        return [{}, {"nodes": nodes, "reactions": {}, "text_labels": {}}]

    plain = metrics.blank_space(ring_map(False))["blank_share"]
    ring = metrics.blank_space(ring_map(True))["blank_share"]
    assert plain > 0.3 and ring < plain / 2, (plain, ring)


# --------------------------------------------------------------------------
# The TCA cycle, end to end. Shipped wrong three ways: MitoMammal's fumarase
# and malate dehydrogenase were filed under the malate-aspartate shuttle,
# because ring closure met the shuttle's ring before the TCA cycle; its
# succinate/malate carrier was paired malate -> succinate on the whole model,
# which is a chord of the ring, so ring closure pulled a transporter into the
# TCA map; and antiporters across the corpus (yeast's citrate/isocitrate
# carrier, the ornithine/citrulline carrier, the ADP/ATP translocase) were
# drawn as conversions between the two compounds they swap.
# --------------------------------------------------------------------------

def test_a_carrier_is_drawn_as_the_compound_it_carries(core_model):
    """An antiporter converts nothing, however much skeleton the two swapped
    compounds share and whatever cycle pairing them would close."""
    import cobra
    from src.layout import identity
    from src.layout.compound import build_compound_graph

    model = core_model.copy()
    carrier = cobra.Reaction("SUCMALt_test", lower_bound=-1000, upper_bound=1000)
    m = model.metabolites
    carrier.add_metabolites({m.succ_c: -1, m.mal__L_e: -1, m.succ_e: 1, m.mal__L_c: 1})
    model.add_reactions([carrier])
    identity.register(model)
    rec = build_compound_graph(model, list(model.reactions)).reactions["SUCMALt_test"]
    assert identity.species(rec.main_sub) == identity.species(rec.main_prod), (
        rec.main_sub, rec.main_prod)


def _tca_report(path, **kwargs):
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "check_tca", os.path.join("scripts", "check_tca.py"))
    check_tca = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(check_tca)
    report = check_tca.check_model(path, **kwargs)
    failures = [f"{name}: {detail}" for name, ok, detail in report.rows if ok is False]
    checked = {name for name, ok, _ in report.rows if ok is not None}
    return failures, checked


def test_tca_cycle_is_drawn_whole_and_correct(core_model):
    """Ring in textbook order, one node per member, round, every step on its
    own arc, no false chord, one cluster, clean text: scripts/check_tca.py."""
    failures, checked = _tca_report(os.path.join("data", "bigg", "models", "e_coli_core.json"))
    assert {"cluster", "ring", "closed", "round", "arcs", "chords", "middle", "clean"} <= checked
    assert not failures, failures


MITOMAMMAL = os.path.join("data", "other_models", "MitoMammal.json")


@pytest.mark.skipif(not os.path.exists(MITOMAMMAL),
                    reason="MitoMammal.json not present (data/other_models/)")
def test_mitomammal_tca_cycle_is_one_map():
    """FUMm and MDHm on the TCA map, with complex II closing the ring, and
    no transporter pulled in as a chord."""
    failures, checked = _tca_report(MITOMAMMAL)
    assert {"cluster", "ring", "closed", "round", "arcs", "chords", "middle"} <= checked
    assert not failures, failures


# --------------------------------------------------------------------------
# Label options. Shipped wrong in a downstream figure package: a metabolite
# label was PLACED by `display_label`'s short form (`pimACP`, `thissh`) while
# the renderer DREW the caller's full name (`pimeloyl-ACP`, `ThiS-SH`), so the
# box kept clear of the arrows was two to four times too narrow -- every
# struck-through label on fourteen panels was a metabolite name for this
# reason. And the far-label recovery must never move a label further away.
# --------------------------------------------------------------------------

def _largest_cluster(core_model, core_clusters):
    name = max(core_clusters, key=lambda k: len(core_clusters[k]))
    return name, core_clusters[name]


def test_caller_text_is_what_the_box_is_reserved_for(core_model, core_clusters):
    from src.layout import render
    from src.layout.engine import layout_reactions
    name, rxns = _largest_cluster(core_model, core_clusters)
    mets = sorted({m.id for r in rxns for m in r.metabolites})
    long_name = "a deliberately long metabolite name"
    texts = {mets[0]: long_name, mets[1]: ""}
    opts = render.LabelOptions(texts=texts, stamp=True)
    emap = layout_reactions(core_model, rxns, name,
                            label_options=opts).escher_map
    nodes = [n for n in emap[1]["nodes"].values()
             if n.get("node_type") == "metabolite"]
    longs = [n for n in nodes if n.get("bigg_id") == mets[0]]
    hidden = [n for n in nodes if n.get("bigg_id") == mets[1]]
    assert longs and all(n["label_text"] == long_name for n in longs)
    # The font ladder may have stepped this map down, so the width is
    # checked at the size the node actually carries.
    for node in longs:
        base = node.get("font_size_base", render.ESCHER_DEFAULT_FONT_BASE)
        expect = render.text_em(long_name) * base * render.METABOLITE_FONT_FACTOR
        assert abs(node["label_w"] - expect) < 0.05, (
            "the reserved box must be the caller's text, not the short form")
    assert hidden and all(n.get("label_hidden") and n["label_w"] == 0
                          for n in hidden)


def test_default_options_change_nothing(core_model, core_clusters):
    """No options and empty options must emit the same map, byte for byte."""
    import json
    from src.layout import render
    from src.layout.engine import layout_reactions
    name, rxns = _largest_cluster(core_model, core_clusters)
    a = layout_reactions(core_model, rxns, name).escher_map
    b = layout_reactions(core_model, rxns, name,
                         label_options=render.LabelOptions()).escher_map
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def test_recovery_never_moves_a_label_further_away(core_model, core_clusters):
    """Same layout with and without the recovery pass: every label's box ends
    at most as far from what it names as it started. (Its left edge may not:
    a label moved from the right of a node to the left of it is anchored a
    label's width further away and is nearer all the same.)"""
    import math
    from src.layout import render
    from src.layout.engine import layout_reactions
    name, rxns = _largest_cluster(core_model, core_clusters)

    def dists(emap):
        out = {}
        for key, n in emap[1]["nodes"].items():
            if n.get("node_type") == "metabolite" and "label_x" in n:
                w, h = render.label_box(n["label_text"], n["font_size_base"],
                                        render.METABOLITE_FONT_FACTOR)
                out[key] = math.hypot(
                    max(n["label_x"] - n["x"], n["x"] - n["label_x"] - w, 0.0),
                    max(abs(n["label_y"] - n["y"]) - h / 2.0, 0.0))
        return out

    big = render.LabelOptions(font_base=40.0)
    before = dists(layout_reactions(core_model, rxns, name,
                                    label_options=big).escher_map)
    after = dists(layout_reactions(
        core_model, rxns, name,
        label_options=render.LabelOptions(font_base=40.0, recover=True)).escher_map)
    worse = [k for k in before if after[k] > before[k] + 0.1]
    assert not worse, worse


# --------------------------------------------------------------------------
# Currency lists in a merged model. Shipped wrong: iJB792 merged into a
# yeast model spells its ids `elongatus_pq_um`, `canonical` returned
# `elongatus_pq`, and a caller's currency entry `pq` matched nothing -- only
# compounds recognised from their annotation (CO2, protons) escaped it.
# NDH-1 went on drawing PQ -> PQH2 as its backbone.
# --------------------------------------------------------------------------

def _namespaced_model(prefix="org", n=25):
    cobra = pytest.importorskip("cobra")
    model = cobra.Model("merged")
    mets = [cobra.Metabolite("%s_m%d_c" % (prefix, i), compartment="c")
            for i in range(n)]
    mets += [cobra.Metabolite(prefix + "_pq_um", compartment="um"),
             cobra.Metabolite(prefix + "_fdxrd_c", compartment="c"),
             # Yeast-GEM numbering: one prefix on every id, no compartment.
             cobra.Metabolite("s_0434", compartment="c", name="ATP [cytoplasm]"),
             cobra.Metabolite("s_0394", compartment="c", name="ADP [cytoplasm]")]
    model.add_metabolites(mets)
    return model


def test_namespaced_ids_reach_the_curated_lists():
    from src.layout import identity
    from src.layout.compound import strip_compartment
    identity.register(_namespaced_model())
    assert strip_compartment("org_pq_um") == "pq"
    assert strip_compartment("org_fdxrd_c") == "fdxrd"
    # species keeps the prefix: it decides what is one compound moving
    # between compartments, and two organisms' pools are not one compound.
    assert identity.species("org_pq_um") == "org_pq"
    assert "s" not in identity._namespaces


def test_bigg_models_have_no_namespace(core_model):
    """A BiGG id's own underscores (`glu__L`, `lipa_cold`) are not a prefix."""
    from src.layout import identity
    identity.register(core_model)
    assert identity._namespaces == set()


# --------------------------------------------------------------------------
# render.py imported NEVER_PRIMARY by name, so a caller (or the ablation
# harness) that rebinds compound.NEVER_PRIMARY changed the main-pair choice
# but not the renderer, which went on demoting the same nodes to stubs.
# --------------------------------------------------------------------------

def test_render_reads_never_primary_when_it_runs(core_model):
    from src.layout import compound
    from src.layout.engine import layout_reactions
    rxns = [core_model.reactions.get_by_id(r) for r in ("CO2t", "PGK")]

    def co2_primary():
        emap = layout_reactions(core_model, rxns, "co2", use_fba=False).escher_map
        return {n["node_is_primary"] for n in emap[1]["nodes"].values()
                if n.get("node_type") == "metabolite"
                and n["bigg_id"].startswith("co2_")}

    assert co2_primary() == {False}
    saved = compound.NEVER_PRIMARY
    compound.NEVER_PRIMARY = saved - {"co2"}
    try:
        assert True in co2_primary(), (
            "co2 was taken off NEVER_PRIMARY and still drawn as a stub")
    finally:
        compound.NEVER_PRIMARY = saved


# --------------------------------------------------------------------------
# Arrowheads in the exports. The PNG, SVG and PDF writers put a head on a
# segment's `to_node`, on the grounds that the chain is emitted substrate ->
# product. It is emitted in the direction the reaction is *drawn*: the opposed
# member of a pair (PPS beside PYK, FBP beside PFK, FRD7 beside SUCDi) is laid
# along its partner's axis, backwards. The JSON was right and Escher drew it
# right; every figure showed those reactions running the wrong way.
# --------------------------------------------------------------------------

def _heads_of(escher_map, reaction_id):
    """bigg ids of the metabolites a reaction is drawn with an arrowhead at."""
    from src.layout import heads
    body = escher_map[1]
    reaction = next(r for r in body["reactions"].values() if r["bigg_id"] == reaction_id)
    out = set()
    for segment in reaction["segments"].values():
        at_from, at_to = heads.segment_heads(reaction, segment, body["nodes"])
        if at_from:
            out.add(body["nodes"][segment["from_node_id"]]["bigg_id"])
        if at_to:
            out.add(body["nodes"][segment["to_node_id"]]["bigg_id"])
    return out


def test_arrowheads_follow_the_stoichiometry_not_the_drawn_direction(core_model, core_clusters):
    maps = _core_maps(core_model, core_clusters)
    drawn = next(m for m in maps
                 if any(r["bigg_id"] == "PPS" for r in m[1]["reactions"].values()))
    body = drawn[1]
    pps = next(r for r in body["reactions"].values() if r["bigg_id"] == "PPS")

    # The premise: PPS (pyr -> pep, irreversible) is drawn from pep to pyr.
    ends = {body["nodes"][s["to_node_id"]].get("bigg_id") for s in pps["segments"].values()}
    assert "pyr_c" in ends and not pps["reversibility"], (
        "PPS is no longer drawn against its own direction; pick another "
        "opposed reaction for this test")

    assert _heads_of(drawn, "PPS") == {"pep_c", "amp_c", "pi_c"}
    # A reversible reaction keeps a head at every end, as Escher draws it.
    assert _heads_of(drawn, "ENO") == {"2pg_c", "pep_c"}


def test_the_svg_draws_exactly_the_heads_escher_would(core_model, core_clusters, tmp_path):
    from src.layout import heads, svgout
    for number, escher_map in enumerate(_core_maps(core_model, core_clusters)):
        body = escher_map[1]
        expected = sum(sum(heads.segment_heads(reaction, segment, body["nodes"]))
                       for reaction in body["reactions"].values()
                       for segment in reaction["segments"].values())
        path = tmp_path / f"map{number}.svg"
        svgout.render(escher_map, str(path))
        drawn = path.read_text(encoding="utf-8").count(' Z" fill=')
        assert drawn == expected, (escher_map[0]["map_name"], drawn, expected)


# --------------------------------------------------------------------------
# Cofactors. A stub was separated from other nodes and from markers, never
# from lines, and its curve ran along the backbone into the metabolite the
# reaction ends on before turning out to it.
# --------------------------------------------------------------------------

def test_a_cofactor_curve_turns_off_the_axis_at_its_marker():
    """It used to run 0.85 of its span along the axis first -- further than
    the metabolite at the end of the reaction -- so NAD and Pi were drawn
    leaving glyceraldehyde 3-phosphate instead of joining GAPD."""
    from src.layout import render
    anchor, direction = (0.0, 0.0), (0.0, 1.0)
    for count in (1, 2, 3):
        for forward in (True, False):
            for stub in render._stub_positions(anchor, direction, 1, count, forward):
                b1, b2 = render._bezier_to_stub(anchor, stub, direction, forward)
                curve = render._segment_points({"x": 0.0, "y": 0.0},
                                               {"x": stub[0], "y": stub[1]},
                                               {"b1": b1, "b2": b2}, steps=40)
                sign = 1.0 if forward else -1.0
                level = sign * stub[1]
                span = (stub[0] ** 2 + stub[1] ** 2) ** 0.5
                furthest = max(sign * y for _, y in curve)
                assert furthest <= max(level, render.STUB_LEAD * span) + 1e-6


def test_nothing_is_drawn_across_a_metabolite_it_does_not_belong_to(core_model, core_clusters):
    """On e_coli_core these were 8, 3 and 5: the phosphate of ATP synthase on
    cytochrome bd's arrow, the NADH of malic enzyme on malic enzyme's own line,
    the NAD of GAPD drawn out of glyceraldehyde 3-phosphate."""
    from src.layout import metrics
    total = {}
    for escher_map in _core_maps(core_model, core_clusters):
        for key, value in metrics.ink_on_nodes(escher_map).items():
            total[key] = total.get(key, 0) + value
    assert total["line_on_node"] == 0, total
    assert total["own_line_on_stub"] == 0, total
    assert total["stub_through_end"] <= 1, total


def test_coincident_nodes_part_the_same_way_in_every_process():
    """The tie-break was `hash(bigg_id)`, which Python salts per process: one
    run agreed with itself, which is all an in-process test can see, and the
    next run parted the same two stubs in another direction."""
    import subprocess
    import sys
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    seen = set()
    for seed in ("1", "2"):
        result = subprocess.run(
            [sys.executable, "-c",
             "from src.layout import render; print(repr(render._tie_angle('atp_c')))"],
            cwd=root, env=dict(os.environ, PYTHONHASHSEED=seed),
            capture_output=True, text=True, check=True)
        seen.add(result.stdout.strip())
    assert len(seen) == 1, seen


# --------------------------------------------------------------------------
# Determinism across processes. Python salts string hashes per process, so
# anything decided by the order of a set of ids -- which of several equal
# merge partners, which of several equal cycles -- was decided differently
# from one run to the next. An in-process test agrees with itself and cannot
# see it; these compare interpreters started with different PYTHONHASHSEEDs,
# or feed the same graph in two orders.
# --------------------------------------------------------------------------

def test_equal_cycles_are_chosen_the_same_whatever_order_they_are_found_in():
    """iML1515 has enough equal-length chordless cycles that each run drew a
    different disjoint set of them as rings, and `close_cycles` then moved
    different reactions between maps."""
    import networkx as nx
    from src.layout.motifs import find_rings
    edges = [("a", "b"), ("b", "c"), ("c", "d"), ("d", "a"),        # one ring
             ("c", "e"), ("e", "f"), ("f", "g"), ("g", "c")]        # another, sharing c
    results = set()
    for order in (edges, edges[::-1], edges[4:] + edges[:4]):
        D = nx.DiGraph()
        D.add_edges_from(order)
        rings = find_rings(D)
        assert len(rings) == 1, rings
        results.add(tuple(rings[0]))
    assert results == {("a", "b", "c", "d")}, results


def _in_processes(code, seeds=("1", "2")):
    import subprocess
    import sys
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = []
    for seed in seeds:
        result = subprocess.run([sys.executable, "-c", code], cwd=root,
                                env=dict(os.environ, PYTHONHASHSEED=seed),
                                capture_output=True, text=True)
        assert result.returncode == 0, result.stderr[-2000:]
        out.append(result.stdout.strip().splitlines()[-1])
    return out


@pytest.mark.skipif(not os.path.exists(MITOMAMMAL),
                    reason="MitoMammal.json not present (data/other_models/)")
def test_a_model_is_cut_into_the_same_maps_in_every_process():
    """MitoMammal's small pathways tie for a merge partner often enough that
    five runs gave five decompositions, of 44, 45 and 46 maps: the candidates
    were tried in the order of a set."""
    code = (
        "import hashlib, layout_v2\n"
        "from src.layout.compound import compute_cofactor_scores\n"
        "from src.layout.decompose import clusters\n"
        f"model = layout_v2.load_model({MITOMAMMAL!r})\n"
        "groups = clusters(model, compute_cofactor_scores(model))\n"
        "print(len(groups), hashlib.md5(repr([(k, [r.id for r in v]) "
        "for k, v in groups.items()]).encode()).hexdigest())\n")
    first, second = _in_processes(code)
    assert first == second


def test_a_map_is_the_same_bytes_in_every_process():
    code = (
        "import hashlib, json, cobra\n"
        "from src.layout.compound import compute_cofactor_scores\n"
        "from src.layout.decompose import clusters\n"
        "from src.layout.engine import layout_reactions\n"
        "model = cobra.io.load_json_model('data/bigg/models/e_coli_core.json')\n"
        "groups = clusters(model, compute_cofactor_scores(model))\n"
        "digest = hashlib.md5()\n"
        "for name in sorted(groups):\n"
        "    result = layout_reactions(model, groups[name], name)\n"
        "    digest.update(json.dumps(result.escher_map).encode())\n"
        "print(digest.hexdigest())\n")
    if not os.path.exists(os.path.join("data", "bigg", "models", "e_coli_core.json")):
        pytest.skip("e_coli_core.json not present; run scripts/fetch_bigg.py")
    first, second = _in_processes(code)
    assert first == second


def test_a_head_on_a_segment_with_no_length_follows_the_line_arriving(tmp_path):
    """A route's marker can stand exactly on the metabolite the route ends at.
    The segment joining them has no length and so no direction, and the
    writers drew no head there: 23 products in Recon3D's published maps."""
    from src.layout import heads, svgout
    nodes = {
        "a": {"node_type": "metabolite", "x": 0.0, "y": 0.0, "bigg_id": "a_c",
              "label_x": 0.0, "label_y": 0.0, "node_is_primary": True},
        "in": {"node_type": "multimarker", "x": 0.0, "y": 100.0},
        "mid": {"node_type": "midmarker", "x": 0.0, "y": 150.0},
        "out": {"node_type": "multimarker", "x": 0.0, "y": 200.0},
        "jog": {"node_type": "multimarker", "x": 0.0, "y": 300.0},      # on b
        "b": {"node_type": "metabolite", "x": 0.0, "y": 300.0, "bigg_id": "b_c",
              "label_x": 0.0, "label_y": 300.0, "node_is_primary": True},
        "c": {"node_type": "metabolite", "x": 150.0, "y": 300.0, "bigg_id": "c_c",
              "label_x": 150.0, "label_y": 300.0, "node_is_primary": False},
    }

    def seg(a, b, b1=None, b2=None):
        return {"from_node_id": a, "to_node_id": b, "b1": b1, "b2": b2}

    last = seg("jog", "b")
    reaction = {
        "bigg_id": "R", "reversibility": False, "label_x": 30.0, "label_y": 150.0,
        "metabolites": [{"bigg_id": "a_c", "coefficient": -1.0},
                        {"bigg_id": "b_c", "coefficient": 1.0},
                        {"bigg_id": "c_c", "coefficient": 1.0}],
        # The cofactor's curve leaves the same marker and is listed first: the
        # head on b must follow the backbone, not that curve.
        "segments": {"1": seg("jog", "c", {"x": 50.0, "y": 300.0}, {"x": 100.0, "y": 300.0}),
                     "2": seg("a", "in"), "3": seg("in", "mid"), "4": seg("mid", "out"),
                     "5": seg("out", "jog"), "6": last},
    }
    assert heads.aimed_from(reaction, last, nodes, "to", (0.0, 300.0)) == (0.0, 200.0)
    # An ordinary segment is left alone.
    assert heads.aimed_from(reaction, reaction["segments"]["2"], nodes, "from",
                            (0.0, 100.0)) == (0.0, 100.0)

    escher_map = [{"map_name": "t"}, {"nodes": nodes, "reactions": {"0": reaction},
                                      "text_labels": {},
                                      "canvas": {"x": -100.0, "y": -100.0,
                                                 "width": 400.0, "height": 500.0}}]
    path = tmp_path / "t.svg"
    svgout.render(escher_map, str(path))
    assert path.read_text(encoding="utf-8").count(' Z" fill=') == 2    # b and c


def _optional_model(model_id):
    cobra = pytest.importorskip("cobra")
    path = os.path.join("data", "bigg", "models", model_id + ".json")
    if not os.path.exists(path):
        pytest.skip("%s.json not present; run scripts/fetch_bigg.py" % model_id)
    return cobra.io.load_json_model(path)


def test_reversible_steps_without_flux_carry_direction_through(core_model):
    """With no flux to go by, glycolysis was drawn glucose -> G6P <- F6P -> FBP
    <- G3P: each reversible step took whichever way a tie fell, every
    metabolite became a source or a sink, and RECON1's glycolysis -- a model
    whose pFBA optimum is zero -- came out as three rows of nodes joined by
    forty crossing lines. Direction is carried along from the irreversible
    steps instead."""
    from src.layout.compound import build_compound_graph
    from src.layout.direction import orient_compound_graph
    ids = ["GLCpts", "PGI", "PFK", "FBA", "TPI", "GAPD", "PGK", "PGM", "ENO", "PYK"]
    cgraph = build_compound_graph(core_model, [core_model.reactions.get_by_id(i) for i in ids])
    orient_compound_graph(cgraph, model=core_model, use_fba=False)
    drawn = {rid: (rec.main_sub, rec.main_prod) for rid, rec in cgraph.reactions.items()}
    assert drawn["PGI"] == ("g6p_c", "f6p_c")
    assert drawn["FBA"][0] == "fdp_c"
    assert drawn["GAPD"] == ("g3p_c", "13dpg_c")
    assert drawn["PGK"] == ("13dpg_c", "3pg_c")
    assert drawn["PGM"] == ("3pg_c", "2pg_c")
    assert drawn["ENO"] == ("2pg_c", "pep_c")
    D = cgraph.D
    stuck = [n for n in D if D.degree(n) >= 2 and (D.in_degree(n) == 0 or D.out_degree(n) == 0)]
    assert stuck == [], stuck


def test_a_branch_off_the_backbone_leaves_it(core_model):
    """Acetate overflow is acetyl-CoA -> acetyl phosphate -> acetate -> out.
    Neither step carries flux in the default solution, and they were drawn
    acetyl phosphate -> acetyl-CoA (and, one attempt later, acetate feeding
    acetyl-CoA)."""
    from src.layout.compound import build_compound_graph
    from src.layout.direction import orient_compound_graph
    cgraph = build_compound_graph(core_model, list(core_model.reactions))
    orient_compound_graph(cgraph, model=core_model, use_fba=True)
    drawn = {rid: (rec.main_sub, rec.main_prod) for rid, rec in cgraph.reactions.items()}
    assert drawn["PTAr"] == ("accoa_c", "actp_c")
    assert drawn["ACKr"] == ("actp_c", "ac_c")
    assert drawn["ALCD2x"] == ("acald_c", "etoh_c")
    assert drawn["LDH_D"] == ("pyr_c", "lac__L_c".replace("__L", "__D"))


def test_a_nucleotide_being_made_outranks_the_one_paying_for_it():
    """ATP + CMP <=> ADP + CDP: every participant is a carrier, so the tier said
    nothing and ATP -> ADP won on its larger shared skeleton. The curators of
    the Escher maps draw CMP -> CDP. The same for ribonucleotide reductase,
    drawn along glutaredoxin until glutaredoxin was listed as a carrier."""
    model = _optional_model("iJO1366")
    from src.layout.compound import build_compound_graph
    ids = ["CYTK1", "UMPK", "NDPK2", "NDPK3", "RNDR1b", "PDH", "PGK"]
    cgraph = build_compound_graph(model, [model.reactions.get_by_id(i) for i in ids])
    drawn = {rid: {rec.main_sub, rec.main_prod} for rid, rec in cgraph.reactions.items()}
    assert drawn["CYTK1"] == {"cmp_c", "cdp_c"}
    assert drawn["UMPK"] == {"ump_c", "udp_c"}
    assert drawn["NDPK2"] == {"udp_c", "utp_c"}
    assert drawn["NDPK3"] == {"cdp_c", "ctp_c"}
    assert drawn["RNDR1b"] == {"adp_c", "dadp_c"}
    assert drawn["PDH"] == {"pyr_c", "accoa_c"}           # unchanged
    assert drawn["PGK"] == {"3pg_c", "13dpg_c"}


def test_a_main_pair_can_be_set_by_the_user(core_model, tmp_path):
    """Malate synthase joins glyoxylate and acetyl-CoA into malate, and which
    of the two it is drawn from depends on what the map is about. `--pairs`
    takes the reader's word for it."""
    from src.layout import compound
    mals = [core_model.reactions.get_by_id("MALS")]
    before = compound.build_compound_graph(core_model, mals).reactions["MALS"]
    assert (before.main_sub, before.main_prod) == ("glx_c", "mal__L_c")

    listing = tmp_path / "pairs.tsv"
    listing.write_text("# reaction substrate product\nMALS\tmal__L_c\taccoa_c\n", encoding="utf-8")
    try:
        compound.set_pair_overrides(compound.read_pair_overrides(str(listing), core_model))
        after = compound.build_compound_graph(core_model, mals).reactions["MALS"]
        assert (after.main_sub, after.main_prod) == ("accoa_c", "mal__L_c")   # put the right way round
    finally:
        compound.set_pair_overrides(None)

    listing.write_text("MALS glx_c accoa_c\nNOPE a b\nPGK atp_c h2o_c\n", encoding="utf-8")
    with pytest.raises(ValueError) as error:
        compound.read_pair_overrides(str(listing), core_model)
    message = str(error.value)
    assert "same side" in message and "NOPE" in message and "h2o_c" in message


def test_pfba_is_retried_a_hair_below_the_optimum():
    """iJN678 grows, and pFBA's second problem -- least total flux at exactly
    that growth -- came back infeasible from GLPK, so the whole model was drawn
    with no flux to go by. A billionth off the optimum it solves."""
    model = _optional_model("iJN678")
    from src.layout import direction
    direction._flux_cache.pop(id(model), None)
    signs = direction.flux_directions(model)
    assert len(signs) > 400, direction._flux_status.get(id(model))
    assert direction._flux_status[id(model)].startswith("solved")


def test_fast_crossing_counts_agree_with_the_slow_ones(core_model, core_clusters):
    """The benchmarks count crossings with numpy (`bench.crossings`), because the
    pairwise loop took over an hour a model on fCoSE's drawings. The two must
    give the same numbers, on a drawing with curves, lanes and a ring."""
    from src.bench import crossings
    for escher_map in _core_maps(core_model, core_clusters):
        body = escher_map[1]
        assert crossings.meetings(body) == crossings.slow_meetings(body)


def test_a_placeholder_formula_does_not_leave_a_reaction_off_the_map():
    """iSB619 pools six fatty acids into SA_FREE_FA, whose formula is "X", and
    iCHOv1 writes peptide-bound lysine as "HX". A formula was there, so the
    fallback for missing formulae did not fire, every pair scored zero, and the
    reaction was left off its map -- the only reactions with participants in
    108 models that were not drawn."""
    import cobra
    from src.layout.engine import layout_reactions
    model = cobra.Model("placeholder")
    lysine = cobra.Metabolite("lys__L_n", formula="C6H15N2O2", name="L-Lysine", compartment="n")
    bound = cobra.Metabolite("peplys_n", formula="HX", name="Peptidyl-L-lysine", compartment="n")
    pool = cobra.Metabolite("pool_n", formula="X", name="Protein pool", compartment="n")
    made = cobra.Reaction("peplys_synthesis")
    made.add_metabolites({lysine: -1, bound: 1})
    pooled = cobra.Reaction("pooling")
    pooled.add_metabolites({lysine: -2, bound: -1, pool: 1})
    model.add_reactions([made, pooled])
    result = layout_reactions(model, list(model.reactions), "placeholder", use_fba=False)
    assert result is not None
    drawn = {r["bigg_id"] for r in result.escher_map[1]["reactions"].values()}
    assert drawn == {"peplys_synthesis", "pooling"}


def test_map_files_anchor_labels_where_escher_draws_them(core_model, core_clusters, tmp_path):
    """Escher sets label_y as the text's baseline; the placer works with its
    centre line. A file must carry the baseline, so that in the viewer each
    label sits where it was placed, and must read back to the same map."""
    from src.layout import metrics, render
    escher_map = _core_maps(core_model, core_clusters)[0]
    path = tmp_path / "map.json"
    render.save(escher_map, str(path))
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw[0]["label_anchor"] == "baseline"
    node = next(n for n in escher_map[1]["nodes"].values()
                if n["node_type"] == "metabolite" and "label_y" in n)
    key = next(k for k, n in escher_map[1]["nodes"].items() if n is node)
    size = node.get("font_size_base", render.ESCHER_DEFAULT_FONT_BASE) * render.METABOLITE_FONT_FACTOR
    assert raw[1]["nodes"][key]["label_y"] == pytest.approx(node["label_y"] + render.BASELINE_DROP * size)
    back = render.load(str(path))
    assert back[1]["nodes"][key]["label_y"] == pytest.approx(node["label_y"])
    assert metrics.score(back)["label_overlaps"] == metrics.score(escher_map)["label_overlaps"]
    assert render.from_viewer(escher_map) is escher_map       # an unmarked map is left alone


# --- cofactor couples, protons, spines, ladders -----------------------------

def test_a_cofactor_couple_is_not_what_the_reaction_is_about():
    """Glutamine is spent to glutamate, succinyl-CoA to CoA, ATP to ADP; the
    pair drawn is what is left. Each of these was drawn along its couple."""
    from src.layout.compound import build_compound_graph
    model = _optional_model("iJO1366")
    expected = {
        "CTPS2": ("utp_c", "ctp_c"), "GMPS2": ("xmp_c", "gmp_c"),
        "ASNS1": ("asp__L_c", "asn__L_c"), "GTHS": ("glucys_c", "gthrd_c"),
        "HSST": ("hom__L_c", "suchms_c"), "SERAT": ("ser__L_c", "acser_c"),
        "AST": ("arg__L_c", "sucarg_c"), "ADK1": ("amp_c", "adp_c"),
        # Still about the acyl group, or about the carrier itself.
        "PDH": ("pyr_c", "accoa_c"), "PTAr": ("accoa_c", "actp_c"),
        "PFL": ("pyr_c", "accoa_c"), "TRDR": ("trdox_c", "trdrd_c"),
    }
    reactions = [model.reactions.get_by_id(r) for r in expected]
    records = build_compound_graph(model, reactions).reactions
    drawn = {r: (records[r].main_sub, records[r].main_prod) for r in expected}
    assert drawn == expected


def test_protons_are_drawn_where_they_cross_a_membrane(core_model):
    from src.layout.engine import layout_reactions
    ids = ["ATPS4r", "NADH16", "CYTBD", "PFK", "GAPD"]
    body = layout_reactions(core_model, [core_model.reactions.get_by_id(i) for i in ids],
                            "protons").escher_map[1]
    protons = {}
    for reaction in body["reactions"].values():
        ends = {e for s in reaction["segments"].values()
                for e in (s["from_node_id"], s["to_node_id"])}
        protons[reaction["bigg_id"]] = sorted(
            body["nodes"][e]["bigg_id"] for e in ends
            if body["nodes"][e].get("bigg_id") in ("h_c", "h_e", "h2o_c"))
    assert protons == {"ATPS4r": ["h_c", "h_e"], "NADH16": ["h_c", "h_e"],
                       "CYTBD": ["h_c", "h_e"], "PFK": [], "GAPD": []}


def _core_carbon(core_model):
    from src.layout.engine import layout_reactions
    ids = ("PGI PFK FBP FBA TPI GAPD PGK PGM ENO PYK PPS PDH G6PDH2r PGL GND RPI RPE TKT1 "
           "TKT2 TALA CS ACONTa ACONTb ICDHyr AKGDH SUCOAS SUCDi FRD7 FUM MDH ICL MALS PPC PPCK").split()
    return layout_reactions(core_model, [core_model.reactions.get_by_id(i) for i in ids], "core")


def test_glycolysis_is_one_unbroken_line(core_model):
    """Every step from glucose 6-phosphate to pyruvate spans one layer. The
    first used to span seven, pushed down by the pentose phosphate pathway."""
    result = _core_carbon(core_model)
    layer = result.layering.layer_of
    line = ["g6p_c", "f6p_c", "fdp_c", "g3p_c", "13dpg_c", "3pg_c", "2pg_c", "pep_c", "pyr_c"]
    steps = [abs(layer[b] - layer[a]) for a, b in zip(line, line[1:])]
    assert all(s == 1 for i, s in enumerate(steps) if i != 2), steps
    assert steps[2] <= 2, steps                  # through dihydroxyacetone phosphate


def test_the_tca_cycle_turns_clockwise_beside_acetyl_coa(core_model):
    result = _core_carbon(core_model)
    pos = result.pos
    ring = ["oaa_c", "cit_c", "icit_c", "akg_c", "succoa_c", "succ_c", "fum_c", "mal__L_c"]
    area = sum(pos[a][0] * pos[b][1] - pos[b][0] * pos[a][1]
               for a, b in zip(ring, ring[1:] + ring[:1]))
    assert area > 0                              # y grows downwards on the page
    centre = tuple(sum(pos[n][i] for n in ring) / len(ring) for i in (0, 1))
    radius = math.dist(pos["cit_c"], centre)
    assert math.dist(pos["accoa_c"], centre) < 3.5 * radius


def test_a_large_fan_is_a_ladder_without_crossings():
    """Fifty precursors of growth, fanned on one circle, crossed 4165 times."""
    from src.layout.crossings import meetings
    from src.layout.engine import layout_reactions
    model = _optional_model("iSB619")
    growth = max(model.reactions, key=lambda r: len(r.metabolites))
    body = layout_reactions(model, [growth], "growth").escher_map[1]
    assert len(body["nodes"]) > 40
    assert meetings(body)["within"] == 0


def test_network_simplex_finds_the_shortest_layers():
    """Against exhaustive search on small random graphs."""
    import itertools
    import random
    from src.layout.sugiyama import assign_layers
    for seed in range(25):
        rng = random.Random(seed)
        nodes = list(range(6))
        edges = [(a, b) for a, b in itertools.combinations(nodes, 2) if rng.random() < 0.45]
        weight = {e: rng.randint(1, 5) for e in edges}
        cost = lambda layer: sum(weight[e] * (layer[e[1]] - layer[e[0]]) for e in edges)
        got = assign_layers(edges, nodes, weight=lambda u, v: weight[u, v])
        assert all(got[b] > got[a] for a, b in edges)
        best = min(cost(layer) for layer in itertools.product(range(6), repeat=6)
                   if all(layer[b] > layer[a] for a, b in edges)) if edges else 0
        assert cost(got) <= best


def test_a_strip_is_cut_into_slabs_that_keep_their_chains():
    """RECON1's fatty acids run to a few pools in sixty short chains, twenty
    times wider than tall. Cut into rows layer by layer it had 663 crossings."""
    from src.layout.sugiyama import layered_layout
    import networkx as nx
    D = nx.DiGraph()
    for i in range(60):
        nx.add_path(D, [f"acid{i:02d}", f"ester{i:02d}", f"pool{i // 15}"])
    size = {n: 160.0 for n in D}, {n: 80.0 for n in D}
    nx.add_path(D, ["pool0", "all"]); D.add_edges_from((f"pool{k}", "all") for k in (1, 2, 3))
    size = {n: 160.0 for n in D}, {n: 80.0 for n in D}
    pos, layering = layered_layout(D, *size, max_width=2000.0, wrap="slabs")
    assert layering.wrapped
    upright = sum(abs(pos[f"acid{i:02d}"][0] - pos[f"ester{i:02d}"][0]) < 1.0 for i in range(60))
    assert upright >= 55
    xs, ys = zip(*pos.values())
    assert (max(xs) - min(xs)) < 6.0 * (max(ys) - min(ys))


def test_one_methyltransferase_closes_the_methionine_cycle():
    """Every methyltransferase turns SAM into SAH; only one may give up its
    own substrate to close the ring."""
    import layout_v2
    from src.layout.compound import build_compound_graph
    from src.layout.direction import orient_compound_graph

    _optional_model("iMM904")                      # skips where it was not fetched
    model = layout_v2.load_model(os.path.join("data", "bigg", "models", "iMM904.json"))
    wanted = ["NNMT", "DIPS", "UPP3MT", "SAM24MT", "METAT", "AHCi", "METS", "HCYSMT"]
    cgraph = build_compound_graph(model, [model.reactions.get_by_id(r) for r in wanted
                                          if r in model.reactions])
    orient_compound_graph(cgraph, model=model, use_fba=False)
    assert cgraph.canonical_rings
    on_arc = [r for r in ("NNMT", "DIPS", "UPP3MT", "SAM24MT")
              if {cgraph.reactions[r].main_sub, cgraph.reactions[r].main_prod}
              == {"amet_c", "ahcys_c"}]
    assert len(on_arc) <= 1
    pairs = [(cgraph.reactions[r].main_sub, cgraph.reactions[r].main_prod) for r in ("NNMT",)
             if r not in on_arc]
    assert pairs in ([], [("ncam_c", "1mncam_c")])


def test_three_reactions_on_one_ring_step_have_a_line_each():
    """The middle of three lanes has offset zero, which put it on the first."""
    import layout_v2
    from src.layout import engine

    _optional_model("iJO1366")                      # skips where it was not fetched
    model = layout_v2.load_model(os.path.join("data", "bigg", "models", "iJO1366.json"))
    wanted = ["CS", "ACONTa", "ACONTb", "ICDHyr", "AKGDH", "SUCOAS", "SUCDi", "FRD2", "FRD3",
              "FUM", "MDH", "MDH2", "MDH3"]
    body = engine.layout_reactions(model, [model.reactions.get_by_id(r) for r in wanted],
                                   "TCA").escher_map[1]
    mids = {}
    for reaction in body["reactions"].values():
        for segment in reaction["segments"].values():
            node = body["nodes"][str(segment["from_node_id"])]
            if node["node_type"] == "midmarker":
                mids[reaction["bigg_id"]] = (node["x"], node["y"])
    for step in (("SUCDi", "FRD2", "FRD3"), ("MDH", "MDH2", "MDH3")):
        for i, a in enumerate(step):
            for b in step[i + 1:]:
                assert math.dist(mids[a], mids[b]) > 22.0, (a, b)


def test_unrelated_routes_do_not_turn_on_one_spot():
    """Two routes of reactions with nothing in common, bending at one point,
    read as one line that branches; one of them steps aside."""
    from types import SimpleNamespace
    from src.layout import render

    def node(kind, x, y):
        return {"node_type": kind, "x": float(x), "y": float(y), "node_is_primary": True}

    nodes = {"a": node("metabolite", 0, 0), "p": node("multimarker", 0, 300),
             "q": node("multimarker", 300, 300), "b": node("metabolite", 300, 600),
             "c": node("metabolite", 600, 0), "r": node("multimarker", 600, 300),
             "s": node("multimarker", 300, 300), "d": node("metabolite", 300, -300)}

    def chain(*ids):
        return {"segments": {str(i): {"from_node_id": u, "to_node_id": v, "b1": None, "b2": None}
                             for i, (u, v) in enumerate(zip(ids, ids[1:]))}}

    builder = SimpleNamespace(nodes=nodes, reactions={"R1": chain("a", "p", "q", "b"),
                                                      "R2": chain("c", "r", "s", "d")})
    fixed = {k: (nodes[k]["x"], nodes[k]["y"]) for k in "abcd"}
    render._part_corners(builder)
    assert math.dist((nodes["q"]["x"], nodes["q"]["y"]),
                     (nodes["s"]["x"], nodes["s"]["y"])) >= render.CORNER_GAP
    assert fixed == {k: (nodes[k]["x"], nodes[k]["y"]) for k in "abcd"}
    for reaction in builder.reactions.values():         # still orthogonal
        for q in reaction["segments"].values():
            u, v = nodes[q["from_node_id"]], nodes[q["to_node_id"]]
            assert u["x"] == v["x"] or u["y"] == v["y"]


def _shaft_free_heads(escher_map):
    """Arrowheads on a primary metabolite whose line turns under the disc, so
    that nothing is seen behind the head."""
    nodes = escher_map[1]["nodes"]
    out = []
    for reaction in escher_map[1]["reactions"].values():
        makes = {m["bigg_id"] for m in reaction["metabolites"]
                 if m["coefficient"] > 0 or reaction["reversibility"]}
        at = {}
        for segment in reaction["segments"].values():
            for end in (segment["from_node_id"], segment["to_node_id"]):
                at.setdefault(end, []).append(segment)
        for segment in reaction["segments"].values():
            for m, t in ((segment["from_node_id"], segment["to_node_id"]),
                         (segment["to_node_id"], segment["from_node_id"])):
                node, turn = nodes[m], nodes[t]
                if (node["node_type"] != "metabolite" or not node["node_is_primary"]
                        or node["bigg_id"] not in makes or segment.get("b1")):
                    continue
                dx, dy = node["x"] - turn["x"], node["y"] - turn["y"]
                length = math.hypot(dx, dy)
                if not 1.0 <= length < 34.0:
                    continue
                for after in at[t]:
                    if after is segment:
                        continue
                    far = nodes[after["to_node_id"] if after["from_node_id"] == t
                                else after["from_node_id"]]
                    ex, ey = turn["x"] - far["x"], turn["y"] - far["y"]
                    if dx * ex + dy * ey > 0.9 * length * math.hypot(ex, ey):
                        break
                else:
                    out.append((reaction["bigg_id"], node["bigg_id"]))
    return out


def test_an_arrowhead_has_a_line_behind_it(core_model, core_clusters, monkeypatch):
    """Nudging a run aside left the step under the metabolite's disc: 5,197
    heads in the collection pointed at a compound from nowhere. What is left is
    where every way out would run into something else."""
    from src.layout import render
    from src.layout.engine import layout_reactions
    from layout_v2 import merge_by_function
    name, reactions = max(merge_by_function(core_clusters, max_size=120).items(),
                          key=lambda kv: (len(kv[1]), kv[0]))

    def heads():
        return len(_shaft_free_heads(layout_reactions(core_model, reactions, name).escher_map))

    assert heads() <= 1
    monkeypatch.setattr(render, "_lead_out", lambda builder: None)
    assert heads() >= 3


def test_a_turn_under_a_disc_moves_out_along_its_route():
    from types import SimpleNamespace
    from src.layout import render

    def node(kind, x, y):
        return {"node_type": kind, "x": float(x), "y": float(y), "node_is_primary": True}

    def build(length, blocker=None):
        nodes = {"m": node("metabolite", 0, 0), "t": node("multimarker", 20, 0),
                 "u": node("multimarker", 20, length), "v": node("multimarker", 300, length)}
        if blocker:
            nodes["x"] = node("metabolite", *blocker)
        ids = "mtuv"
        segments = {str(i): {"from_node_id": a, "to_node_id": b, "b1": None, "b2": None}
                    for i, (a, b) in enumerate(zip(ids, ids[1:]))}
        builder = SimpleNamespace(nodes=nodes, reactions={"R": {"segments": segments}})
        render._lead_out(builder)
        return builder

    long = build(300)
    assert (long.nodes["t"]["x"], long.nodes["t"]["y"]) == (20.0, render.LEAD_OUT[0])
    short = build(30)                       # no room for a turn: the step is dropped
    assert "t" not in short.nodes
    ends = [(s["from_node_id"], s["to_node_id"]) for s in short.reactions["R"]["segments"].values()]
    assert ends == [("m", "u"), ("u", "v")]


def test_labels_are_measured_in_the_font_escher_sets():
    """At 0.58 em a character, capitals came out wider than their box and were
    drawn across the line the box had been kept off."""
    from src.layout import render, textmetrics
    for text in ("ACONTa", "GAPD", "glyoxylate", "D-Fructose 6-phosphate"):
        width, _h = render.label_box(text, 20.0, render.REACTION_FONT_FACTOR)
        assert width == pytest.approx(
            20.0 * render.REACTION_FONT_FACTOR * textmetrics.arial_bold(text))
    assert render.text_em("MMMM") > 4 * render.CHAR_WIDTH_RATIO > render.text_em("illi")


def test_stock_labels_are_clean_in_escher_as_distributed(core_model, core_clusters, tmp_path):
    """Escher as distributed writes full ids at 20 and 30 px whatever the map
    says; `--stock-labels` places the labels for that."""
    import layout_v2
    from src.layout import metrics, render
    from src.layout.engine import LAYER_GAP
    name, reactions = _largest_cluster(core_model, core_clusters)
    made = layout_v2.emit(core_model, reactions, name, str(tmp_path), False, True,
                          False, LAYER_GAP, stock_labels=True)
    path = next(p for p in tmp_path.iterdir() if p.suffix == ".json")
    written = render.from_viewer(render.as_stock(json.loads(path.read_text(encoding="utf-8"))))
    values = metrics.score(written)
    assert (values["label_overlaps"], values["label_on_node"], values["label_on_edge"]) == (0, 0, 0)
    assert all(n["label_text"] == n["bigg_id"] for n in made[1]["nodes"].values()
               if n["node_type"] == "metabolite")


def test_the_finishing_passes_only_ever_help(core_model, core_clusters, monkeypatch):
    """A run takes the track, and a reaction's cofactors the place, that crosses
    least -- and not at the price of ink on a compound or on an arrow."""
    from src.layout import metrics, render
    from src.layout.crossings import meetings
    from src.layout.engine import layout_reactions
    from layout_v2 import merge_by_function
    name, reactions = max(merge_by_function(core_clusters, max_size=120).items(),
                          key=lambda kv: (len(kv[1]), kv[0]))

    def drawn():
        made = layout_reactions(core_model, reactions, name).escher_map
        return (meetings(made[1])["cross"], metrics.ink_on_nodes(made)["line_on_node"],
                sorted(r["bigg_id"] for r in made[1]["reactions"].values()),
                sorted(n["bigg_id"] for n in made[1]["nodes"].values()
                       if n["node_type"] == "metabolite"))

    after = drawn()
    for name_of in ("_uncross_runs", "_reseat_fans"):
        monkeypatch.setattr(render, name_of, lambda builder: None)
    before = drawn()
    assert after[0] < before[0] and after[1] <= before[1]
    assert after[2:] == before[2:]              # nothing gained or lost on the way


def _hand_drawn(nodes, chains):
    """A builder holding these nodes and {reaction: [(from, to[, b1, b2])]}."""
    from types import SimpleNamespace
    made = {k: {"node_type": kind, "x": float(x), "y": float(y), "bigg_id": k,
                "node_is_primary": primary}
            for k, (kind, x, y, primary) in nodes.items()}
    reactions = {}
    for rid, segments in chains.items():
        reactions[rid] = {"_anchor": (0.0, 0.0), "label_x": 0.0, "label_y": 0.0, "segments": {
            str(i): {"from_node_id": seg[0], "to_node_id": seg[1],
                     "b1": seg[2] if len(seg) > 2 else None,
                     "b2": seg[3] if len(seg) > 2 else None}
            for i, seg in enumerate(segments)}}
    return SimpleNamespace(nodes=made, reactions=reactions)


def test_two_nested_routes_are_drawn_without_a_crossing():
    """a->d and b->c, one turning inside the other: on the wrong tracks they
    cross twice, on the right ones not at all."""
    from src.layout import render
    from src.layout.crossings import meetings
    M, T = "metabolite", "multimarker"
    builder = _hand_drawn(
        {"a": (M, 0, 0, True), "a1": (T, 0, 180, True), "a2": (T, 600, 180, True),
         "d": (M, 600, 0, True),
         "b": (M, 200, 0, True), "b1": (T, 200, 210, True), "b2": (T, 400, 210, True),
         "c": (M, 400, 0, True)},
        {"R1": [("a", "a1"), ("a1", "a2"), ("a2", "d")],
         "R2": [("b", "b1"), ("b1", "b2"), ("b2", "c")]})

    def crossings():
        body = {"nodes": builder.nodes, "reactions": builder.reactions}
        return meetings(body)["cross"]

    assert crossings() == 2
    render._uncross_runs(builder)
    assert crossings() == 0
    assert (builder.nodes["a"]["y"], builder.nodes["d"]["x"]) == (0.0, 600.0)
    assert builder.nodes["b1"]["y"] == builder.nodes["b2"]["y"]


def test_cofactors_move_off_another_reactions_line():
    from src.layout import render
    from src.layout.crossings import meetings
    M, T, C = "metabolite", "multimarker", "midmarker"
    down = (0.0, 1.0)
    atp = render._stub_positions((0.0, 270.0), down, 1, 1, False)[0]
    adp = render._stub_positions((0.0, 330.0), down, 1, 1, True)[0]
    b1, b2 = render._bezier_to_stub((0.0, 270.0), atp, down, False)
    c1, c2 = render._bezier_to_stub((0.0, 330.0), adp, down, True)
    wall = (atp[0] / 2.0)
    builder = _hand_drawn(
        {"s": (M, 0, 0, True), "i": (T, 0, 270, True), "m": (C, 0, 300, True),
         "o": (T, 0, 330, True), "p": (M, 0, 600, True),
         "atp": (M, *atp, False), "adp": (M, *adp, False),
         "u": (M, wall, -200, True), "v": (M, wall, 800, True)},
        {"R": [("s", "i"), ("i", "m"), ("m", "o"), ("o", "p"),
               ("atp", "i", b2, b1), ("o", "adp", c1, c2)],
         "X": [("u", "v")]})
    body = {"nodes": builder.nodes, "reactions": builder.reactions}
    assert meetings(body)["cross"] == 2
    render._reseat_fans(builder)
    assert meetings(body)["cross"] == 0
    assert builder.nodes["atp"]["x"] * wall < 0 and builder.nodes["adp"]["x"] * wall < 0
