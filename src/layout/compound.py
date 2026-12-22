"""Primary-compound reduction (layout_algorithm.md S1).

Collapses the bipartite reaction/metabolite graph into a sparse *directed*
graph over primary metabolites, one edge per reaction, plus a table of side
(cofactor) metabolites per reaction. This is the representation curated KEGG
and Escher maps are drawn in, and it is what makes an orthogonal drawing
possible at all: in the bipartite graph every reaction node has degree 4-8.
"""

import math
from dataclasses import dataclass, field

import networkx as nx

from . import identity
from .formula import parse_formula, moiety_score

# Prior, not the rule. Metabolites outside this list are still detected as
# cofactors by connectivity; the list exists so that a small subsystem, where
# nothing looks high-degree locally, still gets ATP/NAD(P)H right.
CURATED_COFACTORS = {
    "h", "h2o", "o2", "co2", "pi", "ppi", "pppi", "nh4", "nh3", "so4", "so3",
    "atp", "adp", "amp", "gtp", "gdp", "gmp", "utp", "udp", "ump", "ctp",
    "cdp", "cmp", "itp", "idp", "imp", "datp", "dadp", "damp", "dgtp", "dctp",
    "dttp", "nad", "nadh", "nadp", "nadph", "fad", "fadh2", "fmn", "fmnh2",
    "coa", "q8", "q8h2", "mqn8", "mql8", "q6", "q6h2", "thf", "mlthf",
    "methf", "5mthf", "10fthf", "trdox", "trdrd", "gthox", "gthrd",
    "na1", "k", "cl", "ca2", "mg2", "fe2", "fe3", "mn2", "zn2", "cu2",
    "cobalt2", "hco3", "h2o2", "no", "no2", "no3", "n2", "h2", "h2s",
    # Electron carriers the list did not know: see REDOX_CARRIERS.
    "grxox", "grxrd", "flxr", "flxso", "fldox", "fldrd", "ficytC", "focytC",
    "ficytb5", "focytb5", "2dmmq8", "2dmmql8", "q10", "q10h2",
    "thbpt", "thbpt4acam", "dhbpt",
}

# Glutaredoxin, flavodoxin, cytochromes c and b5, demethylmenaquinone,
# ubiquinone-10 and tetrahydrobiopterin: each is reduced in one reaction and
# oxidised in the next, like thioredoxin and Q8, which were already listed.
# Without them ribonucleotide reductase was drawn glutaredoxin(red) ->
# glutaredoxin(ox) with ADP -> dADP as its side branch, and phenylalanine
# hydroxylase along tetrahydrobiopterin -- 12 of the 49 reactions on which
# MetaCarto and the curators of the Escher maps drew different pairs.
REDOX_CARRIERS = {
    "grxox", "grxrd", "flxr", "flxso", "fldox", "fldrd", "ficytC", "focytC",
    "ficytb5", "focytb5", "2dmmq8", "2dmmql8", "q10", "q10h2",
    "thbpt", "thbpt4acam", "dhbpt",
}

# Not drawn where they only balance a reaction. Curated maps omit those
# protons and that water -- t1 draws zero of each -- because they participate
# in most reactions and carry no information when they do. They accounted for
# roughly 30% of every disc in the emitted figures. A proton that *crosses a
# membrane* is a different matter, and is drawn: see `drawn_sides`.
SUPPRESSED = {"h", "h2o"}

# Never drawn as a primary (large, coloured) node, whatever the main-pair
# search decided, unless a map has no other chemistry at all. A big orange ATP
# reads as a pathway intermediate.
NEVER_PRIMARY = {
    "atp", "adp", "amp", "gtp", "gdp", "gmp", "utp", "udp", "ump", "ctp",
    "cdp", "cmp", "pi", "ppi", "pppi", "nad", "nadh", "nadp", "nadph",
    "fad", "fadh2", "fmn", "fmnh2", "coa", "co2", "o2", "h2o2", "nh4",
    "gthrd", "gthox", "q8", "q8h2", "mqn8", "mql8", "trdox", "trdrd",
    "h", "h2o",
} | REDOX_CARRIERS

# Carriers that are also what a nucleotide pathway is made of. Where every
# participant of a reaction is a carrier the tier used to say nothing and raw
# chemistry decided -- and in a nucleoside-phosphate kinase (ATP + CMP <=> ADP +
# CDP) that is ATP -> ADP, the larger shared skeleton. The curators of the
# Escher maps draw CMP -> CDP there, every time. These count half as much as
# any other carrier, so between two carrier pairs the nucleotide being made
# wins over the one paying for it.
_BUILDING_BLOCKS = {"gtp", "gdp", "gmp", "utp", "udp", "ump", "ctp", "cdp", "cmp"}


def _carrier_weight(met_id):
    base = strip_compartment(met_id)
    if base not in NEVER_PRIMARY:
        return 0
    return 1 if base in _BUILDING_BLOCKS else 2


# --- cofactor couples -------------------------------------------------------
#
# Whether a compound is a cofactor depends on the reaction, not only on the
# compound. Glutamine is a pathway metabolite; in CTP synthase it is spent to
# glutamate to pay for an amino group, exactly as ATP is spent to ADP. A list
# of carriers cannot say so, and read one compound at a time CTP synthase was
# drawn glutamine -> glutamate, GMP synthase XMP -> glutamate, homoserine
# succinyltransferase succinyl-CoA -> succinylhomoserine and glutathione
# synthetase gamma-glutamylcysteine -> ADP.
#
# So couples are recognised first: two forms of one carrier on opposite sides
# of a reaction, one charged and one spent. What is left when they are set
# aside is what the reaction is about. Each couple is textbook biochemistry --
# phosphoryl, electron, amino, methyl, sulfuryl and acyl transfer -- and is
# written down as such. The rule was prompted by disagreements with KEGG, so
# agreement with KEGG afterwards is not independent evidence for it.
_COUPLES = tuple(frozenset(c) for c in (
    ("atp", "adp"), ("atp", "amp"), ("nad", "nadh"), ("nadp", "nadph"),
    ("fad", "fadh2"), ("fmn", "fmnh2"), ("q8", "q8h2"), ("q6", "q6h2"),
    ("q10", "q10h2"), ("mqn8", "mql8"), ("2dmmq8", "2dmmql8"),
    ("trdox", "trdrd"), ("grxox", "grxrd"), ("flxr", "flxso"),
    ("fldox", "fldrd"), ("ficytC", "focytC"), ("ficytb5", "focytb5"),
    ("gthox", "gthrd"), ("thbpt", "dhbpt"), ("thbpt", "thbpt4acam"),
    ("gln__L", "glu__L"),       # amide nitrogen
    ("glu__L", "akg"),          # transamination
    ("amet", "ahcys"),          # methyl
    ("paps", "pap"),            # sulfuryl
))
# Nucleotides that a pathway may also be about: a couple only when spent, and
# only when no adenylate couple is what drives the reaction.
_PAYING = ({"nad", "nadh"}, {"nadp", "nadph"}, {"atp", "adp"}, {"atp", "amp"})
_SPENT_COUPLES = (("gtp", "gdp"), ("utp", "udp"), ("ctp", "cdp"), ("itp", "idp"))
# A 2-oxoglutarate-dependent dioxygenase burns 2-oxoglutarate to succinate to
# oxidise something else. Without O2 the same two compounds are the TCA cycle.
_DIOXYGENASE = ("akg", "succ")
# What carries an acyl group, and what an acyl group is loaded onto to be
# carried further. Loading carnitine is about the acyl group, not carnitine.
_ACYL_CARRIERS = ("coa", "ACP")
_ACYL_VEHICLES = {"coa", "ACP", "crn"}
USE_COUPLES = True             # benchmarks switch this off
_COUPLE_TIER = 6               # past any two carriers, and past `moved`


def _key(met_id):
    """`canonical`, with the couples' few non-currency members recognised by
    KEGG id or name as well, so that they are found however a model spells
    them."""
    base = identity.canonical(met_id)
    if base in _COUPLE_KEYS:
        return base
    for kegg_id in sorted(identity.kegg(met_id)):
        if kegg_id in _COUPLE_KEGG:
            return _COUPLE_KEGG[kegg_id]
    return _COUPLE_NAMES.get(identity.name(met_id), base)


_COUPLE_KEGG = {"C00064": "gln__L", "C00025": "glu__L", "C00026": "akg",
                "C00042": "succ", "C00019": "amet", "C00021": "ahcys",
                "C00053": "paps", "C00054": "pap", "C00229": "ACP",
                "C00318": "crn", "C00487": "crn"}
_COUPLE_NAMES = {name: key for key, names in {
    "gln__L": ("l-glutamine", "glutamine"),
    "glu__L": ("l-glutamate", "glutamate", "l-glutamic acid"),
    "akg": ("2-oxoglutarate", "alpha-ketoglutarate", "oxoglutarate", "akg"),
    "succ": ("succinate", "succinic acid"),
    "amet": ("s-adenosyl-l-methionine", "s-adenosylmethionine"),
    "ahcys": ("s-adenosyl-l-homocysteine", "s-adenosylhomocysteine"),
    "paps": ("3'-phosphoadenylyl sulfate", "3'-phospho-5'-adenylyl sulfate", "paps"),
    "pap": ("adenosine 3',5'-bisphosphate", "pap"),
    "ACP": ("acyl-carrier protein", "acyl carrier protein", "acp"),
    "crn": ("l-carnitine", "carnitine"),
}.items() for name in names}
_COUPLE_KEYS = (frozenset().union(*_COUPLES) | set(_DIOXYGENASE) | _ACYL_VEHICLES
                | {x for couple in _SPENT_COUPLES for x in couple})


def _loaded(donor, carrier, formulas):
    """True if `donor` is `carrier` with a carbon group on it, by formula."""
    d, c = formulas.get(donor) or {}, formulas.get(carrier) or {}
    if not d or not c or d.get("C", 0) <= c.get("C", 0):
        return False
    return all(d.get(e, 0) >= n for e, n in c.items() if e in ("N", "P", "S"))


def cofactor_couples(subs, prods, formulas):
    """[(substrate, product)] that are two forms of one carrier in a reaction.

    Each compound is in one couple at most, the first that claims it: in
    adenosine kinase ATP is spent to ADP, and the AMP beside it is the product.
    """
    keys = {m: _key(m) for m in list(subs) + list(prods)}
    found, taken = [], set()

    def claim(match):
        for s in sorted(subs):
            for p in sorted(prods):
                if s not in taken and p not in taken and match(s, p):
                    found.append((s, p))
                    taken.update((s, p))

    for couple in _COUPLES:
        claim(lambda s, p: frozenset((keys[s], keys[p])) == couple)
    if not any({keys[s], keys[p]} <= {"atp", "adp", "amp"} for s, p in found):
        claim(lambda s, p: (keys[s], keys[p]) in _SPENT_COUPLES)
    if "o2" in {identity.canonical(m) for m in subs}:
        claim(lambda s, p: (keys[s], keys[p]) == _DIOXYGENASE)
    # Every acyl form, not one: a condensation can load two.
    for s in subs:
        for p in prods:
            if (keys[p] in _ACYL_CARRIERS and _loaded(s, p, formulas)
                    or keys[s] in _ACYL_CARRIERS and _loaded(p, s, formulas)):
                found.append((s, p))
    return found


def _outside_couples(s, p, members, cargo, formulas):
    """Can s -> p be what the reaction is about once its couples are set aside?

    Both must be organic. `cargo` is the number of carbons in the acyl group
    being transferred, 0 in any other reaction. The acceptor of an acyl group
    is the backbone (homoserine -> O-succinylhomoserine, glycerol 3-phosphate
    -> lysophosphatidate) unless it is
      - a vehicle or a nucleotide: phosphotransacetylase, carnitine
        acyltransferase and pyruvate formate-lyase are about the acyl group;
      - a small amine taking a larger group: conjugation of a bile acid with
        glycine, or 8-amino-7-oxononanoate from pimeloyl-CoA and alanine,
        follows the group, and the amino acid is what is added to it.
    """
    if s in members or p in members:
        return False
    fs, fp = formulas.get(s) or {}, formulas.get(p) or {}
    least = 2 if cargo else 1
    if fs.get("C", 0) < least or fp.get("C", 0) < least:
        return False
    if "co2" in (identity.canonical(s), identity.canonical(p)):
        return False
    weight = _carrier_weight(s) + _carrier_weight(p)
    if cargo:
        if weight or {_key(s), _key(p)} & _ACYL_VEHICLES:
            return False
        small = min((fs, fp), key=lambda f: f.get("C", 0))
        if small.get("N", 0) and not small.get("P", 0) and small["C"] <= 6 and small["C"] < cargo:
            return False
    return weight <= 3


# Multiplicative, not additive: a cofactor pair such as ATP -> ADP shares a
# large absolute skeleton, so an additive penalty would need retuning per
# model. Scaling the score instead is unit-free and holds across models.
_COFACTOR_DAMPING = 0.88


@dataclass
class ReactionRecord:
    rid: str
    name: str
    reversible: bool
    stoichiometry: dict
    main_sub: str = None
    main_prod: str = None
    consumed: list = field(default_factory=list)   # side metabolites, substrate side
    produced: list = field(default_factory=list)   # side metabolites, product side
    is_boundary: bool = False
    genes: str = ""


@dataclass
class CompoundGraph:
    D: nx.DiGraph                 # primary metabolites; edge attr 'rxns' = [reaction id]
    reactions: dict               # reaction id -> ReactionRecord
    metabolites: dict             # metabolite id -> {name, formula, compartment, degree, virtual}
    roles: dict                   # metabolite id -> 'source' | 'sink'
    cofactor_score: dict          # metabolite id -> [0, 1]
    # Canonical cycles (TCA, urea, ...) set by direction.orient_compound_graph,
    # each a node list in its textbook direction. find_rings takes them first.
    canonical_rings: list = field(default_factory=list)


def strip_compartment(met_id):
    """The compound behind a metabolite id, in the vocabulary of the lists above.

    'atp_c' -> 'atp'. For a model that does not spell ids the BiGG way,
    currency is recognised from its annotation, formula or name instead, so
    Human-GEM's `MAM01371c` is 'atp' here too; see `identity`.
    """
    return identity.canonical(met_id)


def drawn_sides(stoichiometry, *sides):
    """Each side's metabolites that are drawn, given the reaction's
    stoichiometry.

    Protons and water are left out where they only balance the equation. One
    that the reaction moves between compartments is what the reaction does:
    without it NADH dehydrogenase, the cytochrome oxidases, ATP synthase and
    every proton symporter lost the proton gradient that couples them, and
    ATP synthase read as ADP + Pi -> ATP with nothing driving it.
    """
    consumed = {identity.species(m) for m, c in stoichiometry.items() if c < 0}
    produced = {identity.species(m) for m, c in stoichiometry.items() if c > 0}
    crossing = consumed & produced
    return [[m for m in side if strip_compartment(m) not in SUPPRESSED
             or identity.species(m) in crossing]
            for side in sides]


def compute_cofactor_scores(model):
    """Score in [0, 1]: how cofactor-like each metabolite is.

    Connectivity is measured on the *whole* model, not on the subsystem being
    drawn -- a metabolite in 200 reactions is currency wherever it appears,
    even if the current subsystem happens to use it twice.
    """
    identity.register(model)
    degrees = {m.id: len(m.reactions) for m in model.metabolites}
    if not degrees:
        return {}

    ordered = sorted(degrees.values())
    n = len(ordered)
    # Connectivity contributes nothing below the 85th percentile and ramps to
    # 1.0 at the 98th.
    lo = ordered[max(0, min(n - 1, int(0.85 * n)))]
    hi = ordered[max(0, min(n - 1, int(0.98 * n)))]

    scores = {}
    for met_id, deg in degrees.items():
        if hi > lo:
            by_degree = (deg - lo) / (hi - lo)
        else:
            by_degree = 1.0 if deg >= hi else 0.0
        by_degree = max(0.0, min(1.0, by_degree))
        by_prior = 1.0 if strip_compartment(met_id) in CURATED_COFACTORS else 0.0
        scores[met_id] = max(by_degree, by_prior)
    return scores


# `_COFACTOR_CUTOFF = 0.5` used to live here, from when the tier was a
# threshold on the connectivity score. The tier has been membership of
# NEVER_PRIMARY since, and nothing read the constant -- but the ablation
# harness went on patching it, so `no_cofactor_tiering` silently measured
# nothing and reported the carrier constraint as worth zero. It is deleted
# rather than left in place so that cannot happen again.


def _candidate_pairs(rxn, formulas, cofactor_score, degrees):
    """Rank candidate (substrate, product) main pairs for one reaction.

    Cofactor-ness is applied as a *tier*, not only as a score penalty. Carrier
    chemistry is the reason: CoA -> acetyl-CoA shares 21 carbons and scores far
    higher than pyruvate -> acetyl-CoA, so any purely additive or multiplicative
    penalty has to be tuned until it happens to invert that one comparison.
    Tiering states the actual rule instead -- a curated/high-degree cofactor is
    never a backbone member while a non-cofactor alternative exists on its side
    -- and degrades gracefully: when *every* participant is currency (H2O_e ->
    H2O_c transport, ion exchange, NAD biosynthesis) the whole reaction sits in
    one tier and raw chemistry decides.

    Returns [(substrate, product, score)] within the best available tier,
    best first.
    """
    subs = [m.id for m, c in rxn.metabolites.items() if c < 0]
    prods = [m.id for m, c in rxn.metabolites.items() if c > 0]
    if not subs or not prods:
        return []
    names = {m.id: (m.name or m.id) for m in rxn.metabolites}
    # Compounds the reaction carries across a membrane. An antiporter
    # (succ_c + mal_m -> succ_m + mal_c) converts nothing, but malate ->
    # succinate shares the whole C4 skeleton and, on a whole model, closes a
    # cycle through fumarate -- so it won, MitoMammal's succinate/malate carrier
    # was drawn as a chord across the TCA cycle, and ring closure pulled it into
    # the TCA map. Yeast's citrate/isocitrate carrier, the ornithine/citrulline
    # carrier across the urea cycle and the ADP/ATP translocase were drawn as
    # conversions the same way. A pair joining a carried compound to a
    # *different* one goes in a tier of its own; the carried compound paired
    # with itself is always available instead.
    moved = ({identity.species(s) for s in subs}
             & {identity.species(p) for p in prods})

    # Set the couples aside, if a transformation of something else is left.
    couples = cofactor_couples(subs, prods, formulas) if USE_COUPLES else []
    aside, halves, pays, loaded = set(), {}, set(), set()
    if couples:
        members = {m for couple in couples for m in couple}
        # Even where nothing else is left, half a couple is no partner for a
        # compound outside it: carbamate kinase is CO2 -> carbamoyl phosphate,
        # not ATP -> carbamoyl phosphate. An acyl form is, being half cargo.
        # Nor is a compound made in excess of its couple: adenylate kinase
        # turns ATP and AMP into two ADP, one of them out of the AMP.
        amount = {m.id: abs(c) for m, c in rxn.metabolites.items()}
        for s, p in couples:
            if not {_key(s), _key(p)} & set(_ACYL_CARRIERS):
                if amount[s] <= amount[p]:
                    halves[s] = p
                if amount[p] <= amount[s]:
                    halves[p] = s
        # Two carrier couples and nothing else: NADPH pays for the glutathione
        # that glutathione reductase makes, and for the thioredoxin.
        pays = {m for s, p in couples if {_key(s), _key(p)} in _PAYING for m in (s, p)}
        if len({frozenset(c) for c in couples}) < 2 or all(m in pays for m in members):
            pays = set()
        cargo = max([abs((formulas.get(s) or {}).get("C", 0)
                         - (formulas.get(p) or {}).get("C", 0))
                     for s, p in couples if {_key(s), _key(p)} & set(_ACYL_CARRIERS)],
                    default=0)
        if any(_outside_couples(s, p, members, cargo, formulas)
               and moiety_score(formulas.get(s, {}), formulas.get(p, {}))
               and not (identity.species(s) != identity.species(p)
                        and moved & {identity.species(s), identity.species(p)})
               for s in subs for p in prods):
            aside = members
        elif cargo:
            # The acyl group is then the point, and its loaded form is on the
            # line: pyruvate formate-lyase makes acetyl-CoA, and formate leaves.
            loaded = {m for couple in couples
                      if {_key(x) for x in couple} & set(_ACYL_CARRIERS)
                      for m in couple if _key(m) not in _ACYL_CARRIERS}

    candidates = []
    unscored = []
    for s in subs:
        for p in prods:
            if s == p:
                continue
            cof_s = cofactor_score.get(s, 0.0)
            cof_p = cofactor_score.get(p, 0.0)
            # The curated list outranks the connectivity score.
            #
            # `compute_cofactor_scores` is a connectivity percentile, and on a
            # genome-scale model it saturates: in iJO1366 pyruvate and
            # acetyl-CoA both score 1.000, exactly like NAD. Every participant
            # of pyruvate dehydrogenase therefore landed in the same tier, the
            # tier carried no signal, the damping cancelled, and the ranking
            # fell back to raw shared chemistry -- which picks NAD -> NADH,
            # because they share an entire ADP-ribose skeleton. PDH is the
            # example this module's own docstring uses to explain why tiering
            # exists, and it was drawing the cofactor pair as the backbone.
            # Acetyl-CoA synthetase was drawing CoA -> acetyl-CoA for the same
            # reason.
            #
            # NEVER_PRIMARY was defined here for exactly this and then consulted
            # only by the renderer. Weighted above the score tier it degrades
            # the same graceful way: when every participant is on the list
            # (water transport, ion exchange) all pairs tie and raw chemistry
            # still decides.
            # Only the curated list tiers. The connectivity percentile stays
            # as the damping term below, where a continuous score belongs.
            #
            # Tiering on it as well was measured and dropped: against the
            # substrate/product pairs KEGG's curators drew, across four models,
            # it cost 0.9, 0.4 and 0.7 points of agreement and gained nothing
            # on the fourth. It saturates -- pyruvate and acetyl-CoA score
            # 1.000 in iJO1366, the same as NAD -- so as a *threshold* it fires
            # on ordinary metabolites and adds noise, while as a weight it
            # still orders candidates usefully.
            tier = _carrier_weight(s) + _carrier_weight(p)
            if (identity.species(s) != identity.species(p)
                    and moved & {identity.species(s), identity.species(p)}):
                tier += 5          # above any two carriers
            if s in aside or p in aside:
                tier += _COUPLE_TIER
            elif (s in halves or p in halves) and p != halves.get(s) and s != halves.get(p):
                tier += 1
            elif s in pays and p in pays:
                tier += 1
            elif loaded and not loaded & {s, p}:
                tier += 1

            value = moiety_score(formulas.get(s, {}), formulas.get(p, {}))
            if not value and identity.species(s) == identity.species(p):
                # The same compound on both sides is a transport step, even
                # when it has no skeleton to share. H+ -> H+ scores zero, and
                # MitoMammal's two proton-escape reactions (h_e <=> h_c,
                # h_e <=> h_m) were dropped from every map for it. Protons and
                # water rank last, so a symport carries its cargo and not its
                # proton: phosphate-proton symport (PIt2r) draws Pi -> Pi.
                value = 0.1 if identity.canonical(s) in SUPPRESSED else 1.0
            elif not value and not (formulas.get(s) and formulas.get(p)):
                # No formula to compare. Plenty of reconstructions leave them
                # blank -- iMM1415, iYL1228 and iSynCJ816 have none at all --
                # and a zero here dropped the reaction from the map without a
                # word: 88% of iMM1415 went undrawn. The names stand in for the
                # skeleton: "D-glucose" and "D-glucose 6-phosphate" share most
                # of theirs, UDP-glucose and glycogen little. A flat score here
                # instead picked pairs alphabetically and tangled every such
                # map. It stays below any formula-backed score.
                value = 0.05 + 0.9 * _name_similarity(names.get(s, s), names.get(p, p))
            # Soft damping still orders candidates *within* a tier.
            value *= (1.0 - _COFACTOR_DAMPING * cof_s) * (1.0 - _COFACTOR_DAMPING * cof_p)
            # Tie-breakers: prefer the less connected pair, and a pair that
            # stays in one compartment -- a transport step should read as one
            # arrow, not as a compartment change bolted onto a chemical change.
            # Both are multiplicative and bounded. Subtracting an absolute
            # constant instead lets connectivity swamp the score outright on a
            # genome-scale model, where H2O sits in thousands of reactions:
            # catalase and CO2 transport then score negative, get filtered, and
            # the reaction silently vanishes from the map.
            connectivity = min(degrees.get(s, 0) + degrees.get(p, 0), 2000)
            value *= (1.0 - 0.1 * connectivity / 2000.0)
            if identity.compartment(s) == identity.compartment(p):
                value *= 1.02
            if value > 0.0:
                candidates.append((tier, -value, s, p))
            else:
                unscored.append((tier, s, p))

    if not candidates:
        # Formulae are present and no pair shares an atom. That is what a
        # placeholder formula does: iSB619 pools six fatty acids into
        # SA_FREE_FA, formula "X", and iCHOv1 writes peptide-bound lysine as
        # "HX". The missing-formula branch above does not fire, because a
        # formula *is* there, so every pair scored zero and the reaction was
        # left off its map without a word -- 17 reactions in the corpus, the
        # only ones with participants that were not drawn. The names decide,
        # as they do where there is no formula at all. Only when nothing
        # scored: a zero pair must not enter a tier a scored pair is in.
        candidates = [
            (tier, -(0.05 + 0.9 * _name_similarity(names.get(s, s), names.get(p, p))), s, p)
            for tier, s, p in unscored]
    if not candidates:
        return []

    candidates.sort()
    best_tier = candidates[0][0]
    return [(s, p, -neg) for tier, neg, s, p in candidates if tier == best_tier]


def _trigrams(text):
    text = " " + text + " "
    return {text[i:i + 3] for i in range(len(text) - 2)}


def _name_similarity(a, b):
    """Character-trigram overlap of two metabolite names, in [0, 1].

    Names are compared without compartment tags or appended formulas, so
    `ATP [cytoplasm]` and `ATP C10H12N5O13P3` are the same name.
    """
    a, b = identity._clean_name(a), identity._clean_name(b)
    if not a or not b:
        return 0.0
    ta, tb = _trigrams(a), _trigrams(b)
    return len(ta & tb) / float(len(ta | tb))


_ALTERNATE_TOLERANCE = 0.70


def _resolve_main_pairs(pending, passes=3):
    """Commit one main pair per reaction, preferring globally coherent choices.

    Chemistry alone often leaves two near-tied candidates -- citrate synthase
    scores acetyl-CoA -> citrate and oxaloacetate -> citrate within 2% of each
    other. Chemistry cannot break that tie, but topology can: only one of them
    closes the TCA ring. So candidates within `_ALTERNATE_TOLERANCE` of the
    best are re-scored by what they do to the backbone -- close a cycle, or
    join two disconnected pieces -- which is the same criterion a human curator
    applies when deciding which arrow is "the" pathway.
    """
    for rec, candidates in pending.values():
        rec.main_sub, rec.main_prod = candidates[0][0], candidates[0][1]

    flexible = []
    for rec, candidates in pending.values():
        best = candidates[0][2]
        alternates = [c for c in candidates if c[2] >= _ALTERNATE_TOLERANCE * best]
        if len(alternates) > 1:
            flexible.append((rec, alternates, best))
    if not flexible:
        return

    for _ in range(passes):
        changed = False
        edge_use = {}
        for rec, _candidates in pending.values():
            key = (rec.main_sub, rec.main_prod)
            edge_use[key] = edge_use.get(key, 0) + 1

        for rec, alternates, best in flexible:
            current = (rec.main_sub, rec.main_prod)
            others = nx.DiGraph()
            for key, count in edge_use.items():
                if key == current and count == 1:
                    continue
                others.add_edge(*key)
            components = {
                node: i
                for i, comp in enumerate(nx.weakly_connected_components(others))
                for node in comp
            }

            def value(option):
                s, p, score = option
                v = score / best
                if others.has_node(p) and others.has_node(s) and nx.has_path(others, p, s):
                    v += 1.0          # closes a cycle
                elif components.get(s, -1) != components.get(p, -2):
                    v += 0.8          # joins two disconnected pieces
                # Continue an existing chain rather than dangle a new stub off
                # it: prefer a substrate something already produces and a
                # product something already consumes.
                if others.has_node(s) and others.in_degree(s) > 0:
                    v += 0.3
                if others.has_node(p) and others.out_degree(p) > 0:
                    v += 0.3
                return v

            choice = max(alternates, key=value)
            if (choice[0], choice[1]) != current:
                edge_use[current] -= 1
                if edge_use[current] == 0:
                    del edge_use[current]
                new_key = (choice[0], choice[1])
                edge_use[new_key] = edge_use.get(new_key, 0) + 1
                rec.main_sub, rec.main_prod = choice[0], choice[1]
                changed = True

        if not changed:
            break


# {reaction id: (substrate id, product id)} the user has decided. Which pair a
# reaction is drawn along is a judgement where a reaction has two carbon
# products, or two substrates of comparable size: of the 49 reactions on which
# MetaCarto and the curators of the Escher maps differ, 19 are of that kind
# (malate synthase from glyoxylate or from acetyl-CoA), and they turn on which
# pathway the map is about. A pair given here is taken as it is -- no tier, no
# score, no topology -- and a canonical cycle does not claim the reaction back.
PAIR_OVERRIDES = {}


def set_pair_overrides(overrides=None):
    PAIR_OVERRIDES.clear()
    PAIR_OVERRIDES.update(overrides or {})


def read_pair_overrides(path, model, missing="error"):
    """Read `reaction substrate product` lines (or a JSON object) for `model`.

    Columns are separated by tabs, commas or spaces; `#` starts a comment. The
    two metabolites may be given in either order: they are put the way the
    reaction is written. A reaction the model does not have is an error, or is
    skipped with `missing="skip"` (one file used for several models). Anything
    else that cannot be drawn -- a metabolite the reaction does not use, two on
    the same side -- is always an error, with every problem listed at once.
    """
    import json as _json

    with open(path, encoding="utf-8") as handle:
        text = handle.read()
    rows = []
    if text.lstrip().startswith("{"):
        for rid, pair in _json.loads(text).items():
            rows.append((rid, list(pair)))
    else:
        for number, line in enumerate(text.splitlines(), 1):
            line = line.split("#", 1)[0].replace(",", " ").split()
            if not line:
                continue
            if len(line) != 3:
                raise ValueError("%s line %d: expected reaction, substrate, product" % (path, number))
            rows.append((line[0], line[1:]))

    out, problems = {}, []
    for rid, pair in rows:
        if rid not in model.reactions:
            if missing != "skip":
                problems.append("%s: no such reaction in the model" % rid)
            continue
        if len(pair) != 2:
            problems.append("%s: expected two metabolites" % rid)
            continue
        stoich = {m.id: c for m, c in model.reactions.get_by_id(rid).metabolites.items()}
        a, b = pair
        absent = [m for m in (a, b) if m not in stoich]
        if absent:
            problems.append("%s: %s does not take part in it" % (rid, ", ".join(absent)))
        elif stoich[a] * stoich[b] > 0:
            problems.append("%s: %s and %s are on the same side" % (rid, a, b))
        else:
            out[rid] = (a, b) if stoich[a] < 0 else (b, a)
    if problems:
        raise ValueError("pair overrides in %s:\n  %s" % (path, "\n  ".join(problems)))
    return out


def _add_edge(D, u, v, rid):
    if D.has_edge(u, v):
        D.edges[u, v]["rxns"].append(rid)
    else:
        D.add_edge(u, v, rxns=[rid])


BIOMASS_INPUTS = 10         # precursors from which a reaction making only currency is growth


def build_compound_graph(model, reactions):
    """Reduce `reactions` (a list of cobra Reactions) to a CompoundGraph."""
    cofactor_score = compute_cofactor_scores(model)
    degrees = {m.id: len(m.reactions) for m in model.metabolites}
    formulas = {m.id: parse_formula(m.formula) for m in model.metabolites}

    D = nx.DiGraph()
    records, met_info, roles, pending = {}, {}, {}, {}

    def touch(met_id, name=None, virtual=False):
        if met_id not in met_info:
            met = model.metabolites.get_by_id(met_id) if met_id in model.metabolites else None
            met_info[met_id] = {
                "name": (met.name if met is not None else name) or met_id,
                "formula": met.formula if met is not None else "",
                "compartment": met.compartment if met is not None else "",
                "degree": degrees.get(met_id, 0),
                "virtual": virtual or met is None,
            }
        D.add_node(met_id)

    for rxn in reactions:
        stoich = {m.id: c for m, c in rxn.metabolites.items()}
        rec = ReactionRecord(
            rid=rxn.id,
            name=rxn.name or rxn.id,
            reversible=(rxn.lower_bound < 0 < rxn.upper_bound),
            stoichiometry=stoich,
            genes=getattr(rxn, "gene_reaction_rule", "") or "",
        )
        subs = [m for m, c in stoich.items() if c < 0]
        prods = [m for m, c in stoich.items() if c > 0]

        if not subs and not prods:
            continue

        if not subs or not prods:
            # Boundary reaction: exchange, demand, sink, or biomass.
            rec.is_boundary = True
            present = subs or prods
            for met_id in present:
                touch(met_id)

            if subs:
                role = "source" if rxn.lower_bound < 0 else "sink"
            else:
                role = "source"

            if len(present) == 1:
                # Ordinary exchange: no extra node, just a boundary role that
                # pins the metabolite to the top or bottom of the drawing.
                met_id = present[0]
                if role == "source":
                    rec.main_prod = met_id
                else:
                    rec.main_sub = met_id
                roles[met_id] = role
            else:
                # Biomass / multi-substrate demand: draw as a fan into a named
                # pool node, the way curated maps draw "Biomass".
                pool = f"{rxn.id}__pool"
                touch(pool, name=rxn.name or rxn.id, virtual=True)
                roles[pool] = "sink" if subs else "source"
                for met_id in present:
                    if subs:
                        _add_edge(D, met_id, pool, rxn.id)
                    else:
                        _add_edge(D, pool, met_id, rxn.id)
                rec.main_sub = present[0] if subs else pool
                rec.main_prod = pool if subs else present[0]
            records[rxn.id] = rec
            continue

        if rxn.id in PAIR_OVERRIDES:
            candidates = [PAIR_OVERRIDES[rxn.id] + (1.0,)]
        else:
            candidates = _candidate_pairs(rxn, formulas, cofactor_score, degrees)
        if not candidates:
            continue
        pending[rxn.id] = (rec, candidates)
        records[rxn.id] = rec

    _resolve_main_pairs(pending)

    for rid, (rec, _) in pending.items():
        subs = [m for m, c in rec.stoichiometry.items() if c < 0]
        prods = [m for m, c in rec.stoichiometry.items() if c > 0]
        # A growth reaction written without a biomass metabolite: dozens of
        # precursors, and only ADP, phosphate and the like come out. None of
        # those is what it makes, and drawn as if one were, every such reaction
        # of a model ran to the same ADP. It ends on a node named after itself,
        # as the one-sided biomass reactions above do.
        # (Nor is the 2-oxoglutarate left of the glutamate that paid for the
        # amino groups, which is how e_coli_core writes growth.)
        inputs = drawn_sides(rec.stoichiometry, subs)[0]
        if (len(inputs) >= BIOMASS_INPUTS and rid not in PAIR_OVERRIDES
                and {p for p in prods if not _carrier_weight(p)}
                <= {p for _, p in cofactor_couples(subs, prods, formulas)}):
            pool = f"{rid}__pool"
            touch(pool, name=rec.name, virtual=True)
            roles[pool] = "sink"
            rec.main_prod = pool
        rec.consumed = [m for m in subs if m != rec.main_sub]
        rec.produced = [m for m in prods if m != rec.main_prod]

        touch(rec.main_sub)
        touch(rec.main_prod)
        for met_id in rec.consumed + rec.produced:
            touch(met_id)
        _add_edge(D, rec.main_sub, rec.main_prod, rid)

    # Metabolites that ended up with no edge are pure cofactors of this
    # subsystem. They are dropped from the layout graph but still drawn, as
    # per-reaction side nodes.
    #
    # Boundary metabolites are the exception: an exchange reaction contributes
    # no edge because it has only one participant, so dropping its metabolite
    # deletes the reaction from the map. A cluster of nothing but exchanges --
    # which is exactly what `Extracellular exchange` is -- would then vanish
    # entirely. Curated maps draw these as named nodes on the border.
    for met_id in [n for n in D.nodes if D.degree(n) == 0 and n not in roles]:
        D.remove_node(met_id)

    return CompoundGraph(
        D=D,
        reactions=records,
        metabolites=met_info,
        roles=roles,
        cofactor_score=cofactor_score,
    )
