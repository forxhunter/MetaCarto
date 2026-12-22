"""Reaction orientation (layout_algorithm.md S1, "edge direction").

BiGG writes reversible reactions in whichever direction the reconstruction
happened to pick, so PGM appears as 2pg -> 3pg and PGK as 3pg -> 13dpg, i.e.
glycolysis is stored partly backwards. Drawn as stored, the pathway fragments
into three short chains instead of one spine. Orientation therefore has to be
decided, not read off the model.

Three steps, each used only where the one before is silent:

  1. parsimonious FBA flux sign -- the direction the reaction actually carries
     flux in under the model's own medium and objective (one LP per model,
     cached; retried a hair below the optimum if the second problem fails).
  2. a linear arrangement of the compound graph for the connections with no
     flux: a minimum-cost feedback arc set in which a flux edge costs 6 to
     turn, an irreversible one 3 and a reversible one 1 in either direction.
     It settles the irreversible steps (and may turn one against its bounds
     where that is cheaper elsewhere in the order).
  3. `_follow_through` for the reversible ones, which the arrangement cannot
     settle: direction is carried along the pathway from the edges already
     decided, never closing a directed cycle.

Canonical cycles are oriented before all three (`motifs.CANONICAL_CYCLES`).
"""

FLUX_TOLERANCE = 1e-9

# pFBA fixes the objective at its optimum and minimises total flux. Held to the
# last digit that second problem can come back infeasible though the first was
# solved: iJN678 grows at 0.0632 and GLPK then finds no flux distribution with
# exactly that growth. Giving up a billionth of the optimum solves it, with 528
# reactions carrying flux, so the fractions are tried in turn.
PFBA_FRACTIONS = (1.0, 1.0 - 1e-9, 1.0 - 1e-6)

_flux_cache = {}
_flux_status = {}      # id(model) -> 'solved' | 'solved at <fraction>' | 'failed: ...'
_flux_near_zero = {}   # id(model) -> fluxes between FLUX_TOLERANCE and NEAR_ZERO
NEAR_ZERO = 1e-6       # a solver's feasibility tolerance; a flux below it could be noise


def flux_directions(model, verbose=False):
    """{reaction id: +1 | -1} from pFBA. Empty dict if the LP does not solve."""
    key = id(model)
    if key in _flux_cache:
        return _flux_cache[key]

    directions, status = {}, "failed"
    for fraction in PFBA_FRACTIONS:
        try:
            from cobra.flux_analysis import pfba

            solution = pfba(model, fraction_of_optimum=fraction)
        except Exception as exc:                              # infeasible, no solver, ...
            status = f"failed: {exc}"
            continue
        for rid, flux in solution.fluxes.items():
            if abs(flux) > FLUX_TOLERANCE:
                directions[rid] = 1 if flux > 0 else -1
        _flux_near_zero[key] = sum(1 for flux in solution.fluxes
                                   if FLUX_TOLERANCE < abs(flux) < NEAR_ZERO)
        status = "solved" if fraction == 1.0 else f"solved at {fraction!r} of the optimum"
        break
    if verbose:
        if status.startswith("failed"):
            print(f"    pFBA unavailable ({status}); direction from irreversibility "
                  "and the pathway only")
        else:
            print(f"    pFBA {status}: {len(directions)}/{len(model.reactions)} "
                  "reactions carry flux")

    _flux_cache[key] = directions
    _flux_status[key] = status
    return directions


def orient_compound_graph(cgraph, model=None, use_fba=True, verbose=False):
    """Flip edges of `cgraph.D` in place so the drawing reads with the biology.

    Returns the set of reaction ids whose stored direction was reversed, so the
    renderer can draw their arrowheads correctly.
    """
    import networkx as nx

    from .sugiyama import greedy_feedback_arc_set

    D = cgraph.D
    directions = flux_directions(model, verbose=verbose) if (use_fba and model is not None) else {}

    # Canonical cycles are found, and their arcs claimed, on the graph as
    # stored: claiming can change a reaction's main pair (citrate synthase
    # becomes oxaloacetate -> citrate), and every flip below is relative to it.
    from .motifs import canonical_cycles, orient_cycle

    cycles = canonical_cycles(cgraph)

    # --- pass 1: flux sign ---
    flipped_reactions = set()
    decided = set()
    for u, v, data in list(D.edges(data=True)):
        signs = {directions.get(r, 0) for r in data["rxns"]}
        signs.discard(0)
        if len(signs) != 1:
            continue
        decided.add((u, v))
        if signs.pop() < 0:
            flipped_reactions.update(data["rxns"])

    # --- pass 2: linear arrangement for everything flux left undecided ---
    # Offer each undecided reversible edge in both directions; the arrangement
    # keeps whichever agrees with the global ordering.
    probe = nx.DiGraph()
    probe.add_nodes_from(D.nodes)
    cost = {}
    for u, v, data in D.edges(data=True):
        reversible = any(cgraph.reactions[r].reversible for r in data["rxns"])
        stored = (v, u) if any(r in flipped_reactions for r in data["rxns"]) else (u, v)
        probe.add_edge(*stored)
        cost[stored] = 6.0 if (u, v) in decided else (1.0 if reversible else 3.0)
        if reversible and (u, v) not in decided:
            back = stored[::-1]
            if not probe.has_edge(*back):
                probe.add_edge(*back)
                cost[back] = 1.0

    reverse = greedy_feedback_arc_set(probe, lambda a, b: cost.get((a, b), 1.0))

    # The arrangement settles the irreversible steps flux left undecided. It
    # cannot settle the reversible ones: each was offered in both directions at
    # the same cost, so every ordering pays for exactly one of the two and the
    # choice falls to how the greedy pass happens to break ties. Those are
    # oriented afterwards, so that what enters a metabolite leaves it again.
    drawn, free = [], []
    for u, v, data in list(D.edges(data=True)):
        stored = (v, u) if any(r in flipped_reactions for r in data["rxns"]) else (u, v)
        if (u, v) in decided:
            drawn.append(stored)
            continue
        back = stored[::-1]
        # Reversed by the arrangement, and the opposite direction survived.
        turned = stored in reverse and back not in reverse
        if any(cgraph.reactions[r].reversible for r in data["rxns"]):
            free.append((stored, turned, data["rxns"]))
            continue
        if turned:
            flipped_reactions.update(data["rxns"])
        # Bookkeeping only: how often the arrangement drew a step against the
        # one direction its bounds allow (benchmarks report it).
        counts = cgraph.__dict__.setdefault("orientation_counts", {})
        key = "irreversible_turned" if turned else "irreversible_kept"
        counts[key] = counts.get(key, 0) + 1
        drawn.append(back if turned else stored)

    for (a, b), rxns in _follow_through(D.nodes, drawn, free):
        flipped_reactions.update(rxns)

    # --- apply ---
    for u, v, data in list(D.edges(data=True)):
        if all(r in flipped_reactions for r in data["rxns"]):
            D.remove_edge(u, v)
            if D.has_edge(v, u):
                D.edges[v, u]["rxns"].extend(data["rxns"])
            else:
                D.add_edge(v, u, **data)

    # --- canonical cycles ---
    # The TCA and urea cycles are drawn round, whatever the flux. Recon3D's
    # pFBA runs aconitase and isocitrate dehydrogenase backwards, which broke
    # the directed cycle and drew the TCA cycle as a column. Reversible steps
    # on such a cycle are turned to run around it; flux is still what the data
    # overlay shows, and a reversible reaction is drawn with a head at each end.
    pinned = set()
    for _, cycle in cycles:
        orient_cycle(cgraph, cycle, flipped_reactions)
        pinned.update(zip(cycle, cycle[1:] + cycle[:1]))
    cgraph.canonical_rings = [cycle for _, cycle in cycles]

    flipped_reactions |= _collapse_antiparallel(D, directions, pinned)

    for rid in flipped_reactions:
        rec = cgraph.reactions.get(rid)
        if rec is None:
            continue
        rec.main_sub, rec.main_prod = rec.main_prod, rec.main_sub
        rec.consumed, rec.produced = rec.produced, rec.consumed

    return flipped_reactions


def _follow_through(nodes, drawn, free):
    """Which of the undecided reversible steps to turn round.

    `drawn` are the steps whose direction is settled, as (from, to). `free` are
    the others, as ((from, to) as stored, whether the arrangement would turn
    it, reactions). Yields ((from, to) as stored, reactions) for each step to
    be reversed.

    BiGG writes PGM as 2pg -> 3pg and PGK as 3pg -> 13dpg, so glycolysis as
    stored runs partly backwards, and where there is flux pFBA puts that right.
    Where there is none -- a model with no objective (RECON1: 0 of 3741
    reactions carry flux), or a pathway the optimum does not use -- nothing
    did. RECON1's glycolysis came out as glucose -> G6P <- F6P -> FBP <- G3P,
    every metabolite a source or a sink, and was drawn as three rows of nodes
    joined by forty-odd crossing lines.

    So direction is carried along from what is known: a metabolite that so far
    only receives passes on through its next undecided step, one that only
    gives is fed by it, a step between two such metabolites takes the direction
    that lets both pass through, and a branch off a metabolite the flow already
    passes through leaves it. Irreversible steps are what is known first; in a
    component that has none, one step takes the arrangement's direction and the
    rest follow from it. A step is never turned so as to
    close a directed cycle that was not already there -- rings are for the
    cycles the biochemistry has, not for ones this pass makes.
    """
    succ = {n: set() for n in nodes}
    pred = {n: set() for n in nodes}
    for a, b in drawn:
        succ[a].add(b)
        pred[b].add(a)

    pending = {}                       # node -> [index into free]
    for index, ((a, b), _, _) in enumerate(free):
        pending.setdefault(a, []).append(index)
        pending.setdefault(b, []).append(index)
    settled = [False] * len(free)

    def reaches(start, goal):
        if not succ[start] or not pred[goal]:
            return False
        seen, stack = {start}, [start]
        while stack:
            for nxt in succ[stack.pop()]:
                if nxt == goal:
                    return True
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        return False

    def settle(index, a, b):
        # a -> b unless that would close a cycle and b -> a would not.
        if reaches(b, a) and not reaches(a, b):
            a, b = b, a
        succ[a].add(b)
        pred[b].add(a)
        settled[index] = True
        return (a, b)

    def role(n):
        return (bool(pred[n]), bool(succ[n]))

    turn = []

    def decide(index, way):
        (a, b), _, rxns = free[index]
        if settle(index, *way) != (a, b):
            turn.append(((a, b), rxns))

    def open_steps(n):
        return sorted((i for i in pending.get(n, ()) if not settled[i]),
                      key=lambda i: (free[i][0], i))

    # What is certain is carried as far as it goes before anything is guessed.
    # Guessing at both ends of a chain at once sends two fronts towards each
    # other, and the metabolite where they meet becomes a sink.
    sure = sorted(n for n in nodes if pred[n] or succ[n])
    unsure = list(sure)
    waiting = sorted(pending)
    while True:
        while sure:
            n = sure.pop(0)
            for index in open_steps(n):
                (a, b), _, _ = free[index]
                other = b if n == a else a
                receives, gives = role(n)
                if receives == gives:
                    break                      # passes through, or knows nothing
                decide(index, (n, other) if receives else (other, n))
                sure.append(other)
                unsure.append(other)
        guess = None
        while unsure and guess is None:
            n = unsure[0]
            steps = open_steps(n)
            if not steps or not (pred[n] or succ[n]):
                unsure.pop(0)
                continue
            guess = (n, steps[0])
        if guess is not None:
            n, index = guess
            (a, b), turned, _ = free[index]
            other = b if n == a else a
            receives, gives = role(other)
            if receives != gives:
                way = (other, n) if receives else (n, other)
            elif not receives:
                # A branch off a metabolite the flow already passes through
                # leaves it: acetyl-CoA -> acetyl phosphate -> acetate, not
                # acetate drawn feeding acetyl-CoA.
                way = (n, other)
            else:
                way = (b, a) if turned else (a, b)
            decide(index, way)
            sure = sorted({n, other})
            unsure.append(other)
            continue
        # A component nothing is known about: start at an end of it, if it has one.
        waiting = [n for n in waiting if open_steps(n)]
        if not waiting:
            break
        ends = [n for n in waiting if len(open_steps(n)) == 1]
        start_at = (ends or waiting)[0]
        index = open_steps(start_at)[0]
        (a, b), turned, _ = free[index]
        decide(index, (b, a) if turned else (a, b))
        sure = sorted({a, b})
        unsure = sorted({a, b})
    return turn


def _collapse_antiparallel(D, directions, pinned=frozenset()):
    """Merge futile-cycle pairs (PFK/FBP, PYK/PPS) onto a single axis.

    A kinase and its phosphatase are stored as two opposed edges between the
    same metabolites. Left alone they are a 2-cycle, which forces the layering
    to break one arbitrarily and pushes fructose-1,6-bisphosphate above
    glucose-6-phosphate. Curated maps draw them as two parallel arrows between
    the same pair of nodes, so collapse them to one edge here and let the
    renderer lay the opposed reaction alongside it.
    """
    flipped = set()
    for u, v in list(D.edges):
        if u >= v or not D.has_edge(v, u):
            continue

        forward = D.edges[u, v]["rxns"]
        backward = D.edges[v, u]["rxns"]

        def rank(rxns):
            return (sum(1 for r in rxns if r in directions), len(rxns))

        # A canonical cycle's arc keeps its direction; the step written
        # against the cycle is the one laid alongside.
        if (v, u) in pinned or ((u, v) not in pinned and rank(backward) > rank(forward)):
            keep, drop, keep_key, drop_key = backward, forward, (v, u), (u, v)
        else:
            keep, drop, keep_key, drop_key = forward, backward, (u, v), (v, u)

        flipped.update(drop)
        D.edges[keep_key]["rxns"] = list(keep) + list(drop)
        D.edges[keep_key]["opposed"] = list(drop)
        D.remove_edge(*drop_key)
    return flipped
