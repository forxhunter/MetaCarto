"""Layered (Sugiyama) drawing of the primary-compound digraph
(layout_algorithm.md S3).

Replaces the v1 simulated-annealing placement. The four classical stages are:

    1. cycle removal        greedy feedback arc set, biased to reverse
                            reversible reactions rather than irreversible ones
    2. layer assignment     longest-path, with exchange metabolites pinned to
                            the top and bottom edges of the drawing
    3. crossing reduction   median heuristic + adjacent transpose sweeps
    4. x-coordinates        Brandes-Koepf

Stage 4 is the one that matters aesthetically: it explicitly aligns chains of
degree-1 nodes into straight vertical runs, which is what makes glycolysis read
as a spine instead of a staircase. A barycenter x-assignment does not do this.
"""

import math
import sys
import zlib
from dataclasses import dataclass, field

INF = float("inf")


@dataclass
class ProperLayering:
    layers: list = field(default_factory=list)      # list[list[node]], ordered
    layer_of: dict = field(default_factory=dict)    # node -> layer index
    prev: dict = field(default_factory=dict)        # node -> [nodes in layer-1]
    next: dict = field(default_factory=dict)        # node -> [nodes in layer+1]
    dummies: dict = field(default_factory=dict)     # dummy id -> (u, v) original edge
    chains: dict = field(default_factory=dict)      # (u, v) -> [dummy ids, top to bottom]
    reversed_edges: set = field(default_factory=set)
    box_of: dict = field(default_factory=dict)      # frozenset(u, v) -> dummy holding its box
    wrapped: bool = False                           # was any component too wide for a page
    sizes: tuple = ({}, {})                         # (width, height) of every node, dummies too


# --------------------------------------------------------------------------
# 1. cycle removal
# --------------------------------------------------------------------------

def greedy_feedback_arc_set(D, reversal_cost=None):
    """Eades-Lin-Smyth greedy linear arrangement; returns edges to reverse.

    `reversal_cost(u, v) -> float` lets an irreversible reaction resist being
    drawn against its thermodynamic direction while a reversible one flips
    freely. Metabolic networks are full of cycles, so which arcs get reversed
    decides whether the drawing reads with the biology or against it.
    """
    if reversal_cost is None:
        reversal_cost = lambda u, v: 1.0

    remaining = set(D.nodes)
    out_w = {v: 0.0 for v in remaining}
    in_w = {v: 0.0 for v in remaining}
    for u, v in D.edges:
        w = reversal_cost(u, v)
        out_w[u] += w
        in_w[v] += w

    succ = {v: set(D.successors(v)) for v in remaining}
    pred = {v: set(D.predecessors(v)) for v in remaining}

    head, tail = [], []

    def drop(v):
        remaining.discard(v)
        for w in succ[v]:
            if w in remaining:
                in_w[w] -= reversal_cost(v, w)
                pred[w].discard(v)
        for w in pred[v]:
            if w in remaining:
                out_w[w] -= reversal_cost(w, v)
                succ[w].discard(v)

    while remaining:
        moved = True
        while moved:
            moved = False
            for v in [v for v in remaining if out_w[v] <= 1e-12]:
                if v in remaining:
                    tail.append(v)
                    drop(v)
                    moved = True
            for v in [v for v in remaining if in_w[v] <= 1e-12]:
                if v in remaining:
                    head.append(v)
                    drop(v)
                    moved = True
        if remaining:
            v = max(remaining, key=lambda n: (out_w[n] - in_w[n], str(n)))
            head.append(v)
            drop(v)

    order = {v: i for i, v in enumerate(head + tail[::-1])}
    return {(u, v) for u, v in D.edges if order[u] > order[v]}


# --------------------------------------------------------------------------
# 2. layer assignment
# --------------------------------------------------------------------------

def assign_layers(acyclic_edges, nodes, sinks=(), span=None, weight=None,
                  simplex=True):
    """Longest-path layering, then network simplex. Returns {node: layer}.

    `span(u, v)` is the least number of layers an edge must cross (default 1).
    """
    def length(u, v):
        return max(1, int(span(u, v))) if span is not None else 1

    succ, pred = {n: [] for n in nodes}, {n: [] for n in nodes}
    for u, v in acyclic_edges:
        succ[u].append(v)
        pred[v].append(u)

    layer, visiting = {}, set()
    sys.setrecursionlimit(max(sys.getrecursionlimit(), 10000))

    def depth(v):
        if v in layer:
            return layer[v]
        if v in visiting:           # defensive: should be acyclic by now
            return 0
        visiting.add(v)
        layer[v] = max((depth(u) + length(u, v) for u in pred[v]), default=0)
        visiting.discard(v)
        return layer[v]

    for n in nodes:
        depth(n)

    if simplex:
        return network_simplex(acyclic_edges, nodes, layer, length,
                               weight or (lambda u, v: 1.0))

    # Secreted / demanded metabolites belong at the bottom edge of the drawing,
    # the way curated maps put extracellular products on the border. Only pull
    # down true dead ends, so nothing mid-pathway gets stretched.
    if layer:
        bottom = max(layer.values())
        for n in sinks:
            if n in layer and not succ.get(n) and (len(pred.get(n, ())) > 1):
                layer[n] = bottom

    _tighten_leaves(layer, pred, succ, length)
    if layer:
        base = min(layer.values())
        if base:
            for n in layer:
                layer[n] -= base
    return layer


SIMPLEX_LIMIT = 6000        # edges past which longest-path layering is kept


def network_simplex(edges, nodes, layer, length, weight):
    """Layers minimising the summed weighted length of all edges.

    Longest-path layering is feasible, not short: a source goes to the top
    however far down it is used, and every step beside a longer parallel route
    is stretched. Total edge length is what decides how many edges cross each
    layer, hence most crossings, and it is a linear program whose dual is a
    minimum-cost flow, solved here by network simplex on spanning trees
    (Gansner, Koutsofios, North and Vo, 1993), starting from the longest-path
    layers. Bland's rule on both choices, so it ends and always the same way.
    """
    layer = dict(layer)
    if not edges or len(edges) > SIMPLEX_LIMIT:
        return layer
    E = [(u, v, length(u, v), weight(u, v)) for u, v in edges]
    slack = lambda e: layer[E[e][1]] - layer[E[e][0]] - E[e][2]
    incident = {n: [] for n in nodes}
    for i, (u, v, _, _) in enumerate(E):
        incident[u].append(i)
        incident[v].append(i)

    seen = set()
    for root in nodes:                     # one spanning tree per component
        if root in seen:
            continue
        members, stack = [root], [root]
        seen.add(root)
        while stack:
            for i in incident[stack.pop()]:
                for n in E[i][:2]:
                    if n not in seen:
                        seen.add(n)
                        members.append(n)
                        stack.append(n)
        if len(members) < 3:
            continue
        own = sorted({i for n in members for i in incident[n]})

        # A tight spanning tree, grown from the root and shifted onto the
        # nearest edge that touches it whenever it cannot grow.
        inside, tree = {root}, set()
        while len(inside) < len(members):
            grew, best = False, None
            for i in own:
                u, v = E[i][:2]
                if (u in inside) == (v in inside):
                    continue
                gap = slack(i)
                if gap == 0:
                    tree.add(i)
                    inside.update((u, v))
                    grew = True
                elif best is None or gap < best[0]:
                    best = (gap, i)
            if not grew:
                gap, i = best
                step = gap if E[i][1] not in inside else -gap
                for n in inside:
                    layer[n] += step

        surplus = {n: 0.0 for n in members}
        for i in own:
            surplus[E[i][0]] += E[i][3]
            surplus[E[i][1]] -= E[i][3]
        for _ in range(20 * len(own)):
            # Root the tree; the cut value of a tree edge is the surplus of the
            # subtree on its tail's side.
            parent, order, links = {root: None}, [root], {n: [] for n in members}
            for i in sorted(tree):
                links[E[i][0]].append(i)
                links[E[i][1]].append(i)
            for n in order:
                for i in links[n]:
                    other = E[i][1] if E[i][0] == n else E[i][0]
                    if i != parent[n]:
                        parent[other] = i
                        order.append(other)
            total = dict(surplus)
            leaving = None
            for n in reversed(order[1:]):
                i = parent[n]
                up = E[i][0] if E[i][1] == n else E[i][1]
                total[up] += total[n]
                cut = total[n] if E[i][0] == n else -total[n]
                if cut < -1e-9 and (leaving is None or i < leaving[0]):
                    leaving = (i, n)
            if leaving is None:
                break
            i, child = leaving
            below, stack = {child}, [child]
            while stack:
                n = stack.pop()
                for j in links[n]:
                    if j != i:
                        for o in E[j][:2]:
                            if o not in below:
                                below.add(o)
                                stack.append(o)
            tail_side = E[i][0] == child         # `below` holds the tail
            entering = None
            for j in own:
                u, v = E[j][:2]
                if (u in below) != (v in below) and (v in below) == tail_side:
                    gap = slack(j)
                    if entering is None or gap < entering[0]:
                        entering = (gap, j)
            if entering is None:
                break
            gap, j = entering
            # Shift so that the entering edge becomes tight.
            for n in below:
                layer[n] += -gap if tail_side else gap
            tree.discard(i)
            tree.add(j)
        top = min(layer[n] for n in members)
        for n in members:
            layer[n] -= top
    return layer


def keep_spines(edges, spines, reverse):
    """Turn the edges that would pull a spine apart.

    `spines` are directed node lists that belong on consecutive layers. An
    edge that leaves a spine and comes back further down than its length
    allows would stretch it; that last edge is drawn upwards instead. Returns
    the edges, still acyclic: a node reachable from the turned edge's target
    would have to re-enter the spine by an edge that was itself turned.
    """
    edges = list(edges)
    for spine in spines:
        position = {n: i for i, n in enumerate(spine)}
        steps = set(zip(spine, spine[1:]))
        if not steps <= set(edges):
            continue                        # the arrangement broke it already
        for node in spine[1:]:
            succ, indegree = {}, {}
            for u, v in edges:
                succ.setdefault(u, []).append(v)
                indegree[v] = indegree.get(v, 0) + 1
                indegree.setdefault(u, 0)
            depth = {spine[0]: 0}
            ready = [n for n in indegree if not indegree[n]]
            while ready:
                u = ready.pop()
                for v in succ.get(u, ()):
                    if u in depth:
                        depth[v] = max(depth.get(v, 0), depth[u] + 1)
                    indegree[v] -= 1
                    if not indegree[v]:
                        ready.append(v)
            turned = []
            for u, v in edges:
                if v == node and (u, v) not in steps and depth.get(u, -1) + 1 > position[node]:
                    turned.append((v, u))
                    if (v, u) in reverse:
                        reverse.discard((v, u))
                    else:
                        reverse.add((u, v))
                else:
                    turned.append((u, v))
            edges = list(dict.fromkeys(turned))
    return edges


SPINE_WEIGHT = 8.0          # a stretched spine costs this many stretched edges


def _tighten_leaves(layer, pred, succ, length=lambda u, v: 1, passes=4):
    """Pull degree-1 nodes next to their single neighbour.

    Longest-path layering puts every source on layer 0, which for a metabolic
    model means every uptake metabolite sits in one row at the top with a
    column of empty space running down to wherever it is actually consumed --
    that is most of the whitespace in a naive layered map. A transported
    metabolite has exactly one neighbour, so it can simply sit beside it, which
    is also where a curated map draws it.
    """
    for _ in range(passes):
        changed = False
        for node in list(layer):
            ups, downs = pred.get(node, ()), succ.get(node, ())
            if len(ups) + len(downs) != 1:
                continue
            target = ((layer[ups[0]] + length(ups[0], node)) if ups
                      else (layer[downs[0]] - length(node, downs[0])))
            if target != layer[node]:
                layer[node] = target
                changed = True
        if not changed:
            break


# --------------------------------------------------------------------------
# 3. proper layering (dummy nodes) + crossing reduction
# --------------------------------------------------------------------------

def build_proper_layering(edges, layer, reversed_edges):
    """Split multi-layer edges with dummy nodes; returns a ProperLayering."""
    pl = ProperLayering(reversed_edges=set(reversed_edges))
    height = (max(layer.values()) + 1) if layer else 0
    pl.layers = [[] for _ in range(height)]
    pl.layer_of = dict(layer)

    for n, i in layer.items():
        pl.layers[i].append(n)
        pl.prev[n] = []
        pl.next[n] = []

    for u, v in edges:
        span = layer[v] - layer[u]
        if span <= 0:
            continue
        chain = []
        upper = u
        for i in range(layer[u] + 1, layer[v]):
            d = f"__dummy__{u}__{v}__{i}"
            pl.dummies[d] = (u, v)
            pl.layer_of[d] = i
            pl.layers[i].append(d)
            pl.prev[d] = [upper]
            pl.next[d] = []
            pl.next[upper].append(d)
            chain.append(d)
            upper = d
        pl.next[upper].append(v)
        pl.prev[v].append(upper)
        pl.chains[(u, v)] = chain

    return pl


def _crossings_between(pl, i, index):
    """Crossing count between layers i and i+1 for the current ordering."""
    pairs = []
    for v in pl.layers[i]:
        for w in pl.next[v]:
            pairs.append((index[v], index[w]))
    pairs.sort()
    count = 0
    for a in range(len(pairs)):
        for b in range(a + 1, len(pairs)):
            if pairs[b][1] < pairs[a][1]:
                count += 1
    return count


def total_crossings(pl):
    index = {v: k for layer in pl.layers for k, v in enumerate(layer)}
    return sum(_crossings_between(pl, i, index) for i in range(len(pl.layers) - 1))


def reduce_crossings(pl, groups=None, sweeps=8, start=0):
    """Median heuristic + adjacent transpose.

    `start` numbers the order the sweeps begin from: 0 is the order the nodes
    came in, others are shuffles by a checksum of the node, the same in every
    process.

    `groups` maps a node to a cluster key (compartment, or subsystem in the
    meta-layout). Nodes are kept contiguous within their cluster during
    ordering, which is how compartments stay in one piece instead of being
    interleaved by the crossing minimiser.
    """
    if not pl.layers:
        return pl
    groups = groups or {}
    if start:
        for layer in pl.layers:
            layer.sort(key=lambda v: (zlib.crc32(f"{start}:{v}".encode()), str(v)))

    def group_key(v):
        if v in pl.dummies:
            u, w = pl.dummies[v]
            return groups.get(u, groups.get(w, ""))
        return groups.get(v, "")

    def median_value(v, neighbours, index):
        positions = sorted(index[n] for n in neighbours if n in index)
        if not positions:
            return -1.0
        m = len(positions) // 2
        if len(positions) % 2 == 1:
            return float(positions[m])
        return (positions[m - 1] + positions[m]) / 2.0

    def reorder(target_layer, neighbour_of, index):
        medians = {}
        for k, v in enumerate(pl.layers[target_layer]):
            med = median_value(v, neighbour_of[v], index)
            medians[v] = med if med >= 0 else float(k)

        # Groups are ordered by where their members actually want to be, not
        # by name. Sorting on the key itself keeps clusters contiguous but
        # imposes an arbitrary (alphabetical) left-to-right order on the
        # pathways, which costs more crossings than the clustering saves.
        buckets = {}
        for v in pl.layers[target_layer]:
            buckets.setdefault(group_key(v), []).append(medians[v])
        anchor = {g: sum(vals) / len(vals) for g, vals in buckets.items()}

        keyed = [(anchor[group_key(v)], group_key(v), medians[v], k, v)
                 for k, v in enumerate(pl.layers[target_layer])]
        keyed.sort()
        pl.layers[target_layer] = [v for _, _, _, _, v in keyed]

    best_order = [list(l) for l in pl.layers]
    best_cost = total_crossings(pl)

    for sweep in range(sweeps):
        index = {v: k for layer in pl.layers for k, v in enumerate(layer)}
        if sweep % 2 == 0:
            for i in range(1, len(pl.layers)):
                reorder(i, pl.prev, index)
                index = {v: k for layer in pl.layers for k, v in enumerate(layer)}
        else:
            for i in range(len(pl.layers) - 2, -1, -1):
                reorder(i, pl.next, index)
                index = {v: k for layer in pl.layers for k, v in enumerate(layer)}

        _transpose(pl, group_key)
        cost = total_crossings(pl)
        if cost < best_cost:
            best_cost = cost
            best_order = [list(l) for l in pl.layers]

    pl.layers = best_order
    return pl


def _transpose(pl, group_key):
    improved = True
    while improved:
        improved = False
        for i, layer in enumerate(pl.layers):
            index = {v: k for l in pl.layers for k, v in enumerate(l)}
            for k in range(len(layer) - 1):
                v, w = layer[k], layer[k + 1]
                if group_key(v) != group_key(w):
                    continue
                before = _pair_crossings(pl, v, w, index)
                index[v], index[w] = index[w], index[v]
                after = _pair_crossings(pl, v, w, index)
                if after < before:
                    layer[k], layer[k + 1] = w, v
                    improved = True
                else:
                    index[v], index[w] = index[w], index[v]


def _pair_crossings(pl, v, w, index):
    count = 0
    for direction in (pl.prev, pl.next):
        a = sorted(index[n] for n in direction[v] if n in index)
        b = sorted(index[n] for n in direction[w] if n in index)
        for x in a:
            for y in b:
                if y < x:
                    count += 1
    return count


# --------------------------------------------------------------------------
# 4. x-coordinates: Brandes-Koepf
# --------------------------------------------------------------------------

def brandes_koepf(pl, width, gap):
    """Assign an x coordinate per node. `width[v]` is the node's drawn width."""
    if not pl.layers:
        return {}

    marked = _mark_type1_conflicts(pl)
    runs = []
    for vertical in ("down", "up"):
        for horizontal in ("left", "right"):
            x = _aligned_layout(pl, marked, width, gap, vertical, horizontal)
            if horizontal == "right":
                x = {v: -c for v, c in x.items()}
            runs.append(x)
    return _enforce_separation(pl, _balance(runs), width, gap)


def _enforce_separation(pl, x, width, gap):
    """Guarantee the minimum gap between neighbours in a layer.

    Each of the four alignment runs satisfies the separation constraints, but
    the balancing step takes a per-node median across them, and a median picks
    a different run for different nodes -- so it is not a convex combination
    and can produce overlapping nodes. One left-to-right sweep per layer costs
    nothing and makes the guarantee unconditional.
    """
    for layer in pl.layers:
        for i in range(1, len(layer)):
            left, right = layer[i - 1], layer[i]
            needed = (width.get(left, 0.0) + width.get(right, 0.0)) / 2.0 + gap
            if x[right] - x[left] < needed:
                x[right] = x[left] + needed
    return x


def _has_inner_segment(pl, v):
    return v in pl.dummies and any(u in pl.dummies for u in pl.prev[v])


def _mark_type1_conflicts(pl):
    """Type-1 conflicts: a segment crossing an inner (dummy-to-dummy) segment.

    These are the edges Brandes-Koepf refuses to straighten, so that long
    edges -- which in a metabolic map are exactly the pathway backbones
    spanning several reactions -- win the competition for a straight line.
    """
    marked = set()
    index = {v: k for layer in pl.layers for k, v in enumerate(layer)}

    for i in range(1, len(pl.layers) - 1):
        lower = pl.layers[i + 1]
        k0, l = 0, 0
        for l1, v in enumerate(lower):
            inner = _has_inner_segment(pl, v)
            if l1 == len(lower) - 1 or inner:
                k1 = len(pl.layers[i]) - 1
                if inner:
                    for u in pl.prev[v]:
                        if u in pl.dummies:
                            k1 = index[u]
                            break
                while l <= l1:
                    for u in pl.prev[lower[l]]:
                        k = index[u]
                        if k < k0 or k > k1:
                            marked.add(frozenset((u, lower[l])))
                    l += 1
                k0 = k1
    return marked


def _aligned_layout(pl, marked, width, gap, vertical, horizontal):
    layers = [list(l) for l in pl.layers]
    if vertical == "up":
        layers.reverse()
    if horizontal == "right":
        layers = [l[::-1] for l in layers]

    upper_of = {}
    for i, layer in enumerate(layers):
        for v in layer:
            if i == 0:
                upper_of[v] = []
            else:
                above = set(layers[i - 1])
                nbrs = (pl.prev[v] if vertical == "down" else pl.next[v])
                upper_of[v] = [u for u in nbrs if u in above]

    index = {v: k for layer in layers for k, v in enumerate(layer)}
    for layer in layers:
        for v in layer:
            upper_of[v].sort(key=lambda u: index[u])

    # --- vertical alignment: build blocks of nodes that share an x ---
    root = {v: v for layer in layers for v in layer}
    align = {v: v for layer in layers for v in layer}

    for i in range(1, len(layers)):
        r = -1
        for v in layers[i]:
            ups = upper_of[v]
            if not ups:
                continue
            m = (len(ups) - 1) / 2.0
            for mi in {int(m), int(m + 0.5)}:
                if align[v] != v:
                    break
                u = ups[mi]
                if frozenset((u, v)) in marked:
                    continue
                if r < index[u]:
                    align[u] = v
                    root[v] = root[u]
                    align[v] = root[v]
                    r = index[u]

    # --- horizontal compaction ---
    sink = {v: v for v in root}
    shift = {v: INF for v in root}
    x = {}
    left_of = {}
    for layer in layers:
        for k, v in enumerate(layer):
            left_of[v] = layer[k - 1] if k > 0 else None

    def separation(a, b):
        return (width.get(a, 0.0) + width.get(b, 0.0)) / 2.0 + gap

    def place_block(v):
        if v in x:
            return
        x[v] = 0.0
        w = v
        while True:
            left = left_of[w]
            if left is not None:
                u = root[left]
                place_block(u)
                if sink[v] == v:
                    sink[v] = sink[u]
                if sink[v] != sink[u]:
                    shift[sink[u]] = min(shift[sink[u]], x[v] - x[u] - separation(left, w))
                else:
                    x[v] = max(x[v], x[u] + separation(left, w))
            w = align[w]
            if w == v:
                break

    for v in root:
        if root[v] == v:
            place_block(v)

    result = {}
    for v in root:
        base = x[root[v]]
        s = shift[sink[root[v]]]
        result[v] = base + (s if s < INF else 0.0)
    return result


def _balance(runs):
    """Combine the four alignment runs: align their extents, take the median."""
    widths = [max(r.values()) - min(r.values()) if r else 0.0 for r in runs]
    reference = runs[widths.index(min(widths))]
    ref_lo, ref_hi = min(reference.values()), max(reference.values())

    aligned = []
    for i, run in enumerate(runs):
        lo, hi = min(run.values()), max(run.values())
        # runs 0 and 2 are left-biased, 1 and 3 right-biased (already negated)
        delta = (ref_lo - lo) if i % 2 == 0 else (ref_hi - hi)
        aligned.append({v: c + delta for v, c in run.items()})

    out = {}
    for v in runs[0]:
        values = sorted(run[v] for run in aligned)
        out[v] = (values[1] + values[2]) / 2.0
    return out


# --------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------

def layered_layout(D, width, height, sinks=(), groups=None, x_gap=40.0, y_gap=120.0,
                   fold_after=26, max_width=None,
                   reversal_cost=None, sweeps=8, min_span=None, boxes=None,
                   spines=(), start=0, simplex=True, wrap="rows"):
    """Full Sugiyama pass. Returns (positions, ProperLayering).

    `width`/`height` are per-node drawn extents; layer pitch adapts to the
    tallest node in each layer so that a ring motif can occupy a whole band
    without colliding with its neighbours.

    `boxes` maps an edge to the (width, height) that what is drawn on it needs.
    The dummy at the middle of the edge takes that size, so the edge is given
    room the way a node is. `ProperLayering.box_of` records which dummy.
    """
    reverse = greedy_feedback_arc_set(D, reversal_cost)
    acyclic = [(v, u) if (u, v) in reverse else (u, v) for u, v in D.edges]
    # Once each: an opposed pair of edges becomes the same edge twice here, and
    # laid in twice its dummies stood twice in every layer they cross.
    acyclic = list(dict.fromkeys((u, v) for u, v in acyclic if u != v))

    acyclic = keep_spines(acyclic, spines, reverse)
    on_spine = {step for spine in spines for step in zip(spine, spine[1:])}

    layer = assign_layers(acyclic, list(D.nodes), sinks=sinks, span=min_span,
                          weight=lambda u, v: SPINE_WEIGHT if (u, v) in on_spine else 1.0,
                          simplex=simplex)
    pl = build_proper_layering(acyclic, layer, reverse)
    reduce_crossings(pl, groups=groups, sweeps=sweeps, start=start)

    dummy_width = 1.0
    full_width = dict(width)
    for d in pl.dummies:
        full_width[d] = dummy_width
    height = dict(height)
    for (u, v), (box_width, box_height) in (boxes or {}).items():
        chain = pl.chains.get((u, v)) or pl.chains.get((v, u))
        if chain:
            middle = chain[len(chain) // 2]
            full_width[middle], height[middle] = box_width, box_height
            pl.box_of[frozenset((u, v))] = middle
    pl.sizes = (full_width, height)

    xs = brandes_koepf(pl, full_width, x_gap)

    ys, cursor = {}, 0.0
    for layer_nodes in pl.layers:
        tallest = max((height.get(v, 0.0) for v in layer_nodes), default=0.0)
        cursor += tallest / 2.0
        for v in layer_nodes:
            ys[v] = cursor
        cursor += tallest / 2.0 + y_gap

    # Wrapping runs before folding: it changes the layer stack's height, which
    # is the quantity folding then decides on.
    xs, ys = wrap_wide_layers(pl, xs, ys, full_width, height, x_gap, y_gap,
                              max_width, wrap)
    xs, ys = _fold_columns(pl, xs, ys, full_width, height, x_gap, y_gap, fold_after)

    pos = {v: (xs.get(v, 0.0), ys.get(v, 0.0)) for v in xs}
    return pos, pl


WRAP_TOLERANCE = 1.5
WRAP_ASPECT = 2.5          # width over height past which a component is a strip


def wrap_wide_layers(pl, xs, ys, width, height, x_gap, y_gap, max_width, wrap="rows"):
    """Re-flow layers that are far wider than they are tall into sub-rows.

    `_fold_columns` handles the opposite problem -- a pathway so long it becomes
    an unreadably tall column. A merged functional map has the reverse shape:
    few layers, each enormously wide. Lipid metabolism in Recon3D is ~3000
    reactions at a shallow topological depth, so one layer holds a thousand
    nodes and the drawing comes out 500,000 units wide and 135,000 tall -- a
    horizontal smear with no readable structure, measured at 18.8:1 for the
    worst tile.

    Nodes keep their within-layer order, so the crossing reduction that ran
    earlier is not thrown away; each over-wide layer is simply cut into
    consecutive chunks and stacked. Layers below shift down to make room.

    This is what a curated global map does with a wide pathway family -- KEGG's
    map01100 wraps them into rectangular blocks rather than drawing one long
    line.
    """
    if not max_width:
        return xs, ys

    def node_width(v):
        return width.get(v, 0.0)

    # Only re-flow components that are themselves too wide.
    #
    # Re-flowing a layer rebuilds its x-coordinates from the within-layer
    # order, starting at x=0, which throws away the Brandes-Koepf assignment
    # that aligns a reaction's substrate above its product. Done to every layer
    # that is a fair trade on one enormous component and pure damage on a map
    # of small ones: a substrate at order-position i in layer L and its product
    # at position j in layer L+1 get unrelated x, so the edge becomes a
    # diagonal and the router draws it as a wide Z. On RECON1's transport map
    # -- 66 components, the largest 4% of nodes -- single transport reactions
    # came out 2460 x 1820 units, and only 4 of 96 reactions were drawn
    # vertically.
    #
    # Components that fit are left exactly where Brandes-Koepf put them.
    # `_pack_components` arranges them against each other afterwards, so
    # nothing here needs to lay them out relative to one another.
    parent = {}

    def find(a):
        parent.setdefault(a, a)
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for layer in pl.layers:
        for v in layer:
            find(v)
            for w in pl.next.get(v, ()):
                ra, rb = find(v), find(w)
                if ra != rb:
                    parent[ra] = rb

    span = {}
    for layer in pl.layers:
        per_component = {}
        for v in layer:
            root = find(v)
            per_component[root] = per_component.get(root, 0.0) + node_width(v) + x_gap
        for root, used in per_component.items():
            span[root] = max(span.get(root, 0.0), used)

    # ... and only those well over the budget. Re-flowing costs a component
    # every alignment it has, and a long edge its straight line: its dummies
    # get an x from their place in each row, a different one in every layer.
    # iMM904's central carbon map was 10% over, because the layer holding the
    # TCA ring is as wide as the ring; for that, acetate transport was drawn as
    # a staircase forty rows long that crossed acetyl-CoA synthetase's 26
    # times. Cutting a layer in two saves at most half the width, so below
    # WRAP_TOLERANCE the alignment is worth more.
    #
    # And width alone is no reason: a component as tall as it is wide is a
    # good page. iAF692's carbohydrate map, twelve layers of 1.1 : 1, was cut
    # into rows for being wider than the budget, and its lines then ran back
    # through every row: 26 crossings became 231. Only a strip is wrapped.
    tall = {}
    for layer in pl.layers:
        per_component = {}
        for v in layer:
            root = find(v)
            per_component[root] = max(per_component.get(root, 0.0), height.get(v, 0.0))
        for root, h in per_component.items():
            tall[root] = tall.get(root, 0.0) + h + y_gap
    wide = {root for root, used in span.items()
            if used > max(WRAP_TOLERANCE * max_width, WRAP_ASPECT * tall[root])}
    pl.wrapped = bool(wide)
    if not wide:
        return xs, ys
    if wrap == "slabs":
        return _stack_slabs(pl, xs, ys, width, height, x_gap, y_gap,
                            {v: find(v) for layer in pl.layers for v in layer
                             if find(v) in wide})

    new_xs, new_ys = dict(xs), dict(ys)
    cursor = None

    for layer in pl.layers:
        layer = [v for v in layer if find(v) in wide]
        if not layer:
            continue
        ordered = sorted(layer, key=lambda v: xs[v])
        layer_top = min(ys[v] for v in layer) if cursor is None else cursor

        # Cut into chunks that each fit the width budget.
        chunks, current, used = [], [], 0.0
        for v in ordered:
            w = node_width(v) + x_gap
            if current and used + w > max_width:
                chunks.append(current)
                current, used = [], 0.0
            current.append(v)
            used += w
        if current:
            chunks.append(current)

        row_y = layer_top
        for chunk in chunks:
            x = 0.0
            row_height = max((height.get(v, 0.0) for v in chunk), default=0.0)
            for v in chunk:
                w = node_width(v)
                new_xs[v] = x + w / 2.0
                new_ys[v] = row_y + row_height / 2.0
                x += w + x_gap
            row_y += row_height + y_gap
        cursor = row_y

    return new_xs, new_ys


SLAB_ASPECT = 1.3          # width over height a stack of slabs aims at


def _stack_slabs(pl, xs, ys, width, height, x_gap, y_gap, component):
    """Cut a component too wide for the page into upright slabs, and stack them.

    Cutting every layer into rows keeps the order within a layer and nothing
    else: each short chain running down the page is cut at every step. A wide
    shallow component is mostly such chains -- a fatty acid to its CoA ester
    to a pool, sixty times over -- side by side. A slab keeps the chains in it
    whole and aligned, and only what runs from one slab to another is drawn
    long. The cuts are made where the fewest lines cross them.
    """
    xs, ys = dict(xs), dict(ys)
    members = {}
    for v, root in component.items():
        members.setdefault(root, []).append(v)
    for nodes in members.values():
        half = lambda v, size: size.get(v, 0.0) / 2.0
        left = min(xs[v] - half(v, width) for v in nodes)
        right = max(xs[v] + half(v, width) for v in nodes)
        top = min(ys[v] - half(v, height) for v in nodes)
        tall = max(ys[v] + half(v, height) for v in nodes) - top + y_gap
        count = max(2, round(math.sqrt((right - left) / (SLAB_ASPECT * tall))))
        spans = sorted((min(xs[v], xs[w]), max(xs[v], xs[w]))
                       for v in nodes for w in pl.next.get(v, ()))
        centres = sorted({xs[v] for v in nodes if v not in pl.dummies})
        places = [(a + b) / 2.0 for a, b in zip(centres, centres[1:])]
        cuts, pitch = [], (right - left) / count
        for k in range(1, count):
            ideal = left + k * pitch
            near = [c for c in places if abs(c - ideal) < 0.35 * pitch
                    and (not cuts or c > cuts[-1])]
            if near:
                cuts.append(min(near, key=lambda c: (
                    sum(a < c < b for a, b in spans), abs(c - ideal))))
        slabs = [[] for _ in range(len(cuts) + 1)]
        for v in nodes:
            slabs[sum(xs[v] > c for c in cuts)].append(v)
        cursor = top
        for slab in slabs:
            if not slab:
                continue
            x0 = min(xs[v] - half(v, width) for v in slab)
            y0 = min(ys[v] - half(v, height) for v in slab)
            depth = max(ys[v] + half(v, height) for v in slab) - y0
            for v in slab:
                xs[v] += left - x0
                ys[v] += cursor - y0
            cursor += depth + y_gap
    return xs, ys


def _fold_columns(pl, xs, ys, width, height, x_gap, y_gap, fold_after):
    """Wrap a very tall stack of layers into boustrophedon columns.

    A forty-step linear pathway is correct as one column and unreadable as one
    column. Curated maps fold long runs back on themselves -- the fatty-acid
    elongation ladders in `templates/t4` are exactly this -- so past a height
    where the drawing stops fitting on a page, break the layer stack into
    columns and reverse every other one, which keeps the two layers either side
    of a fold adjacent instead of a page apart.

    Left alone below the threshold: a ten-step pathway drawn as a tall column
    is what a reader expects, and folding it would be worse.
    """
    count = len(pl.layers)
    if not fold_after or count <= fold_after:
        return xs, ys

    spans = [
        (min(xs[v] - width.get(v, 0.0) / 2.0 for v in layer),
         max(xs[v] + width.get(v, 0.0) / 2.0 for v in layer))
        if layer else (0.0, 0.0)
        for layer in pl.layers
    ]
    column_width = max(hi - lo for lo, hi in spans) + 4.0 * x_gap
    left_edge = min(lo for lo, _ in spans)

    layer_heights = [max((height.get(v, 0.0) for v in layer), default=0.0)
                     for layer in pl.layers]
    total_height = sum(layer_heights) + y_gap * max(count - 1, 0)

    best, best_cost = 1, None
    for columns in range(1, count + 1):
        rows = math.ceil(count / columns)
        block_h = total_height * rows / count
        block_w = column_width * columns
        cost = abs(math.log(max(block_w, 1.0) / max(block_h, 1.0)))
        if best_cost is None or cost < best_cost:
            best_cost, best = cost, columns
    if best <= 1:
        return xs, ys

    rows_per_column = math.ceil(count / best)
    placement = {}
    for index in range(count):
        column, row = divmod(index, rows_per_column)
        if column % 2 == 1:
            row = rows_per_column - 1 - row
        placement[index] = (column, row)

    row_height = {}
    for index, (_, row) in placement.items():
        row_height[row] = max(row_height.get(row, 0.0), layer_heights[index])

    row_centre, cursor = {}, 0.0
    for row in sorted(row_height):
        row_centre[row] = cursor + row_height[row] / 2.0
        cursor += row_height[row] + y_gap

    new_xs, new_ys = dict(xs), dict(ys)
    for index, layer in enumerate(pl.layers):
        column, row = placement[index]
        for v in layer:
            new_xs[v] = xs[v] + column * column_width - left_edge
            new_ys[v] = row_centre[row]
    return new_xs, new_ys
