"""Which ends of a segment carry an arrowhead.

One rule, shared by every export (PNG, SVG, PDF), and it is Escher's own
(`escher/src/Draw.js`): a segment end that is a metabolite gets a head when the
reaction is reversible or that metabolite's coefficient is positive. Nothing
else decides it -- in particular not the order a segment happens to be stored
in.

The exports used to put the head on `to_node`, on the grounds that the chain is
emitted substrate -> product. It is emitted in the direction the reaction is
*drawn*, which is not the same thing: `direction._collapse_antiparallel` lays
the opposed member of a pair (FBP beside PFK, PPS beside PYK, FRD7 beside
SUCDi, GLUN beside GLNS) along its partner's axis, and the linear arrangement
turns zero-flux steps to lengthen chains. The JSON stayed right, because Escher
reads the signed coefficients, while every figure drawn from it showed those
reactions running backwards: 40 of e_coli_core's 264 heads pointed at a
substrate and 48 products had none.
"""


def coefficients(reaction):
    """{metabolite id: signed coefficient} of one map reaction."""
    return {entry["bigg_id"]: entry["coefficient"]
            for entry in reaction.get("metabolites", ())}


def has_head(reaction, node, signed=None):
    """Whether a segment ending on `node` is drawn with an arrowhead there."""
    if node is None or node.get("node_type") != "metabolite":
        return False
    if reaction.get("reversibility", False):
        return True
    if signed is None:
        signed = coefficients(reaction)
    return signed.get(node.get("bigg_id"), 0.0) > 0


def segment_heads(reaction, segment, nodes, signed=None):
    """(head at from_node, head at to_node) for one segment."""
    if signed is None:
        signed = coefficients(reaction)
    return (has_head(reaction, nodes.get(segment["from_node_id"]), signed),
            has_head(reaction, nodes.get(segment["to_node_id"]), signed))


def aimed_from(reaction, segment, nodes, end, default):
    """The point a head at one end of `segment` is aimed from.

    `end` is "from" or "to"; `default` is where the segment itself comes from
    -- its far end, or the control point beside the headed end. That is the
    answer unless it sits on the headed node itself, which leaves the head no
    direction, and the writers then drew none. It happens where a route's
    marker stands exactly on the metabolite the route ends at: the segment
    joining the two has no length, and the line a reader sees arriving is the
    next segment along. Recon3D's published maps have 23 such ends, each a
    product drawn without a head. The head follows that next segment instead.
    """
    head = nodes.get(segment[end + "_node_id"])
    if head is None:
        return default

    def clear(point):
        return abs(point[0] - head["x"]) > 1e-6 or abs(point[1] - head["y"]) > 1e-6

    if clear(default):
        return default
    current = segment["to_node_id" if end == "from" else "from_node_id"]
    # A curve whose control sits on the node still has another end.
    other = nodes.get(current)
    if other is not None and clear((other["x"], other["y"])):
        return (other["x"], other["y"])
    done = {id(segment)}
    for _ in range(len(reaction["segments"])):
        node = nodes.get(current)
        if node is None or node.get("node_type") == "metabolite":
            break
        # The backbone before a cofactor: a marker's other segments include
        # the curves to its cofactors, and the line arriving is not one of them.
        onward = sorted(
            (s for s in reaction["segments"].values()
             if id(s) not in done and current in (s["from_node_id"], s["to_node_id"])),
            key=lambda s: nodes.get(
                s["to_node_id"] if s["from_node_id"] == current else s["from_node_id"],
                {}).get("node_type") == "metabolite")
        if not onward:
            break
        step = onward[0]
        done.add(id(step))
        at_from = step["from_node_id"] == current
        far_id = step["to_node_id"] if at_from else step["from_node_id"]
        far = nodes.get(far_id)
        if far is None:
            break
        candidates = [(far["x"], far["y"])]
        if step.get("b1") and step.get("b2"):
            control = step["b1"] if at_from else step["b2"]
            candidates.insert(0, (control["x"], control["y"]))
        for point in candidates:
            if clear(point):
                return point
        current = far_id
    return default
