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
