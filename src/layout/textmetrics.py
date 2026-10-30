"""How wide a label will be set, for callers that know their renderer's font.

`render.label_box` reserves a label's box as ``len(text) * 0.58 em`` unless a
`LabelOptions.text_width` is supplied. That flat ratio is a fair average for
Helvetica/Arial and wrong for any particular string: measured against Arial
over one set of maps it ran from -12% to +22% of the real width. Short
upper-case names (`HMP-PP`, `DAPA`) came out wider than the space kept for
them, which is strike-through; long lower-case ones (`glycine cleavage`)
reserved a fifth more than they need, which inflates the layout and pushes
other labels further out.

The default stays the flat ratio, because the right table depends on the font
the viewer uses -- Escher's embedded stylesheet sets labels in bold italic
sans-serif, MetaCarto's SVG writer in Helvetica -- and changing what every
existing map reserves is a decision for whoever regenerates the collection.
A caller that knows its font passes one of these:

    from src.layout import render, textmetrics
    opts = render.LabelOptions(text_width=textmetrics.arial)

SUB- AND SUPERSCRIPTS. Arial has no superscript minus and no subscript digits,
so `CO₂`, `HCO₃⁻` and `gDW⁻¹` cannot be set in it as
written: a viewer substitutes another font for exactly those glyphs. A
renderer that draws them as ordinary characters, raised or lowered and
shrunk, gets the width `width_em(..., pt=...)` returns; `SUPER`, `SUB`,
`SHRINK` and `SHRINK_MIN_PT` are the conventions it assumes.
"""
from . import textmetrics_data as _data

FALLBACK_EM = 0.58          # render.CHAR_WIDTH_RATIO

SUPER = {
    "⁰": "0", "¹": "1", "²": "2", "³": "3",
    "⁴": "4", "⁵": "5", "⁶": "6", "⁷": "7",
    "⁸": "8", "⁹": "9",
    "⁺": "+", "⁻": "−", "⁼": "=",
    "⁽": "(", "⁾": ")", "ⁿ": "n",
}
SUB = {
    "₀": "0", "₁": "1", "₂": "2", "₃": "3",
    "₄": "4", "₅": "5", "₆": "6", "₇": "7",
    "₈": "8", "₉": "9",
    "₊": "+", "₋": "−", "₌": "=",
    "₍": "(", "₎": ")",
    "ᵢ": "i", "ⱼ": "j",
}
# A raised or lowered run is drawn at this fraction of the surrounding size --
# matplotlib's own mathtext ratio -- but never below SHRINK_MIN_PT, the 5 pt
# floor journals set. Baseline shifts are in em of the surrounding size.
SHRINK = 0.72
SHRINK_MIN_PT = 5.0
RISE = 0.36
DROP = 0.14

TABLES = {"arial": _data.ARIAL, "arial_bold": _data.ARIAL_BOLD}


def runs(text):
    """`text` as (kind, plain) runs, kind '' / 'sup' / 'sub'.

    Consecutive raised or lowered characters are ONE run, so `gDW⁻¹`
    is a single raised `−1`.
    """
    out = []
    for ch in str(text):
        if ch in SUPER:
            kind, plain = "sup", SUPER[ch]
        elif ch in SUB:
            kind, plain = "sub", SUB[ch]
        else:
            kind, plain = "", ch
        if out and out[-1][0] == kind:
            out[-1][1] += plain
        else:
            out.append([kind, plain])
    return [(k, v) for k, v in out]


def shrink_for(pt):
    """The fraction of `pt` a raised run is set at, floored at 5 pt."""
    if not pt or pt <= 0:
        return SHRINK
    return max(SHRINK, min(1.0, SHRINK_MIN_PT / pt))


def width_em(text, table="arial", pt=0.0):
    """Width of one line in em of its own size.

    Kerning is ignored -- summing advances can only overestimate, which is the
    safe direction for a reservation. A character the table lacks costs the
    flat 0.58 em; `missing` says which those are.
    """
    adv = TABLES[table] if isinstance(table, str) else table
    f = shrink_for(pt)
    total = 0.0
    for kind, plain in runs(text):
        w = sum(adv.get(c, FALLBACK_EM) for c in plain)
        total += w * (f if kind else 1.0)
    return total


def missing(text, table="arial"):
    """Characters of `text` the font cannot set, sub/superscripts converted."""
    adv = TABLES[table] if isinstance(table, str) else table
    return [c for _k, plain in runs(text) for c in plain if c not in adv]


def arial(text, kind=None):
    """`LabelOptions.text_width` for labels set in Arial regular."""
    return width_em(text, "arial")


def arial_bold(text, kind=None):
    """`LabelOptions.text_width` for labels set in Arial bold -- Escher's
    embedded stylesheet draws labels bold."""
    return width_em(text, "arial_bold")
