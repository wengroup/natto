"""Arithmetic counts of the tensor-product strategies of natto.ops.

Counts only, no timings: multiplications per channel of one evaluation with one
sector. Two columns:

- ``formula``: from the exact nonzero terms, the target of a generated or sparse
  kernel; dense has none.
- ``executed``: what the current PyTorch plan runs, as the plan reports it
  (``multiplications``): every matrix product at its full size, zeros included,
  path weights, both input contractions, and rotations only when there is a frame.

``unavailable`` means that no count is provided for that strategy/column. It
does not imply a particular contraction order or execution mechanism.

``+n/edge`` is shared by all channels of an edge; ``+n/fwd`` is per channel once per
forward pass (``folded`` forming its coefficients from the weights). Additions are
not counted. Usage::

    python dev/ops/counts.py --L 1 2 3 --paths polar
"""

import argparse

import torch
from bench_tp import paths  # dev/ops/bench_tp.py, on the path when this script runs

from natto.expression import symmetrize
from natto.ops import ATOM_STRATEGIES, EDGE_STRATEGIES, AtomTP, EdgeTP
from natto.ops.frame import EDGE_FRAME_MULTIPLICATIONS


def edge_counts(L: int, polar: bool) -> dict[str, tuple[str, str]]:
    p, L3 = paths(L, polar), list(range(L + 1))
    tps = {s: EdgeTP(p, L, L, L3, s) for s in EDGE_STRATEGIES}
    expr = tps["dense"].expression
    c = _counts(expr)
    frame = tps["so2_reference"].plan.sums
    M = frame.coefficients.exact("M", torch.zeros((), dtype=torch.float64))
    if frame.framed:
        rotate = sum((2 * ell + 1) ** 2 for ell in range(frame.L1 + 1))
        rotate += sum((2 * ell + 1) ** 2 for ell in frame.L3)
        # D(Q) up to L1 and D(Q)^-1 up to the largest output weight
        per_edge = EDGE_FRAME_MULTIPLICATIONS + _rotation(frame.L1)
        per_edge += _rotation(max(frame.L3))
    else:
        rotate = per_edge = 0
    formula = {
        "dense": "-",
        "shared": str(c["products"] + c["terms"] + c["weights"]),
        "harmonic_first": _fmt(c["y_first_channel"] + c["weights"], c["terms"]),
        "so2_reference": _fmt(rotate + int((M != 0).sum()) + len(M), per_edge),
        "fused": str(3 * c["terms"]),
    }

    return {s: (formula.get(s, "unavailable"), _executed(tp)) for s, tp in tps.items()}


def atom_counts(L: int, polar: bool) -> dict[str, tuple[str, str]]:
    p, L3 = paths(L, polar), list(range(L + 1))
    tps = {s: AtomTP(p, L, L, L3, s) for s in ATOM_STRATEGIES}
    expr = tps["dense"].expression
    sym = symmetrize(expr)
    c, s = _counts(expr), _counts(sym)
    formula = {
        "dense": "-",
        "shared": str(c["products"] + c["terms"] + c["weights"]),
        "folded": str(c["products"] + _folded_terms(expr)),
        "self": str(s["products"] + s["terms"] + s["weights"]),
        "self_folded": str(s["products"] + _folded_terms(sym)),
        "fused": str(3 * c["terms"]),
    }

    return {s: (formula.get(s, "unavailable"), _executed(tp)) for s, tp in tps.items()}


def _executed(tp) -> str:
    m = tp.plan.multiplications()
    if m is None:
        return "unavailable"

    return _fmt(m["channel"], m["row"], m["forward"])


def _fmt(channel: int, row: int = 0, forward: int = 0) -> str:
    out = str(channel)
    if row:
        out += f" +{row}/edge"
    if forward:
        out += f" +{forward}/fwd"

    return out


def _counts(expr) -> dict[str, int]:
    """Multiplications per channel of one expression, with its path weights.

    ``terms`` and ``products`` are natto's: nonzero terms, each a coefficient
    multiply-add, and distinct products x[a] y[b]. ``weights``: multiplications by
    a path weight, one per nonzero (path, output component) sum. When y has no
    channel (an edge harmonic) it can be contracted first: ``terms`` multiply-adds
    once for all channels, then ``y_first_channel`` per channel.
    """
    return dict(
        expr.counts(),
        weights=sum(len({t.output for t in path}) for path in expr.terms),
        y_first_channel=sum(
            len({(t.output, t.a) for t in path}) for path in expr.terms
        ),
    )


def _rotation(L: int) -> int:
    """D_l(Q), l = 1, ..., L, by the recurrence of CompactRotation with only the
    nonzero terms of each linear factor, then the contraction with the lift."""
    count = 0
    # Rank one uses D_1(Q) = Q directly, without recurrence arithmetic.
    for ell in range(2, L + 1):
        monomials = [
            (a, b, ell - a - b) for a in range(ell + 1) for b in range(ell + 1 - a)
        ]
        factor = sum(sum(1 for k in m if k > 0) for m in monomials)
        count += (2 * ell + 1) * factor + (2 * ell + 1) ** 2 * len(monomials)

    return count


def _folded_terms(expr) -> int:
    """Distinct (output component, product) pairs, once the weights are folded."""
    terms = expr.terms

    return len(
        {(p[2], t.output, t.a, t.b) for p, ts in zip(expr.paths, terms) for t in ts}
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--L", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--paths", default="polar", choices=["all", "polar"])
    args = parser.parse_args()

    print(f"{'TP':<5} {'L':>2}  {'strategy':<15} {'formula':<20} executed")
    for L in args.L:
        for name, counts in (
            ("edge", edge_counts(L, args.paths == "polar")),
            ("atom", atom_counts(L, args.paths == "polar")),
        ):
            for strategy, (formula, executed) in counts.items():
                print(f"{name:<5} {L:>2}  {strategy:<15} {formula:<20} {executed}")


if __name__ == "__main__":
    main()
