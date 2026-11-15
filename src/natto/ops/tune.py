"""Explicit operator calibration: python -m natto.ops.tune --help."""

import argparse
from pathlib import Path

import torch

from natto.ops import AtomTP, MessageTP, tune_gpu


def main(argv=None):
    """Tune a representative operator including first and second derivatives.

    Args:
        argv: Optional command-line arguments.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("triton", "tilelang"), required=True)
    parser.add_argument("--operator", choices=("message", "atom"), default="message")
    parser.add_argument("--L", type=int, default=2)
    parser.add_argument("--channels", type=int, default=128)
    parser.add_argument("--events", type=int, default=4096)
    parser.add_argument("--atoms", type=int, default=128)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.L < 0 or min(args.channels, args.events, args.atoms) < 1:
        parser.error("rank must be nonnegative and workload sizes positive")
    torch.manual_seed(17)
    paths = [
        (a, b, c)
        for c in range(args.L + 1)
        for a in range(args.L + 1)
        for b in range(args.L + 1)
        if abs(a - b) <= c <= a + b and (a + b + c) % 2 == 0
    ]
    width, channels = (args.L + 1) ** 2, args.channels
    count = args.atoms if args.operator == "message" else args.events
    x = torch.randn(count, 1, channels, width, device="cuda", requires_grad=True)
    if args.operator == "message":
        op = MessageTP(
            paths,
            args.L,
            args.L,
            list(range(args.L + 1)),
            strategy="fused",
            backend=args.backend,
        ).cuda()
        y = torch.randn(args.events, width, device="cuda", requires_grad=True)
        weights = torch.randn(
            args.events, 1, len(paths), channels, device="cuda", requires_grad=True
        )
        sender, receiver = torch.randint(count, (2, args.events), device="cuda")

        def run():
            return op(x, y, weights, sender, receiver, count)
    else:
        op = AtomTP(
            paths,
            args.L,
            args.L,
            list(range(args.L + 1)),
            strategy="fused",
            backend=args.backend,
        ).cuda()
        y = torch.randn_like(x, requires_grad=True)
        weights = torch.randn(len(paths), channels, device="cuda", requires_grad=True)

        def run():
            return op(x, y, weights)

    with tune_gpu(args.out) as profile:
        output = run()
        first = torch.autograd.grad(
            output.square().mean(), (x, y, weights), create_graph=True
        )
        torch.autograd.grad(sum(t.square().mean() for t in first), (x, y, weights))
    print(f"Saved {len(profile.entries)} contraction schedules to {args.out}")


if __name__ == "__main__":
    main()
