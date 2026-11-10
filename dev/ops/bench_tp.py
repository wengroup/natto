"""Benchmark the tensor-product strategies of natto.ops.

Times one edge or atom tensor product per strategy, on the same inputs and path
weights, so the strategies are compared in isolation from any model.

Workloads
    ``edge``: ``EdgeTP`` on E edges: x (E, Nz, F, (L+1)^2), the harmonics of random
    edge vectors and path weights (E, Nz, P, F); with Nz = 2 the sectors are routed
    by the parity of l2. The harmonics are formed inside the step, so derivatives
    reach the edge vectors, as forces do.
    ``atom``: ``AtomTP`` on N atoms as the self-product x (x) x, with one set of
    path weights or, with ``--table T``, a table of T sets indexed per atom.
    ``message``: ``MessageTP`` on E edges between E / ``--degree`` atoms with
    random senders and receivers: the edge TP of the sender features summed onto
    the receivers, gathered and scattered around an edge strategy, or ``fused``.

Steps
    ``forward``: under ``no_grad``.
    ``backward``: forward and the gradient of a scalar loss with respect to the
    features (and the edge vectors), as for forces.
    ``double``: that gradient with ``create_graph``, then a backward of a loss on
    it to the features and the path weights, as in force training.

Every strategy is first checked against ``dense`` on the first rows of the same
inputs; the dense TP is released before any strategy is measured. A strategy that
fails to build, disagrees or fails a step is recorded as failed, and the sweep goes
on. Each record is appended to the output as soon as it is complete. Memory is
reported as ``persistent_mib``, the buffers of the TP, and on CUDA
``temporary_peak_mib``, the peak of a step above the TP and its inputs. The
process exits with 1 if anything failed.

Usage::

    python dev/ops/bench_tp.py --tp edge --L 2 --rows 32000 --device cuda \
        --out edge_L2.jsonl
"""

import argparse
import itertools
import json
import sys

import harness  # dev/ops/harness.py, on the path when this script runs
import torch

from natto.ops import (
    ATOM_STRATEGIES,
    EDGE_STRATEGIES,
    MESSAGE_STRATEGIES,
    AtomTP,
    EdgeTP,
    Harmonics,
    MessageTP,
)

STRATEGIES = dict(
    edge=EDGE_STRATEGIES, atom=ATOM_STRATEGIES, message=MESSAGE_STRATEGIES
)

DTYPES = {"float32": torch.float32, "float64": torch.float64}


def paths(L: int, polar: bool) -> list[tuple[int, int, int]]:
    """Every path up to weight L, by output weight; ``polar`` keeps even sums."""
    return [
        (l1, l2, l3)
        for l3 in range(L + 1)
        for l1, l2 in itertools.product(range(L + 1), repeat=2)
        if abs(l1 - l2) <= l3 <= l1 + l2 and not (polar and (l1 + l2 + l3) % 2)
    ]


def build(args, strategy: str) -> torch.nn.Module:
    p = paths(args.L, args.paths == "polar")
    L3 = list(range(args.L + 1))
    if args.tp == "edge":
        return EdgeTP(p, args.L, args.L, L3, strategy, args.Nz == 2, args.backend)
    if args.tp == "message":
        return MessageTP(p, args.L, args.L, L3, strategy, args.Nz == 2, args.backend)

    return AtomTP(p, args.L, args.L, L3, strategy, args.Nz, args.backend)


def inputs(args, device, dtype) -> dict:
    g = torch.Generator().manual_seed(args.seed)
    W = (args.L + 1) ** 2
    P = len(paths(args.L, args.paths == "polar"))
    atoms = num_atoms(args) if args.tp == "message" else args.rows
    out = dict(x=torch.randn(atoms, args.Nz, args.F, W, generator=g))
    if args.tp == "message":
        out["sender"], out["receiver"] = torch.randint(
            atoms, (2, args.rows), generator=g
        )
    if args.tp in ("edge", "message"):
        out.update(
            v=torch.randn(args.rows, 3, generator=g),
            W=torch.randn(args.rows, args.Nz, P, args.F, generator=g) * 0.5,
        )
    else:
        shape = (P, args.F) if args.Nz == 1 else (2, 2, P, args.F)
        if args.table:
            shape = (args.table,) + shape
            out["index"] = torch.randint(args.table, (args.rows,), generator=g)
        out["W"] = torch.randn(shape, generator=g) * 0.5

    return {
        k: t.to(device, dtype) if t.is_floating_point() else t.to(device)
        for k, t in out.items()
    }


def num_atoms(args) -> int:
    return max(1, args.rows // args.degree)


def differentiable(args) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The inputs that derivatives reach: the features, then the path weights."""
    return (("x",) if args.tp == "atom" else ("x", "v")), ("W",)


def forward_fn(args, tp, harmonics):
    """The TP as a function of its inputs, the differentiable ones first."""
    if args.tp == "edge":

        def f(x, v, W):
            return tp(x, harmonics(torch.nn.functional.normalize(v, dim=-1)), W)

        return f
    if args.tp == "message":
        atoms = num_atoms(args)

        def f(x, v, W, sender, receiver):
            y = harmonics(torch.nn.functional.normalize(v, dim=-1))

            return tp(x, y, W, sender, receiver, atoms)

        return f

    def f(x, W, index=None):
        return tp(x, x, W, index)

    return f


def make_step(f, data: dict, features, weights, step: str):
    names = features + weights
    others = {k: t for k, t in data.items() if k not in names}

    def call(*diff):
        return f(*diff, **others)

    if step == "forward":

        def run():
            with torch.no_grad():
                return call(*(data[k] for k in names))

    elif step == "backward":

        def run():
            diff = [data[k].detach().requires_grad_(k in features) for k in names]
            loss = call(*diff).square().sum()
            return torch.autograd.grad(loss, diff[: len(features)])

    elif step == "double":

        def run():
            diff = [data[k].detach().requires_grad_(True) for k in names]
            loss = call(*diff).square().sum()
            grads = torch.autograd.grad(loss, diff[: len(features)], create_graph=True)
            second = sum(g.square().sum() for g in grads)
            return torch.autograd.grad(second, diff, allow_unused=True)

    else:
        raise ValueError(f"unknown step {step!r}")

    return run


def head(args, f, data: dict, rows: int) -> torch.Tensor:
    """The TP on the first rows of the batch: edges for a message TP, whose atoms
    are all kept; atom weights are not per row."""
    features, weights = differentiable(args)
    names = features + weights
    whole = {"W"} if args.tp == "atom" else {"x"} if args.tp == "message" else set()
    small = {k: v if k in whole else v[:rows] for k, v in data.items()}

    return f(
        *(small[k] for k in names), **{k: v for k, v in small.items() if k not in names}
    )


def reference(args, data, harmonics, device, dtype) -> torch.Tensor:
    """The dense output on the first rows, kept for checking the strategies."""
    tp = build(args, "dense").to(device, dtype)
    f = forward_fn(args, tp, harmonics)
    with torch.no_grad():
        out = head(args, f, data, args.check_rows)
    del tp, f
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return out


def persistent_mib(module: torch.nn.Module) -> float:
    """Buffers of the TP, its coefficients."""
    return sum(t.numel() * t.element_size() for t in module.buffers()) / 2**20


def run_strategy(args, strategy, data, harmonics, ref, device, dtype, emit) -> bool:
    """Build, check against dense, then time each step; every outcome a record."""
    base = dict(strategy=strategy, backend=args.backend)
    try:
        tp = build(args, strategy).to(device, dtype)
        f = forward_fn(args, tp, harmonics)
        with torch.no_grad():
            out = head(args, f, data, args.check_rows)
        error = ((out - ref).abs().max() / ref.abs().max().clamp_min(1e-30)).item()
        base.update(check_error=error, persistent_mib=persistent_mib(tp))
        if not error <= args.tolerance:
            raise RuntimeError(f"check exceeded tolerance: {error:.3g}")
    except Exception as exc:  # construction, check, out of memory
        for step in args.steps.split(","):
            emit(
                dict(
                    base,
                    step=step,
                    status="failed",
                    stage="build or check",
                    error=repr(exc),
                )
            )
        return False

    ok = True
    for step in args.steps.split(","):
        record = dict(base, step=step)
        try:
            run = make_step(f, data, *differentiable(args), step)
            record.update(
                status="ok",
                **harness.time_step(run, device, args.warmup, args.repeats),
            )
        except Exception as exc:  # out of memory included
            record.update(status="failed", stage="step", error=repr(exc))
            ok = False
        if device.type == "cuda":
            torch.cuda.empty_cache()
        emit(record)
    del tp, f

    return ok


def main(argv=None) -> int:
    args = parser.parse_args(argv)
    device = torch.device(args.device)
    dtype = DTYPES[args.dtype]
    torch.manual_seed(args.seed)
    table = STRATEGIES[args.tp]
    strategies = list(table) if args.strategies == "all" else args.strategies.split(",")
    harmonics = Harmonics(args.L).to(device, dtype)
    common = dict(
        tp=args.tp,
        L=args.L,
        F=args.F,
        Nz=args.Nz,
        paths=args.paths,
        table=args.table,
        rows=args.rows,
        atoms=num_atoms(args) if args.tp == "message" else None,
        measurement=dict(
            warmup=args.warmup,
            repeats=args.repeats,
            dtype=args.dtype,
            device=args.device,
            threads=torch.get_num_threads(),
            seed=args.seed,
            check_rows=args.check_rows,
            tolerance=args.tolerance,
        ),
        environment=harness.environment(device),
    )

    def emit(record: dict) -> None:
        """Print, and append to the output at once, so earlier records survive."""
        record = dict(common, **record)
        line = f"{args.tp} L={args.L} {record['strategy']:<15} {record['step']:<9}"
        line += f" {record['status']}"
        if "median_ms" in record:
            line += f" {record['median_ms']:9.3f} ms"
        print(line, flush=True)
        if args.out:
            with open(args.out, "a") as fh:
                fh.write(json.dumps(record) + "\n")

    data = inputs(args, device, dtype)
    # the reference is released before any strategy is measured
    ref = reference(args, data, harmonics, device, dtype)
    ok = True
    for strategy in strategies:
        ok &= run_strategy(args, strategy, data, harmonics, ref, device, dtype, emit)

    return 0 if ok else 1


parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--tp", default="edge", choices=["edge", "atom", "message"])
parser.add_argument("--L", type=int, default=2)
parser.add_argument("--F", type=int, default=128)
parser.add_argument("--Nz", type=int, default=1, choices=[1, 2])
parser.add_argument("--paths", default="polar", choices=["all", "polar"])
parser.add_argument("--table", type=int, default=0, help="rows of an atom weight table")
parser.add_argument("--rows", type=int, default=32000, help="edges or atoms")
parser.add_argument("--degree", type=int, default=32, help="message: edges per atom")
parser.add_argument("--strategies", default="all")
parser.add_argument(
    "--backend",
    default="torch",
    choices=["torch", "triton", "tilelang"],
    help="where fused runs",
)
parser.add_argument("--steps", default="forward,backward,double")
parser.add_argument("--dtype", default="float32", choices=sorted(DTYPES))
parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
parser.add_argument("--warmup", type=int, default=3)
parser.add_argument("--repeats", type=int, default=20)
parser.add_argument("--check-rows", type=int, default=64)
parser.add_argument("--tolerance", type=float, default=1e-4)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--out", default=None)

if __name__ == "__main__":
    sys.exit(main())
