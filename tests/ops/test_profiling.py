"""Contraction scopes identify forward and higher-derivative work."""

import torch

from natto.ops.fused import Contraction, Rows, Slot, TermTable, TorchBackend


def test_contraction_scopes_cover_derivative_slots():
    table = TermTable([(0, 0, 0, 0, 1.0)], dict(q=1, a=1, b=1, c=1))
    indices = torch.tensor([0, 1, 0])
    slots = dict(
        g=Slot(indices, 2),
        x=Slot(indices, 2),
        y=Slot(Rows.IDENTITY, 3),
        w=Slot(Rows.SINGLE, 1),
    )
    op = Contraction(table, 3, slots, TorchBackend())
    values = [torch.ones(n, 2, 1, requires_grad=True) for n in (2, 3, 1)]
    with torch.profiler.profile() as profile:
        out = op("g", **dict(zip(("x", "y", "w"), values)))
        first = torch.autograd.grad(out.square().sum(), values, create_graph=True)
        torch.autograd.grad(sum(x.sum() for x in first), values)
    scopes = {
        event.key: event.count
        for event in profile.key_averages()
        if event.key.startswith("tp/")
    }
    assert set(scopes) == {
        "tp/TorchBackend/g/indexed/channelled",
        "tp/TorchBackend/x/indexed/channelled",
        "tp/TorchBackend/y/identity/channelled",
        "tp/TorchBackend/w/shared/channelled",
    }
    # Higher derivatives reuse g; the label denotes a slot, not derivative order.
    assert scopes["tp/TorchBackend/g/indexed/channelled"] > 1
