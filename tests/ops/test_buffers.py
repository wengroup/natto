import pytest
import torch

from natto.ops import ExactBuffers, buffers


@pytest.mark.parametrize(
    "get",
    [
        lambda: buffers.coupling(2, 2, 2),
        lambda: buffers.harmonic(2)[0],
        lambda: buffers.metric(2),
        lambda: buffers.lift(2),
        lambda: buffers.selection(2),
    ],
)
def test_cached_arrays_are_read_only(get):
    array = get()
    before = array.copy()
    with pytest.raises(ValueError):
        array[(0,) * array.ndim] = 7.0
    assert get() is array
    assert (array == before).all()


def test_exact_buffer_owns_its_source():
    source = torch.tensor([1.0, 2.0], dtype=torch.float64)
    module = ExactBuffers()
    module.register_exact("c", source)
    source[0] = 7.0
    assert module.double().c[0] == 1.0


@pytest.mark.parametrize("default", [torch.float32, torch.float64])
def test_double_recovers_exact(default):
    # built in either default, a round trip through float32 must still give the
    # float64 values exactly
    torch.set_default_dtype(default)
    module = ExactBuffers()
    module.register_exact("K", buffers.coupling(2, 2, 2))
    module = module.float().double()
    assert torch.equal(module.K, torch.tensor(buffers.coupling(2, 2, 2)))
