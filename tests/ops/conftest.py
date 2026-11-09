import importlib.util

import pytest

# natto.ops needs PyTorch, an optional dependency: skip these tests without it
collect_ignore_glob = [] if importlib.util.find_spec("torch") else ["*.py"]


@pytest.fixture(autouse=True)
def _float64():
    import torch

    default = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(default)
