"""Batched PyTorch operations on compact features: harmonics, rotations, tensor
products and message passing.

The exact coefficients come from `natto.compact` and `natto.expression`; this
subpackage evaluates them on batches of features, with gradients. It needs PyTorch,
installed with ``pip install natto[ops]``; the rest of natto does not import it.
"""

try:
    import torch  # noqa: F401
except ImportError as error:
    raise ImportError("natto.ops needs PyTorch: pip install natto[ops]") from error

from natto.ops.buffers import (
    ExactBufferList,
    ExactBuffers,
    coupling,
    harmonic,
    lift,
    metric,
    rank_slice,
    selection,
    slice_sizes,
    width,
)
from natto.ops.frame import CompactRotation, edge_frame
from natto.ops.gpu import (
    FixedGPUProfile,
    GPUProfile,
    TileLangSchedule,
    TritonSchedule,
    gpu_execution,
    gpu_execution_active,
)
from natto.ops.harmonics import Harmonics
from natto.ops.message import MESSAGE_STRATEGIES, MessageTP, WeightRows
from natto.ops.product import AtomTP, EdgeTP
from natto.ops.strategies import ATOM_STRATEGIES, EDGE_STRATEGIES, GENERAL_STRATEGY
from natto.ops.tuning import tune_gpu

__all__ = [
    "ATOM_STRATEGIES",
    "EDGE_STRATEGIES",
    "GENERAL_STRATEGY",
    "MESSAGE_STRATEGIES",
    "FixedGPUProfile",
    "GPUProfile",
    "TileLangSchedule",
    "TritonSchedule",
    "gpu_execution",
    "gpu_execution_active",
    "tune_gpu",
    "AtomTP",
    "CompactRotation",
    "EdgeTP",
    "ExactBufferList",
    "ExactBuffers",
    "Harmonics",
    "MessageTP",
    "WeightRows",
    "coupling",
    "edge_frame",
    "harmonic",
    "lift",
    "metric",
    "rank_slice",
    "selection",
    "slice_sizes",
    "width",
]
