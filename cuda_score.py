"""Score candidate hyperplanes using the CUDA kernel built by the Makefile."""

import ctypes
from functools import cache
from pathlib import Path

import torch


@cache
def _load_kernel():
    library = Path(__file__).resolve().with_name("_ice_score.so")
    if not library.is_file():
        return None

    kernel = ctypes.CDLL(str(library)).ice_score
    pointer = ctypes.c_void_p
    integer = ctypes.c_int
    kernel.argtypes = [pointer, pointer, pointer, pointer, integer, integer, integer, pointer]
    kernel.restype = integer
    return kernel


def score_losses(scores, labels, anchors):
    """Count mistakes in either orientation, treating the anchors as correct.

    The PyTorch path uses scores as scratch space.
    """
    candidates, samples = scores.shape
    dimensions = anchors.shape[1]
    kernel = _load_kernel() if scores.is_cuda else None
    if kernel is None:
        assignments = scores.sub_(1.0).sign().to(torch.int8)
        rows = torch.arange(candidates, device=scores.device).unsqueeze(1)
        assignments[rows, anchors] = labels[anchors]
        pos = (assignments != labels).sum(dim=1, dtype=torch.int32)
        return torch.minimum(pos, samples - dimensions - pos)

    scores = scores.contiguous()
    labels = labels.contiguous()
    anchors = anchors.contiguous()
    losses = torch.empty(candidates, dtype=torch.int32, device=scores.device)
    with torch.cuda.device(scores.device):
        stream = torch.cuda.current_stream().cuda_stream
        error = kernel(scores.data_ptr(), labels.data_ptr(), anchors.data_ptr(), losses.data_ptr(),
                       candidates, samples, dimensions, stream)
    if error:
        raise RuntimeError(f"CUDA candidate scoring failed with error {error}")
    return losses
