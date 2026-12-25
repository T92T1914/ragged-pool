"""Pooling that leaves the answer of its admission check on the card.

CUDA_GRAPH.md gives the design. ragged_pool waits on the host for that answer
before it launches its kernel, and a CUDA graph cannot capture a wait. Here the
kernel reads the answer itself and the caller asks for it when it suits.
"""
import torch

__all__ = ["ragged_pool_deferred", "raise_for_status"]


def ragged_pool_deferred(values, logits, offsets):
    """Pool as ragged_pool does and return (pooled, status) without waiting on the host.

    The inputs, the bounds and the metadata refusals are those of ragged_pool.
    Refused contents raise nothing here. They leave NaN in every entry of pooled
    and their code in status, one int32 entry on the card. Give status to
    raise_for_status before using pooled. A captured call writes both again on
    every replay, so read status before the next one.
    """
    return torch.ops.ragged_pool_cuda.pool_deferred.default(values, logits, offsets)


def raise_for_status(status):
    """Wait for the current stream and raise the error ragged_pool raises for these contents.

    Call it on the stream the pooling ran on, outside any capture. For a captured
    call that is the stream current at the replay. A status means nothing between a
    capture and its first replay, because a capture runs no kernel. The entry then
    holds what the memory held, and only some of those values are refused here.
    """
    torch.ops.ragged_pool_cuda._raise_for_status.default(status)
