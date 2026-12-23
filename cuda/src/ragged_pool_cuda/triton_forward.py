"""The Triton forward kernel, registered so that torch.compile can trace into it.

TRITON_KERNEL.md gives the design. Importing this module needs the Triton that
pairs with the pinned torch. The rest of the package does not import it unless
RAGGED_POOL_CUDA_FORWARD=triton selects this kernel for the public pool.
"""
import torch

try:
    import triton
    import triton.language as tl
except ImportError as error:
    raise ImportError("ragged_pool_cuda.triton_forward needs Triton 3.5, the version that pairs with "
                      "torch 2.9.1. On Windows that is triton-windows==3.5.1.post24.") from error

from ._registration import _backward, _setup_context

__all__ = ["ragged_pool_triton"]

WARPS = 8  # 256 threads per group, as in the adaptive kernel
SCAN_ITEMS = 256  # logits one step of either outer loop reads, one per thread


@triton.jit
def ragged_pool_triton_kernel(values_ptr, logits_ptr, offsets_ptr, output_ptr,
                              D: tl.constexpr, COLUMNS: tl.constexpr,
                              ITEMS: tl.constexpr, SCAN: tl.constexpr):
    """Pool one group per program. Admission has already checked every offset read here."""
    group = tl.program_id(0)
    # N <= 4096 and D <= 128, so item and column indices fit in int32.
    start = tl.load(offsets_ptr + group).to(tl.int32)
    stop = tl.load(offsets_ptr + group + 1).to(tl.int32)
    if start < stop:  # The row of an empty group keeps its zeros.
        maximum = tl.load(logits_ptr + start).to(tl.float64)
        scan = tl.arange(0, SCAN)
        for base in range(start, stop, SCAN):
            item = base + scan
            logit = tl.load(logits_ptr + item, mask=item < stop, other=float("-inf"))
            maximum = tl.maximum(maximum, tl.max(logit.to(tl.float64), axis=0))
        denominator = tl.zeros((), dtype=tl.float64)
        total = tl.zeros((COLUMNS,), dtype=tl.float64)
        row = tl.arange(0, ITEMS)
        column = tl.arange(0, COLUMNS)
        for base in range(start, stop, SCAN):
            item = base + scan
            owned = item < stop
            logit = tl.load(logits_ptr + item, mask=owned, other=0.0).to(tl.float64)
            weight = tl.where(owned, tl.exp(logit - maximum), 0.0)
            denominator += tl.sum(weight, axis=0)
            for first in range(0, tl.minimum(stop - base, SCAN), ITEMS):
                place = first + row
                # The gather hands the weights over in shared memory. Without it Triton computes
                # the exponentials again in every lane that needs them, once for each column.
                shared = tl.gather(weight, place, axis=0)
                pooled = base + place
                entry = tl.load(values_ptr + pooled[:, None] * D + column[None, :],
                                mask=(pooled < stop)[:, None] & (column[None, :] < D), other=0.0).to(tl.float64)
                total += tl.sum(shared[:, None] * entry, axis=0)
        tl.store(output_ptr + group * D + column, total / denominator, mask=column < D)


def block_shape(width):
    """The columns and items one step of the inner pooling loop holds for rows of this width.

    Columns are the smallest power of two covering D, because Triton blocks need
    one. Items keep a step at 2048 entries, 8 per thread, inside [16, 256], so
    they always divide the SCAN_ITEMS weights a step picks from.
    """
    columns = 1
    while columns < width:
        columns *= 2
    return columns, max(16, min(256, 2048 // columns))


@torch.library.triton_op("ragged_pool_cuda::pool_triton", mutates_args=())
def _pool_triton(values: torch.Tensor, logits: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
    output = torch.ops.ragged_pool_cuda._admitted_output.default(values, logits, offsets)
    # D is a compile time constant of the kernel, so a traced graph is tied to its D.
    width = int(values.shape[1])
    columns, items = block_shape(width)
    torch.library.wrap_triton(ragged_pool_triton_kernel)[(offsets.shape[0] - 1,)](
        values, logits, offsets, output, D=width, COLUMNS=columns, ITEMS=items, SCAN=SCAN_ITEMS,
        num_warps=WARPS)
    return output


# The gradients come from the native backward, which copies the upstream gradient
# into a contiguous tensor before it reads it.
_pool_triton.register_autograd(_backward, setup_context=_setup_context)


def ragged_pool_triton(values, logits, offsets):
    """Pool as ragged_pool does, with the Triton forward kernel and the native backward.

    The inputs, bounds and refusals are those of ragged_pool, and the inputs must be
    on the current CUDA device, where Triton launches. torch.compile traces into the
    kernel. A new D or dtype compiles the kernel on its first call.
    """
    if values.device.type == "cuda" and values.device.index != torch.cuda.current_device():
        raise RuntimeError("ragged_pool_triton needs its inputs on the current CUDA device")
    # The dispatcher resolves a negative view before the operation could refuse it, so the
    # originals are checked here. The pinned Dynamo cannot trace is_neg, as in padded.py.
    if not torch.compiler.is_compiling() and (values.is_neg() or logits.is_neg() or offsets.is_neg()):
        raise RuntimeError("logical negative primal views are not supported")
    return torch.ops.ragged_pool_cuda.pool_triton.default(values, logits, offsets)
