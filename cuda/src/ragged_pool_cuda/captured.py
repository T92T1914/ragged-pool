"""One captured pooling call that serves batches of changing size.

A CUDA graph replays the same kernels on the same addresses with the same
shapes, and a ragged batch changes its N and B from one call to the next.
CapturedPool holds buffers of one fixed size, copies each batch into them and
pads the rest. CUDA_GRAPH.md gives the design and what the padding costs.
"""
import torch

from .deferred import ragged_pool_deferred

__all__ = ["CapturedPool", "ITEM_BUCKETS", "GROUPS", "bucket_items"]

ITEM_BUCKETS = (256, 1024, 4096)
GROUPS = 128


def fits(count, groups, item_capacity, group_capacity):
    """Whether a batch fits. Padding items need a group of their own to sit in."""
    return (count <= item_capacity and groups <= group_capacity
            and (count == item_capacity or groups < group_capacity))


def bucket_items(count, groups):
    """The smallest of ITEM_BUCKETS that holds a batch of count items in groups groups."""
    for items in ITEM_BUCKETS:
        if fits(count, groups, items, GROUPS):
            return items
    raise RuntimeError(f"no bucket holds {count} items in {groups} groups")


class CapturedPool:
    """ragged_pool_deferred captured once for up to items items and groups groups of one width and dtype.

    A call copies the batch into fixed buffers, replays the graph and returns
    (pooled, status) as ragged_pool_deferred does, without waiting on the host.
    Both are views of memory the next call writes again, so clone what has to
    last. It is a forward route only and refuses inputs that need a gradient.
    """

    def __init__(self, items, groups, width, dtype, device=None):
        if not (0 <= items <= 4096 and 0 <= groups <= 128 and 1 <= width <= 128):
            raise RuntimeError("a captured pool needs items<=4096, groups<=128 and width in [1,128]")
        if items > 0 and groups == 0:
            raise RuntimeError("a captured pool with items needs a group")
        if dtype not in (torch.float32, torch.float64):
            raise RuntimeError("values must be float32 or float64")
        device = torch.device("cuda", torch.cuda.current_device()) if device is None else torch.device(device)
        self.items, self.groups, self.width, self.dtype = items, groups, width, dtype
        # Buffers made inside inference mode could not be written outside it.
        with torch.inference_mode(False), torch.no_grad():
            self.values = torch.zeros(items, width, dtype=dtype, device=device)
            self.logits = torch.zeros(items, dtype=dtype, device=device)
            self.offsets = torch.zeros(groups + 1, dtype=torch.int64, device=device)
            self.device = self.offsets.device
            self._size = self._steps = None
            self._written = 0  # Items past this one are zeros.
            self._resize(0, 0)
            self._write_tail(self.offsets[:1], 0)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.device(self.device):
                ragged_pool_deferred(self.values, self.logits, self.offsets)  # Loads the kernels first.
                # torch's own capture stream is on the device of the process's first capture, and a
                # capture there would record none of the work this device's current stream is given.
                with torch.cuda.graph(self.graph, stream=torch.cuda.Stream(self.device)):
                    self._pooled, self.status = ragged_pool_deferred(self.values, self.logits, self.offsets)

    def _resize(self, count, groups):
        """Prepare the padding for batches of this size. Nothing here runs again while the size stays."""
        spare = self.groups - groups
        padding = self.items - count
        # The padding items are spread over the spare groups, so no single group grows long.
        # Entry k is ceil(padding * k / spare), worked out on the card, since a copy from the host waits.
        order = torch.arange(1, spare + 1, dtype=torch.int64, device=self.device)
        self._steps = (order * padding + spare - 1) // spare if spare else None
        self._size = (count, groups)

    def _write_tail(self, last, groups):
        """Fill the offsets past the batch from the batch's own last offset.

        The final entry is then `items` exactly when the batch's offsets end at
        its N, so the check on the card refuses a batch the default route would
        refuse, although it only sees the padded offsets.
        """
        if self._steps is not None:
            torch.add(last, self._steps, out=self.offsets[groups + 1:])

    @torch.no_grad()
    def load(self, values, logits, offsets):
        """Copy a batch into the buffers and pad it. Reads no contents on the host."""
        if values.dtype != self.dtype or logits.dtype != self.dtype or offsets.dtype != torch.int64:
            raise RuntimeError("inputs must have the dtype of the captured pool and int64 offsets")
        if not values.device == logits.device == offsets.device == self.device:
            raise RuntimeError("inputs must be on the CUDA device of the captured pool")
        if values.dim() != 2 or logits.dim() != 1 or offsets.dim() != 1 or offsets.shape[0] < 1:
            raise RuntimeError("inputs must have shapes [N,D], [N] and [B+1]")
        count, groups = values.shape[0], offsets.shape[0] - 1
        if values.shape[1] != self.width or logits.shape[0] != count:
            raise RuntimeError("inputs must have the width of the captured pool and one logit for each item")
        if not fits(count, groups, self.items, self.groups):
            raise RuntimeError(f"{count} items in {groups} groups do not fit a captured pool of "
                               f"{self.items} items and {self.groups} groups")
        written, self._written = self._written, max(self._written, count)  # Right even if a copy below fails.
        if (count, groups) == (self.items, self.groups):
            self.values.copy_(values)
            self.logits.copy_(logits)
            self.offsets.copy_(offsets)
        else:
            if (count, groups) != self._size:
                self._resize(count, groups)
            self.values[:count].copy_(values)
            self.logits[:count].copy_(logits)
            if count < written:  # What an earlier batch left here is not padding.
                self.values[count:written].zero_()
                self.logits[count:written].zero_()
            self.offsets[:groups + 1].copy_(offsets)
            self._write_tail(offsets[-1:], groups)
        self._written = count
        return groups

    def __call__(self, values, logits, offsets):
        if torch.is_grad_enabled() and (values.requires_grad or logits.requires_grad):
            raise RuntimeError("a captured pool computes no gradient. Use ragged_pool, or call it under torch.no_grad()")
        groups = self.load(values, logits, offsets)
        self.graph.replay()
        # A replay writes behind autograd's back. This makes a backward pass that saved an earlier
        # result raise instead of using the new one.
        torch.autograd.graph.increment_version((self._pooled, self.status))
        return self._pooled if groups == self.groups else self._pooled[:groups], self.status
