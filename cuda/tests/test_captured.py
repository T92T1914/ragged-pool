"""One captured graph that serves batches of changing size through padding.

CUDA_GRAPH.md gives the design. A padded batch must give the bytes of the
default route on the batch alone, and the padding must hide no fault the
default route would refuse. These tests make no speed claim.
"""
import pytest
import torch

from ragged_pool_cuda.captured import GROUPS, ITEM_BUCKETS, CapturedPool, bucket_items
from ragged_pool_cuda.deferred import raise_for_status


DTYPES = (torch.float32, torch.float64)
WAITS = "called a synchronizing CUDA operation"


@pytest.fixture(scope="module", autouse=True)
def declared_environment():
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    assert str(torch.__version__) == "2.9.1+cu128", "Use the declared isolated CUDA environment"
    assert torch.version.cuda == "12.8"
    assert torch.cuda.is_available(), "An unavailable CUDA prerequisite is not a skipped pass"
    torch.cuda.set_device(0)


def batch(lengths, width, dtype, seed, scale=6.0):
    generator = torch.Generator().manual_seed(seed)
    count = sum(lengths)
    values = (torch.rand(count, width, generator=generator, dtype=torch.float64) * 2 - 1) * scale
    logits = (torch.rand(count, generator=generator, dtype=torch.float64) * 2 - 1) * scale
    offsets = torch.tensor([0, *lengths], dtype=torch.int64).cumsum(0)
    return values.to(dtype).cuda(), logits.to(dtype).cuda(), offsets.cuda()


def default_route(values, logits, offsets):
    return torch.ops.ragged_pool_cuda._route_forward.default(values, logits, offsets, 1, 1)


def same_bytes(first, second):
    if first.dtype != second.dtype or first.shape != second.shape:
        return False
    integer = torch.int32 if first.dtype == torch.float32 else torch.int64
    return torch.equal(first.contiguous().view(integer), second.contiguous().view(integer))


def refusal(call):
    try:
        call()
    except RuntimeError as error:
        return type(error).__name__, str(error).splitlines()[0]
    return None


# Sizes that grow, shrink, repeat, fill the item capacity, fill the group capacity and are empty.
SIZES = ([3, 0, 40, 1], [5], [3, 0, 40, 1], [2, 1, 41], [64], [0, 0], [], [8] * 8, [1] * 7, [16, 16, 16, 15], [7] * 7,
         [0] * 7 + [64], [64] + [0] * 7)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("width", (1, 9, 128))
def test_batches_of_changing_size_give_the_bytes_of_the_default_route(dtype, width):
    pool = CapturedPool(64, 8, width, dtype)
    for step, lengths in enumerate(SIZES + SIZES[::-1]):
        inputs = batch(lengths, width, dtype, seed=76000 + step)
        pooled, status = pool(*inputs)
        raise_for_status(status)
        assert pooled.shape == (len(lengths), width)
        assert same_bytes(pooled, default_route(*inputs)), lengths


@pytest.mark.parametrize("dtype", DTYPES)
def test_every_bucket_serves_a_batch_that_does_not_fill_it(dtype):
    for items in ITEM_BUCKETS:
        pool = CapturedPool(items, GROUPS, 128, dtype)
        for seed, lengths in enumerate(([items // 2 + 1], [1] * 127, [3] * 85, [items] + [0] * 127, [items // 128] * 128)):
            assert bucket_items(sum(lengths), len(lengths)) <= items
            inputs = batch(lengths, 128, dtype, seed=76100 + seed)
            pooled, status = pool(*inputs)
            raise_for_status(status)
            assert same_bytes(pooled, default_route(*inputs)), (items, lengths)


# Six items. The first two end before or past N, which padding with fixed offsets would hide.
@pytest.mark.parametrize("bad_offsets", ((0, 2, 5), (0, 2, 7), (1, 2, 6), (0, 3, 2, 6), (0, -1, 6), (0, 7, 6), (0,), (6,),
                                         (0, 0), (0, 2, 64), (0, -(2**63), 6), (0, 2**63 - 1, 6), (0, 2, 2**63 - 1)))
def test_padding_hides_no_bad_offset(bad_offsets):
    values, logits, good = batch([2, 0, 3, 1], 3, torch.float64, seed=76200)
    offsets = torch.tensor(bad_offsets, dtype=torch.int64, device="cuda")
    pool = CapturedPool(64, 8, 3, torch.float64)
    pooled, status = pool(values, logits, offsets)
    assert bool(torch.isnan(pooled).all())
    found = refusal(lambda: raise_for_status(status))
    assert found is not None and found == refusal(lambda: default_route(values, logits, offsets)), found
    pooled, status = pool(values, logits, good)
    raise_for_status(status)
    assert same_bytes(pooled, default_route(values, logits, good))


def test_a_refused_batch_in_a_large_bucket_does_not_refuse_the_next_one():
    # The check of this pool runs on 259 blocks, so its code depends on the memset in the graph.
    good = batch([32] * 100, 128, torch.float32, seed=76250)
    bad = (good[0], good[1], good[2].clone())
    bad[2][50] = 3201
    pool = CapturedPool(4096, GROUPS, 128, torch.float32)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="offsets must start at zero"):
            raise_for_status(pool(*bad)[1])
        pooled, status = pool(*good)
        raise_for_status(status)
        assert same_bytes(pooled, default_route(*good))


def test_what_a_larger_refused_batch_left_does_not_refuse_the_next_one():
    large = batch([30, 30], 3, torch.float32, seed=76300)
    large[0][59, 2], large[1][58] = float("nan"), float("inf")
    small = batch([2, 0, 3, 1], 3, torch.float32, seed=76301)
    pool = CapturedPool(64, 8, 3, torch.float32)
    with pytest.raises(RuntimeError, match="values/logits must be finite"):
        raise_for_status(pool(*large)[1])
    pooled, status = pool(*small)
    raise_for_status(status)
    assert same_bytes(pooled, default_route(*small))


@pytest.mark.parametrize("lengths", ([11, 11, 11, 11], [2, 1], [8] * 8))
def test_no_call_waits_on_the_host_whatever_the_size_does(lengths):
    first, second = (batch(sizes, 9, torch.float32, seed=76400) for sizes in ([3, 0, 40, 1], lengths))
    pool = CapturedPool(64, 8, 9, torch.float32)
    pool(*first)
    torch.cuda.set_sync_debug_mode("error")
    try:
        pooled, status = pool(*second)
        with pytest.raises(RuntimeError, match=WAITS):
            raise_for_status(status)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    raise_for_status(status)
    assert same_bytes(pooled, default_route(*second))


def test_a_pool_made_in_inference_mode_works_outside_it_and_the_other_way_round():
    inputs = batch([3, 0, 40, 1], 9, torch.float64, seed=76500)
    expected = default_route(*inputs)
    with torch.inference_mode():
        pool = CapturedPool(64, 8, 9, torch.float64)
        assert same_bytes(pool(*inputs)[0], expected)
    pooled, status = pool(*inputs)
    raise_for_status(status)
    assert same_bytes(pooled, expected)


def test_a_view_of_another_layout_is_copied_like_any_batch():
    values, logits, offsets = batch([3, 0, 40, 1], 9, torch.float64, seed=76550)
    pool = CapturedPool(64, 8, 9, torch.float64)
    pooled, status = pool(values.t().contiguous().t(), logits, offsets)
    raise_for_status(status)
    assert same_bytes(pooled, default_route(values, logits, offsets))


def test_the_capture_runs_on_a_stream_of_the_pools_own_device(monkeypatch):
    # torch's own capture stream stays on the device of the process's first capture. This machine
    # has one card, so the test reads which stream the pool gives and cannot run a second device.
    given, capture = [], torch.cuda.graph
    monkeypatch.setattr(torch.cuda, "graph", lambda graph, stream=None: given.append(stream) or capture(graph, stream=stream))
    pool = CapturedPool(64, 8, 3, torch.float32)
    assert len(given) == 1 and given[0].device == pool.device


def test_a_backward_pass_does_not_use_a_result_the_next_call_overwrote():
    first, second = (batch([3, 0, 40, 1], 9, torch.float64, seed=seed) for seed in (76560, 76561))
    pool, weight = CapturedPool(64, 8, 9, torch.float64), torch.ones(4, 9, dtype=torch.float64, device="cuda")
    weight.requires_grad_()
    loss = (weight * pool(*first)[0]).sum()
    pool(*second)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        loss.backward()


def test_what_does_not_fit_is_refused_at_the_call():
    pool = CapturedPool(64, 8, 3, torch.float32)
    values, logits, offsets = batch([2, 0, 3, 1], 3, torch.float32, seed=76600)
    for inputs, message in (
        (batch([65], 3, torch.float32, seed=76601), "do not fit"),
        (batch([7] * 9, 3, torch.float32, seed=76602), "do not fit"),
        (batch([7] * 8, 3, torch.float32, seed=76603), "do not fit"),  # No spare group for the padding.
        (batch([2], 4, torch.float32, seed=76604), "width"),
        (batch([2], 3, torch.float64, seed=76605), "dtype"),
        ((values, logits, offsets.int()), "dtype"),
        ((values, logits[:-1], offsets), "one logit"),
        ((values, logits, offsets[:0]), "shapes"),
        ((values.cpu(), logits.cpu(), offsets.cpu()), "device"),
        ((values.clone().requires_grad_(), logits, offsets), "no gradient"),
    ):
        with pytest.raises(RuntimeError, match=message):
            pool(*inputs)
    with torch.no_grad():
        pooled, status = pool(values.clone().requires_grad_(), logits, offsets)
    raise_for_status(status)
    assert same_bytes(pooled, default_route(values, logits, offsets))
    for arguments in ((4097, 8, 3), (64, 129, 3), (64, 8, 129), (64, 8, 0), (64, 0, 3)):
        with pytest.raises(RuntimeError, match="captured pool"):
            CapturedPool(*arguments, torch.float32)


def test_the_bucket_is_the_smallest_that_leaves_room_for_padding():
    assert [bucket_items(*size) for size in ((0, 0), (256, 5), (257, 5), (1024, 128), (1025, 127), (4096, 128))] \
        == [256, 256, 1024, 1024, 4096, 4096]
    assert bucket_items(256, 128) == 256 and bucket_items(255, 127) == 256
    for size in ((4095, 128), (255, 128), (4097, 1), (1, 129)):
        with pytest.raises(RuntimeError, match="no bucket"):
            bucket_items(*size)
