"""The deferred route: pooling that reads the code of its check on the card and not on the host.

CUDA_GRAPH.md gives the design. Every admitted batch must give the bytes of the
default route, every refused batch must raise the default route's error at the
first read of its status, and no call may wait on the host, because a CUDA graph
cannot capture a wait. These tests make no speed claim.
"""
import importlib.util
import os
import subprocess
import sys

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from ragged_pool_cuda import ragged_pool
from ragged_pool_cuda.deferred import raise_for_status, ragged_pool_deferred


PARALLEL, ADAPTIVE = 1, 1
DTYPES = (torch.float32, torch.float64)
OFFSETS = "offsets must start at zero, end at N, stay in [0,N] and be nondecreasing"
CONTENTS = "values/logits must be finite and within [-1000,1000]"
WAITS = "called a synchronizing CUDA operation"

# The fourteen shapes of the forward study.
SHAPES = {
    "empty batch": ([], 8, torch.float32),
    "empty groups": ([0, 0, 0, 0], 8, torch.float64),
    "singletons": ([1] * 128, 8, torch.float32),
    "many short": ([4] * 128, 16, torch.float32),
    "balanced": ([32] * 32, 32, torch.float32),
    "skewed": ([0] + [1] * 14 + [1000], 32, torch.float32),
    "one long": ([4096], 16, torch.float64),
    "wide": ([64] * 8, 128, torch.float64),
    "full batch float32": ([32] * 128, 128, torch.float32),
    "full batch float64": ([32] * 128, 128, torch.float64),
    "one full group": ([4096], 128, torch.float64),
    "narrowest full batch": ([32] * 128, 1, torch.float32),
    "skewed full batch": ([1] * 127 + [3969], 128, torch.float32),
    "widest singletons": ([1] * 128, 128, torch.float32),
}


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
    """What pool does with no variable set: the parallel check, its host wait, the adaptive kernel."""
    return torch.ops.ragged_pool_cuda._route_forward.default(values, logits, offsets, PARALLEL, ADAPTIVE)


def same_bytes(first, second):
    """Compare the stored bits, so -0.0 and 0.0 count as different."""
    if first.dtype != second.dtype or first.shape != second.shape:
        return False
    integer = torch.int32 if first.dtype == torch.float32 else torch.int64
    return torch.equal(first.contiguous().view(integer), second.contiguous().view(integer))


def refusal(call):
    """The type and first line of the error a call raises, or None when it raises nothing."""
    try:
        call()
    except RuntimeError as error:
        return type(error).__name__, str(error).splitlines()[0]
    return None


def assert_refused_like_the_default(values, logits, offsets, message):
    pooled, status = ragged_pool_deferred(values, logits, offsets)  # Raises nothing.
    assert bool(torch.isnan(pooled).all()), "a refused batch must not leave a number in the output"
    found = refusal(lambda: raise_for_status(status))
    assert found == refusal(lambda: default_route(values, logits, offsets))
    assert found is not None and message in found[1], found
    # The card still works, and the next valid call is admitted.
    valid = batch([2, 0, 3, 1], 3, torch.float64, seed=75001)
    pooled, status = ragged_pool_deferred(*valid)
    raise_for_status(status)
    assert same_bytes(pooled, default_route(*valid))


class Captured:
    """One captured call on static copies of the inputs, with a check of what a replay leaves."""

    def __init__(self, values, logits, offsets):
        self.static = tuple(tensor.clone() for tensor in (values, logits, offsets))
        self.graph = torch.cuda.CUDAGraph()
        ragged_pool_deferred(*self.static)  # The kernels load before the capture.
        with torch.cuda.graph(self.graph):
            self.pooled, self.status = ragged_pool_deferred(*self.static)

    def replay(self, *inputs):
        for static, fresh in zip(self.static, inputs):
            static.copy_(fresh)
        self.graph.replay()
        return self.pooled, self.status


@pytest.mark.parametrize("name", tuple(SHAPES))
def test_the_study_shapes_give_the_bytes_of_the_default_route(name):
    lengths, width, dtype = SHAPES[name]
    values, logits, offsets = batch(lengths, width, dtype, seed=75010)
    pooled, status = ragged_pool_deferred(values, logits, offsets)
    assert status.shape == (1,) and status.dtype == torch.int32 and status.device == values.device
    assert raise_for_status(status) is None
    assert same_bytes(pooled, default_route(values, logits, offsets))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("width", (1, 2, 3, 7, 16, 31, 33, 64, 127, 128))
def test_every_kind_of_group_gives_the_bytes_of_the_default_route(dtype, width):
    values, logits, offsets = batch([0, 1, 8, 9, 0, 0, 16, 33, 129, 300, 0], width, dtype, seed=75020 + width)
    pooled, status = ragged_pool_deferred(values, logits, offsets)
    raise_for_status(status)
    assert same_bytes(pooled, default_route(values, logits, offsets))


# The bad offset lists of test_cuda.py, with values for six items of width 3. The last two hold an
# entry far outside the values. The rows of NaN show that the guard ran, since a kernel that took
# these offsets would leave numbers or zeros in some row.
@pytest.mark.parametrize("bad_offsets", ((1, 2, 6), (0, 2, 5), (0, 3, 2, 6), (0, -1, 6),
                                         (0, 7, 6), (0, -(2**63), 6), (0, 2**63 - 1, 6)))
@pytest.mark.parametrize("dtype", DTYPES)
def test_bad_offsets_leave_only_nan_and_are_refused_at_the_first_read(bad_offsets, dtype):
    values, logits, _ = batch([2, 0, 3, 1], 3, dtype, seed=75030)
    offsets = torch.tensor(bad_offsets, dtype=torch.int64, device="cuda")
    assert_refused_like_the_default(values, logits, offsets, OFFSETS)


@pytest.mark.parametrize("index", (0, 1))
@pytest.mark.parametrize("bad_value", (float("nan"), float("inf"), -float("inf"), 1000.01, -1000.01))
@pytest.mark.parametrize("dtype", DTYPES)
def test_bad_contents_are_refused_at_the_first_read(index, bad_value, dtype):
    inputs = batch([2, 0, 3, 1], 3, dtype, seed=75040)
    inputs[index].view(-1)[-1] = bad_value
    assert_refused_like_the_default(*inputs, CONTENTS)


@pytest.mark.parametrize("array, message", (("values", CONTENTS), ("logits", CONTENTS), ("offsets", OFFSETS)))
def test_a_fault_in_a_grid_of_many_blocks_is_refused_at_the_first_read(array, message):
    values, logits, offsets = batch([32] * 128, 16, torch.float32, seed=75050)
    target = {"values": values, "logits": logits, "offsets": offsets}[array].view(-1)
    middle = target.numel() // 2
    target[middle] = target[middle - 1] - 1 if array == "offsets" else float("nan")
    assert_refused_like_the_default(values, logits, offsets, message)


def test_two_kinds_of_fault_report_the_offsets_first():
    values, logits, offsets = batch([2, 0, 3, 1], 3, torch.float32, seed=75060)
    values[0, 0], offsets[-1] = float("nan"), 7
    assert_refused_like_the_default(values, logits, offsets, OFFSETS)


def test_an_empty_batch_with_a_bad_offset_is_refused():
    values, logits, offsets = batch([], 8, torch.float32, seed=75065)
    offsets[0] = 1
    pooled, status = ragged_pool_deferred(values, logits, offsets)
    assert pooled.shape == (0, 8)
    with pytest.raises(RuntimeError, match="offsets must start at zero"):
        raise_for_status(status)


# One captured call, replayed on batches with the same N, B and D and other boundaries.
PARTITIONS = ([3, 0, 40, 1], [44, 0, 0, 0], [11, 11, 11, 11], [0, 0, 0, 44], [1, 1, 41, 1])


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("width", (1, 9, 128))
def test_a_replay_follows_changed_offsets_and_inputs(dtype, width):
    captured = Captured(*batch(PARTITIONS[0], width, dtype, seed=75070))
    for step, lengths in enumerate(PARTITIONS + PARTITIONS[::-1]):
        inputs = batch(lengths, width, dtype, seed=75071 + step)
        pooled, status = captured.replay(*inputs)
        raise_for_status(status)
        assert same_bytes(pooled, default_route(*inputs))


@pytest.mark.parametrize("dtype", DTYPES)
def test_a_replay_at_the_bounds_follows_changed_offsets(dtype):
    partitions = ([32] * 128, [1] * 127 + [3969], [3969] + [1] * 127, [0] * 127 + [4096])
    captured = Captured(*batch(partitions[0], 128, dtype, seed=75080))
    for step, lengths in enumerate(partitions):
        inputs = batch(lengths, 128, dtype, seed=75081 + step)
        pooled, status = captured.replay(*inputs)
        raise_for_status(status)
        assert same_bytes(pooled, default_route(*inputs))


@pytest.mark.parametrize("bad_offsets", ((0, 3, 2, 43, 44), (0, 3, 3, 43, 43), (1, 3, 3, 43, 44),
                                         (0, 2**63 - 1, 3, 43, 44), (0, -(2**63), 3, 43, 44)))
def test_a_replay_with_bad_offsets_raises_the_default_error_at_the_first_read(bad_offsets):
    values, logits, offsets = batch(PARTITIONS[0], 9, torch.float64, seed=75090)
    captured = Captured(values, logits, offsets)
    bad = torch.tensor(bad_offsets, dtype=torch.int64, device="cuda")
    pooled, status = captured.replay(values, logits, bad)
    assert bool(torch.isnan(pooled).all())
    found = refusal(lambda: raise_for_status(status))
    assert found == refusal(lambda: default_route(values, logits, bad))
    assert found is not None and OFFSETS in found[1], found
    # The same graph serves the next valid batch.
    pooled, status = captured.replay(values, logits, offsets)
    raise_for_status(status)
    assert same_bytes(pooled, default_route(values, logits, offsets))


@pytest.mark.parametrize("width", (16, 128))  # Checks of 35 and 259 blocks.
def test_a_replay_on_a_grid_of_many_blocks_forgets_the_code_before_it(width):
    # With more than one block the check adds its bits to a code a memset cleared, so the memset
    # has to be in the graph. A code left by a refused batch would refuse the valid one after it.
    good = batch([32] * 128, width, torch.float32, seed=75095)
    late = good[2].clone()
    late[64] = late[63] - 1
    spoiled = good[0].clone()
    spoiled[2048, 0] = float("nan")
    captured = Captured(*good)
    for inputs, message in ((good, None), ((good[0], good[1], late), OFFSETS), (good, None),
                            ((spoiled, good[1], good[2]), CONTENTS), (good, None)):
        pooled, status = captured.replay(*inputs)
        found = refusal(lambda: raise_for_status(status))
        assert found == refusal(lambda: default_route(*inputs))
        if message is None:
            assert found is None and same_bytes(pooled, default_route(*inputs))
        else:
            assert message in found[1] and bool(torch.isnan(pooled).all())


def test_a_replay_and_its_status_work_on_a_stream_of_the_callers():
    good = batch([32] * 128, 128, torch.float32, seed=75097)
    bad = (good[0].clone(), good[1], good[2])
    bad[0][4095, 127] = float("inf")
    captured, stream = Captured(*good), torch.cuda.Stream()
    torch.cuda.synchronize()
    with torch.cuda.stream(stream):
        for _ in range(3):
            _, status = captured.replay(*bad)
            with pytest.raises(RuntimeError, match="values/logits must be finite"):
                raise_for_status(status)
            pooled, status = captured.replay(*good)
            raise_for_status(status)
        stream.synchronize()
    assert same_bytes(pooled, default_route(*good))


def test_a_status_collected_inside_the_graph_survives_later_replays():
    # Each replay writes its own status over the last one, so a caller who reads
    # only now and then collects the codes inside the captured region.
    good = batch(PARTITIONS[0], 9, torch.float32, seed=75100)
    bad = (good[0].clone(), good[1], good[2])
    bad[0][5, 5] = float("inf")
    static = tuple(tensor.clone() for tensor in good)
    seen = torch.zeros(1, dtype=torch.int32, device="cuda")
    graph = torch.cuda.CUDAGraph()
    ragged_pool_deferred(*static)
    with torch.cuda.graph(graph):
        _, status = ragged_pool_deferred(*static)
        seen.bitwise_or_(status)
    for inputs in (good, bad, good):
        for target, fresh in zip(static, inputs):
            target.copy_(fresh)
        graph.replay()
    raise_for_status(status)  # The last replay was valid.
    with pytest.raises(RuntimeError, match="values/logits must be finite"):
        raise_for_status(seen)


@pytest.fixture
def waits_are_errors():
    """A switch for the mode in which a host wait inside c10's CUDA functions raises."""
    yield lambda on: torch.cuda.set_sync_debug_mode("error" if on else "default")
    torch.cuda.set_sync_debug_mode("default")


@pytest.mark.parametrize("name", tuple(SHAPES))
def test_the_captured_region_waits_on_nothing(name, waits_are_errors):
    lengths, width, dtype = SHAPES[name]
    inputs = batch(lengths, width, dtype, seed=75110)
    static = tuple(tensor.clone() for tensor in inputs)
    expected = default_route(*inputs)
    ragged_pool_deferred(*static)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):  # Entering waits for the card, so the mode starts inside.
        waits_are_errors(True)
        try:
            pooled, status = ragged_pool_deferred(*static)
        finally:
            waits_are_errors(False)
    waits_are_errors(True)
    graph.replay()
    ragged_pool_deferred(*static)  # An eager call waits on nothing either.
    with pytest.raises(RuntimeError, match=WAITS):
        default_route(*static)  # The mode does see the default route's wait.
    with pytest.raises(RuntimeError, match=WAITS):
        raise_for_status(status)
    waits_are_errors(False)
    raise_for_status(status)
    assert same_bytes(pooled, expected)


DEFAULT_CAPTURE = """
import torch, ragged_pool_cuda
values = torch.ones(3, 2).cuda()
logits = torch.zeros(3).cuda()
offsets = torch.tensor([0, 3]).cuda()
call = torch.ops.ragged_pool_cuda._route_forward.default
call(values, logits, offsets, 1, 1)
deferred = torch.ops.ragged_pool_cuda.pool_deferred.default
deferred(values, logits, offsets)
with torch.cuda.graph(torch.cuda.CUDAGraph()):
    deferred(values, logits, offsets)
print("control captured")
try:
    with torch.cuda.graph(torch.cuda.CUDAGraph()):
        call(values, logits, offsets, 1, 1)
    print("captured")
except RuntimeError as error:
    print("refused", str(error).splitlines()[0])
"""


def test_the_default_route_cannot_be_captured():
    # The reason this route exists. It runs in its own process, because a failed
    # capture leaves the stream's state behind.
    completed = subprocess.run([sys.executable, "-I", "-c", DEFAULT_CAPTURE], capture_output=True, text=True,
                               timeout=300, check=False)
    assert completed.returncode == 0, completed.stderr
    control, outcome = completed.stdout.strip().splitlines()[-2:]
    assert control == "control captured" and outcome.startswith("refused"), completed.stdout


@pytest.mark.parametrize("dtype", DTYPES)
def test_gradients_are_those_of_pool(dtype):
    values, logits, offsets = batch([3, 0, 40, 1], 9, dtype, seed=75120)
    upstream = torch.linspace(-2, 2, 36, dtype=dtype, device="cuda").reshape(4, 9)
    found = []
    for call in (ragged_pool, lambda *inputs: ragged_pool_deferred(*inputs)[0]):
        leaves = values.clone().requires_grad_(), logits.clone().requires_grad_()
        found.append(torch.autograd.grad(call(*leaves, offsets), leaves, upstream))
    assert all(same_bytes(first, second) for first, second in zip(*found))


def test_a_refused_batch_gives_no_gradient_even_when_nobody_read_its_status():
    values, logits, offsets = batch([3, 0, 40, 1], 9, torch.float64, seed=75130)
    offsets[1] = 41
    pooled, status = ragged_pool_deferred(values.requires_grad_(), logits.requires_grad_(), offsets)
    assert pooled.requires_grad and not status.requires_grad
    with pytest.raises(RuntimeError, match="offsets must start at zero"):
        torch.autograd.grad(pooled, (values, logits), torch.ones_like(pooled))


def test_metadata_is_refused_at_the_call():
    values, logits, offsets = batch([2, 3], 4, torch.float64, seed=75140)
    with pytest.raises(RuntimeError, match="offsets must be int64"):
        ragged_pool_deferred(values, logits, offsets.int())
    with pytest.raises(RuntimeError, match="dtypes must match"):
        ragged_pool_deferred(values, logits.float(), offsets)
    with pytest.raises(RuntimeError, match="negative"):
        ragged_pool_deferred(torch._neg_view(values), logits, offsets)
    with pytest.raises(RuntimeError, match="N must be <=4096"):
        ragged_pool_deferred(torch.zeros(4097, 1, device="cuda"), torch.zeros(4097, device="cuda"),
                             torch.tensor([0, 4097], device="cuda"))
    with pytest.raises(RuntimeError):
        ragged_pool_deferred(values.cpu(), logits.cpu(), offsets.cpu())


def test_only_a_status_is_read_as_one():
    entry = torch.zeros(1, dtype=torch.int32, device="cuda")
    assert raise_for_status(entry) is None
    for wrong in (entry.long(), torch.zeros(2, dtype=torch.int32, device="cuda")):
        with pytest.raises(RuntimeError, match="status must be"):
            raise_for_status(wrong)
    with pytest.raises(RuntimeError):
        raise_for_status(entry.cpu())
    for code in (16, -1, 2**30):  # What memory may hold before the first replay writes a code.
        with pytest.raises(RuntimeError, match="holds no code"):
            raise_for_status(torch.full_like(entry, code))


def test_opcheck_passes_with_its_default_tests():
    values, logits, offsets = batch([3, 0, 2, 1], 3, torch.float64, seed=75150)
    report = torch.library.opcheck(torch.ops.ragged_pool_cuda.pool_deferred.default,
                                   (values.requires_grad_(), logits.requires_grad_(), offsets))
    assert set(report) == {"test_schema", "test_autograd_registration", "test_faketensor", "test_aot_dispatch_dynamic"}


def test_fake_tensors_give_the_metadata_of_both_outputs():
    inputs = batch([3, 0, 2, 1], 3, torch.float64, seed=75160)
    with FakeTensorMode() as mode:
        pooled, status = ragged_pool_deferred(*(mode.from_tensor(tensor) for tensor in inputs))
    assert tuple(pooled.shape) == (4, 3) and pooled.dtype == torch.float64 and pooled.device.type == "cuda"
    assert tuple(status.shape) == (1,) and status.dtype == torch.int32 and status.device.type == "cuda"


CHILD = """
import sys, torch, ragged_pool_cuda
from torch.profiler import profile, ProfilerActivity
values = torch.tensor([[1.0], [2.0]], dtype=torch.float64).cuda()
logits = torch.zeros(2, dtype=torch.float64).cuda()
offsets = torch.tensor([0, 2], dtype=torch.int64).cuda()
pool = ragged_pool_cuda.ragged_pool
assert pool(values, logits, offsets).item() == 1.5
torch.cuda.synchronize()
print("BEGIN", file=sys.stderr, flush=True)
torch.cuda.set_sync_debug_mode("warn")
pool(values, logits, offsets)
torch.cuda.set_sync_debug_mode("default")
print("END", file=sys.stderr, flush=True)
with profile(activities=[ProfilerActivity.CUDA]) as trace:
    pool(values, logits, offsets)
    torch.cuda.synchronize()
names = [event.name for event in trace.events()]
def count(name): return sum(name in item for item in names)
guarded, adaptive = count("pool_forward_adaptive_guarded"), count("pool_forward_adaptive")
try:
    pool(values, logits, offsets.flip(0))
except RuntimeError as error:
    refused = "offsets must start at zero" in str(error)
print(guarded, adaptive - guarded, count("pool_forward") - adaptive, count("validate_contents_parallel"), refused)
"""


# Guarded, adaptive and existing pooling kernels, parallel checks, and whether bad offsets were refused.
@pytest.mark.parametrize("admission, forward, expected", (
    (None, None, "0 1 0 1 True"), ("parallel", None, "0 1 0 1 True"), ("deferred", None, "1 0 0 1 True"),
    ("deferred", "adaptive", "1 0 0 1 True"), ("deferred", "existing", "0 0 1 1 True"),
    ("deferred", "triton", "0 0 0 1 True")))
def test_environment_switch_selects_the_guarded_kernel_for_pool(admission, forward, expected):
    if forward == "triton" and importlib.util.find_spec("triton") is None:
        pytest.skip("Triton is not installed, so its kernel is not checked here")
    environment = {name: value for name, value in os.environ.items() if not name.startswith("RAGGED_POOL_CUDA_")}
    environment.update({f"RAGGED_POOL_CUDA_{name}": value
                        for name, value in (("ADMISSION", admission), ("FORWARD", forward)) if value is not None})
    completed = subprocess.run([sys.executable, "-I", "-c", CHILD], env=environment, capture_output=True, text=True,
                               timeout=300, check=False)
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip().splitlines()[-1] == expected
    between = completed.stderr.split("BEGIN")[1].split("END")[0]
    assert between.count(WAITS) == 1, between  # pool reads its status once, on either route.
