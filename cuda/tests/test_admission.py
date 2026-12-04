"""The parallel admission check against the serial check it sits beside.

COMPLETE_CALL.md gives the design. Every input one path refuses must be refused
by the other with the same message, and every input both admit must give the
same bytes. These tests make no speed claim.
"""
import importlib.util
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

import ragged_pool_cuda  # noqa: F401  Loads the operations this file calls through torch.ops.


SERIAL, PARALLEL = 0, 1
ADMISSIONS = (SERIAL, PARALLEL)
EXISTING = 0
SYNC_SOURCE = Path(__file__).resolve().parents[1] / "examples" / "admission_sync.py"


@pytest.fixture(scope="module", autouse=True)
def declared_environment():
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    assert str(torch.__version__) == "2.9.1+cu128", "Use the declared isolated CUDA environment"
    assert torch.version.cuda == "12.8"
    assert torch.cuda.is_available(), "An unavailable CUDA prerequisite is not a skipped pass"
    torch.cuda.set_device(0)


def sync_module():
    spec = importlib.util.spec_from_file_location("cuda_admission_sync_tests", SYNC_SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def route_forward(values, logits, offsets, admission, kernel=EXISTING):
    return torch.ops.ragged_pool_cuda._route_forward.default(values, logits, offsets, admission, kernel)


def route_backward(upstream, values, logits, offsets, admission, kernel=EXISTING):
    return torch.ops.ragged_pool_cuda._route_backward.default(
        upstream, values, logits, offsets, admission, kernel)


def items(groups, count, width, backward):
    return (groups + 1) + count * width + count + (groups * width if backward else 0)


def batch(lengths, width, dtype, seed, scale=6.0):
    generator = torch.Generator().manual_seed(seed)
    count = sum(lengths)
    values = (torch.rand(count, width, generator=generator, dtype=torch.float64) * 2 - 1) * scale
    logits = (torch.rand(count, generator=generator, dtype=torch.float64) * 2 - 1) * scale
    upstream = (torch.rand(len(lengths), width, generator=generator, dtype=torch.float64) * 2 - 1) * scale
    offsets = torch.tensor([0, *lengths], dtype=torch.int64).cumsum(0)
    return values.to(dtype).cuda(), logits.to(dtype).cuda(), offsets.cuda(), upstream.to(dtype).cuda()


def same_bytes(first, second):
    """Compare the stored bits, so -0.0 and 0.0 count as different."""
    if first.dtype != second.dtype or first.shape != second.shape:
        return False
    integer = torch.int32 if first.dtype == torch.float32 else torch.int64
    return torch.equal(first.contiguous().view(integer), second.contiguous().view(integer))


def refusal(call):
    """The type and first line of the error a call raises, or None when it is admitted."""
    try:
        call()
    except RuntimeError as error:
        return type(error).__name__, str(error).splitlines()[0]
    torch.cuda.synchronize()
    return None


def refusals(values, logits, offsets, upstream):
    """Each path's refusal of the forward and the backward call on one input."""
    found = {}
    for admission in ADMISSIONS:
        found[admission] = (
            refusal(lambda: route_forward(values, logits, offsets, admission)),
            refusal(lambda: route_backward(upstream, values, logits, offsets, admission)))
    return found


def assert_same_refusal(values, logits, offsets, upstream, forward_message, backward_message=None):
    found = refusals(values, logits, offsets, upstream)
    assert found[SERIAL] == found[PARALLEL], found
    forward, backward = found[PARALLEL]
    assert forward is not None and forward_message in forward[1], found
    assert backward is not None and (backward_message or forward_message) in backward[1], found
    valid_after_refusal()


def existing_forward(values, logits, offsets):
    return torch.ops.ragged_pool_cuda._forward_study.default(values, logits, offsets, EXISTING, 32, 0)[0]


def valid_after_refusal():
    values, logits, offsets, upstream = batch([2, 0, 3, 1], 3, torch.float64, seed=72901)
    for admission in ADMISSIONS:
        assert same_bytes(route_forward(values, logits, offsets, admission), existing_forward(values, logits, offsets))
        gradients = route_backward(upstream, values, logits, offsets, admission)
        assert all(bool(torch.isfinite(gradient).all()) for gradient in gradients)
    torch.cuda.synchronize()


OFFSETS = "offsets must start at zero, end at N, stay in [0,N] and be nondecreasing"
CONTENTS = "values/logits must be finite and within [-1000,1000]"
UPSTREAM = "grad_output must be finite and within [-1000,1000]"

# Shapes from the forward study. The last four read more than 2048 entries, so
# the parallel check runs them on a grid of more than one block.
SHAPES = {
    "empty batch": ([], 8, torch.float32),
    "empty groups": ([0, 0, 0, 0], 8, torch.float64),
    "singletons": ([1] * 128, 8, torch.float32),
    "skewed": ([0] + [1] * 14 + [1000], 32, torch.float32),
    "one long": ([4096], 16, torch.float64),
    "full batch float32": ([32] * 128, 128, torch.float32),
    "skewed full batch": ([1] * 127 + [3969], 128, torch.float32),
}


@pytest.mark.parametrize("name", tuple(SHAPES))
def test_admitted_inputs_give_the_same_bytes_on_both_paths(name):
    lengths, width, dtype = SHAPES[name]
    values, logits, offsets, upstream = batch(lengths, width, dtype, seed=72910)
    serial = route_forward(values, logits, offsets, SERIAL)
    parallel = route_forward(values, logits, offsets, PARALLEL)
    assert same_bytes(serial, parallel)
    serial_gradients = route_backward(upstream, values, logits, offsets, SERIAL)
    parallel_gradients = route_backward(upstream, values, logits, offsets, PARALLEL)
    assert all(same_bytes(first, second) for first, second in zip(serial_gradients, parallel_gradients))


# The bad offset lists of test_cuda.py, with values for six items of width 3.
@pytest.mark.parametrize("bad_offsets", ((1, 2, 6), (0, 2, 5), (0, 3, 2, 6), (0, -1, 6),
                                         (0, 7, 6), (0, -(2**63), 6), (0, 2**63 - 1, 6)))
def test_bad_offsets_are_refused_with_the_same_message_on_both_paths(bad_offsets):
    values, logits, _, _ = batch([2, 0, 3, 1], 3, torch.float64, seed=72920)
    offsets = torch.tensor(bad_offsets, dtype=torch.int64, device="cuda")
    upstream = torch.ones(len(bad_offsets) - 1, 3, dtype=values.dtype, device="cuda")
    assert_same_refusal(values, logits, offsets, upstream, OFFSETS)


@pytest.mark.parametrize("index", (0, 1, 2))
@pytest.mark.parametrize("bad_value", (float("nan"), float("inf"), -float("inf"), 1000.01, -1000.01))
@pytest.mark.parametrize("dtype", (torch.float32, torch.float64))
def test_bad_contents_are_refused_with_the_same_message_on_both_paths(index, bad_value, dtype):
    values, logits, offsets, upstream = batch([2, 0, 3, 1], 3, dtype, seed=72930)
    (values, logits, upstream)[index].view(-1)[0] = bad_value
    if index == 2:
        found = refusals(values, logits, offsets, upstream)
        assert found[SERIAL] == found[PARALLEL], found
        # Forward reads no upstream gradient, so only backward refuses it.
        assert found[PARALLEL][0] is None and UPSTREAM in found[PARALLEL][1][1], found
        valid_after_refusal()
    else:
        assert_same_refusal(values, logits, offsets, upstream, CONTENTS)


def test_the_bound_itself_is_admitted_on_both_paths():
    values, logits, offsets, upstream = batch([2, 0, 3, 1], 3, torch.float32, seed=72935)
    values.view(-1)[0], logits[-1], upstream.view(-1)[-1] = 1000.0, -1000.0, 1000.0
    found = refusals(values, logits, offsets, upstream)
    assert found[SERIAL] == found[PARALLEL] == (None, None), found


# A grid of 35 blocks in forward and 36 in backward. Each fault sits in the
# first entry, the middle entry or the last entry of the array it is in.
LARGE = ([32] * 128, 16, torch.float32)


@pytest.mark.parametrize("where", ("first", "middle", "last"))
@pytest.mark.parametrize("array", ("values", "logits", "upstream", "offsets"))
def test_a_fault_anywhere_in_a_grid_of_many_blocks_is_refused_the_same_way(array, where):
    lengths, width, dtype = LARGE
    values, logits, offsets, upstream = batch(lengths, width, dtype, seed=72940)
    assert items(len(lengths), sum(lengths), width, False) > 34 * 2048
    target = {"values": values, "logits": logits, "upstream": upstream, "offsets": offsets}[array]
    flat = target.view(-1)
    position = {"first": 0, "middle": flat.numel() // 2, "last": flat.numel() - 1}[where]
    if array == "offsets" and where == "first":
        flat[position] = 1  # The first offset is no longer zero.
    elif array == "offsets" and where == "middle":
        flat[position] = flat[position - 1] - 1  # Below the offset before it.
    elif array == "offsets":
        flat[position] = flat[position] - 1  # The last offset falls short of N.
    else:
        flat[position] = float("nan")
    if array == "upstream":
        found = refusals(values, logits, offsets, upstream)
        assert found[SERIAL] == found[PARALLEL], found
        assert found[PARALLEL][0] is None and UPSTREAM in found[PARALLEL][1][1], found
        valid_after_refusal()
    else:
        message = OFFSETS if array == "offsets" else CONTENTS
        assert_same_refusal(values, logits, offsets, upstream, message)


def admission_blocks(entries):
    """The grid of the parallel check, as pool.cu sizes it."""
    return max(1, min(512, -(-entries // 2048)))


@pytest.mark.parametrize("backward", (False, True))
def test_a_fault_read_by_the_last_block_of_the_grid_is_refused_the_same_way(backward):
    # In a grid stride loop entry i goes to thread i % stride, so the last
    # thread of the grid reads entry stride - 1. Only the values array of
    # this shape is long enough to reach it, in forward and in backward.
    lengths, width, dtype = LARGE
    values, logits, offsets, upstream = batch(lengths, width, dtype, seed=72945)
    stride = admission_blocks(items(len(lengths), sum(lengths), width, backward)) * 256
    assert stride - 1 < values.numel()
    values.view(-1)[stride - 1] = float("nan")
    call = (lambda admission: route_backward(upstream, values, logits, offsets, admission)) if backward         else (lambda admission: route_forward(values, logits, offsets, admission))
    found = {admission: refusal(lambda: call(admission)) for admission in ADMISSIONS}
    assert found[SERIAL] == found[PARALLEL], found
    assert found[PARALLEL] is not None and CONTENTS in found[PARALLEL][1], found
    valid_after_refusal()


@pytest.mark.parametrize("position", ("last block", "last entry"))
def test_a_bad_tangent_in_a_grid_of_many_blocks_is_refused(position):
    # JVP checks its tangents with the admission this process chose, so the
    # suite run with RAGGED_POOL_CUDA_ADMISSION=parallel covers the tangent
    # check's grid of 34 blocks here.
    lengths, width, dtype = LARGE
    values, logits, offsets, _ = batch(lengths, width, dtype, seed=72947)
    dvalues, dlogits = torch.zeros_like(values), torch.zeros_like(logits)
    entries = dvalues.numel() + dlogits.numel()
    assert admission_blocks(entries) == 34
    index = admission_blocks(entries) * 256 - 1 if position == "last block" else dvalues.numel() - 1
    dvalues.view(-1)[index] = float("inf")
    jvp = torch.ops.ragged_pool_cuda._jvp.default
    with pytest.raises(RuntimeError, match="tangents must be finite"):
        jvp(values, logits, offsets, dvalues, dlogits)
    dvalues.view(-1)[index] = 0.0
    assert bool(torch.isfinite(jvp(values, logits, offsets, dvalues, dlogits)).all())


def shape_with_items(target, backward):
    """Groups, items and width whose admission reads exactly target entries."""
    for groups in range(1, 9):
        for width in range(1, 129):
            rest = target - (groups + 1) - (groups * width if backward else 0)
            if rest > 0 and rest % (width + 1) == 0 and groups <= rest // (width + 1) <= 4096:
                count = rest // (width + 1)
                lengths = [count // groups] * (groups - 1) + [count - (count // groups) * (groups - 1)]
                return lengths, width
    raise AssertionError(f"No shape reads exactly {target} entries")


@pytest.mark.parametrize("target", (2048, 2049))
@pytest.mark.parametrize("backward", (False, True))
@pytest.mark.parametrize("array", ("values", "logits", "offsets", "upstream", "none"))
def test_the_step_from_one_block_to_two_keeps_every_refusal(target, backward, array):
    lengths, width = shape_with_items(target, backward)
    assert items(len(lengths), sum(lengths), width, backward) == target
    values, logits, offsets, upstream = batch(lengths, width, torch.float64, seed=72950)
    if array == "offsets":
        offsets[-1] = offsets[-1] - 1
    elif array != "none":
        {"values": values, "logits": logits, "upstream": upstream}[array].view(-1)[-1] = float("inf")
    call = (lambda admission: route_backward(upstream, values, logits, offsets, admission)) if backward \
        else (lambda admission: route_forward(values, logits, offsets, admission))
    found = {admission: refusal(lambda: call(admission)) for admission in ADMISSIONS}
    assert found[SERIAL] == found[PARALLEL], found
    expected = {"values": CONTENTS, "logits": CONTENTS, "offsets": OFFSETS,
                "upstream": UPSTREAM if backward else None, "none": None}[array]
    if expected is None:
        assert found[PARALLEL] is None, found
    else:
        assert found[PARALLEL] is not None and expected in found[PARALLEL][1], found
    valid_after_refusal()


@pytest.mark.parametrize("faults, message", (
    (("offsets", "values"), OFFSETS), (("offsets", "upstream"), OFFSETS),
    (("values", "upstream"), CONTENTS), (("logits", "upstream"), CONTENTS),
    (("offsets", "values", "logits", "upstream"), OFFSETS),
))
@pytest.mark.parametrize("lengths, width", (([2, 0, 3, 1], 3), LARGE[:2]))
def test_two_kinds_of_fault_report_the_first_in_the_fixed_order(faults, message, lengths, width):
    values, logits, offsets, upstream = batch(lengths, width, torch.float32, seed=72960)
    if "offsets" in faults:
        offsets[-1] = offsets[-1] + 1
    if "values" in faults:
        values.view(-1)[-1] = float("nan")
    if "logits" in faults:
        logits[0] = -float("inf")
    if "upstream" in faults:
        upstream.view(-1)[0] = 1000.5
    found = refusals(values, logits, offsets, upstream)
    assert found[SERIAL] == found[PARALLEL], found
    backward = found[PARALLEL][1]
    assert backward is not None and message in backward[1], found
    forward_faults = [fault for fault in faults if fault != "upstream"]
    if forward_faults:
        assert found[PARALLEL][0] is not None and message in found[PARALLEL][0][1], found
    valid_after_refusal()


@pytest.mark.parametrize("operation", ("forward", "backward"))
@pytest.mark.parametrize("admission, kernel, message", (
    (2, EXISTING, "admission must"), (-1, EXISTING, "admission must"),
    (PARALLEL, 2, "kernel must"), (PARALLEL, -1, "kernel must"),
))
def test_route_arguments_are_refused_before_admission(operation, admission, kernel, message):
    # A NaN would fail admission, so the argument message shows the argument
    # check ran first.
    values, logits, offsets, upstream = batch([2, 3], 4, torch.float32, seed=72970)
    values[0, 0] = float("nan")
    with pytest.raises(RuntimeError, match=message):
        if operation == "forward":
            route_forward(values, logits, offsets, admission, kernel)
        else:
            route_backward(upstream, values, logits, offsets, admission, kernel)
    valid_after_refusal()


def test_the_backward_route_offers_only_the_existing_kernel_so_far():
    values, logits, offsets, upstream = batch([2, 3], 4, torch.float32, seed=72975)
    with pytest.raises(RuntimeError, match="kernel must be 0"):
        route_backward(upstream, values, logits, offsets, PARALLEL, 1)


@pytest.mark.parametrize("admission", ADMISSIONS)
def test_the_routes_match_the_public_operations(admission):
    values, logits, offsets, upstream = batch([3, 0, 5, 2], 6, torch.float64, seed=72980)
    assert same_bytes(route_forward(values, logits, offsets, admission, EXISTING),
                      existing_forward(values, logits, offsets))
    # The adaptive route uses the switch for the width, which may differ from
    # 32, so it agrees within the float64 tolerance and not bit for bit.
    adaptive, _ = torch.ops.ragged_pool_cuda._forward_study.default(values, logits, offsets, 1, 32, 0)
    torch.testing.assert_close(route_forward(values, logits, offsets, admission, 1), adaptive,
                               rtol=2e-10, atol=2e-12)
    gradients = route_backward(upstream, values, logits, offsets, admission)
    public = torch.ops.ragged_pool_cuda._backward.default(upstream, values, logits, offsets)
    assert all(same_bytes(first, second) for first, second in zip(gradients, public))


CHILD = """
import sys, torch, ragged_pool_cuda
values = torch.tensor([[1.0], [2.0]], dtype=torch.float64).cuda()
logits = torch.zeros(2, dtype=torch.float64).cuda()
offsets = torch.tensor([0, 2], dtype=torch.int64).cuda()
upstream = torch.ones(1, 1, dtype=torch.float64).cuda()
from torch.profiler import profile, ProfilerActivity
try:
    with profile(activities=[ProfilerActivity.CUDA]) as trace:
        ragged_pool_cuda.ragged_pool(values, logits, offsets)
        torch.ops.ragged_pool_cuda._backward.default(upstream, values, logits, offsets)
        torch.cuda.synchronize()
except RuntimeError as error:
    print("refused", "RAGGED_POOL_CUDA_ADMISSION" in str(error))
    sys.exit(0)
names = [event.name for event in trace.events() if "validate_contents" in event.name]
parallel = sum("validate_contents_parallel" in name for name in names)
print(f"{parallel} {len(names) - parallel}")
"""


def child_admission(setting):
    environment = dict(os.environ)
    environment.pop("RAGGED_POOL_CUDA_ADMISSION", None)
    if setting is not None:
        environment["RAGGED_POOL_CUDA_ADMISSION"] = setting
    completed = subprocess.run([sys.executable, "-I", "-c", CHILD], env=environment,
                               capture_output=True, text=True, timeout=300, check=False)
    assert completed.returncode == 0, completed.stderr
    return completed.stdout.strip().splitlines()[-1]


def test_environment_switch_selects_the_public_admission_for_the_whole_process():
    # The profiler names the kernels each call launched: parallel, then serial.
    assert child_admission(None) == "0 2"
    assert child_admission("serial") == "0 2"
    assert child_admission("parallel") == "2 0"
    assert child_admission("fastest") == "refused True"


def test_each_call_waits_on_the_host_exactly_once_on_both_paths():
    records = sync_module().count_waits()
    assert {(record["admission"], record["operation"]) for record in records} == {
        (admission, operation) for admission in ("serial", "parallel") for operation in ("forward", "backward")}
    assert any(record["parallel_grid_blocks"] == 1 for record in records)
    assert any(record["parallel_grid_blocks"] > 1 for record in records)
    assert all(record["sync_warnings"] == 1 for record in records), records
