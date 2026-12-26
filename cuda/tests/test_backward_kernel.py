"""The adaptive backward kernel against float64 math, finite differences and the existing kernel.

COMPLETE_CALL.md gives the design. These tests check values only. Timing
belongs to the study, and these tests make no speed claim.
"""
import os
import subprocess
import sys

import pytest
import torch

import ragged_pool_cuda  # noqa: F401  Loads the operations this file calls through torch.ops.


DTYPES = (torch.float32, torch.float64)
SERIAL, PARALLEL = 0, 1
EXISTING, ADAPTIVE = 0, 1


@pytest.fixture(scope="module", autouse=True)
def declared_environment():
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    assert str(torch.__version__) == "2.9.1+cu128", "Use the declared isolated CUDA environment"
    assert torch.version.cuda == "12.8"
    assert torch.cuda.is_available(), "An unavailable CUDA prerequisite is not a skipped pass"
    torch.cuda.set_device(0)


def tolerance(dtype):
    """The default tolerances of the README for gradients."""
    if dtype == torch.float32:
        return {"rtol": 2e-4, "atol": 2e-6}
    return {"rtol": 2e-10, "atol": 2e-12}


def route_forward(values, logits, offsets, admission=SERIAL, kernel=EXISTING):
    return torch.ops.ragged_pool_cuda._route_forward.default(values, logits, offsets, admission, kernel)


def route_backward(upstream, values, logits, offsets, admission=SERIAL, kernel=ADAPTIVE):
    return torch.ops.ragged_pool_cuda._route_backward.default(
        upstream, values, logits, offsets, admission, kernel)


def batch(lengths, width, dtype, seed, scale=6.0):
    generator = torch.Generator().manual_seed(seed)
    count = sum(lengths)
    values = (torch.rand(count, width, generator=generator, dtype=torch.float64) * 2 - 1) * scale
    logits = (torch.rand(count, generator=generator, dtype=torch.float64) * 2 - 1) * scale
    upstream = (torch.rand(len(lengths), width, generator=generator, dtype=torch.float64) * 2 - 1) * scale
    offsets = torch.tensor([0, *lengths], dtype=torch.int64).cumsum(0)
    return values.to(dtype).cuda(), logits.to(dtype).cuda(), offsets.cuda(), upstream.to(dtype).cuda()


def oracle(upstream, values, logits, offsets):
    """Float64 autograd of softmax and weighted sums on the CPU, one group at a time."""
    values64 = values.detach().cpu().to(torch.float64).requires_grad_(True)
    logits64 = logits.detach().cpu().to(torch.float64).requires_grad_(True)
    upstream64 = upstream.detach().cpu().to(torch.float64)
    boundaries = offsets.cpu().tolist()
    total = torch.zeros((), dtype=torch.float64)
    for group, (start, stop) in enumerate(zip(boundaries, boundaries[1:])):
        if start == stop:
            continue
        weights = torch.softmax(logits64[start:stop], dim=0)
        row = (weights[:, None] * values64[start:stop]).sum(dim=0)
        total = total + (row * upstream64[group]).sum()
    if not total.requires_grad:
        return torch.zeros_like(values64), torch.zeros_like(logits64)
    return torch.autograd.grad(total, (values64, logits64))


def assert_matches_oracle(gradients, upstream, values, logits, offsets):
    expected = oracle(upstream, values, logits, offsets)
    for actual, wanted, tensor in zip(gradients, expected, (values, logits)):
        assert actual.dtype == tensor.dtype and actual.device == tensor.device and actual.shape == tensor.shape
        torch.testing.assert_close(actual.cpu(), wanted.to(tensor.dtype), **tolerance(tensor.dtype))


def same_bytes(first, second):
    """Compare the stored bits, so -0.0 and 0.0 count as different."""
    if first.dtype != second.dtype or first.shape != second.shape:
        return False
    integer = torch.int32 if first.dtype == torch.float32 else torch.int64
    return torch.equal(first.contiguous().view(integer), second.contiguous().view(integer))


def row_lanes(width):
    lanes = 1
    while lanes < 32 and lanes < width:
        lanes *= 2
    return lanes


def switch_for_width(width):
    """The switch pool uses with adaptive, as pool.cu computes it."""
    return min(4 * 32, 8 * (32 // row_lanes(width)))


# The eight CPU study shapes and the six shapes at the bounds from FORWARD_KERNEL.md.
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


@pytest.mark.parametrize("admission", (SERIAL, PARALLEL))
@pytest.mark.parametrize("name", tuple(SHAPES))
def test_adaptive_backward_matches_float64_math_on_every_study_shape(name, admission):
    lengths, width, dtype = SHAPES[name]
    values, logits, offsets, upstream = batch(lengths, width, dtype, seed=73001)
    gradients = route_backward(upstream, values, logits, offsets, admission, ADAPTIVE)
    assert_matches_oracle(gradients, upstream, values, logits, offsets)
    again = route_backward(upstream, values, logits, offsets, admission, ADAPTIVE)
    assert all(same_bytes(first, second) for first, second in zip(gradients, again))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("width", (1, 2, 3, 4, 5, 8, 9, 16, 17, 31, 32, 33, 64, 100, 128))
def test_groups_on_both_sides_of_the_switch_match_float64_math(width, dtype):
    switch = switch_for_width(width)
    # Groups just under, at and over the switch, a single item and an empty
    # group, so one launch takes the warp path and the block path.
    lengths = [switch - 1, switch, switch + 1, 1, 0, 2 * switch + 3]
    values, logits, offsets, upstream = batch(lengths, width, dtype, seed=73100 + width)
    gradients = route_backward(upstream, values, logits, offsets, SERIAL, ADAPTIVE)
    assert_matches_oracle(gradients, upstream, values, logits, offsets)


def documented_order(values, upstream, warps):
    """Both gradients of one group of equal logits, added on the CPU in the order of the adaptive kernel.

    Every weight is 1/L rounded once to double. The output row is added as
    documented_order in test_forward_kernel.py adds it. A lane adds the terms of
    its columns from the first to the last, and the butterfly pairs the lanes of a
    row from the widest distance down. The float64 cases decide the order, because
    the cast to float32 hides most changes of the last bits.
    """
    length, width = values.shape
    lanes = row_lanes(width)
    slots, weight, v, g = 32 // lanes, 1.0 / length, values.double(), upstream.double()
    sums = torch.zeros(warps * slots, width, dtype=torch.float64)
    for first in range(0, length, warps * slots):
        rows = weight * v[first:first + warps * slots]
        sums[:len(rows)] += rows
    sums = sums.view(warps, slots, width)
    while sums.shape[1] > 1:
        sums = sums[:, 0::2] + sums[:, 1::2]
    y = sums[0, 0]
    for warp in range(1, warps):
        y = y + sums[warp, 0]
    dots = torch.zeros(length, lanes, dtype=torch.float64)
    for first in range(0, width, lanes):
        columns = slice(first, first + lanes)
        terms = g[columns] * (v[:, columns] - y[columns])
        dots[:, :terms.shape[1]] += terms
    while dots.shape[1] > 1:
        half = dots.shape[1] // 2
        dots = dots[:, :half] + dots[:, half:]
    return (weight * g).expand(length, width).contiguous(), weight * dots[:, 0]


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("width", (1, 2, 3, 5, 16, 17, 31, 32, 33, 64, 65, 96, 97, 100, 128))
def test_every_width_gives_the_bytes_of_the_documented_order(width, dtype):
    switch = switch_for_width(width)
    for length in (1, switch, switch + 1, 300):
        values, _, offsets, upstream = batch([length], width, dtype, seed=73700 + width)
        logits = torch.zeros(length, dtype=dtype, device="cuda")
        expected = documented_order(values.cpu(), upstream[0].cpu(), 1 if length <= switch else 8)
        for actual, wanted in zip(route_backward(upstream, values, logits, offsets), expected):
            assert same_bytes(actual.cpu(), wanted.to(dtype))


@pytest.mark.parametrize("dtype", DTYPES)
def test_both_kernels_agree_with_float64_math_on_the_same_inputs(dtype):
    values, logits, offsets, upstream = batch([3, 0, 40, 1, 200, 7], 24, dtype, seed=73200)
    existing = route_backward(upstream, values, logits, offsets, SERIAL, EXISTING)
    adaptive = route_backward(upstream, values, logits, offsets, SERIAL, ADAPTIVE)
    assert_matches_oracle(existing, upstream, values, logits, offsets)
    assert_matches_oracle(adaptive, upstream, values, logits, offsets)


@pytest.mark.parametrize("dtype", DTYPES)
def test_a_single_item_gets_its_upstream_row_and_a_zero_logit_gradient(dtype):
    # A group of one has weight exactly 1, so every centered difference is 0.
    values, logits, offsets, upstream = batch([1] * 9, 40, dtype, seed=73300)
    grad_values, grad_logits = route_backward(upstream, values, logits, offsets, SERIAL, ADAPTIVE)
    assert same_bytes(grad_values, upstream)
    assert torch.equal(grad_logits, torch.zeros_like(grad_logits))


@pytest.mark.parametrize("dtype", DTYPES)
def test_values_at_the_bound_stay_inside_the_tolerance(dtype):
    # Every entry near magnitude 1000. The default tolerances hold for both
    # gradients in float32 and for grad_values in float64. In float64 a logit
    # gradient whose centered differences nearly cancel keeps the rounding of
    # y, a few units in the last place of 1000 in each of the D columns, each
    # weighted by an upstream entry up to 1000, so it gets that absolute bound.
    width = 33
    values, logits, offsets, upstream = batch([5, 70, 300], width, dtype, seed=73400, scale=1000.0)
    grad_values, grad_logits = route_backward(upstream, values, logits, offsets, SERIAL, ADAPTIVE)
    expected_values, expected_logits = oracle(upstream, values, logits, offsets)
    torch.testing.assert_close(grad_values.cpu(), expected_values.to(dtype), **tolerance(dtype))
    limits = tolerance(dtype)
    if dtype == torch.float64:
        unit = 1000.0 - torch.nextafter(torch.tensor(1000.0, dtype=torch.float64),
                                         torch.tensor(0.0, dtype=torch.float64)).item()
        limits = {"rtol": limits["rtol"], "atol": 8 * width * 1000.0 * unit}
    torch.testing.assert_close(grad_logits.cpu(), expected_logits.to(dtype), **limits)


class AdaptiveRoute(torch.autograd.Function):
    """The new route: parallel admission, the adaptive forward and the adaptive backward."""

    @staticmethod
    def forward(ctx, values, logits, offsets):
        ctx.save_for_backward(values, logits, offsets)
        return route_forward(values, logits, offsets, PARALLEL, ADAPTIVE)

    @staticmethod
    def backward(ctx, upstream):
        # autograd.Function turns an undefined gradient into zeros by default,
        # so gradcheck's undefined gradient check reaches the kernel as zeros.
        values, logits, offsets = ctx.saved_tensors
        grad_values, grad_logits = route_backward(upstream.contiguous(), values, logits, offsets,
                                                  PARALLEL, ADAPTIVE)
        return grad_values, grad_logits, None


@pytest.mark.parametrize("width", (1, 4, 40))
def test_float64_finite_differences_agree_on_both_sides_of_the_switch(width):
    switch = switch_for_width(width)
    lengths = [2, 0, switch + 1]
    values, logits, offsets, _ = batch(lengths, width, torch.float64, seed=73500 + width, scale=2.0)
    values.requires_grad_(True)
    logits.requires_grad_(True)
    assert torch.autograd.gradcheck(lambda v, l: AdaptiveRoute.apply(v, l, offsets), (values, logits),
                                    eps=1e-6, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("kernel", (EXISTING, ADAPTIVE))
def test_the_backward_route_matches_the_public_backward_when_their_choices_match(kernel):
    values, logits, offsets, upstream = batch([3, 0, 40, 1], 9, torch.float64, seed=73600)
    chosen = EXISTING if os.environ.get("RAGGED_POOL_CUDA_BACKWARD") == "existing" else ADAPTIVE
    public = torch.ops.ragged_pool_cuda._backward.default(upstream, values, logits, offsets)
    routed = route_backward(upstream, values, logits, offsets, SERIAL, kernel)
    matches = all(same_bytes(first, second) for first, second in zip(public, routed))
    if kernel == chosen:
        assert matches
    assert_matches_oracle(routed, upstream, values, logits, offsets)


CHILD = """
import sys, torch, ragged_pool_cuda
values = torch.tensor([[1.0], [2.0], [4.0]], dtype=torch.float64).cuda()
logits = torch.tensor([0.0, 0.5, -0.5], dtype=torch.float64).cuda()
offsets = torch.tensor([0, 3], dtype=torch.int64).cuda()
upstream = torch.ones(1, 1, dtype=torch.float64).cuda()
from torch.profiler import profile, ProfilerActivity
try:
    with profile(activities=[ProfilerActivity.CUDA]) as trace:
        torch.ops.ragged_pool_cuda._backward.default(upstream, values, logits, offsets)
        torch.cuda.synchronize()
except RuntimeError as error:
    print("refused", "RAGGED_POOL_CUDA_BACKWARD" in str(error))
    sys.exit(0)
# Kernel names may stay mangled on Windows, so match the identifiers alone.
names = [event.name for event in trace.events()]
adaptive = sum("pool_backward_adaptive" in name for name in names)
existing = sum("pool_backward" in name and "pool_backward_adaptive" not in name for name in names)
print(f"{adaptive} {existing}")
"""


def child_backward(setting):
    environment = dict(os.environ)
    environment.pop("RAGGED_POOL_CUDA_BACKWARD", None)
    if setting is not None:
        environment["RAGGED_POOL_CUDA_BACKWARD"] = setting
    completed = subprocess.run([sys.executable, "-I", "-c", CHILD], env=environment,
                               capture_output=True, text=True, timeout=300, check=False)
    assert completed.returncode == 0, completed.stderr
    return completed.stdout.strip().splitlines()[-1]


def test_environment_switch_selects_the_public_backward_for_the_whole_process():
    # The profiler names the kernel the public backward launched: adaptive, then existing.
    # Unset selects the adaptive backward, the default since the complete call study.
    assert child_backward(None) == "1 0"
    assert child_backward("existing") == "0 1"
    assert child_backward("adaptive") == "1 0"
    assert child_backward("fastest") == "refused True"
