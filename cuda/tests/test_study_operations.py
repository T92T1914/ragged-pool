"""The two private study operations of COMPLETE_CALL.md, checked for values and refusals.

`_admission_study` and `_backward_study` exist for `examples/complete_call_study.py`.
These tests check what they return and what they refuse. The times they return
are only checked for shape and sign here, and these tests make no speed claim.
"""
import math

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


def admission_study(values, logits, offsets, upstream, admission, repeats):
    return torch.ops.ragged_pool_cuda._admission_study.default(
        values, logits, offsets, upstream, admission, repeats)


def backward_study(upstream, values, logits, offsets, kernel, switch_length, repeats):
    return torch.ops.ragged_pool_cuda._backward_study.default(
        upstream, values, logits, offsets, kernel, switch_length, repeats)


def route_backward(upstream, values, logits, offsets, admission, kernel):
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


def same_bytes(first, second):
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
    return min(4 * 32, 8 * (32 // row_lanes(width)))


@pytest.mark.parametrize("with_upstream", (False, True))
@pytest.mark.parametrize("admission", (SERIAL, PARALLEL))
@pytest.mark.parametrize("dtype", DTYPES)
def test_admission_study_returns_one_positive_host_time_per_repeat(dtype, admission, with_upstream):
    # 3000 entries at width 16 give a grid of more than one block on the parallel path.
    values, logits, offsets, upstream = batch([40, 0, 130, 1], 16, dtype, seed=74001)
    times = admission_study(values, logits, offsets, upstream if with_upstream else None, admission, 7)
    assert times.dtype == torch.float64 and times.device.type == "cpu" and times.shape == (7,)
    assert all(math.isfinite(time) and time > 0 for time in times.tolist())


@pytest.mark.parametrize("admission", (SERIAL, PARALLEL))
def test_admission_study_with_no_repeats_still_admits(admission):
    values, logits, offsets, upstream = batch([3, 5], 4, torch.float32, seed=74002)
    assert admission_study(values, logits, offsets, upstream, admission, 0).shape == (0,)
    values[2, 1] = float("nan")
    with pytest.raises(RuntimeError, match="values/logits must be finite"):
        admission_study(values, logits, offsets, upstream, admission, 0)


@pytest.mark.parametrize("admission", (SERIAL, PARALLEL))
def test_admission_study_refuses_what_a_call_refuses(admission):
    values, logits, offsets, upstream = batch([3, 5], 4, torch.float64, seed=74003)
    upstream[1, 3] = float("inf")
    with pytest.raises(RuntimeError, match="grad_output must be finite"):
        admission_study(values, logits, offsets, upstream, admission, 3)
    assert admission_study(values, logits, offsets, None, admission, 3).shape == (3,)
    offsets[1] = 9
    with pytest.raises(RuntimeError, match="offsets must start at zero"):
        admission_study(values, logits, offsets, None, admission, 3)


def test_admission_study_refuses_its_arguments_before_reading_contents():
    values, logits, offsets, upstream = batch([3, 5], 4, torch.float32, seed=74004)
    values[0, 0] = float("nan")
    with pytest.raises(RuntimeError, match="admission must be 0"):
        admission_study(values, logits, offsets, upstream, 2, 3)
    with pytest.raises(RuntimeError, match="repeats must be in"):
        admission_study(values, logits, offsets, upstream, SERIAL, 1001)
    with pytest.raises(RuntimeError, match="repeats must be in"):
        admission_study(values, logits, offsets, upstream, SERIAL, -1)
    with pytest.raises(RuntimeError):
        admission_study(values, logits, offsets, upstream[:1], SERIAL, 3)


@pytest.mark.parametrize("kernel", (EXISTING, ADAPTIVE))
@pytest.mark.parametrize("dtype", DTYPES)
def test_backward_study_gives_the_route_gradients_and_a_time_per_launch(dtype, kernel):
    width = 24
    values, logits, offsets, upstream = batch([1, 0, 9, switch_for_width(width) + 3, 200], width,
                                              dtype, seed=74005)
    grad_values, grad_logits, times = backward_study(upstream, values, logits, offsets, kernel,
                                                     switch_for_width(width), 6)
    expected = route_backward(upstream, values, logits, offsets, SERIAL, kernel)
    assert same_bytes(grad_values, expected[0]) and same_bytes(grad_logits, expected[1])
    assert times.dtype == torch.float64 and times.device.type == "cpu" and times.shape == (7,)
    launches, span = times[:6].tolist(), times[6].item()
    assert all(math.isfinite(time) and time > 0 for time in launches)
    assert span >= max(launches)


@pytest.mark.parametrize("switch_length", (0, 4096))
def test_backward_study_takes_either_path_of_the_adaptive_kernel_on_request(switch_length):
    # Switch 0 sends every group to the block path and 4096 every group to the warp path.
    width = 5
    values, logits, offsets, upstream = batch([1, 2, 31, 300], width, torch.float64, seed=74006)
    grad_values, grad_logits, _ = backward_study(upstream, values, logits, offsets, ADAPTIVE,
                                                 switch_length, 0)
    expected = route_backward(upstream, values, logits, offsets, SERIAL, EXISTING)
    torch.testing.assert_close(grad_values, expected[0], rtol=2e-10, atol=2e-12)
    torch.testing.assert_close(grad_logits, expected[1], rtol=2e-10, atol=2e-12)


def test_backward_study_refuses_its_arguments_and_bad_contents():
    values, logits, offsets, upstream = batch([3, 5], 4, torch.float32, seed=74007)
    with pytest.raises(RuntimeError, match="kernel must be"):
        backward_study(upstream, values, logits, offsets, 2, 32, 3)
    with pytest.raises(RuntimeError, match="switch_length must be in"):
        backward_study(upstream, values, logits, offsets, ADAPTIVE, 4097, 3)
    with pytest.raises(RuntimeError, match="repeats must be in"):
        backward_study(upstream, values, logits, offsets, ADAPTIVE, 32, 201)
    upstream[0, 0] = float("nan")
    with pytest.raises(RuntimeError, match="grad_output must be finite"):
        backward_study(upstream, values, logits, offsets, ADAPTIVE, 32, 3)


def test_backward_study_of_empty_groups_times_launches_that_do_nothing():
    values = torch.empty(0, 3, device="cuda")
    logits = torch.empty(0, device="cuda")
    offsets = torch.zeros(4, dtype=torch.int64, device="cuda")
    upstream = torch.zeros(3, 3, device="cuda")
    grad_values, grad_logits, times = backward_study(upstream, values, logits, offsets, ADAPTIVE, 32, 4)
    assert grad_values.shape == (0, 3) and grad_logits.shape == (0,) and times.shape == (5,)
