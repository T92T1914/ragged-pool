"""The Triton forward kernel against float64 math, the adaptive kernel and the compiler.

TRITON_KERNEL.md gives the design. These tests check values, refusals, gradients
and registration. They time nothing and make no speed claim.
"""
import logging
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch
from torch._inductor.codecache import output_code_log
from torch._library.triton import get_triton_kernels_for_op
from torch._subclasses.fake_tensor import FakeTensorMode

from ragged_pool_cuda import ragged_pool

# Triton is optional for the companion, so without it this file is reported as skipped.
pytest.importorskip("triton", reason="Triton is not installed, so its kernel is not checked here")
from ragged_pool_cuda import triton_forward  # noqa: E402
from ragged_pool_cuda.triton_forward import ragged_pool_triton  # noqa: E402


DTYPES = (torch.float32, torch.float64)
KERNEL = "ragged_pool_triton_kernel"


@pytest.fixture(scope="module", autouse=True)
def declared_environment():
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    assert str(torch.__version__) == "2.9.1+cu128", "Use the declared isolated CUDA environment"
    assert torch.cuda.is_available(), "An unavailable CUDA prerequisite is not a skipped pass"
    torch.cuda.set_device(0)


@pytest.fixture(scope="module", autouse=True)
def one_triton_cache(tmp_path_factory):
    """Without a folder of its own, Inductor would leave one test's temporary folder set for all later ones."""
    with pytest.MonkeyPatch.context() as patch:
        if "TRITON_CACHE_DIR" not in os.environ:
            patch.setenv("TRITON_CACHE_DIR", str(tmp_path_factory.mktemp("triton")))
        yield


@pytest.fixture(autouse=True)
def fresh_compile_cache(tmp_path, monkeypatch):
    """No test may run a graph that an earlier run compiled from an older kernel."""
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "inductor"))
    torch._dynamo.reset()


def tolerance(dtype, endpoints=False):
    if dtype == torch.float32:
        return {"rtol": 2e-5, "atol": 2e-6}
    return {"rtol": 2e-10, "atol": 2e-10 if endpoints else 2e-12}


def adaptive(values, logits, offsets):
    """The route pool takes with the adaptive kernel, whatever this process selected."""
    return torch.ops.ragged_pool_cuda._route_forward.default(values, logits, offsets, 1, 1)


def batch(lengths, width, dtype, seed, scale=6.0):
    generator = torch.Generator().manual_seed(seed)
    count = sum(lengths)
    values = (torch.rand(count, width, generator=generator, dtype=torch.float64) * 2 - 1) * scale
    logits = (torch.rand(count, generator=generator, dtype=torch.float64) * 2 - 1) * scale
    offsets = torch.tensor([0, *lengths], dtype=torch.int64).cumsum(0)
    return values.to(dtype).cuda(), logits.to(dtype).cuda(), offsets.cuda()


def composition(values, logits, offsets):
    """Softmax and weighted sums one group at a time in primitive operations, so autograd can follow."""
    boundaries = offsets.cpu().tolist()
    rows = [torch.softmax(logits[start:stop], dim=0) @ values[start:stop] if stop > start
            else values.new_zeros(values.shape[1]) for start, stop in zip(boundaries, boundaries[1:])]
    return torch.stack(rows) if rows else values.new_zeros((0, values.shape[1]))


def assert_matches_oracle(actual, values, logits, offsets, endpoints=False):
    assert actual.dtype == values.dtype and actual.device == values.device
    expected = composition(values.detach().cpu().double(), logits.detach().cpu().double(), offsets.cpu())
    torch.testing.assert_close(actual.detach().cpu(), expected.to(values.dtype), **tolerance(values.dtype, endpoints))


def same_bytes(first, second):
    """Compare the stored bits, so -0.0 and 0.0 count as different."""
    if first.dtype != second.dtype or first.shape != second.shape:
        return False
    integer = torch.int32 if first.dtype == torch.float32 else torch.int64
    return torch.equal(first.contiguous().view(integer), second.contiguous().view(integer))


# The fourteen shapes of the forward study in FORWARD_KERNEL.md.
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


@pytest.mark.parametrize("name", list(SHAPES))
def test_every_study_shape_matches_float64_math_and_the_adaptive_kernel(name):
    lengths, width, dtype = SHAPES[name]
    values, logits, offsets = batch(lengths, width, dtype, seed=74001)
    actual = ragged_pool_triton(values, logits, offsets)
    assert actual.shape == (len(lengths), width)
    assert_matches_oracle(actual, values, logits, offsets)
    expected = adaptive(values, logits, offsets)
    if dtype == torch.float32:
        assert same_bytes(actual, expected)
    else:
        torch.testing.assert_close(actual, expected, **tolerance(dtype))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("width", (1, 2, 3, 7, 8, 9, 16, 31, 32, 33, 63, 64, 65, 96, 127, 128))
def test_every_block_shape_with_lengths_on_both_sides_of_a_step(dtype, width):
    _, items = triton_forward.block_shape(width)
    scan = triton_forward.SCAN_ITEMS
    lengths = [1, 2, items - 1, items, items + 1, 0, 2 * items + 1, scan - 1, scan, scan + 1, 5, 0]
    values, logits, offsets = batch(lengths, width, dtype, seed=74100 + width)
    assert_matches_oracle(ragged_pool_triton(values, logits, offsets), values, logits, offsets)


def test_block_shapes_cover_the_width_and_stay_in_their_bounds():
    for width in range(1, 129):
        columns, items = triton_forward.block_shape(width)
        assert columns >= width and (columns == 1 or columns // 2 < width)
        assert 16 <= items <= 256 and items & (items - 1) == 0 and columns * items <= 2048


@pytest.mark.parametrize("dtype", DTYPES)
def test_documented_endpoints_keep_the_maximum_subtraction(dtype):
    # Logits at +-1000 overflow exp() without the maximum subtraction.
    values, logits, offsets = batch([3, 40, 1], 5, dtype, seed=74200, scale=1000.0)
    logits[0], logits[1], logits[2] = 1000.0, -1000.0, 1000.0
    logits[3:43] = torch.linspace(-1000, 1000, 40, dtype=dtype, device="cuda")
    actual = ragged_pool_triton(values, logits, offsets)
    assert torch.isfinite(actual).all()
    assert_matches_oracle(actual, values, logits, offsets, endpoints=True)


def generated_cases(count, seed):
    generator = torch.Generator().manual_seed(seed)
    for index in range(count):
        groups = int(torch.randint(0, 129, (1,), generator=generator))
        width = int(torch.randint(1, 129, (1,), generator=generator))
        budget = int(torch.randint(0, 4097, (1,), generator=generator))
        lengths = []
        for _ in range(groups):
            # Mostly short groups, some long, some empty, never past N=4096.
            kind = int(torch.randint(0, 4, (1,), generator=generator))
            ceiling = (0, 8, 64, 4096)[kind]
            length = int(torch.randint(0, ceiling + 1, (1,), generator=generator))
            lengths.append(min(length, budget - sum(lengths)))
        yield index, lengths, width, DTYPES[index % 2]


@pytest.mark.parametrize("index, lengths, width, dtype", list(generated_cases(48, 74300)))
def test_generated_batches_match_float64_math_and_the_adaptive_kernel(index, lengths, width, dtype):
    values, logits, offsets = batch(lengths, width, dtype, seed=74400 + index)
    actual = ragged_pool_triton(values, logits, offsets)
    assert_matches_oracle(actual, values, logits, offsets)
    expected = adaptive(values, logits, offsets)
    if dtype == torch.float32:
        assert same_bytes(actual, expected)
    else:
        torch.testing.assert_close(actual, expected, **tolerance(dtype))


@pytest.mark.parametrize("name", ("balanced", "skewed full batch", "one full group", "many short"))
def test_repeated_launches_give_identical_bytes(name):
    lengths, width, dtype = SHAPES[name]
    values, logits, offsets = batch(lengths, width, dtype, seed=74001)
    first = ragged_pool_triton(values, logits, offsets)
    assert all(same_bytes(first, ragged_pool_triton(values, logits, offsets)) for _ in range(3))


def one_element_later(tensor):
    """The same numbers in a contiguous tensor that starts one element past an aligned address."""
    moved = tensor.new_empty(tensor.numel() + 1)[1:].view(tensor.shape)
    moved.copy_(tensor)
    assert moved.is_contiguous() and moved.data_ptr() % 16 == tensor.element_size()
    return moved


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("width", (1, 7, 8, 32, 128))
def test_inputs_at_an_unaligned_address_match_float64_math_and_the_adaptive_kernel(dtype, width):
    # Triton compiles another version of the kernel for these pointers.
    values, logits, offsets = batch([1, 0, 40, 257, 16], width, dtype, seed=74450 + width)
    actual = ragged_pool_triton(one_element_later(values), one_element_later(logits), offsets)
    assert_matches_oracle(actual, values, logits, offsets)
    expected = adaptive(values, logits, offsets)
    if dtype == torch.float32:
        assert same_bytes(actual, expected)
    else:
        torch.testing.assert_close(actual, expected, **tolerance(dtype))


def test_the_address_of_the_values_can_decide_the_order_of_the_additions():
    # Nine equal weights, and one column that holds 1000, then 2**-50, then -1000 at item 8.
    # At an aligned address a warp holds two neighbouring rows, so 2**-50 meets 1000 first and
    # rounds away. One element later a warp holds rows 0 and 8, which cancel first.
    values = torch.zeros(9, 32, dtype=torch.float64, device="cuda")
    values[0, 0], values[1, 0], values[8, 0] = 1000.0, 2.0 ** -50, -1000.0
    logits = torch.zeros(9, dtype=torch.float64, device="cuda")
    offsets = torch.tensor([0, 9], device="cuda")
    aligned = ragged_pool_triton(values, logits, offsets)
    moved = ragged_pool_triton(one_element_later(values), logits, offsets)
    assert aligned[0, 0].item() == 0.0 and 0.0 < moved[0, 0].item() < 2.0 ** -50
    assert same_bytes(aligned[:, 1:], moved[:, 1:])


OFFSETS, CONTENTS = "offsets must start at zero", "values/logits must be finite"
CONTENT_REFUSALS = ("bad start", "decreasing", "past the end", "nan value", "infinite logit", "outside the bound")
METADATA_REFUSALS = ("int32 offsets", "half values", "not contiguous", "negative view", "cpu")


def refusals():
    """Arguments the contract refuses, by name, with the message that refuses them."""
    values, logits, offsets = batch([3, 0, 2], 4, torch.float32, seed=74500)
    nan, inf = values.clone(), logits.clone()
    nan[4, 3], inf[0] = float("nan"), float("inf")
    return {
        "bad start": ((values, logits, offsets + 1), OFFSETS),
        "decreasing": ((values, logits, torch.tensor([0, 4, 3, 5], device="cuda")), OFFSETS),
        "past the end": ((values, logits, torch.tensor([0, 3, 9, 5], device="cuda")), OFFSETS),
        "nan value": ((nan, logits, offsets), CONTENTS),
        "infinite logit": ((values, inf, offsets), CONTENTS),
        "outside the bound": ((torch.full_like(values, 1001), logits, offsets), CONTENTS),
        "int32 offsets": ((values, logits, offsets.int()), "offsets must be int64"),
        "half values": ((values.half(), logits.half(), offsets), "values must be float32 or float64"),
        "not contiguous": ((values.repeat(1, 2)[:, ::2], logits, offsets), "contiguous"),
        "negative view": ((torch._neg_view(values), logits, offsets), "negative"),
        "cpu": ((values.cpu(), logits.cpu(), offsets.cpu()), "CUDA|CPU"),
    }


@pytest.mark.parametrize("name", CONTENT_REFUSALS + METADATA_REFUSALS)
def test_every_refusal_of_the_contract_reaches_python_and_the_next_call_works(name):
    arguments, message = refusals()[name]
    for pool in (ragged_pool_triton, torch.ops.ragged_pool_cuda.pool_triton.default):
        with pytest.raises(RuntimeError, match=message):
            pool(*arguments)
    values, logits, offsets = batch([3, 0, 2], 4, torch.float32, seed=74500)
    assert_matches_oracle(ragged_pool_triton(values, logits, offsets), values, logits, offsets)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("layout", ("contiguous", "expanded", "transposed", "negative"))
def test_both_gradients_match_the_composition_for_every_upstream_layout(dtype, layout):
    values, logits, offsets = batch([3, 0, 40, 1, 300], 6, dtype, seed=74600)
    upstream = {
        "contiguous": lambda: torch.linspace(-1, 1, 30, dtype=dtype, device="cuda").reshape(5, 6),
        "expanded": lambda: torch.tensor(0.5, dtype=dtype, device="cuda").expand(5, 6),
        "transposed": lambda: torch.linspace(-1, 1, 30, dtype=dtype, device="cuda").reshape(6, 5).t(),
        "negative": lambda: torch._neg_view(torch.ones(5, 6, dtype=dtype, device="cuda")),
    }[layout]()
    leaves = [tensor.clone().requires_grad_() for tensor in (values, logits)]
    ragged_pool_triton(*leaves, offsets).backward(upstream)
    exact = [tensor.cpu().double().requires_grad_() for tensor in (values, logits)]
    composition(*exact, offsets.cpu()).backward(upstream.resolve_neg().cpu().double())
    bound = {"rtol": 2e-4, "atol": 2e-6} if dtype == torch.float32 else {"rtol": 2e-10, "atol": 2e-12}
    for leaf, wanted in zip(leaves, exact):
        torch.testing.assert_close(leaf.grad.cpu(), wanted.grad.to(dtype), **bound)


def test_float64_finite_differences_agree():
    values, logits, offsets = batch([3, 0, 5, 1], 3, torch.float64, seed=74700, scale=2.0)
    assert torch.autograd.gradcheck(lambda v, l: ragged_pool_triton(v, l, offsets),
                                    (values.requires_grad_(), logits.requires_grad_()),
                                    eps=1e-6, atol=1e-5, rtol=1e-4)


def test_a_second_derivative_and_a_changed_input_are_refused():
    values, logits, offsets = batch([3, 2], 3, torch.float64, seed=74800)
    values.requires_grad_()
    gradient, = torch.autograd.grad(ragged_pool_triton(values, logits, offsets).square().sum(), values,
                                    create_graph=True)
    with pytest.raises(RuntimeError, match="first-order reverse differentiation only"):
        gradient.sum().backward()
    output = ragged_pool_triton(values, logits, offsets)
    logits.add_(1)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        output.sum().backward()


def test_opcheck_passes_with_its_default_tests():
    values, logits, offsets = batch([3, 0, 2, 1], 3, torch.float64, seed=74900)
    report = torch.library.opcheck(torch.ops.ragged_pool_cuda.pool_triton.default,
                                   (values.requires_grad_(), logits.requires_grad_(), offsets))
    assert set(report) == {"test_schema", "test_autograd_registration", "test_faketensor", "test_aot_dispatch_dynamic"}


def test_fake_tensors_give_the_metadata_and_keep_the_metadata_refusals():
    values, logits, offsets = batch([3, 0, 2, 1], 3, torch.float64, seed=74900)
    with FakeTensorMode() as mode:
        fakes = [mode.from_tensor(tensor) for tensor in (values, logits, offsets)]
        output = torch.ops.ragged_pool_cuda.pool_triton.default(*fakes)
        assert tuple(output.shape) == (4, 3) and output.dtype == torch.float64
        assert output.device.type == "cuda" and output.is_contiguous()
        with pytest.raises(RuntimeError, match="offsets must be int64"):
            torch.ops.ragged_pool_cuda.pool_triton.default(*fakes[:2], fakes[2].int())


class Records(logging.Handler):
    def __init__(self):
        super().__init__()
        self.messages = []

    def emit(self, record):
        self.messages.append(record.getMessage())


@pytest.fixture
def output_code():
    """The code Inductor writes while the test runs."""
    handler = Records()
    torch._logging.set_logs(output_code=True)
    output_code_log.addHandler(handler)  # set_logs replaces handlers, so this comes after it
    yield handler.messages
    output_code_log.removeHandler(handler)
    torch._logging.set_logs()


def training_step(pool, model, features, scores, offsets, target):
    hidden = torch.tanh(model["project"](features))
    prediction = model["head"](pool(hidden, scores + model["scorer"](features).squeeze(-1), offsets))
    return (prediction - target).square().mean()


def test_a_compiled_training_step_holds_the_kernel_in_its_output_code(output_code, tmp_path):
    torch.manual_seed(75000)
    lengths = [3, 0, 40, 1, 20]
    offsets = torch.tensor([0, *lengths]).cumsum(0).cuda()
    features, scores = torch.randn(64, 12).cuda(), torch.randn(64).cuda()
    target = torch.randn(5, 1).cuda()
    initial = torch.nn.ModuleDict({"project": torch.nn.Linear(12, 24), "scorer": torch.nn.Linear(12, 1),
                                   "head": torch.nn.Linear(24, 1)}).cuda()
    results = {}
    for name in ("adaptive", "compiled"):
        model = torch.nn.ModuleDict({key: torch.nn.Linear(layer.in_features, layer.out_features).cuda()
                                     for key, layer in initial.items()})
        model.load_state_dict(initial.state_dict())
        step = training_step
        pool = adaptive_with_backward if name == "adaptive" else ragged_pool_triton
        if name == "compiled":
            step = torch.compile(training_step, backend="inductor", fullgraph=True)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        loss = step(pool, model, features, scores, offsets, target)
        loss.backward()
        optimizer.step()
        results[name] = [loss.detach(), *(parameter.detach() for parameter in model.parameters())]
    for (key, before), after in zip(initial.named_parameters(), results["compiled"][1:]):
        # The scorer's bias shifts every logit alike, so its exact gradient is zero.
        assert key == "scorer.bias" or not torch.equal(before, after), key
    for compiled, eager in zip(results["compiled"], results["adaptive"]):
        torch.testing.assert_close(compiled, eager, rtol=2e-4, atol=2e-6)
    saved = tmp_path / "output_code.py"
    saved.write_text("\n\n".join(output_code), encoding="utf-8")
    text = saved.read_text(encoding="utf-8")
    assert f"def {KERNEL}(" in text and "_admitted_output" in text
    folder = os.environ.get("RAGGED_POOL_TEST_OUTPUT_CODE")
    if folder:
        (Path(folder) / "triton-output-code.py").write_text(text, encoding="utf-8")


class AdaptiveRoute(torch.autograd.Function):
    @staticmethod
    def forward(ctx, values, logits, offsets):
        ctx.save_for_backward(values, logits, offsets)
        return adaptive(values, logits, offsets)

    @staticmethod
    def backward(ctx, upstream):
        return *torch.ops.ragged_pool_cuda._backward.default(upstream, *ctx.saved_tensors), None


def adaptive_with_backward(values, logits, offsets):
    return AdaptiveRoute.apply(values, logits, offsets)


@pytest.mark.parametrize("name", CONTENT_REFUSALS + METADATA_REFUSALS)
def test_a_compiled_call_keeps_every_refusal(name):
    pool = torch.compile(ragged_pool_triton, backend="inductor", fullgraph=True)
    values, logits, offsets = batch([3, 0, 2], 4, torch.float32, seed=74500)
    assert_matches_oracle(pool(values, logits, offsets), values, logits, offsets)
    arguments, message = refusals()[name]
    with pytest.raises(RuntimeError, match=message):
        pool(*arguments)
    assert_matches_oracle(pool(values, logits, offsets), values, logits, offsets)


def test_torch_finds_the_kernel_whose_source_goes_into_its_compile_cache_key():
    assert get_triton_kernels_for_op("ragged_pool_cuda::pool_triton") == [triton_forward.ragged_pool_triton_kernel]


IMPORTED_TWICE = """
import sys, torch, ragged_pool_cuda
from ragged_pool_cuda import triton_forward
del sys.modules["ragged_pool_cuda.triton_forward"], ragged_pool_cuda.triton_forward
from ragged_pool_cuda.triton_forward import ragged_pool_triton
values = torch.ones(3, 2, dtype=torch.float64).cuda()
logits = torch.zeros(3, dtype=torch.float64).cuda()
offsets = torch.tensor([0, 3], dtype=torch.int64).cuda()
print(ragged_pool_triton(values, logits, offsets).tolist())
try:
    ragged_pool_triton(torch._neg_view(values), logits, offsets)
except RuntimeError as error:
    print(error)
"""


def test_a_second_import_keeps_the_kernel_and_the_negative_refusal():
    completed = subprocess.run([sys.executable, "-I", "-c", IMPORTED_TWICE], capture_output=True, text=True,
                               timeout=300, check=False)
    assert completed.returncode == 0, completed.stderr
    pooled, refusal = completed.stdout.strip().splitlines()[-2:]
    assert pooled == "[[1.0, 1.0]]" and "negative" in refusal


CHILD = f"""
import sys, torch, ragged_pool_cuda
loaded = "triton" in sys.modules
values = torch.ones(3, 2, dtype=torch.float32).cuda()
logits = torch.zeros(3, dtype=torch.float32).cuda()
offsets = torch.tensor([0, 3], dtype=torch.int64).cuda()
from torch.profiler import profile, ProfilerActivity
ragged_pool_cuda.ragged_pool(values, logits, offsets)
with profile(activities=[ProfilerActivity.CUDA]) as trace:
    ragged_pool_cuda.ragged_pool(values, logits, offsets)
    torch.cuda.synchronize()
names = [event.name for event in trace.events()]
print(loaded, sum("{KERNEL}" in name for name in names), sum("pool_forward_adaptive" in name for name in names))
"""


@pytest.mark.parametrize("setting, expected", ((None, "False 0 1"), ("adaptive", "False 0 1"), ("triton", "True 1 0")))
def test_environment_switch_selects_the_triton_kernel_for_the_whole_process(setting, expected):
    environment = dict(os.environ)
    environment.pop("RAGGED_POOL_CUDA_FORWARD", None)
    if setting is not None:
        environment["RAGGED_POOL_CUDA_FORWARD"] = setting
    completed = subprocess.run([sys.executable, "-I", "-c", CHILD], env=environment,
                               capture_output=True, text=True, timeout=300, check=False)
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip().splitlines()[-1] == expected


def test_the_public_pool_matches_float64_math_and_the_triton_kernel_when_it_is_selected():
    values, logits, offsets = batch([3, 0, 40, 1], 9, torch.float64, seed=72600)
    if os.environ.get("RAGGED_POOL_CUDA_FORWARD") == "triton":
        assert same_bytes(ragged_pool(values, logits, offsets), ragged_pool_triton(values, logits, offsets))
    assert_matches_oracle(ragged_pool(values, logits, offsets), values, logits, offsets)
