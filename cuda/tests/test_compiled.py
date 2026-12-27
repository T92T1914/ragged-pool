"""Pinned CUDA AOTAutograd checks, separate from derivative mathematics."""
import json
import os
import subprocess
import sys

import pytest
import torch

from ragged_pool_cuda import ragged_pool


DTYPES = (torch.float32, torch.float64)
BOUNDARIES = (0, 2, 2, 5, 6)


@pytest.fixture(autouse=True)
def pinned_compiler():
    assert str(torch.__version__) == "2.9.1+cu128"
    assert torch.version.cuda == "12.8" and torch.cuda.is_available()
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.cuda.set_device(0)
    assert not torch._dynamo.config.suppress_errors
    torch._dynamo.reset()
    yield
    torch.cuda.synchronize()
    torch._dynamo.reset()


def inputs(dtype=torch.float64, boundaries=BOUNDARIES):
    count = boundaries[-1]
    values = (torch.arange(count * 3, dtype=dtype, device="cuda").reshape(count, 3) / 11 - 0.7)
    logits = torch.linspace(-0.8, 0.6, count, dtype=dtype, device="cuda")
    return (values.requires_grad_(), logits.requires_grad_(),
            torch.tensor(boundaries, dtype=torch.int64, device="cuda"))


def primitive(values, logits, boundaries):
    rows = []
    for start, stop in zip(boundaries, boundaries[1:]):
        v, l = values[start:stop].double(), logits[start:stop].double()
        row = (v.sum(0) * 0 + l.sum() * 0 if start == stop
               else (l.softmax(0)[:, None] * v).sum(0))
        rows.append(row.to(values.dtype))
    return (torch.stack(rows) if rows else
            values[:0] + logits.sum() * 0)


def compare(pool, dtype=torch.float64, boundaries=BOUNDARIES, upstream=None):
    args = inputs(dtype, boundaries)
    originals = [x.detach().clone() for x in args]
    versions = [x._version for x in args]
    rv, rl = [x.detach().clone().requires_grad_() for x in args[:2]]
    observed = pool(*args)
    expected = primitive(rv, rl, boundaries)
    tolerance = ({"rtol": 2e-4, "atol": 2e-6} if dtype == torch.float32
                 else {"rtol": 2e-10, "atol": 2e-12})
    torch.testing.assert_close(observed, expected, **tolerance)
    if upstream is None:
        actual_grads = torch.autograd.grad(observed.sum(), args[:2])
        wanted_grads = torch.autograd.grad(expected.sum(), (rv, rl))
    else:
        actual_grads = torch.autograd.grad(observed, args[:2], upstream)
        wanted_grads = torch.autograd.grad(expected, (rv, rl), upstream)
    for actual, wanted in zip(actual_grads, wanted_grads):
        torch.testing.assert_close(actual, wanted, **tolerance)
        assert bool(torch.isfinite(actual).all())
    for value, original, version in zip(args, originals, versions):
        torch.testing.assert_close(value, original, rtol=0, atol=0)
        assert value._version == version
    assert args[2].grad is None
    for row, (start, stop) in enumerate(zip(boundaries, boundaries[1:])):
        if start == stop:
            assert torch.count_nonzero(observed[row]) == 0
        elif stop - start == 1:
            assert actual_grads[1][start] == 0
    if not boundaries[-1]:
        assert torch.count_nonzero(observed) == 0
        assert all(torch.count_nonzero(grad) == 0 for grad in actual_grads)
    return observed.detach()


def compiled_pool():
    return torch.compile(ragged_pool, backend="aot_eager", fullgraph=True, dynamic=False)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("operation", ("pool", "backward"))
def test_registration_aot_dispatch_is_separate_from_gradient_checks(dtype, operation):
    values, logits, offsets = inputs(dtype)
    if operation == "pool":
        op = torch.ops.ragged_pool_cuda.pool.default
        args = values, logits, offsets
    else:
        op = torch.ops.ragged_pool_cuda._backward.default
        args = (torch.ones(4, 3, dtype=dtype, device="cuda"),
                values.detach(), logits.detach(), offsets)
    result = torch.library.opcheck(op, args, test_utils=("test_aot_dispatch_dynamic",))
    assert result == {"test_aot_dispatch_dynamic": "SUCCESS"}


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("boundaries", (BOUNDARIES, (0,), (0, 0, 0), (0, 0, 1, 1)))
def test_public_backend_string_outputs_and_first_gradients(dtype, boundaries):
    compare(compiled_pool(), dtype, boundaries)


@pytest.mark.parametrize("dtype", DTYPES)
def test_pinned_graph_callbacks_keep_native_forward_and_backward(dtype):
    # These private v2.9.1 callbacks inspect submissions, not optimized code.
    from torch._dynamo.backends.registry import lookup_backend
    from torch._dynamo.backends.debugging import boxed_nop
    dynamo, forward, backward = [], [], []
    aot = lookup_backend("aot_eager")

    def capture(target):
        def compiler(graph, example_inputs):
            target.append([str(node.target) for node in graph.graph.nodes])
            return boxed_nop(graph, example_inputs)
        return compiler

    def backend(graph, example_inputs):
        dynamo.append([str(node.target) for node in graph.graph.nodes])
        return aot(graph, example_inputs, fw_compiler=capture(forward), bw_compiler=capture(backward))

    pool = torch.compile(ragged_pool, backend=backend, fullgraph=True, dynamic=False)
    first = compare(pool, dtype)
    second = compare(pool, dtype, (0, 0, 1, 4, 6))
    assert not torch.equal(first, second)
    assert len(dynamo) == len(forward) == len(backward) == 1
    assert "ragged_pool_cuda.pool.default" in forward[0]
    assert "ragged_pool_cuda._backward.default" in backward[0]
    print(json.dumps({"status": "passed", "dtype": str(dtype),
                      "scope": "pinned graph callbacks, separate from public backend-string execution",
                      "dynamo_submissions": len(dynamo), "aot_forward": forward, "aot_backward": backward}))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("layout", ("sum", "expanded", "transposed", "stepped", "negative"))
def test_compiled_backward_upstream_layouts(dtype, layout):
    pool = compiled_pool()
    if layout == "sum":
        compare(pool, dtype)
        return
    if layout == "expanded":
        upstream = torch.tensor(0.4, dtype=dtype, device="cuda").expand(4, 3)
        assert upstream.stride() == (0, 0)
    elif layout == "transposed":
        upstream = (torch.arange(12, dtype=dtype, device="cuda").reshape(3, 4) / 10).t()
        assert upstream.stride() == (1, 4) and not upstream.is_contiguous()
    elif layout == "stepped":
        upstream = (torch.arange(24, dtype=dtype, device="cuda").reshape(4, 6) / 10)[:, ::2]
        assert upstream.stride() == (6, 2) and not upstream.is_contiguous()
    else:
        upstream = torch._neg_view(torch.ones(4, 3, dtype=dtype, device="cuda"))
        assert upstream.is_neg()
    original, version = upstream.clone(), upstream._version
    compare(pool, dtype, upstream=upstream)
    torch.testing.assert_close(upstream, original, rtol=0, atol=0)
    assert upstream._version == version


@pytest.mark.parametrize("changed", (0, 1, 2))
def test_compiled_saved_original_mutation_refused(changed):
    pool = compiled_pool()
    compare(pool)
    args = inputs()
    output = pool(*args)
    with torch.no_grad():
        args[changed].view(-1)[0].add_(1)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        output.sum().backward()
    compare(pool)


@pytest.mark.parametrize("case", ("start", "decreasing", "negative", "past_end", "values_nan",
                                  "values_range", "logits_inf", "logits_range"))
def test_compiled_runtime_content_refused_then_recovers(case):
    pool = compiled_pool()
    compare(pool)
    values, logits, offsets = inputs()
    with torch.no_grad():
        if case == "start":
            offsets[0] = 1
        elif case == "decreasing":
            offsets[2] = 1
        elif case == "negative":
            offsets[1] = -1
        elif case == "past_end":
            offsets[2] = 7
        elif case == "values_nan":
            values[0, 0] = float("nan")
        elif case == "values_range":
            values[0, 0] = 1001
        elif case == "logits_inf":
            logits[0] = float("inf")
        else:
            logits[0] = -1001
    with pytest.raises(RuntimeError):
        pool(values, logits, offsets)
    compare(pool)


def test_compiled_private_backward_refuses_nonfinite_upstream_then_recovers():
    backward = torch.compile(torch.ops.ragged_pool_cuda._backward.default,
                             backend="aot_eager", fullgraph=True, dynamic=False)
    values, logits, offsets = inputs()
    values, logits = values.detach(), logits.detach()
    grad = torch.ones(4, 3, dtype=values.dtype, device="cuda")
    before = backward(grad, values, logits, offsets)
    grad[0, 0] = float("nan")
    with pytest.raises(RuntimeError):
        backward(grad, values, logits, offsets)
    grad[0, 0] = 1
    after = backward(grad, values, logits, offsets)
    for first, second in zip(before, after):
        torch.testing.assert_close(first, second, rtol=0, atol=0)


def test_compiled_outputs_own_fresh_storage():
    pool = compiled_pool()
    values, logits, offsets = inputs()
    first, second = pool(values, logits, offsets), pool(values, logits, offsets)
    pointers = [x.untyped_storage().data_ptr() for x in (values, logits, offsets, first, second)]
    assert len(set(pointers)) == len(pointers)


def operations():
    """Arguments for every operation of the package, by name, and whether it waits on the host."""
    values, logits, offsets = (tensor.detach() for tensor in inputs())
    upstream = torch.ones(4, 3, dtype=torch.float64, device="cuda")
    status = torch.zeros(1, dtype=torch.int32, device="cuda")
    batch, mask = values.reshape(2, 3, 3), torch.ones(2, 3, dtype=torch.bool, device="cuda")
    return {
        "pool": ((values, logits, offsets), True),
        "pool_deferred": ((values, logits, offsets), False),
        "_raise_for_status": ((status,), True),
        "_backward": ((upstream, values, logits, offsets), True),
        "_jvp": ((values, logits, offsets, values, logits), True),
        "_double_backward": ((values, logits, upstream, values, logits, offsets), True),
        "_admitted_output": ((values, logits, offsets), True),
        "_route_forward": ((values, logits, offsets, 1, 1), True),
        "_route_backward": ((upstream, values, logits, offsets, 1, 1), True),
        "_forward_study": ((values, logits, offsets, 1, 64, 0), True),
        "_admission_study": ((values, logits, offsets, None, 1, 0), True),
        "_backward_study": ((upstream, values, logits, offsets, 1, 64, 0), True),
        "padded": ((batch, logits.reshape(2, 3), mask), True),
        "_padded_backward": ((upstream[:2], batch, logits.reshape(2, 3), mask), True),
    }


def test_the_tag_for_the_compiler_is_on_the_operations_that_wait_and_on_no_other():
    found = {name.split("::")[1].split(".")[0] for name in torch._C._dispatch_get_all_op_names()
             if name.startswith("ragged_pool_cuda::")}
    # torch.library.triton_op takes no tags. The compiler looks inside that operation and meets _admitted_output.
    assert found - {"pool_triton"} == set(operations())
    for name, (arguments, waits) in operations().items():
        operation = getattr(torch.ops.ragged_pool_cuda, name).default
        assert (torch.Tag.cudagraph_unsafe in operation.tags) == waits, name
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode("error")
        try:
            operation(*arguments)
            waited = False
        except RuntimeError as error:
            assert "called a synchronizing CUDA operation" in str(error), name
            waited = True
        finally:
            torch.cuda.set_sync_debug_mode("default")
        assert waited == waits, name


REDUCE_OVERHEAD = """
import json, logging, os, sys, torch
from torch._dynamo.utils import counters

name, gradients = sys.argv[1], sys.argv[2] == "gradients"
messages = []
class Records(logging.Handler):
    def emit(self, record):
        messages.append(record.getMessage())
torch._logging.set_logs(perf_hints=True)
for module in ("cudagraph_utils", "utils"):  # The first logs a skip and the second a split.
    logging.getLogger(f"torch._inductor.{module}.__perf_hints").addHandler(Records())

values = torch.arange(18, dtype=torch.float32, device="cuda").reshape(6, 3) / 11 - 0.7
logits = torch.linspace(-0.8, 0.6, 6, device="cuda")
last = torch.tensor([0, 2, 2, 5, 6], device="cuda")
if name == "pool":
    from ragged_pool_cuda import ragged_pool as call
elif name == "deferred":
    from ragged_pool_cuda.deferred import ragged_pool_deferred
    def call(*inputs): return ragged_pool_deferred(*inputs)[0]
elif name == "triton":
    from ragged_pool_cuda.triton_forward import ragged_pool_triton as call
else:
    from ragged_pool_cuda.padded import ragged_pool_padded as call
    values, logits = values.reshape(2, 3, 3), logits.reshape(2, 3)
    last = torch.tensor([[True, False, True], [False, True, True]], device="cuda")

def results(function, scale):
    torch.compiler.cudagraph_mark_step_begin()
    leaves = [(tensor * scale).requires_grad_(gradients) for tensor in (values, logits)]
    output = function(*leaves, last)
    found = [output.detach().clone()]
    if gradients:
        output.square().sum().backward()
        found += [leaf.grad.clone() for leaf in leaves]
    return [tensor.cpu().numpy().tobytes() for tensor in found]

# The mode only runs a function on its first call, records it on the second and replays it later.
scales = (1.0, 0.5, 0.25, 1.0)
expected = [results(call, scale) for scale in scales]
compiled = torch.compile(call, mode="reduce-overhead", fullgraph=True, dynamic=False)
same, error = [], ""
try:
    for scale, wanted in zip(scales, expected):
        same.append(results(compiled, scale) == wanted)
except Exception as problem:
    error = str(problem)
from torch._inductor.cudagraph_trees import get_manager
manager = get_manager(0, create_if_none_exists=False)
recorded = 0 if manager is None else sum(len(nodes) for nodes in manager.roots.values())
print(json.dumps({"same": same, "error": error, "recorded": recorded, "messages": messages,
                  "skips": counters["inductor"].get("cudagraph_skips", 0)}), flush=True)
os._exit(0)  # What a failed capture leaves behind takes no part in the exit.
"""


def reduce_overhead(name, gradients, partition, cache):
    """What the mode did with one public call, in a process and a compiler cache of its own.

    The cache does not take tags into account, so a graph from an older build would hide the change.
    """
    pytest.importorskip("triton", reason="Inductor compiles nothing for the card without Triton")
    environment = {**os.environ, "TORCHINDUCTOR_CACHE_DIR": str(cache), "TORCHINDUCTOR_GRAPH_PARTITION": partition}
    completed = subprocess.run([sys.executable, "-I", "-c", REDUCE_OVERHEAD, name, "gradients" if gradients else ""],
                               env=environment, capture_output=True, text=True, timeout=600, check=False)
    assert completed.returncode == 0, completed.stderr
    return json.loads(completed.stdout.strip().splitlines()[-1])


SPLIT = "cudagraph partition due to CUDAGraph-unsafe custom ops"


@pytest.mark.parametrize("name", ("pool", "deferred", "padded", "triton"))
def test_reduce_overhead_keeps_what_waits_out_of_its_captures_and_gives_the_eager_bytes(name, tmp_path):
    found = reduce_overhead(name, False, "1", tmp_path)  # The setting torch 2.9.1 starts with.
    assert found["error"] == "" and found["same"] == [True] * 4, found
    assert any(SPLIT in message for message in found["messages"]) == (name != "deferred"), found


# The mode logs a skip once, when it compiles the graph. After a skip in the forward graph it no longer checks the
# backward graph.
@pytest.mark.parametrize("gradients", (False, True))
@pytest.mark.parametrize("name, operation", (("pool", "pool"), ("padded", "padded"), ("triton", "_admitted_output"),
                                             ("deferred", "_backward")))
def test_without_partition_reduce_overhead_skips_what_waits_and_logs_its_name(name, operation, gradients, tmp_path):
    found = reduce_overhead(name, gradients, "0", tmp_path)
    assert found["error"] == "" and found["same"] == [True] * 4, found
    skipped = name != "deferred" or gradients  # The forward of the deferred call has nothing that waits.
    assert found["skips"] == skipped, found
    assert (found["recorded"] > 0) == (name == "deferred"), found
    assert any(f"incompatible op ragged_pool_cuda.{operation}.default" in message
               for message in found["messages"]) == skipped, found


@pytest.mark.parametrize("name", ("pool", "deferred", "padded", "triton"))
def test_gradients_still_stop_reduce_overhead_when_it_splits_the_graph(name, tmp_path):
    # A limit of torch 2.9.1 that CUDA_GRAPH.md describes. When this test fails, gradients may work and the note may be
    # out of date. The first step already stops.
    found = reduce_overhead(name, True, "1", tmp_path)
    assert found["same"] == [] and "are not allocated in pool" in found["error"], found
    assert any(SPLIT in message for message in found["messages"]), found
