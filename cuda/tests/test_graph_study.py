"""The captured routes that examples/graph_study.py times, and the script's own logic.

CUDA_GRAPH.md gives the design and the predictions. These tests check that the script
holds the chains its model gives, that every captured route follows changed inputs, and
that the readings of the record are judged as the note says. They make no speed claim.
"""
import importlib.util
import json
from pathlib import Path

import pytest
import torch


TOLERANCE = {torch.float32: {"rtol": 2e-5, "atol": 2e-6}, torch.float64: {"rtol": 2e-10, "atol": 2e-12}}


@pytest.fixture(scope="module", autouse=True)
def declared_environment():
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    assert str(torch.__version__) == "2.9.1+cu128", "Use the declared isolated CUDA environment"
    assert torch.version.cuda == "12.8"
    assert torch.cuda.is_available(), "An unavailable CUDA prerequisite is not a skipped pass"
    torch.cuda.set_device(0)


@pytest.fixture(scope="module")
def study():
    path = Path(__file__).resolve().parents[1] / "examples" / "graph_study.py"
    spec = importlib.util.spec_from_file_location("graph_study", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def same_bytes(first, second):
    if first.dtype != second.dtype or first.shape != second.shape:
        return False
    integer = torch.int32 if first.dtype == torch.float32 else torch.int64
    return torch.equal(first.contiguous().view(integer), second.contiguous().view(integer))


def batch(lengths, width, dtype, seed):
    generator = torch.Generator().manual_seed(seed)
    count = sum(lengths)
    values = (torch.rand(count, width, generator=generator, dtype=torch.float64) * 2 - 1) * 6
    logits = (torch.rand(count, generator=generator, dtype=torch.float64) * 2 - 1) * 6
    offsets = torch.tensor([0, *lengths], dtype=torch.int64).cumsum(0)
    return values.to(dtype).cuda(), logits.to(dtype).cuda(), offsets.cuda()


def test_the_chains_are_the_ones_the_model_gives(study, capsys):
    study.print_model()
    rows = capsys.readouterr().out.strip().splitlines()
    assert len(rows) == 2 + 14 and len(study.PREDICTIONS) == len(study.RECORDED) == 14


def test_the_model_uses_the_recorded_medians(study):
    # Two terms of the card's time by hand, for Full batch float32 and for Empty groups.
    full = study.model("full_batch_float32", 128, 4096, 128, "float32")
    assert full["card"] == pytest.approx(1.7 + 1.5 + 2.6 + 1.35 + 9.2 - 2.8)
    empty = study.model("empty_groups", 4, 0, 8, "float64")
    assert empty["card"] == pytest.approx(1.5 + 3.6 * 5 / 528513 + 1.35 + 3.2 - 2.8)
    assert (full["A"], full["D"], full["G"]) == pytest.approx((64.2, 48.2, 15 + full["card"]))
    assert (empty["A"], empty["H"]) == pytest.approx((55.0, 15 + 35 * 77 / 54 + 34 * 1.35))


@pytest.mark.parametrize("name", ("empty_batch", "empty_groups", "singletons", "balanced", "one_long",
                                  "full_batch_float64"))
def test_every_route_of_the_study_passes_the_check_before_timing(study, name):
    case = next(item for item in study.CC.make_cases(torch.device("cuda", 0)) if item["name"] == name)
    routes = study.Routes(case)
    record, outputs, _ = study.check_case(case, routes)
    assert set(outputs) - {"B"} == {"A", "D", "G", "F", "C", "H"}
    assert all(value for key, value in record.items() if key.endswith("_A_identical_bytes"))
    assert ("B" in outputs) == (name not in ("singletons", "full_batch_float64"))


@pytest.mark.parametrize("dtype", (torch.float32, torch.float64))
def test_the_captured_composition_follows_changed_offsets_and_inputs(study, dtype):
    # The replay of the composition with its check left on the card, against the eager composition.
    partitions = ([3, 0, 40, 1], [44, 0, 0, 0], [11, 11, 11, 11], [0, 0, 0, 44])
    static = batch(partitions[0], 9, dtype, seed=77000)
    graph = torch.cuda.CUDAGraph()
    with torch.no_grad():
        study.composition_deferred(*static)
        with torch.cuda.graph(graph):
            pooled, invalid = study.composition_deferred(*static)
    for step, lengths in enumerate(partitions + partitions[::-1]):
        inputs = batch(lengths, 9, dtype, seed=77001 + step)
        for target, fresh in zip(static, inputs):
            target.copy_(fresh)
        graph.replay()
        expected = study.FS.composition(*inputs)
        assert not invalid.item()
        if dtype == torch.float32:
            assert same_bytes(pooled, expected)
        else:
            assert torch.allclose(pooled, expected, **TOLERANCE[dtype])
    # The composition's check only reports. Its kernels run whatever it finds, so the fault here
    # is a value and not an offset, which they would use as an index.
    static[0][5, 5] = float("nan")
    graph.replay()
    assert invalid.item()


def entry(name, count, card, medians):
    return {"name": name, "N": count, "model": {"card": card},
            "complete_call": {route: {"summary": {"median_us": value}} for route, value in medians.items()}}


def test_the_floor_predictions_are_judged_at_their_bounds(study):
    held = study.numeric_predictions([entry("balanced", 1024, 10.0, {"A": 50.0, "G": 20.0, "F": 40.0, "B": 45.0}),
                                      entry("empty_batch", 0, 1.5, {"A": 40.0, "G": 90.0, "F": 30.0, "B": 60.0})])
    assert [item["held"] for item in held] == [True, True, True]  # A shape without items has no say in the first two.
    missed = study.numeric_predictions([entry("balanced", 1024, 10.0, {"A": 50.0, "G": 30.5, "F": 40.0, "B": 44.0})])
    assert [item["held"] for item in missed] == [False, False, False]


GOOD = {"calls": 5, "errors": [], "cudagraph_skips": 0, "graphs_recorded": 1, "every_output_matches_eager": True}
WAIT = {"type": "AcceleratorError", "message": "CUDA error: operation not permitted when stream is capturing"}
AFTER = {"type": "AcceleratorError", "message": "CUDA error: operation failed due to a previous error during capture"}
BREAKS = ["torch.* op returned non-Tensor", "Unsupported Tensor.item() call with capture_scalar_outputs=False"]


def test_the_outcomes_of_reduce_overhead_are_judged_as_the_note_words_them(study):
    def judged(pool, deferred, composition):
        outcomes = [{"function": "pool", **pool}, {"function": "deferred", **deferred},
                    {"function": "composition", **composition}]
        return [item["held"] for item in study.outcome_predictions(outcomes)]

    failed = {"calls": 1, "errors": [WAIT], "cudagraph_skips": 0, "graphs_recorded": 0}
    broken = {**GOOD, "graphs_recorded": 2, "graph_breaks": BREAKS}
    assert judged(failed, GOOD, broken) == [True, True, True]
    assert judged({**failed, "errors": [AFTER, WAIT]}, GOOD, {**broken, "graph_breaks": BREAKS[1:]}) == [True, True, True]
    assert judged(GOOD, {**GOOD, "cudagraph_skips": 1}, GOOD) == [False, False, False]
    missing = {"type": "BackendCompilerFailed", "message": "backend='inductor' raised:\nTritonMissing: triton not installed"}
    process = {"type": "process", "message": "exit code 1 and no outcome"}
    for errors, calls in (([missing], 0), ([process], 0), ([WAIT], 0), ([AFTER], 1)):
        assert judged({**failed, "errors": errors, "calls": calls}, {**GOOD, "errors": errors},
                      {**broken, "graph_breaks": []}) == [False, False, False]


def test_no_link_or_local_path_is_left_in_a_recorded_text(study):
    for text in ('Found from File "C:\\Users\\Some One\\env\\x.py", line 3', "at /home/someone/env/x.py", "D:/a b/c.py",
                 "see https://example.org/Users/page now", "\\\\server\\share\\Some One\\x.py", "C:\\Users\\O'Someone\\x.py",
                 "file:///C:/Users/Some One/x.py", "/tmp/torchinductor_someone/x.py", 'label:"x"', "label:\n\tx", "label:\u00e9\x07"):
        cleaned = study.clean(text)
        assert not any(part in cleaned for part in ("ome", "example", "a b", "server", "One")), cleaned
        assert not study.CC.LOCAL_PATH.search(json.dumps(cleaned))
    assert study.clean("profile: 3, file: x, line 4") == "profile: 3, file: x, line 4"
    assert study.clean('File "C:\\x y\\z.py", line 3') == "File '<path>', line 3"


def test_an_error_is_recorded_with_the_one_it_replaced(study):
    try:
        try:
            raise ValueError("backend='inductor' raised:\nthe wait\nthird line")
        finally:
            raise RuntimeError("the capture")
    except RuntimeError as error:
        chain = study.error_chain(error)
    assert chain == [{"type": "RuntimeError", "message": "the capture"},
                     {"type": "ValueError", "message": "backend='inductor' raised: the wait"}]
    assert not study.CC.LOCAL_PATH.search(json.dumps(chain))


def test_only_the_observation_changes_the_launcher_and_a_silent_child_is_an_outcome(study, monkeypatch):
    settings = {}

    def child(command, env, **_):
        settings[command[-1]] = env.get(study.LAUNCHER_SETTING)
        line = "" if command[-1] == "pool" else 'OUTCOME {"function": "%s", "errors": []}\n' % command[-1]
        return study.subprocess.CompletedProcess(command, 3, stdout=line, stderr="")

    monkeypatch.setenv(study.LAUNCHER_SETTING, "1")
    monkeypatch.setattr(study.subprocess, "run", child)
    outcomes = study.compile_outcomes()
    assert settings == {"pool": None, "deferred": None, "composition": None, study.OTHER_LAUNCHER: "0"}
    assert [item["function"] for item in outcomes] == [*study.OUTCOMES, study.OTHER_LAUNCHER]
    assert outcomes[0]["errors"] == [{"type": "process", "message": "exit code 3 and no outcome"}]


def test_a_setting_that_changes_the_default_route_stops_the_study(study, monkeypatch):
    for name in ("RAGGED_POOL_CUDA_ADMISSION", "RAGGED_POOL_CUDA_FORWARD"):
        monkeypatch.delenv("RAGGED_POOL_CUDA_ADMISSION", raising=False)
        monkeypatch.delenv("RAGGED_POOL_CUDA_FORWARD", raising=False)
        monkeypatch.setenv(name, "serial")
        with pytest.raises(SystemExit, match=name):
            study.check_setting()


def test_a_timed_block_checks_what_its_own_replays_wrote(study):
    case = next(item for item in study.CC.make_cases(torch.device("cuda", 0)) if item["name"] == "balanced")
    routes = study.Routes(case)
    _, references, expected = study.check_case(case, routes)
    plan, meter, hold = {"warmup": 1, "rounds": 1, "samples": 3}, study.Meter(), study.Hold(torch.device("cuda", 0))
    complete = study.time_complete(case, routes, plan, references, expected, meter)
    card = study.time_card(case, routes, plan, references, expected, meter, hold)
    assert set(complete) == {"A", "D", "G", "F", "C", "H", "B"} and set(card) == {"A", "D", "G"}
    for item in (*complete.values(), *card.values()):
        assert item["summary"]["count"] == 3 and item["summary"]["median_us"] > 0
    # A replay that writes nothing leaves the spoiled memory, and the block says so.
    monkey = routes.calls["G"]
    routes.calls["G"] = lambda values, logits, offsets: routes.own._pooled
    with pytest.raises(AssertionError):
        study.time_complete(case, routes, plan, references, expected, meter)
    routes.calls["G"] = monkey
    meter.close()


def test_a_graph_after_another_is_counted_with_it(study):
    class Node:
        def __init__(self, children=None):
            self.children = children or {}

    assert study.count_graphs(None) == 0 and study.count_graphs({}) == 0
    assert study.count_graphs({0: [Node({1: [Node()]})]}) == 2
