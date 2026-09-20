"""CPU checks for the replay workload, mutable cache lifecycle, and timing boundaries."""

import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def bench(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("bench_qwen35")


class FakeModel:
    config = SimpleNamespace(vocab_size=3)

    def __init__(self, events, fault=None):
        self.events = events
        self.fault = fault
        self.caches = []

    def __call__(self, **kwargs):
        assert not torch.is_grad_enabled()
        assert kwargs["attention_mask"] is None
        assert kwargs["use_cache"] and kwargs["return_dict"]
        assert kwargs["logits_to_keep"] == 1
        cache = kwargs["past_key_values"]
        if cache is None:
            cache = SimpleNamespace(length=0)
            cache.get_seq_length = lambda: cache.length
            self.caches.append(cache)
        start = cache.length
        ids = kwargs["input_ids"].tolist()[0]
        assert kwargs["position_ids"].tolist() == [list(range(start, start + len(ids)))]
        self.events.append(("forward", ids, start))
        cache.length += len(ids)
        logits = torch.zeros(1, 1, 3)
        if self.fault == "length":
            cache.get_seq_length = lambda: -1
        elif self.fault == "shape":
            logits = logits[:, :, :2]
        elif self.fault == "nan":
            logits.fill_(float("nan"))
        return SimpleNamespace(past_key_values=cache, logits=logits)


def install_clock(bench, monkeypatch, events, repeats=1):
    times = iter([10., 12., 20., 28.] * repeats)
    monkeypatch.setattr(bench.torch.cuda, "synchronize", lambda: events.append("sync"))

    def clock():
        events.append("clock")
        return next(times)

    monkeypatch.setattr(bench.time, "perf_counter", clock)


def test_trial_boundaries_fresh_cache_and_arithmetic(bench, monkeypatch):
    events = []
    install_clock(bench, monkeypatch, events, repeats=2)
    model = FakeModel(events)
    inputs = bench.prepare_inputs({"prompt_ids": [10, 11, 12], "continuation_ids": [13, 14]}, "cpu")
    for _ in range(2):
        result = bench.run_trial(model, *inputs)
        assert result["prefill_seconds"] == 2
        assert result["decode_seconds"] == 8
        assert result["decode_ms_per_token"] == 4000
        assert result["decode_tokens_per_second"] == 0.25
        assert result["final_cache_length"] == 5
    expected = ["sync", "clock", ("forward", [10, 11, 12], 0), "sync", "clock",
                "sync", "clock", ("forward", [13], 3), ("forward", [14], 4), "sync", "clock"]
    assert events == expected * 2
    assert len(model.caches) == 2 and model.caches[0] is not model.caches[1]


@pytest.mark.parametrize("fault,match", [("length", "Cache length"), ("shape", "logits shape"),
                                        ("nan", "Nonfinite")])
def test_invalid_trial_rejected(bench, monkeypatch, fault, match):
    events = []
    install_clock(bench, monkeypatch, events)
    inputs = bench.prepare_inputs({"prompt_ids": [10], "continuation_ids": [11]}, "cpu")
    with pytest.raises(ValueError, match=match):
        bench.run_trial(FakeModel(events, fault), *inputs)


def test_exact_replayed_sequence(bench):
    class Tokenizer:
        def encode(self, text, add_special_tokens):
            assert add_special_tokens is False
            return list(text.encode())

    cases = bench.bench_utils.make_cases(Tokenizer(), [128, 2048], 128)
    source = (bench.bench_utils.PROSE * 20).encode()
    for case in cases:
        length = len(case["prompt_ids"])
        assert case["prompt_ids"] == list(source[:length])
        assert case["continuation_ids"] == list(source[length:length + 128])


def test_stock_only_cli_and_positive_lengths(bench, tmp_path):
    args = bench.parse_args(["--output", str(tmp_path / "report.json"),
                             "--prompt-lengths", "128", "2048"])
    assert args.model == "stock" and args.prompt_lengths == [128, 2048]
    assert args.decode_steps == 128 and args.warmup_trials == 2 and args.trials == 5
    for extra in (["--model", "vendored"], ["--decode-steps", "0"],
                  ["--prompt-lengths", "128", "0"], ["--trials", "0"],
                  ["--warmup-trials", "-1"]):
        with pytest.raises(SystemExit):
            bench.parse_args(["--output", "unused.json", *extra])


def test_existing_report_preserved(bench, tmp_path):
    output = tmp_path / "report.json"
    output.write_text("original")
    with pytest.raises(FileExistsError):
        bench.main(["--output", str(output)])
    assert output.read_text() == "original"


def test_failure_recorded_before_loading(bench, tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise ValueError("missing checkpoint")

    monkeypatch.setattr(bench, "resolve_model_path", fail)
    output = tmp_path / "report.json"
    assert bench.main(["--output", str(output)]) == 1
    report = json.loads(output.read_text())
    assert not report["complete"] and report["status"] == "error"
    assert report["error"] == "ValueError: missing checkpoint"
    assert report["cases"] == []


@pytest.fixture
def cpu_runner(bench, monkeypatch):
    """Keep the real workload and trial functions; replace GPU/loading/timing only."""
    from transformers import AutoTokenizer

    events = []
    model = FakeModel(events)
    loads = []
    prepared = []

    class Tokenizer:
        def encode(self, text, add_special_tokens):
            assert add_special_tokens is False
            return list(text.encode())

    def load(path):
        loads.append(path)
        return model

    prepare = bench.prepare_inputs

    def prepare_on_cpu(case, device):
        prepared.append(case["name"])
        return prepare(case, "cpu")

    monkeypatch.setattr(bench, "resolve_model_path", lambda *a, **kw: Path("/fake/checkpoint"))
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a, **kw: Tokenizer())
    monkeypatch.setattr(bench.loading, "load_stock_model", load)
    monkeypatch.setattr(bench.bench_utils, "environment", lambda path: {"environment": {}})
    monkeypatch.setattr(bench.bench_utils, "stock_bindings", lambda model: {})
    monkeypatch.setattr(bench.subprocess, "check_output", lambda *a, **kw: "test-revision\n")
    monkeypatch.setattr(bench, "prepare_inputs", prepare_on_cpu)
    monkeypatch.setattr(bench.torch.cuda, "synchronize", lambda: events.append("sync"))

    def set_durations(durations):
        # Four clock readings per trial: prefill start/end, decode start/end.
        readings = []
        now = 0.0
        for prefill, decode in durations:
            for duration in (prefill, decode):
                readings.extend([now, now + duration])
                now += duration + 1
        ticks = iter(readings)
        monkeypatch.setattr(bench.time, "perf_counter", lambda: next(ticks))

    return SimpleNamespace(model=model, events=events, loads=loads,
                           prepared=prepared, set_durations=set_durations)


@pytest.mark.parametrize("measured_count,prefill_median,decode_median", [(3, 2, 4), (4, 2.5, 5)])
def test_repeated_workloads_and_summaries(bench, cpu_runner, tmp_path,
                                        measured_count, prefill_median, decode_median):
    # Deliberately slow warmups must not influence either workload's summary.
    warmups = [(90, 900), (80, 800)]
    measured = [(1, 8), (3, 2), (2, 4), (9, 6)][:measured_count]
    durations = warmups + measured
    cpu_runner.set_durations(durations + [(p * 10, d * 10) for p, d in durations])
    output = tmp_path / "report.json"
    assert bench.main(["--output", str(output), "--prompt-lengths", "3", "5",
                       "--decode-steps", "2", "--warmup-trials", "2",
                       "--trials", str(measured_count)]) == 0
    report = json.loads(output.read_text())
    assert report["complete"] and report["status"] == "completed"
    assert len(report["cases"]) == 2
    assert len(cpu_runner.loads) == 1
    assert cpu_runner.prepared == ["prompt_3", "prompt_5"]

    for case, length, scale in zip(report["cases"], (3, 5), (1, 10)):
        assert len(case["prompt_ids"]) == length
        assert len(case["continuation_ids"]) == 2
        assert len(case["warmup_trials"]) == 2
        assert len(case["measured_trials"]) == measured_count
        raw = case["warmup_trials"] + case["measured_trials"]
        assert [(t["prefill_seconds"], t["decode_seconds"]) for t in raw] == [
            (p * scale, d * scale) for p, d in durations]
        assert all(t["final_cache_length"] == length + 2 for t in raw)
        summary = case["summary"]
        assert summary["num_measured_trials"] == measured_count
        for phase, median, minimum, maximum in (
            ("prefill", prefill_median, 1, 3 if measured_count == 3 else 9),
            ("decode", decode_median, 2, 8),
        ):
            values = summary[phase]
            assert values["median_duration_s"] == pytest.approx(median * scale)
            assert values["median_duration_ms"] == pytest.approx(median * scale * 1000)
            assert values["min_ms"] == minimum * scale * 1000
            assert values["max_ms"] == maximum * scale * 1000
            assert values["range_ms"] == (maximum - minimum) * scale * 1000
        assert summary["decode"]["ms/tok"] == pytest.approx(decode_median * scale * 1000 / 2)
        # With four trials this differs from taking the median of trial throughputs.
        assert summary["decode"]["tok/s"] == pytest.approx(2 / (decode_median * scale))

    trials_per_case = 2 + measured_count
    caches = cpu_runner.model.caches
    assert len(caches) == len({id(cache) for cache in caches}) == 2 * trials_per_case
    forwards = [event for event in cpu_runner.events if isinstance(event, tuple)]
    assert len(forwards) == 2 * trials_per_case * 3
    for index, length in enumerate((3, 5)):
        case = report["cases"][index]
        expected = [("forward", case["prompt_ids"], 0)] + [
            ("forward", [token], length + step)
            for step, token in enumerate(case["continuation_ids"])]
        start = index * trials_per_case * 3
        assert forwards[start:start + trials_per_case * 3] == expected * trials_per_case


def test_zero_warmups_runs_only_measured_trials(bench, cpu_runner, tmp_path):
    cpu_runner.set_durations([(1, 2)])
    output = tmp_path / "report.json"
    assert bench.main(["--output", str(output), "--prompt-lengths", "3",
                       "--decode-steps", "2", "--warmup-trials", "0", "--trials", "1"]) == 0
    case = json.loads(output.read_text())["cases"][0]
    assert case["warmup_trials"] == []
    assert len(case["measured_trials"]) == len(cpu_runner.model.caches) == 1
    assert case["summary"]["prefill"]["range_ms"] == 0
    assert case["summary"]["decode"]["range_ms"] == 0


def test_later_failure_preserves_completed_results(bench, cpu_runner, monkeypatch, tmp_path):
    cpu_runner.set_durations([(1, 2)] * 5)
    run_trial = bench.run_trial
    calls = 0

    def fail_sixth_trial(*args):
        nonlocal calls
        calls += 1
        if calls == 6:
            raise RuntimeError("injected trial failure")
        return run_trial(*args)

    monkeypatch.setattr(bench, "run_trial", fail_sixth_trial)
    output = tmp_path / "report.json"
    assert bench.main(["--output", str(output), "--prompt-lengths", "3", "5",
                       "--decode-steps", "2", "--warmup-trials", "1", "--trials", "2"]) == 1
    report = json.loads(output.read_text())
    assert not report["complete"] and report["status"] == "error"
    assert report["error"] == "RuntimeError: injected trial failure"
    first, second = report["cases"]
    assert len(first["warmup_trials"]) == len(second["warmup_trials"]) == 1
    assert len(first["measured_trials"]) == 2 and first["summary"] is not None
    assert len(second["measured_trials"]) == 1 and second["summary"] is None


def test_completed_trials_saved_before_next_trial(bench, cpu_runner, monkeypatch, tmp_path):
    cpu_runner.set_durations([(1, 2)] * 3)
    output = tmp_path / "report.json"
    run_trial = bench.run_trial
    completed = 0

    def inspect_saved_progress(*args):
        nonlocal completed
        report = json.loads(output.read_text())
        saved = sum(len(case["warmup_trials"]) + len(case["measured_trials"])
                    for case in report["cases"])
        assert saved == completed, "Completed trials must be saved before starting the next trial"
        result = run_trial(*args)
        completed += 1
        return result

    monkeypatch.setattr(bench, "run_trial", inspect_saved_progress)
    assert bench.main(["--output", str(output), "--prompt-lengths", "3",
                       "--decode-steps", "2", "--warmup-trials", "1", "--trials", "2"]) == 0
    assert completed == 3


def test_verifier_keeps_shared_loader_names(bench):
    verifier = importlib.import_module("verify_qwen35")
    assert verifier.load_stock_model is bench.loading.load_stock_model
    assert verifier.load_modified_model is bench.loading.load_vendored_model
    assert verifier.check_loaded_weights is bench.loading.check_loaded_weights


@pytest.mark.parametrize("change", [None, "cache", "logits", "dispatch", "nan"])
def test_mask_diagnostic_detects_changes(bench, change):
    from copy import deepcopy

    diagnostic = importlib.import_module("check_qwen35_padding_mask")
    reference = [{"step": 0, "consumed_tokens": 3, "layers": [],
                  "attention_aten_ops": {"aten::_scaled_dot_product_flash_attention": 8},
                  "tensors": {"layer_00.recurrent": torch.ones(2, 2),
                              "logits": torch.zeros(1, 1, 3)}}]
    candidate = deepcopy(reference)
    if change == "cache":
        candidate[0]["tensors"]["layer_00.recurrent"][0, 0] += 1
    elif change == "logits":
        candidate[0]["tensors"]["logits"][0, 0, 0] += 1
    elif change == "dispatch":
        candidate[0]["attention_aten_ops"] = {"aten::_scaled_dot_product_attention_math": 8}
    elif change == "nan":
        candidate[0]["tensors"]["layer_00.recurrent"][0, 0] = float("nan")
    assert diagnostic.compare_steps(reference, candidate)[0]["passed"] == (change is None)
