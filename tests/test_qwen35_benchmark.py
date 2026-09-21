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


def test_cli_defaults_and_positive_lengths(bench, tmp_path):
    args = bench.parse_args(["--output", str(tmp_path / "report.json"),
                             "--prompt-lengths", "128", "2048"])
    assert args.model == "stock" and args.prompt_lengths == [128, 2048]
    assert args.decode_steps == 128 and args.warmup_trials == 2 and args.trials == 5
    assert args.decode_conv is None and args.decode_delta is None
    for extra in (["--model", "unknown"], ["--decode-steps", "0"],
                  ["--prompt-lengths", "128", "0"], ["--trials", "0"],
                  ["--warmup-trials", "-1"],
                  ["--model", "vendored", "--decode-conv", "torch"],
                  ["--model", "vendored", "--decode-delta", "torch"]):
        with pytest.raises(SystemExit):
            bench.parse_args(["--output", "unused.json", *extra])


@pytest.mark.parametrize("override", [
    ["--decode-conv", "causal_conv1d"], ["--decode-conv", "trkernels"],
    ["--decode-conv", "fla"],
    ["--decode-delta", "fla"], ["--decode-delta", "trkernels"],
])
def test_stock_rejects_explicit_overrides_before_creating_output(bench, tmp_path, capsys, override):
    output = tmp_path / "report.json"
    with pytest.raises(SystemExit) as exc:
        bench.main(["--output", str(output), *override])
    assert exc.value.code == 2
    assert "Backend overrides require --model vendored" in capsys.readouterr().err
    assert not output.exists()


def test_existing_report_preserved(bench, tmp_path):
    output = tmp_path / "report.json"
    output.write_text("original")
    with pytest.raises(FileExistsError):
        bench.main(["--output", str(output)])
    assert output.read_text() == "original"


def test_existing_inputs_preserved(bench, tmp_path):
    output = tmp_path / "report.json"
    inputs = bench.reports.inputs_path(output)
    inputs.write_text("original inputs")
    with pytest.raises(FileExistsError):
        bench.main(["--output", str(output)])
    assert inputs.read_text() == "original inputs" and not output.exists()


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
    assert report["report_version"] == 3 and "created_utc" not in report
    assert report["timezone"] == "America/Los_Angeles"
    inputs = bench.reports.read_inputs(output, report["inputs"])
    assert not report["smoke_test"] and report["warmup_trials"] == 2
    assert report["measured_trials"] == measured_count
    assert report["model_class"].endswith(".FakeModel")
    assert "stock_bindings" in report and "vendored_layer_backends" not in report
    assert report["backends"] == bench.bench_utils.STOCK_BACKENDS
    assert not any("kernels/deltanet/" in path for path in report["source_sha256"])
    assert len(report["cases"]) == 2
    assert len(cpu_runner.loads) == 1
    assert cpu_runner.prepared == ["prompt_3", "prompt_5"]

    for case, tokens, length, scale in zip(report["cases"], inputs, (3, 5), (1, 10)):
        assert case["prompt_tokens"] == len(tokens["prompt_ids"]) == length
        assert case["decode_calls"] == len(tokens["continuation_ids"]) == 2
        assert case["name"] == tokens["name"]
        assert "prompt_ids" not in case and "continuation_ids" not in case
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
        case = inputs[index]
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
    report = json.loads(output.read_text())
    assert report["smoke_test"] and report["warmup_trials"] == 0
    case = report["cases"][0]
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
    original_inputs = None

    def inspect_saved_progress(*args):
        nonlocal completed, original_inputs
        report = json.loads(output.read_text())
        inputs = bench.reports.inputs_path(output)
        current_inputs = (inputs.read_bytes(), inputs.stat().st_mtime_ns)
        if original_inputs is None:
            original_inputs = current_inputs
        assert current_inputs == original_inputs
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


def test_inputs_saved_before_loading_and_preserved_on_failure(bench, cpu_runner, monkeypatch, tmp_path):
    output = tmp_path / "report.json"

    def fail_load(path):
        report = json.loads(output.read_text())
        cases = bench.reports.read_inputs(output, report["inputs"])
        assert cases == [{"name": "prompt_3", "prompt_ids": [84, 104, 101],
                          "continuation_ids": [32, 99]}]
        raise RuntimeError("injected loading failure")

    monkeypatch.setattr(bench.loading, "load_stock_model", fail_load)
    assert bench.main(["--output", str(output), "--prompt-lengths", "3", "--decode-steps", "2"]) == 1
    report = json.loads(output.read_text())
    assert report["error"] == "RuntimeError: injected loading failure"
    assert bench.reports.read_inputs(output, report["inputs"])[0]["prompt_ids"] == [84, 104, 101]


def configure_fake_layers(model, backends):
    # Two linear layers separated by full attention catch first-layer-only checks.
    def linear():
        return SimpleNamespace(linear_attn=SimpleNamespace(
            **{f"{seam}_backend": value for seam, value in backends.items()}))

    model.model = SimpleNamespace(layers=[linear(), SimpleNamespace(), linear()])


@pytest.mark.parametrize("conv,delta", [
    (None, None), ("causal_conv1d", "fla"), ("trkernels", "fla"),
    ("causal_conv1d", "trkernels"), ("trkernels", "trkernels"), ("fla", "fla"),
])
def test_vendored_loading_configuration_and_sources(bench, cpu_runner, monkeypatch, tmp_path,
                                                   conv, delta):
    import hashlib

    expected = {**bench.bench_utils.STOCK_BACKENDS,
                "decode_conv": conv or "causal_conv1d", "decode_delta": delta or "fla"}
    loads = []

    def load_vendored(path, backends):
        loads.append((path, dict(backends)))
        configure_fake_layers(cpu_runner.model, backends)
        return cpu_runner.model

    def reject_stock_check(model):
        pytest.fail("Vendored runs must not use stock binding checks")

    monkeypatch.setattr(bench.loading, "load_vendored_model", load_vendored)
    monkeypatch.setattr(bench.bench_utils, "stock_bindings", reject_stock_check)
    cpu_runner.set_durations([(1, 2), (3, 4)])
    output = tmp_path / "report.json"
    args = ["--model", "vendored", "--output", str(output), "--prompt-lengths", "3", "5",
            "--decode-steps", "2", "--warmup-trials", "0", "--trials", "1"]
    if conv is not None:
        args.extend(["--decode-conv", conv])
    if delta is not None:
        args.extend(["--decode-delta", delta])
    assert bench.main(args) == 0
    assert loads == [(Path("/fake/checkpoint"), expected)] and cpu_runner.loads == []
    report = json.loads(output.read_text())
    assert report["complete"] and report["model"] == "vendored"
    assert report["model_class"].endswith(".FakeModel")
    assert report["backends"] == expected
    assert report["vendored_layer_backends"] == {"0": expected, "2": expected}
    assert "stock_bindings" not in report
    assert report["backend_evidence"] == "configuration_only" and not report["dispatch_profiled"]
    assert [c["measured_trials"][0]["final_cache_length"] for c in report["cases"]] == [5, 7]
    sources = report["source_sha256"]
    assert "src/trkernels/models/qwen35/modeling_qwen3_5.py" in sources
    assert "src/trkernels/models/qwen35/adapters.py" in sources
    assert ("src/trkernels/kernels/deltanet/delta_net_fused_conv.py" in sources) == (conv == "trkernels")
    assert ("src/trkernels/kernels/deltanet/delta_net_recurrent.py" in sources) == (delta == "trkernels")
    repo = Path(__file__).resolve().parents[1]
    for path, digest in sources.items():
        assert digest == hashlib.sha256((repo / path).read_bytes()).hexdigest()


@pytest.mark.parametrize("seam", ["prefill_conv", "prefill_delta", "decode_conv", "decode_delta"])
def test_vendored_mismatch_stops_before_input_preparation(bench, cpu_runner, monkeypatch, tmp_path, seam):
    def load_vendored(path, backends):
        configure_fake_layers(cpu_runner.model, backends)
        setattr(cpu_runner.model.model.layers[2].linear_attn, f"{seam}_backend", "wrong")
        return cpu_runner.model

    monkeypatch.setattr(bench.loading, "load_vendored_model", load_vendored)
    output = tmp_path / "report.json"
    assert bench.main(["--model", "vendored", "--output", str(output)]) == 1
    report = json.loads(output.read_text())
    assert report["status"] == "error" and not report["complete"]
    assert "Vendored layer 2 backend settings" in report["error"]
    assert report["cases"] == [] and cpu_runner.prepared == [] and cpu_runner.events == []


def test_vendored_configuration_requires_linear_layers(bench):
    model = SimpleNamespace(model=SimpleNamespace(layers=[SimpleNamespace()]))
    with pytest.raises(RuntimeError, match="none found"):
        bench.check_vendored_backends(model, bench.bench_utils.STOCK_BACKENDS)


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
