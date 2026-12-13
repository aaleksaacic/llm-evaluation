import json
from pathlib import Path
from time import perf_counter
from unittest.mock import Mock

import pytest

from src.evaluation.config import ngrok_baseurl, auth_header
from src.evaluation import evaluation
from src.evaluation.parser import create_parser


@pytest.fixture
def model():
    model = Mock()
    model.name = "org/test:latest"
    model.to_json.return_value = {"name": model.name}
    return model


@pytest.fixture
def simple_evaluate(monkeypatch):
    fake = Mock()
    monkeypatch.setattr(evaluation.lm_eval, "simple_evaluate", fake)
    monkeypatch.setattr(evaluation, "ngrok_baseurl", "https://example.test/")
    monkeypatch.setattr(evaluation, "auth_header", {"Authorization": "Basic REMOVED"})
    return fake


def make_raw(benchmark):
    return {
        "results": {benchmark: {"sample_len": 2}},
        "n-samples": {benchmark: {"original": 10, "effective": 2}},
        "samples": {benchmark: []},
    }


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_list_benchmarks():
    assert evaluation.list_benchmarks() == ["drop", "triviaqa", "coqa"]


@pytest.mark.parametrize("benchmark", evaluation.BENCHMARKS)
def test_every_listed_benchmark_has_parser(benchmark):
    assert create_parser(benchmark).benchmark == benchmark


def test_evaluate_passes_arguments(model, simple_evaluate):
    result = evaluation._evaluate(model, "coqa", num_fewshot=3, limit=7)

    assert result is simple_evaluate.return_value
    simple_evaluate.assert_called_once_with(
        model="local-chat-completions",
        model_args={
            "model": "org/test:latest",
            "base_url": "https://example.test/v1/chat/completions",
            "num_concurrent": 1,
            "header": {"Authorization": "Basic REMOVED"},
            "verbose": True,
            "max_gen_toks": 2048,
        },
        tasks=["coqa"],
        num_fewshot=3,
        limit=7,
        log_samples=True,
        apply_chat_template=True,
    )


def test_evaluate_defaults(model, simple_evaluate):
    evaluation._evaluate(model, "drop")
    kwargs = simple_evaluate.call_args.kwargs
    assert (kwargs["num_fewshot"], kwargs["limit"]) == (0, 5)


def test_save_results_writes_three_files(model, tmp_path):
    evaluation._save_results(model, {"raw": 1}, {"eval": 2}, {"samples": []}, "coqa", str(tmp_path))

    folder = tmp_path / "org_test_latest" / "coqa"
    assert read_json(folder / "raw.json") == {"raw": 1}
    assert read_json(folder / "evaluation.json") == {"eval": 2}
    assert read_json(folder / "samples.json") == {"samples": []}


def test_save_results_overwrites_previous_run(model, tmp_path):
    for value in (1, 2):
        evaluation._save_results(model, {"run": value}, {}, {}, "drop", str(tmp_path))

    assert read_json(tmp_path / "org_test_latest" / "drop" / "raw.json") == {"run": 2}


def test_save_results_handles_unicode_and_non_serializable(model, tmp_path):
    raw = {"text": "čćžšđ", "path": Path("a")}
    evaluation._save_results(model, raw, {}, {}, "drop", str(tmp_path))

    path = tmp_path / "org_test_latest" / "drop" / "raw.json"
    assert "čćžšđ" in path.read_text(encoding="utf-8")
    assert read_json(path)["path"] == "a"


@pytest.mark.parametrize("benchmark", evaluation.BENCHMARKS)
def test_run_evaluation_end_to_end(model, simple_evaluate, monkeypatch, tmp_path, benchmark):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(evaluation, "perf_counter", Mock(side_effect=[100.0, 110.0]))
    simple_evaluate.return_value = make_raw(benchmark)

    evaluation.run_evaluation(model, benchmark, num_fewshot=1, limit=2)

    folder = tmp_path / "evaluations" / "org_test_latest" / benchmark
    eval = read_json(folder / "evaluation.json")
    assert eval["benchmark"] == benchmark
    assert eval["runtime"] == 10.0
    assert eval["time_per_sample"] == 5.0
    assert read_json(folder / "raw.json") == make_raw(benchmark)
    assert read_json(folder / "samples.json") == {"samples": []}


def test_run_evaluation_failure_saves_nothing(model, simple_evaluate, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    simple_evaluate.side_effect = ConnectionError("offline")

    with pytest.raises(ConnectionError):
        evaluation.run_evaluation(model, "coqa")

    assert not (tmp_path / "evaluations").exists()


def test_run_evaluation_unknown_benchmark(model, simple_evaluate, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)

    with pytest.raises(ValueError):
        evaluation.run_evaluation(model, "squad")

    simple_evaluate.assert_called_once()
    assert not (tmp_path / "evaluations").exists()
