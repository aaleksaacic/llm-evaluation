
import json
import pytest

from unittest.mock import Mock
from pathlib import Path
from types import SimpleNamespace
from typing import Dict

from src.evaluation import evaluation
from src.evaluation.models import OllamaModel


class DummyModel:
    def __init__(self, name="qwen3.5:9b"):
        self.name = name

    def to_json(self):
        return {
            "name": self.name
        }


@pytest.fixture
def model():
    return DummyModel()



@pytest.fixture
def gsm8k_data():
    return {
        "gsm8k": [
            {
                "doc_id": 0,
                "doc": {
                    "question": "What is 2 + 2?",
                    "answer": "4"
                },
                "target": "4",
                "resps": [["The answer is 4."]],
                "filtered_resps": ["4"],
                "filter": "flexible-extract",
                "exact_match": 1.0
            }
        ]
    }


@pytest.fixture
def drop_data():
    return {
        "drop": [
            {
                "doc_id": 0,
                "doc": {
                    "passage": "John had 5 apples. He bought 3 more.",
                    "question": "How many apples does John have?",
                    "answers": [["8"], ["eight"]]
                },
                "resps": [["John has 8 apples."]],
                "filtered_resps": ["8"],
                "filter": "none",
                "em": 1.0,
                "f1": 1.0
            }
        ]
    }


@pytest.fixture
def triviaqa_data():
    return {
        "triviaqa": [
            {
                "doc_id": 0,
                "doc": {
                    "question_id": "123",
                    "question": "Who was the first president of the USA?",
                    "answer": {
                        "value": "George Washington"
                    }
                },
                "target": ["George Washington"],
                "resps": [["George Washington"]],
                "filtered_resps": ["George Washington"],
                "filter": "remove_whitespace",
                "exact_match": 1.0
            }
        ]
    }


def test_parse_gsm8k_samples(gsm8k_data: Dict):
    parser = evaluation.EvaluationParserGSM8K()
    result = parser.parse_samples(gsm8k_data)

    assert len(result["samples"]) == 1
    sample = result["samples"][0]

    assert sample["doc_id"] == 0
    assert sample["question"] == "What is 2 + 2?"
    assert sample["answer"] == "4"
    assert sample["target"] == "4"
    assert sample["response"] == "The answer is 4."
    assert sample["filtered_response"] == "4"
    assert sample["exact_match"] == 1.0


def test_parse_drop_samples(drop_data: Dict):
    parser = evaluation.EvaluationParserDrop()
    result = parser.parse_samples(drop_data)

    assert len(result["samples"]) == 1
    sample = result["samples"][0]

    assert sample["doc_id"] == 0
    assert sample["passage"] == "John had 5 apples. He bought 3 more."
    assert sample["question"] == "How many apples does John have?"
    assert sample["answers"] == ["8", "eight"]
    assert sample["response"] == "John has 8 apples."
    assert sample["filtered_response"] == "8"
    assert sample["em"] == 1.0
    assert sample["f1"] == 1.0


def test_parse_triviaqa_samples(triviaqa_data: Dict):
    parser = evaluation.EvaluationParserTriviaqa()
    result = parser.parse_samples(triviaqa_data)

    assert len(result["samples"]) == 1
    sample = result["samples"][0]

    assert sample["doc_id"] == 0
    assert sample["question_id"] == "123"
    assert sample["question"] == "Who was the first president of the USA?"
    assert sample["answer"] == "George Washington"
    assert sample["target"] == ["George Washington"]
    assert sample["response"] == "George Washington"
    assert sample["filtered_response"] == "George Washington"
    assert sample["exact_match"] == 1.0


def test_parse_empty_samples():
    parser = evaluation.EvaluationParserGSM8K()
    result = parser.parse_samples({})

    assert result == {"samples": []}


def test_parse_samples_with_missing_responses():
    parser = evaluation.EvaluationParserGSM8K()
    data = {
        "gsm8k": [
            {
                "doc_id": 0,
                "doc": {},
                "resps": [],
                "filtered_resps": []
            }
        ]
    }

    result = parser.parse_samples(data)
    sample = result["samples"][0]

    assert sample["response"] == ""
    assert sample["filtered_response"] == ""


def test_parse_gsm8k(model: OllamaModel, gsm8k_data: Dict):
    parser = evaluation.EvaluationParserGSM8K()
    raw_result = {
        "results": {
            "gsm8k": {
                "sample_len": 30,
                "exact_match,flexible-extract": 0.8,
                "exact_match_stderr,flexible-extract": 0.05
            }
        },
        "configs": {
            "gsm8k": {
                "num_fewshot": 5
            }
        },
        "samples": gsm8k_data
    }

    evaluation_result, samples_result = parser.parse(model, raw_result, 12.0)

    assert evaluation_result["model"] == model.to_json()
    assert evaluation_result["benchmark"] == "gsm8k"
    assert evaluation_result["num_fewshot"] == 5
    assert evaluation_result["samples"] == 30
    assert evaluation_result["runtime"] == 12.0
    assert evaluation_result["time_per_sample"] == 0.4
    assert evaluation_result["exact_match,flexible-extract"] == 0.8
    assert len(samples_result["samples"]) == 1


def test_parse_drop(model: OllamaModel, drop_data: Dict):
    parser = evaluation.EvaluationParserDrop()
    raw_result = {
        "results": {
            "drop": {
                "sample_len": 30,
                "em,none": 0.7,
                "em_stderr,none": 0.04,
                "f1,none": 0.8,
                "f1_stderr,none": 0.03
            }
        },
        "configs": {
            "drop": {
                "num_fewshot": 5
            }
        },
        "samples": drop_data
    }

    evaluation_result, samples_result = parser.parse(model, raw_result, 15.0)

    assert evaluation_result["benchmark"] == "drop"
    assert evaluation_result["num_fewshot"] == 5
    assert evaluation_result["samples"] == 30
    assert evaluation_result["time_per_sample"] == 0.5
    assert evaluation_result["em"] == 0.7
    assert evaluation_result["f1"] == 0.8
    assert len(samples_result["samples"]) == 1


def test_parse_triviaqa(model: OllamaModel, triviaqa_data: Dict):
    parser = evaluation.EvaluationParserTriviaqa()
    raw_result = {
        "results": {
            "triviaqa": {
                "sample_len": 30,
                "exact_match,remove_whitespace": 0.75,
                "exact_match_stderr,remove_whitespace": 0.05
            }
        },
        "configs": {
            "triviaqa": {
                "num_fewshot": 5
            }
        },
        "samples": triviaqa_data
    }
    evaluation_result, samples_result = parser.parse(model, raw_result, 20.0)

    assert evaluation_result["benchmark"] == "triviaqa"
    assert evaluation_result["num_fewshot"] == 5
    assert evaluation_result["samples"] == 30
    assert evaluation_result["time_per_sample"] == pytest.approx(20 / 30)
    assert evaluation_result["exact_match,remove_whitespace"] == 0.75
    assert len(samples_result["samples"]) == 1


def test_parse_zero_samples(model: OllamaModel):
    parser = evaluation.EvaluationParserGSM8K()
    raw_result = {
        "results": {
            "gsm8k": {
                "sample_len": 0
            }
        },
        "configs": {
            "gsm8k": {}
        },
        "samples": {}
    }
    result, samples = parser.parse(model, raw_result, 10.0)

    assert result["samples"] == 0
    assert result["time_per_sample"] == 0
    assert samples == {"samples": []}


@pytest.mark.parametrize(
    "benchmark, expected_parser",
    [
        ("gsm8k", evaluation.EvaluationParserGSM8K),
        ("drop", evaluation.EvaluationParserDrop),
        ("triviaqa", evaluation.EvaluationParserTriviaqa),
        ("GSM8K", evaluation.EvaluationParserGSM8K),
        ("DROP", evaluation.EvaluationParserDrop),
    ]
)
def test_get_parser(benchmark: str, expected_parser: evaluation.EvaluationParser):
    parser = evaluation._get_parser(benchmark.lower())
    assert isinstance(parser, expected_parser)


def test_get_parser_unsupported():
    with pytest.raises(ValueError, match="Unsupported benchmark"):
        evaluation._get_parser("unsupported")


def test_evaluate_calls_lm_eval(model: OllamaModel, monkeypatch: pytest.MonkeyPatch):
    expected_result = {"results": {}}
    mock_evaluate = Mock(return_value=expected_result)

    monkeypatch.setattr(
        evaluation.lm_eval,
        "simple_evaluate",
        mock_evaluate
    )
    result = evaluation._evaluate(
        model=model,
        benchmark="gsm8k",
        num_fewshot=5,
        limit=30
    )

    assert result == expected_result

    mock_evaluate.assert_called_once()
    kwargs = mock_evaluate.call_args.kwargs

    assert kwargs["model"] == "local-chat-completions"
    assert kwargs["tasks"] == ["gsm8k"]
    assert kwargs["num_fewshot"] == 5
    assert kwargs["limit"] == 30
    assert kwargs["log_samples"] is True
    assert kwargs["apply_chat_template"] is True
    assert kwargs["model_args"]["model"] == model.name
    assert kwargs["model_args"]["num_concurrent"] == 1


def test_save_results(model: OllamaModel, tmp_path: str):
    raw_result = {"results": {"gsm8k": {}}}
    evaluation_result = {"benchmark": "gsm8k"}
    samples_result = {"samples": []}

    evaluation._save_results(
        model,
        raw_result,
        evaluation_result,
        samples_result,
        output_dir=str(tmp_path)
    )

    model_dir = tmp_path / "qwen3.5_9b"
    assert model_dir.exists()

    evaluation_dirs = list(model_dir.iterdir())
    assert len(evaluation_dirs) == 1

    output_dir = evaluation_dirs[0]
    assert (output_dir / "raw.json").exists()
    assert (output_dir / "evaluation.json").exists()
    assert (output_dir / "samples.json").exists()

    with open(output_dir / "raw.json", encoding="utf-8") as file:
        saved_raw = json.load(file)

    with open(output_dir / "evaluation.json", encoding="utf-8") as file:
        saved_evaluation = json.load(file)

    with open(output_dir / "samples.json", encoding="utf-8") as file:
        saved_samples = json.load(file)

    assert saved_raw == raw_result
    assert saved_evaluation == evaluation_result
    assert saved_samples == samples_result


def test_run_evaluation(model: OllamaModel, monkeypatch: pytest.MonkeyPatch):
    raw_result = {
        "results": {
            "gsm8k": {
                "sample_len": 1,
                "exact_match,flexible-extract": 1.0
            }
        },
        "configs": {
            "gsm8k": {
                "num_fewshot": 5
            }
        },
        "samples": {
            "gsm8k": []
        }
    }

    mock_evaluate = Mock(return_value=raw_result)
    mock_save = Mock()

    monkeypatch.setattr(
        evaluation,
        "_evaluate",
        mock_evaluate
    )

    monkeypatch.setattr(
        evaluation,
        "_save_results",
        mock_save
    )

    evaluation.run_evaluation(
        model=model,
        benchmark="gsm8k",
        num_fewshot=5,
        limit=30
    )

    mock_evaluate.assert_called_once_with(
        model, "gsm8k", 5, 30
    )

    mock_save.assert_called_once()
    args = mock_save.call_args.args

    assert args[0] == model
    assert args[1] == raw_result
    assert args[2]["benchmark"] == "gsm8k"


def test_list_benchmarks():
    assert evaluation.list_benchmarks() == [
        "gsm8k",
        "drop",
        "triviaqa"
    ]
