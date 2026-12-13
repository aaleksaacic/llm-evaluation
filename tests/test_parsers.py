import pytest

from src.evaluation.models import OllamaModel
from src.evaluation.parser import (
    EvaluationParser,
    EvaluationParserCoQA,
    EvaluationParserDrop,
    EvaluationParserTriviaQA,
    create_parser,
)

ALL_PARSERS = [EvaluationParserDrop, EvaluationParserTriviaQA, EvaluationParserCoQA]


@pytest.fixture
def model():
    return OllamaModel.from_json({
        "name": "test:latest",
        "model": "test:latest",
        "modified_at": "2026-01-01T00:00:00Z",
        "size": 1024,
        "digest": "abc123",
        "details": {
            "parent_model": "",
            "format": "gguf",
            "family": "test",
            "families": ["test"],
            "parameter_size": "1B",
            "quantization_level": "Q4_K_M",
        },
    })


def make_sample(doc, **extra):
    return {
        "doc_id": 0,
        "doc": doc,
        "target": ["no"],
        "resps": [["raw answer"]],
        "filtered_resps": ["answer"],
        "filter": "none",
        "doc_hash": "d",
        "prompt_hash": "p",
        "target_hash": "t",
        **extra,
    }


def make_raw(benchmark, metrics, sample_len=4):
    return {
        "results": {benchmark: {"sample_len": sample_len, **metrics}},
        "configs": {benchmark: {"num_fewshot": 2}},
        "versions": {benchmark: 3.0},
        "n-shot": {benchmark: 2},
        "n-samples": {benchmark: {"original": 500, "effective": 4}},
        "samples": {benchmark: []},
    }


def parse_one(parser, sample):
    return parser.parse_samples({parser.benchmark: [sample]})["samples"][0]


@pytest.mark.parametrize("name, cls", [
    ("drop", EvaluationParserDrop),
    ("triviaqa", EvaluationParserTriviaQA),
    ("coqa", EvaluationParserCoQA),
    ("CoQA", EvaluationParserCoQA),
    ("TriviaQA", EvaluationParserTriviaQA),
])
def test_create_parser(name, cls):
    parser = create_parser(name)
    assert isinstance(parser, cls)
    assert parser.benchmark == name.lower()


def test_create_parser_returns_new_instance():
    assert create_parser("drop") is not create_parser("drop")


def test_create_parser_unknown_benchmark():
    with pytest.raises(ValueError, match="Unsupported benchmark: squad"):
        create_parser("SQuAD")


def test_base_parser_is_abstract():
    with pytest.raises(TypeError):
        EvaluationParser("x")


@pytest.mark.parametrize("cls", ALL_PARSERS)
@pytest.mark.parametrize("samples", [{}, {"other": [{}]}])
def test_no_samples_for_benchmark(cls, samples):
    assert cls().parse_samples(samples) == {"samples": []}


@pytest.mark.parametrize("cls", ALL_PARSERS)
@pytest.mark.parametrize("resps, expected", [
    ([["a", "b"]], "a"),
    (["a"], "a"),
    ([[]], ""),
    ([], ""),
])
def test_response_shapes(cls, resps, expected):
    parsed = parse_one(cls(), make_sample({}, resps=resps))
    assert parsed["response"] == expected


@pytest.mark.parametrize("cls", ALL_PARSERS)
def test_empty_sample_uses_defaults(cls):
    parsed = parse_one(cls(), {})
    assert parsed["doc_id"] == -1
    assert parsed["response"] == ""
    assert parsed["filtered_response"] == ""
    assert parsed["doc_hash"] == ""


def test_drop_sample():
    doc = {
        "passage": "  Some passage.  ",
        "question": "Who?",
        "answers": [["Ana", "Ivo"], [], ["Ana"]],
    }
    parsed = parse_one(EvaluationParserDrop(), make_sample(doc, em=1.0, f1=0.5))

    assert parsed["passage"] == "Some passage."
    assert parsed["question"] == "Who?"
    assert parsed["answers"] == ["Ana, Ivo", "Ana"]
    assert parsed["filtered_response"] == "answer"
    assert (parsed["em"], parsed["f1"]) == (1.0, 0.5)


def test_triviaqa_sample():
    doc = {
        "question_id": "q1",
        "question": "Capital of France?",
        "question_source": "web",
        "answer": {
            "value": "Paris",
            "aliases": ["Paris"],
            "normalized_aliases": ["paris"],
            "type": "WikipediaEntity",
        },
    }
    parsed = parse_one(EvaluationParserTriviaQA(), make_sample(doc, exact_match=1.0))

    assert parsed["question_id"] == "q1"
    assert parsed["answer"] == "Paris"
    assert parsed["normalized_aliases"] == ["paris"]
    assert parsed["answer_type"] == "WikipediaEntity"
    assert parsed["exact_match"] == 1.0


def coqa_doc(questions, answers):
    return {
        "id": "c1",
        "source": "mctest",
        "story": "A story.",
        "questions": {"input_text": questions},
        "answers": {"input_text": answers},
    }


def test_coqa_uses_last_turn_and_keeps_history():
    doc = coqa_doc(["q1", "q2", "q3"], ["a1", "a2", "a3"])
    parsed = parse_one(EvaluationParserCoQA(), make_sample(doc, em=1.0, f1=1.0))

    assert parsed["question_id"] == "c1"
    assert parsed["turn_id"] == 3
    assert parsed["question"] == "q3"
    assert parsed["answer"] == "a3"
    assert parsed["history"] == [
        {"question": "q1", "answer": "a1"},
        {"question": "q2", "answer": "a2"},
    ]
    assert parsed["aliases"] == ["no"]
    assert parsed["target"] == ["no"]
    assert (parsed["em"], parsed["f1"]) == (1.0, 1.0)


def test_coqa_first_turn_has_empty_history():
    parsed = parse_one(EvaluationParserCoQA(), make_sample(coqa_doc(["q1"], ["a1"])))
    assert parsed["turn_id"] == 1
    assert parsed["history"] == []


@pytest.mark.parametrize("questions, answers, turn_id, question", [
    ([], [], 0, ""),
    (["q1", "q2"], ["a1"], 2, "q2"),
])
def test_coqa_incomplete_doc(questions, answers, turn_id, question):
    parsed = parse_one(EvaluationParserCoQA(), make_sample(coqa_doc(questions, answers)))
    assert parsed["turn_id"] == turn_id
    assert parsed["question"] == question
    assert parsed["answer"] == ""


@pytest.mark.parametrize("cls, raw_metrics, expected", [
    (
        EvaluationParserDrop,
        {"em,none": 0.5, "em_stderr,none": 0.1, "f1,none": 0.6, "f1_stderr,none": 0.2},
        {"em": 0.5, "em_stderr": 0.1, "f1": 0.6, "f1_stderr": 0.2},
    ),
    (
        EvaluationParserTriviaQA,
        {"exact_match,remove_whitespace": 0.7, "exact_match_stderr,remove_whitespace": 0.05},
        {"exact_match": 0.7, "exact_match_stderr": 0.05},
    ),
    (
        EvaluationParserCoQA,
        {"em,none": 0.5, "em_stderr,none": 0.1, "f1,none": 0.6, "f1_stderr,none": 0.2},
        {"em": 0.5, "em_stderr": 0.1, "f1": 0.6, "f1_stderr": 0.2},
    ),
])
def test_parse(model, cls, raw_metrics, expected):
    parser = cls()
    evaluation, samples = parser.parse(model, make_raw(parser.benchmark, raw_metrics), runtime=10.0)

    assert evaluation == {
        "model": model.to_json(),
        "benchmark": parser.benchmark,
        "benchmark_version": 3.0,
        "num_fewshot": 2,
        "original_samples": 500,
        "effective_samples": 4,
        "samples": 4,
        "runtime": 10.0,
        "time_per_sample": 2.5,
        **expected,
    }
    assert samples == {"samples": []}


@pytest.mark.parametrize("cls", ALL_PARSERS)
def test_parse_zero_samples(model, cls):
    parser = cls()
    raw = make_raw(parser.benchmark, {}, sample_len=0)
    evaluation, _ = parser.parse(model, raw, runtime=10.0)
    assert evaluation["time_per_sample"] == 0


@pytest.mark.parametrize("cls", [EvaluationParserDrop, EvaluationParserTriviaQA])
def test_parse_missing_results_raises(model, cls):
    with pytest.raises(KeyError):
        cls().parse(model, {}, runtime=1.0)


def test_coqa_parse_missing_results_returns_empty_evaluation(model):
    evaluation, samples = EvaluationParserCoQA().parse(model, {}, runtime=1.0)
    assert evaluation["samples"] == 0
    assert evaluation["em"] is None
    assert samples == {"samples": []}
