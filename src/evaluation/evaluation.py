from typing import List, Dict, Tuple
from .models import OllamaModel
from .config import auth_header, ngrok_baseurl
from abc import ABC, abstractmethod
import lm_eval
from time import perf_counter
import json 
from pathlib import Path
from datetime import datetime


BENCHMARKS = ["gsm8k", "drop", "triviaqa"]


class EvaluationParser(ABC):
    def __init__(self, benchmark: str):
        super().__init__()
        self.benchmark = benchmark


    @abstractmethod
    def parse_samples(self, samples: Dict) -> Dict:
        pass


    @abstractmethod
    def parse(self, model: OllamaModel, raw_result: Dict, runtime: float) -> Tuple[Dict, Dict]:
        pass 


class EvaluationParserGSM8K(EvaluationParser):
    def __init__(self, benchmark="gsm8k"):
        super().__init__(benchmark)


    def parse_samples(self, samples: Dict) -> Dict:
        samples = samples.get(self.benchmark, [])
        output = []

        for sample in samples:
            doc = sample.get("doc", {})

            responses = sample.get("resps", [])
            response = ""
            if responses and responses[0]:
                first = responses[0]
                response = first[0] if isinstance(first, list) else first

            filtered_responses = sample.get("filtered_resps", [])
            filtered_response = filtered_responses[0] if filtered_responses else ""

            output.append({
                "doc_id": sample.get("doc_id", -1),
                "question": doc.get("question", ""),
                "answer": doc.get("answer", ""),
                "target": sample.get("target", ""),
                "response": response,
                "filtered_response": filtered_response,
                "filter": sample.get("filter", ""),
                "exact_match": sample.get("exact_match", 0.0),
            })

        return {"samples": output}


    def parse(self, model: OllamaModel, raw_result: Dict, runtime: float) -> Tuple[Dict, Dict]:
        results = raw_result["results"][self.benchmark]
        num_samples = results.get("sample_len", 0)
        configs = raw_result.get("configs", {}).get(self.benchmark, {})

        evaluation = {
            "model": model.to_json(),
            "benchmark": self.benchmark,
            "num_fewshot": configs.get("num_fewshot", 0),
            "samples": num_samples,
            "runtime": runtime,
            "time_per_sample": runtime / num_samples if num_samples else 0,
            "exact_match,flexible-extract": results.get("exact_match,flexible-extract", 0),
            "exact_match_stderr,flexible-extract": results.get("exact_match_stderr,flexible-extract", 0),
        }
        parsed_samples = self.parse_samples(raw_result["samples"])

        return evaluation, parsed_samples


class EvaluationParserDrop(EvaluationParser):
    def __init__(self, benchmark="drop"):
        super().__init__(benchmark)


    def parse_samples(self, samples: Dict) -> Dict:
        samples = samples.get(self.benchmark, [])
        output = []

        for sample in samples:
            doc = sample.get("doc", {})

            responses = sample.get("resps", [])
            response = ""
            if responses and responses[0]:
                first = responses[0]
                response = first[0] if isinstance(first, list) else first

            filtered_responses = sample.get("filtered_resps", [])
            filtered_response = filtered_responses[0] if filtered_responses else ""

            answers = [", ".join(a) for a in doc.get("answers", []) if a]

            output.append({
                "doc_id": sample.get("doc_id", -1),
                "passage": doc.get("passage", "").strip(),
                "question": doc.get("question", ""),
                "answers": answers,
                "response": response,
                "filtered_response": filtered_response,
                "filter": sample.get("filter", ""),
                "em": sample.get("em", 0.0),
                "f1": sample.get("f1", 0.0),
            })

        return {"samples": output}


    def parse(self, model: OllamaModel, raw_result: Dict, runtime: float) -> Tuple[Dict, Dict]:
        results = raw_result["results"][self.benchmark]
        num_samples = results.get("sample_len", 0)

        configs = raw_result.get("configs", {}).get(self.benchmark, {})

        evaluation = {
            "model": model.to_json(),
            "benchmark": self.benchmark,
            "num_fewshot": configs.get("num_fewshot", 0),
            "samples": num_samples,
            "runtime": runtime,
            "time_per_sample": runtime / num_samples if num_samples else 0,
            "em": results.get("em,none", 0),
            "em_stderr": results.get("em_stderr,none", 0),
            "f1": results.get("f1,none", 0),
            "f1_stderr": results.get("f1_stderr,none", 0),
        }
        parsed_samples = self.parse_samples(raw_result["samples"])

        return evaluation, parsed_samples


class EvaluationParserTriviaqa(EvaluationParser):
    def __init__(self, benchmark="triviaqa"):
        super().__init__(benchmark)


    def parse_samples(self, samples: Dict) -> Dict:
        samples = samples.get(self.benchmark, [])
        output = []

        for sample in samples:
            doc = sample.get("doc", {})
            answer = doc.get("answer", {})

            responses = sample.get("resps", [])
            response = ""
            if responses and responses[0]:
                first = responses[0]
                response = first[0] if isinstance(first, list) else first

            filtered_responses = sample.get("filtered_resps", [])
            filtered_response = filtered_responses[0] if filtered_responses else ""

            output.append({
                "doc_id": sample.get("doc_id", -1),
                "question_id": doc.get("question_id", ""),
                "question": doc.get("question", ""),
                "answer": answer.get("value", ""),      
                "target": sample.get("target", []),     
                "response": response,
                "filtered_response": filtered_response,
                "filter": sample.get("filter", ""),
                "exact_match": sample.get("exact_match", 0.0),
            })

        return {"samples": output}

    def parse(self, model: OllamaModel, raw_result: Dict, runtime: float) -> Tuple[Dict, Dict]:
        results = raw_result["results"][self.benchmark]
        num_samples = results.get("sample_len", 0)

        configs = raw_result.get("configs", {}).get(self.benchmark, {})

        evaluation = {
            "model": model.to_json(),
            "benchmark": self.benchmark,
            "num_fewshot": configs.get("num_fewshot", 0),
            "samples": num_samples,
            "runtime": runtime,
            "time_per_sample": runtime / num_samples if num_samples else 0,
            "exact_match,remove_whitespace": results.get("exact_match,remove_whitespace", 0),
            "exact_match_stderr,remove_whitespace": results.get("exact_match_stderr,remove_whitespace", 0),
        }
        parsed_samples = self.parse_samples(raw_result["samples"])

        return evaluation, parsed_samples


def _get_parser(benchmark: str) -> EvaluationParser:
    benchmark = benchmark.lower()
    parsers = {
        "gsm8k": EvaluationParserGSM8K,
        "drop": EvaluationParserDrop,
        "triviaqa": EvaluationParserTriviaqa
    }
    parser = parsers.get(benchmark)

    if parser is None:
        raise ValueError(f"Unsupported benchmark: {benchmark}")

    return parser()


def _evaluate(model: OllamaModel, benchmark: str, num_fewshot: int=0, limit: int=5) -> Dict:
    model_args = {
        "model": model.name,
        "base_url": f"{ngrok_baseurl.rstrip('/')}/v1/chat/completions",
        "num_concurrent": 1,
        "header": auth_header,
        "verbose": True,
        "max_gen_toks": 2048,
    }

    return lm_eval.simple_evaluate(
        model="local-chat-completions",
        model_args=model_args,
        tasks=[benchmark],
        num_fewshot=num_fewshot,
        limit=limit,
        log_samples=True,
        apply_chat_template=True,
    )


def _save_results(model: OllamaModel, raw_result: Dict, evaluation: Dict, samples: Dict, output_dir: str="evaluations"):
    model_name = model.name 
    model_name = model_name.replace(":", "_").replace("/", "_")
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    output_path = Path(output_dir) / model_name / timestamp
    output_path.mkdir(parents=True, exist_ok=True)

    with open(output_path / "raw.json", "w", encoding="utf-8") as file:
        json.dump(
            raw_result,
            file,
            indent=4,
            ensure_ascii=False,
            default=str,
        )

    with open(output_path / "evaluation.json", "w", encoding="utf-8") as file:
        json.dump(
            evaluation,
            file,
            indent=4,
            ensure_ascii=False,
            default=str,
        )

    with open(output_path / "samples.json", "w", encoding="utf-8") as file:
        json.dump(
            samples,
            file,
            indent=4,
            ensure_ascii=False,
            default=str,
        )


def run_evaluation(model: OllamaModel, benchmark: str, num_fewshot: int=0, limit: int=5):
    start = perf_counter()
    raw_result = _evaluate(model, benchmark, num_fewshot, limit)
    runtime = perf_counter() - start

    eval_parser = _get_parser(benchmark.lower())
    evaluation, samples = eval_parser.parse(model, raw_result, runtime)

    _save_results(model, raw_result, evaluation, samples)


def list_benchmarks() -> List[str]:
    return BENCHMARKS
