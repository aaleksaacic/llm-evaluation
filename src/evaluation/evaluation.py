from typing import List, Dict
from .models import OllamaModel
from .config import auth_header, ngrok_baseurl
from src.evaluation.parser import create_parser
import lm_eval
from time import perf_counter
import json 
from pathlib import Path


BENCHMARKS = ["drop", "triviaqa", "coqa"]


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


def _strip_headers(data):
    if isinstance(data, dict):
        return {k: _strip_headers(v) for k, v in data.items() if k != "header"}
    if isinstance(data, list):
        return [_strip_headers(v) for v in data]
    return data


def _save_results(model: OllamaModel, raw_result: Dict, evaluation: Dict, samples: Dict, benchmark: str, output_dir: str="evaluations"):
    model_name = model.name 
    model_name = model_name.replace(":", "_").replace("/", "_")

    output_path = Path(output_dir) / model_name / benchmark
    output_path.mkdir(parents=True, exist_ok=True)

    with open(output_path / "raw.json", "w", encoding="utf-8") as file:
        json.dump(
            _strip_headers(raw_result),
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

    eval_parser = create_parser(benchmark.lower())
    evaluation, samples = eval_parser.parse(model, raw_result, runtime)

    _save_results(model, raw_result, evaluation, samples, benchmark)


def list_benchmarks() -> List[str]:
    return BENCHMARKS
