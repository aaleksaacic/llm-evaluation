from typing import Dict, Tuple
from src.evaluation.models import OllamaModel
from abc import ABC, abstractmethod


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
                "doc_hash": sample.get("doc_hash", ""),
                "prompt_hash": sample.get("prompt_hash", ""),
                "target_hash": sample.get("target_hash", ""),
            })

        return {"samples": output}

    def parse(self, model: OllamaModel, raw_result: Dict, runtime: float) -> Tuple[Dict, Dict]:
        results = raw_result["results"][self.benchmark]

        configs = raw_result.get("configs", {}).get(self.benchmark, {})
        sample_counts = raw_result.get("n-samples", {}).get(self.benchmark, {})

        num_samples = results.get("sample_len", 0)

        original_samples = sample_counts.get("original", 0)
        effective_samples = sample_counts.get("effective", num_samples)

        evaluation = {
            "model": model.to_json(),
            "benchmark": self.benchmark,
            "benchmark_version": raw_result.get("versions", {}).get(self.benchmark),
            "num_fewshot": configs.get("num_fewshot", 0),
            "original_samples": original_samples,
            "effective_samples": effective_samples,
            "samples": num_samples,
            "runtime": runtime,
            "time_per_sample": runtime / num_samples if num_samples else 0,
            "em": results.get("em,none", 0),
            "em_stderr": results.get("em_stderr,none", 0),
            "f1": results.get("f1,none", 0),
            "f1_stderr": results.get("f1_stderr,none", 0),
        }

        parsed_samples = self.parse_samples(raw_result.get("samples", {}))

        return evaluation, parsed_samples


class EvaluationParserTriviaQA(EvaluationParser):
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
                "question_source": doc.get("question_source", ""),

                "answer": answer.get("value", ""),
                "aliases": answer.get("aliases", []),
                "normalized_aliases": answer.get("normalized_aliases", []),
                "answer_type": answer.get("type", ""),

                "target": sample.get("target", []),
                "response": response,
                "filtered_response": filtered_response,
                "filter": sample.get("filter", ""),

                "exact_match": sample.get("exact_match", 0.0),

                "doc_hash": sample.get("doc_hash", ""),
                "prompt_hash": sample.get("prompt_hash", ""),
                "target_hash": sample.get("target_hash", ""),
            })

        return {"samples": output}

    def parse(self, model: OllamaModel, raw_result: Dict, runtime: float) -> Tuple[Dict, Dict]:
        results = raw_result["results"][self.benchmark]

        configs = raw_result.get("configs", {}).get(self.benchmark, {})
        sample_counts = raw_result.get("n-samples", {}).get(self.benchmark, {})

        num_samples = results.get("sample_len", 0)

        original_samples = sample_counts.get("original", 0)
        effective_samples = sample_counts.get("effective", num_samples)

        evaluation = {
            "model": model.to_json(),
            "benchmark": self.benchmark,
            "benchmark_version": raw_result.get("versions", {}).get(self.benchmark),

            "num_fewshot": configs.get("num_fewshot", 0),

            "original_samples": original_samples,
            "effective_samples": effective_samples,
            "samples": num_samples,

            "runtime": runtime,
            "time_per_sample": runtime / num_samples if num_samples else 0,

            "exact_match": results.get("exact_match,remove_whitespace", 0),
            "exact_match_stderr": results.get("exact_match_stderr,remove_whitespace", 0),
        }

        parsed_samples = self.parse_samples(raw_result.get("samples", {}))

        return evaluation, parsed_samples


class EvaluationParserCoQA(EvaluationParser):
    def __init__(self, benchmark="coqa"):
        super().__init__(benchmark)

    def parse_samples(self, samples: Dict) -> Dict:
        output = []

        for sample in samples.get(self.benchmark, []):
            doc = sample.get("doc", {})
            questions = doc.get("questions", {}).get("input_text", [])
            answers = doc.get("answers", {}).get("input_text", [])

            idx = len(questions) - 1
            question = questions[idx] if questions else ""
            answer = answers[idx] if 0 <= idx < len(answers) else ""
            history = [
                {"question": q, "answer": a}
                for q, a in zip(questions[:idx], answers[:idx])
            ]

            responses = sample.get("resps", [])
            response = ""
            if responses and responses[0]:
                first = responses[0]
                response = first[0] if isinstance(first, list) else first

            filtered_responses = sample.get("filtered_resps", [])
            filtered_response = filtered_responses[0] if filtered_responses else ""

            output.append({
                "doc_id": sample.get("doc_id", -1),
                "question_id": doc.get("id", ""),
                "turn_id": idx + 1,
                "question": question,
                "question_source": doc.get("source", ""),
                "story": doc.get("story", ""),
                "history": history,

                "answer": answer,
                "aliases": sample.get("target", []),

                "target": sample.get("target", []),
                "response": response,
                "filtered_response": filtered_response,
                "filter": sample.get("filter", ""),

                "em": sample.get("em", 0.0),
                "f1": sample.get("f1", 0.0),

                "doc_hash": sample.get("doc_hash", ""),
                "prompt_hash": sample.get("prompt_hash", ""),
                "target_hash": sample.get("target_hash", ""),
            })

        return {"samples": output}

    def parse(self, model: OllamaModel, raw_result: Dict, runtime: float) -> Tuple[Dict, Dict]:
        results = raw_result.get("results", {}).get(self.benchmark, {})

        samples_info = raw_result.get("n-samples", {}).get(self.benchmark, {})
        sample_count = results.get("sample_len", 0)

        evaluation = {
            "model": model.to_json(),
            "benchmark": self.benchmark,
            "benchmark_version": raw_result.get("versions", {}).get(self.benchmark),
            "num_fewshot": raw_result.get("n-shot", {}).get(self.benchmark, 0),
            "samples": sample_count,
            "original_samples": samples_info.get("original", 0),
            "effective_samples": samples_info.get("effective", 0),
            "runtime": runtime,
            "time_per_sample": runtime / sample_count if sample_count else 0,
            "em": results.get("em,none"),
            "em_stderr": results.get("em_stderr,none"),
            "f1": results.get("f1,none"),
            "f1_stderr": results.get("f1_stderr,none")
        }

        parsed_samples = self.parse_samples(raw_result.get("samples", {}))

        return evaluation, parsed_samples


def create_parser(benchmark: str) -> EvaluationParser:
    benchmark = benchmark.lower()
    parsers = {
        "drop": EvaluationParserDrop,
        "triviaqa": EvaluationParserTriviaQA,
        "coqa": EvaluationParserCoQA,
    }
    parser = parsers.get(benchmark)

    if parser is None:
        raise ValueError(f"Unsupported benchmark: {benchmark}")

    return parser()
