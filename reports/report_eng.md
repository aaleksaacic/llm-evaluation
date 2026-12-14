# Evaluation of Large Language Models

[Verzija na srpskom](report_srb.md)

A comparison of four large language models on the DROP, CoQA and TriviaQA benchmarks using `lm-evaluation-harness`.

## Contents

1. [Introduction](#1-introduction)
2. [Benchmarks](#2-benchmarks)
3. [Evaluated models](#3-evaluated-models)
4. [Methodology](#4-methodology)
5. [Results](#5-results)
6. [Limitations](#6-limitations)
7. [Conclusion](#7-conclusion)

## 1. Introduction

The growing number of available large language models creates a need to compare them objectively. Model quality cannot be judged reliably from individual examples; standardized datasets and metrics are required.

The goal of this project is to evaluate and compare selected models. The evaluation was run with the `lm-evaluation-harness` library, and a Python application was developed to organize the experiment and to process and visualize the results.

## 2. Benchmarks

A benchmark is a standardized set of tasks with a predefined scoring method. All models receive the same questions and are scored by the same rules. Benchmarks are used to compare models, track progress, find weaknesses and choose a model for a specific application.

How a benchmark is created:

1. Define what is measured (e.g. mathematical reasoning, programming, factual accuracy).
2. Write and collect the tasks.
3. Set the correct solutions or criteria, and have other people review them to remove unclear or wrong questions.
4. Choose a metric that scores correctness.
5. Test several models to check that the benchmark is hard enough and separates stronger models from weaker ones.

### DROP

DROP (Discrete Reasoning Over Paragraphs) tests reading comprehension in English. Questions refer to Wikipedia passages, mostly American football game summaries and history texts. The answer often cannot be copied from the text: the model has to find several facts and perform operations such as addition, subtraction, counting, comparison or sorting.

### CoQA

CoQA (Conversational Question Answering) tests reading comprehension through a conversation. The questions are connected, so the model has to follow the previous turns. Answers are usually short.

### TriviaQA

TriviaQA tests reading comprehension and general knowledge. LLM evaluations often use it without context: the model receives no documents and answers from knowledge acquired during training.

### Metrics

| Metric | Description | Benchmarks |
|---|---|---|
| Exact Match (EM) | Share of answers that fully match the reference after normalization (TriviaQA also accepts aliases) | DROP, CoQA, TriviaQA |
| F1 | Also gives credit for partial token overlap | DROP, CoQA |
| Standard error | Estimate of the uncertainty of a score | DROP, CoQA, TriviaQA |

## 3. Evaluated models

| Model | Family | Format | Parameters | Quantization |
|---|---|---|---:|---|
| apriel:latest | llama | gguf | 14.4B | Q4_K_M |
| glm-4.7-flash:latest | glm4moelite | gguf | 29.9B | Q4_K_M |
| llama3:latest | llama | gguf | 8.0B | Q4_0 |
| qwen3.5:9b | qwen35 | gguf | 9.7B | Q4_K_M |

## 4. Methodology

Four models were evaluated on three benchmarks, 12 evaluations in total.

### Tools

- `lm-evaluation-harness` (`lm_eval.simple_evaluate`) for evaluation
- `local-chat-completions` interface to reach the models through a remote Chat Completions API
- Pandas for processing results
- Matplotlib and Seaborn for charts
- JSON for storing raw and processed results

### Parameters

| Parameter | Value |
|---|---|
| `limit` | 50 |
| `num_fewshot` | 5 (CoQA: 0) |
| `max_gen_toks` | 2048 |
| `num_concurrent` | 1 |
| `apply_chat_templates` | True |
| `log_samples` | True |

CoQA was run with `num_fewshot = 0` because a value of 5 triggers an error in the library.

### Processing and storing results

The raw JSON results are parsed into two files:

- `evaluation.json`: summary of each run (model and its properties, benchmark name and version, `num_fewshot`, number of tasks, total and average time, metrics)
- `samples.json`: individual tasks (identifier and input details, question and context, reference answer, model answer, metrics)

## 5. Results

### Summary table

| Model | Benchmark | Fewshot | Samples | Runtime | Time Per Sample | Exact Match | Stderr | F1 | Empty Responses |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| apriel:latest | coqa | 0 | 50 | 373.49 | 7.47 | 0.66 | 0.06 | 0.77 | 0 |
| apriel:latest | drop | 5 | 50 | 117.86 | 2.36 | 0.0 | 0.0 | 0.0 | 0 |
| apriel:latest | triviaqa | 5 | 50 | 51.37 | 1.03 | 0.34 | 0.07 | - | 0 |
| glm-4.7-flash:latest | coqa | 0 | 50 | 716.56 | 14.33 | 0.64 | 0.06 | 0.77 | 2 |
| glm-4.7-flash:latest | drop | 5 | 50 | 148.9 | 2.98 | 0.0 | 0.0 | 0.0 | 50 |
| glm-4.7-flash:latest | triviaqa | 5 | 50 | 110.3 | 2.21 | 0.0 | 0.0 | - | 50 |
| llama3:latest | coqa | 0 | 50 | 157.65 | 3.15 | 0.13 | 0.05 | 0.26 | 0 |
| llama3:latest | drop | 5 | 50 | 115.08 | 2.3 | 0.02 | 0.02 | 0.14 | 0 |
| llama3:latest | triviaqa | 5 | 50 | 51.29 | 1.03 | 0.54 | 0.07 | - | 0 |
| qwen3.5:9b | coqa | 0 | 50 | 539.39 | 10.79 | 0.52 | 0.07 | 0.59 | 16 |
| qwen3.5:9b | drop | 5 | 50 | 73.48 | 1.47 | 0.0 | 0.0 | 0.0 | 50 |
| qwen3.5:9b | triviaqa | 5 | 50 | 53.55 | 1.07 | 0.0 | 0.0 | - | 50 |

Runtime and Time Per Sample are in seconds. Stderr is the standard error of Exact Match. A "-" means the metric is not used.

### Empty responses

Only `glm-4.7-flash` and `qwen3.5:9b` returned empty responses. On DROP and TriviaQA both returned 50 empty responses out of 50. On CoQA `glm-4.7-flash` had 2 and `qwen3.5:9b` had 16. `apriel` and `llama3` had none.

The 0.00 scores of these two models on DROP and TriviaQA therefore do not reflect their actual knowledge. A possible cause is how the API returns answers from "thinking" models, or generation being cut off at a stop sequence; this should be checked in the raw logs.

![Empty responses by model and benchmark](../output/charts/empty_responses.png)

### Exact Match

On CoQA `apriel` is best (0.66), followed by `glm` (0.64) and `qwen` (0.52), while `llama3` is far weaker (0.13). On TriviaQA `llama3` (0.54) leads `apriel` (0.34). On DROP the scores are close to zero; only `llama3` reaches 0.02.

![Exact Match by model and benchmark](../output/charts/exactmatch.png)

### F1

On CoQA `apriel` and `glm` both score 0.77, `qwen` 0.59 and `llama3` 0.26. On DROP only `llama3` scores above zero (0.14). Its F1 there is much higher than its Exact Match, so some answers are partially correct. TriviaQA does not use F1.

![F1 score on DROP and CoQA](../output/charts/f1.png)

### Evaluation time

CoQA takes the longest: `glm` about 717 s, `qwen` 540 s, `apriel` 373 s, `llama3` 158 s. On DROP times range from about 73 s (`qwen`) to 149 s (`glm`). On TriviaQA three models need about 50 s and `glm` about 110 s.

A short runtime does not always mean a good model: `qwen` is the fastest on DROP but gave no answers there.

![Evaluation time by model and benchmark](../output/charts/time.png)

### Speed versus accuracy

![Time per sample versus Exact Match](../output/charts/exactmatch_time.png)

## 6. Limitations

- A sample of 50 examples per benchmark is small. Small differences, such as 0.66 and 0.64 on CoQA with a standard error of 0.06, do not show that one model is better.
- CoQA was run without in-context examples, so its conditions differ from the other two benchmarks.
- Empty responses prevent a comparison of all models on DROP and TriviaQA.

## 7. Conclusion

No model is best on every test. For CoQA the best choice is `apriel`: it has the highest Exact Match, shares the highest F1 and is faster than `glm` and `qwen`. On TriviaQA `llama3` is best, with an Exact Match of 0.54 and about 1 second per sample. On DROP no model produced a usable result.
