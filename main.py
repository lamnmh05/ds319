"""Prompt builders and evaluation helpers for NLI prompting strategies.

The module is centered on the MultiNLI-style format used in the lab notebooks:
each example has ``premise``, ``hypothesis``, and ``label``.
"""

from __future__ import annotations

import argparse
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Sequence

LABELS: tuple[str, ...] = ("entailment", "contradiction", "neutral")
LABEL_TO_INDEX = {label: index for index, label in enumerate(LABELS)}
INDEX_TO_LABEL = {index: label for label, index in LABEL_TO_INDEX.items()}

try:
    from sklearn.metrics import accuracy_score as _accuracy_score
    from sklearn.metrics import f1_score as _f1_score
except ImportError:  # pragma: no cover - fallback for minimal environments
    _accuracy_score = None
    _f1_score = None


@dataclass(frozen=True)
class NLIExample:
    premise: str
    hypothesis: str
    label: str | int | None = None
    reasoning: str | None = None


@dataclass
class PredictionResult:
    label: str
    raw_text: str
    prompt: str
    usage: dict[str, int] | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_record(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "raw_text": self.raw_text,
            "prompt": self.prompt,
            "usage": self.usage,
            "extra": self.extra,
        }


@dataclass
class EvaluationResult:
    strategy: str
    accuracy: float
    macro_f1: float
    n_samples: int
    correct_predictions: int
    total_prompt_tokens: int
    total_completion_tokens: int
    total_tokens: int
    average_prompt_tokens: float
    average_completion_tokens: float
    average_total_tokens: float
    tokens_per_accuracy: float
    tokens_per_correct: float

    def to_record(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy,
            "accuracy": self.accuracy,
            "macro_f1": self.macro_f1,
            "n_samples": self.n_samples,
            "correct_predictions": self.correct_predictions,
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_completion_tokens": self.total_completion_tokens,
            "total_tokens": self.total_tokens,
            "average_prompt_tokens": self.average_prompt_tokens,
            "average_completion_tokens": self.average_completion_tokens,
            "average_total_tokens": self.average_total_tokens,
            "tokens_per_accuracy": self.tokens_per_accuracy,
            "tokens_per_correct": self.tokens_per_correct,
        }


@dataclass
class ExemplarStore:
    examples: list[Any]
    texts: list[str]
    embeddings: Any = field(repr=False, compare=False)
    encoder: Any = field(repr=False, compare=False)
    model_name: str = "all-MiniLM-L6-v2"


def _get_value(example: Any, key: str, default: Any = None) -> Any:
    if isinstance(example, dict):
        return example.get(key, default)
    return getattr(example, key, default)


def _clean_text(value: Any) -> str:
    return str(value).replace("\r\n", "\n").strip()


def normalize_label(value: Any, label_names: Sequence[str] = LABELS) -> str:
    if value is None:
        return "unknown"

    if isinstance(value, PredictionResult):
        return normalize_label(value.label, label_names=label_names)

    if isinstance(value, int):
        return INDEX_TO_LABEL.get(value, "unknown")

    if isinstance(value, dict):
        for key in ("pred", "label", "answer", "output", "text"):
            if key in value:
                return normalize_label(value[key], label_names=label_names)
        return "unknown"

    text = _clean_text(value).lower()
    if not text:
        return "unknown"

    match = re.search(r"\b(entailment|contradiction|neutral)\b", text, flags=re.IGNORECASE)
    if match:
        return match.group(1).lower()

    first_word = re.sub(r"[^a-z]+$", "", text.split()[0])
    if first_word.startswith("enta") or "entail" in text:
        return "entailment"
    if first_word.startswith("contra") or "contradict" in text:
        return "contradiction"
    if first_word.startswith("neut") or "neutral" in text:
        return "neutral"

    return "unknown"


def majority_vote(labels: Sequence[str]) -> str:
    known = [label for label in labels if label in LABEL_TO_INDEX]
    if known:
        return Counter(known).most_common(1)[0][0]

    non_unknown = [label for label in labels if label and label != "unknown"]
    if non_unknown:
        return Counter(non_unknown).most_common(1)[0][0]

    return "unknown"


def usage_to_dict(usage: Any | None) -> dict[str, int] | None:
    if usage is None:
        return None

    if isinstance(usage, dict):
        prompt_tokens = usage.get("prompt_tokens")
        completion_tokens = usage.get("completion_tokens")
        total_tokens = usage.get("total_tokens")
    else:
        prompt_tokens = getattr(usage, "prompt_tokens", None)
        completion_tokens = getattr(usage, "completion_tokens", None)
        total_tokens = getattr(usage, "total_tokens", None)

    result: dict[str, int] = {}
    if prompt_tokens is not None:
        result["prompt_tokens"] = int(prompt_tokens)
    if completion_tokens is not None:
        result["completion_tokens"] = int(completion_tokens)
    if total_tokens is not None:
        result["total_tokens"] = int(total_tokens)
    if "total_tokens" not in result and ("prompt_tokens" in result or "completion_tokens" in result):
        result["total_tokens"] = int(result.get("prompt_tokens", 0) + result.get("completion_tokens", 0))

    return result or None


def aggregate_usage(usages: Iterable[Any | None]) -> dict[str, int]:
    summary = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "n_calls": 0}
    for usage in usages:
        normalized = usage_to_dict(usage)
        if not normalized:
            continue
        summary["prompt_tokens"] += normalized.get("prompt_tokens", 0)
        summary["completion_tokens"] += normalized.get("completion_tokens", 0)
        summary["total_tokens"] += normalized.get("total_tokens", 0)
        summary["n_calls"] += 1
    return summary


def _manual_accuracy(y_true: Sequence[str], y_pred: Sequence[str]) -> float:
    if not y_true:
        return 0.0
    correct = sum(1 for truth, pred in zip(y_true, y_pred) if truth == pred)
    return correct / len(y_true)


def _manual_macro_f1(y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str]) -> float:
    if not y_true:
        return 0.0

    scores: list[float] = []
    for label in labels:
        tp = sum(1 for truth, pred in zip(y_true, y_pred) if truth == label and pred == label)
        fp = sum(1 for truth, pred in zip(y_true, y_pred) if truth != label and pred == label)
        fn = sum(1 for truth, pred in zip(y_true, y_pred) if truth == label and pred != label)

        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        scores.append(f1)

    return sum(scores) / len(scores) if scores else 0.0


def compute_classification_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Sequence[str] = LABELS,
) -> dict[str, float]:
    if _accuracy_score is not None and _f1_score is not None:
        return {
            "accuracy": float(_accuracy_score(y_true, y_pred)),
            "macro_f1": float(_f1_score(y_true, y_pred, labels=list(labels), average="macro", zero_division=0)),
        }

    return {
        "accuracy": _manual_accuracy(y_true, y_pred),
        "macro_f1": _manual_macro_f1(y_true, y_pred, labels),
    }


def _safe_ratio(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return math.inf if numerator else 0.0
    return numerator / denominator


def format_nli_example(example: Any, include_reasoning: bool = False, label: Any | None = None) -> str:
    if isinstance(example, str):
        return example.strip()

    premise = _clean_text(_get_value(example, "premise", ""))
    hypothesis = _clean_text(_get_value(example, "hypothesis", ""))
    lines = [f"Premise: {premise}", f"Hypothesis: {hypothesis}"]

    if include_reasoning:
        reasoning = _get_value(example, "reasoning", None) or _get_value(example, "rationale", None) or _get_value(example, "explanation", None)
        if reasoning:
            lines.append(f"Reasoning: {_clean_text(reasoning)}")

    chosen_label = label if label is not None else _get_value(example, "label", None)
    if chosen_label is not None:
        lines.append(f"Answer: {normalize_label(chosen_label)}")

    return "\n".join(lines)


def build_zero_shot_prompt(
    premise: str,
    hypothesis: str,
    label_names: Sequence[str] = LABELS,
) -> str:
    label_list = ", ".join(label_names)
    return (
        "You are a precise NLI classifier.\n"
        f"Choose exactly one label from: {label_list}.\n"
        "Do not explain. Return only the label in lowercase.\n\n"
        f"Premise: {premise}\n"
        f"Hypothesis: {hypothesis}\n"
        "Answer:"
    )


def build_few_shot_prompt(
    premise: str,
    hypothesis: str,
    exemplars: Sequence[Any],
    label_names: Sequence[str] = LABELS,
    include_reasoning: bool = False,
) -> str:
    label_list = ", ".join(label_names)
    header = [
        "You are a precise NLI classifier.",
        f"Choose exactly one label from: {label_list}.",
        "Follow the examples and return only the label in lowercase.",
    ]

    rendered_examples = [format_nli_example(example, include_reasoning=include_reasoning) for example in exemplars]
    rendered_examples = [block for block in rendered_examples if block.strip()]
    example_block = "\n\n".join(rendered_examples)

    query_block = f"Premise: {premise}\nHypothesis: {hypothesis}\nAnswer:"
    parts = header[:]
    if example_block:
        parts.extend(["", example_block, ""])
    parts.append(query_block)
    return "\n".join(parts)


def build_cot_prompt(
    premise: str,
    hypothesis: str,
    label_names: Sequence[str] = LABELS,
) -> str:
    label_list = ", ".join(label_names)
    return (
        "You are a careful NLI classifier.\n"
        "Think step by step, but keep the reasoning concise.\n"
        f"Valid labels: {label_list}.\n"
        "After the reasoning, write a final line exactly in the form 'Answer: <label>'.\n\n"
        f"Premise: {premise}\n"
        f"Hypothesis: {hypothesis}\n"
    )


def build_self_consistency_prompt(
    premise: str,
    hypothesis: str,
    label_names: Sequence[str] = LABELS,
) -> str:
    label_list = ", ".join(label_names)
    return (
        "You are a careful NLI classifier.\n"
        "Produce one reasoning path only. Different calls should be allowed to vary in the path.\n"
        f"Valid labels: {label_list}.\n"
        "Finish with 'Answer: <label>'.\n\n"
        f"Premise: {premise}\n"
        f"Hypothesis: {hypothesis}\n"
    )


def build_tot_brainstorm_prompt(
    premise: str,
    hypothesis: str,
    branch_count: int = 3,
    label_names: Sequence[str] = LABELS,
) -> str:
    label_list = ", ".join(label_names)
    return (
        "You are a Tree-of-Thought NLI solver.\n"
        f"Generate {branch_count} distinct reasoning branches.\n"
        "For each branch, output:\n"
        "Branch <n>:\n"
        "Reasoning: <short reasoning>\n"
        "Tentative label: <one label>\n\n"
        f"Valid labels: {label_list}.\n\n"
        f"Premise: {premise}\n"
        f"Hypothesis: {hypothesis}\n"
        "Branches:"
    )


def build_tot_score_prompt(
    premise: str,
    hypothesis: str,
    branches_text: str,
    label_names: Sequence[str] = LABELS,
) -> str:
    label_list = ", ".join(label_names)
    return (
        "You are a strict judge for NLI reasoning branches.\n"
        f"Valid labels: {label_list}.\n"
        "Score each branch from 1 to 10 based on how well it supports the correct label.\n"
        "Return exactly:\n"
        "Best branch: <number>\n"
        "Final label: <label>\n"
        "Short reason: <one sentence>\n\n"
        f"Premise: {premise}\n"
        f"Hypothesis: {hypothesis}\n\n"
        f"Candidate branches:\n{branches_text}\n"
    )


def build_tot_final_prompt(
    premise: str,
    hypothesis: str,
    winning_branch: str,
    label_names: Sequence[str] = LABELS,
) -> str:
    label_list = ", ".join(label_names)
    return (
        "You are finalizing a Tree-of-Thought answer for NLI.\n"
        f"Valid labels: {label_list}.\n"
        "Use the winning branch to produce the final answer only.\n\n"
        f"Premise: {premise}\n"
        f"Hypothesis: {hypothesis}\n\n"
        f"Winning branch:\n{winning_branch}\n\n"
        "Answer:"
    )


def create_openai_client(api_key: str | None = None) -> Any:
    from openai import OpenAI

    return OpenAI(api_key=api_key) if api_key else OpenAI()


def call_chat_completion(
    client: Any,
    prompt: str,
    *,
    model: str = "gpt-4o-mini",
    temperature: float = 0.0,
    max_tokens: int = 64,
    n: int = 1,
    system_prompt: str | None = None,
) -> Any:
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})
    return client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        n=n,
    )


def _response_text(response: Any, choice_index: int = 0) -> str:
    choices = getattr(response, "choices", None) or []
    if not choices:
        return ""
    choice = choices[min(choice_index, len(choices) - 1)]
    message = getattr(choice, "message", None)
    content = getattr(message, "content", None)
    return _clean_text(content or "")


def _response_texts(response: Any) -> list[str]:
    choices = getattr(response, "choices", None) or []
    texts = []
    for choice in choices:
        message = getattr(choice, "message", None)
        texts.append(_clean_text(getattr(message, "content", "") or ""))
    return texts


def _coerce_prediction_result(result: Any, prompt: str = "") -> PredictionResult:
    if isinstance(result, PredictionResult):
        return result

    if isinstance(result, dict):
        label = normalize_label(result.get("pred", result.get("label", result.get("answer", result.get("output", "unknown")))))
        raw_text = _clean_text(result.get("raw_text", result.get("text", label)))
        usage = usage_to_dict(result.get("usage"))
        extra = {key: value for key, value in result.items() if key not in {"pred", "label", "answer", "output", "raw_text", "text", "usage"}}
        return PredictionResult(label=label, raw_text=raw_text, prompt=prompt, usage=usage, extra=extra)

    if isinstance(result, tuple):
        label = normalize_label(result[0] if len(result) > 0 else "unknown")
        usage = usage_to_dict(result[1] if len(result) > 1 else None)
        raw_text = _clean_text(result[2] if len(result) > 2 else result[0] if len(result) > 0 else label)
        extra = result[3] if len(result) > 3 and isinstance(result[3], dict) else {}
        return PredictionResult(label=label, raw_text=raw_text, prompt=prompt, usage=usage, extra=extra)

    if isinstance(result, str):
        return PredictionResult(label=normalize_label(result), raw_text=result, prompt=prompt)

    raise TypeError(f"Unsupported prediction result type: {type(result)!r}")


def _make_llm_prediction(
    client: Any,
    prompt: str,
    *,
    model: str,
    temperature: float,
    max_tokens: int,
    n: int = 1,
    system_prompt: str | None = None,
) -> tuple[str, dict[str, int] | None, Any]:
    response = call_chat_completion(
        client,
        prompt,
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        n=n,
        system_prompt=system_prompt,
    )
    return _response_text(response), usage_to_dict(getattr(response, "usage", None)), response


def make_zero_shot_predictor(
    client: Any,
    *,
    model: str = "gpt-4o-mini",
    temperature: float = 0.0,
    max_tokens: int = 8,
    label_names: Sequence[str] = LABELS,
) -> Callable[[str, str], PredictionResult]:
    def predict(premise: str, hypothesis: str) -> PredictionResult:
        prompt = build_zero_shot_prompt(premise, hypothesis, label_names=label_names)
        raw_text, usage, _ = _make_llm_prediction(
            client,
            prompt,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return PredictionResult(label=normalize_label(raw_text), raw_text=raw_text, prompt=prompt, usage=usage, extra={"strategy": "zero_shot"})

    return predict


def make_few_shot_predictor(
    client: Any,
    exemplars: Sequence[Any],
    *,
    model: str = "gpt-4o-mini",
    temperature: float = 0.0,
    max_tokens: int = 8,
    label_names: Sequence[str] = LABELS,
    include_reasoning: bool = False,
) -> Callable[[str, str], PredictionResult]:
    exemplar_list = list(exemplars)

    def predict(premise: str, hypothesis: str) -> PredictionResult:
        prompt = build_few_shot_prompt(
            premise,
            hypothesis,
            exemplar_list,
            label_names=label_names,
            include_reasoning=include_reasoning,
        )
        raw_text, usage, _ = _make_llm_prediction(
            client,
            prompt,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return PredictionResult(label=normalize_label(raw_text), raw_text=raw_text, prompt=prompt, usage=usage, extra={"strategy": "few_shot"})

    return predict


def build_exemplar_store(
    exemplars: Sequence[Any],
    *,
    model_name: str = "all-MiniLM-L6-v2",
    text_fn: Callable[[Any], str] = format_nli_example,
) -> ExemplarStore:
    from sentence_transformers import SentenceTransformer

    examples = list(exemplars)
    texts = [text_fn(example) for example in examples]
    encoder = SentenceTransformer(model_name)
    embeddings = encoder.encode(texts, convert_to_tensor=True, normalize_embeddings=True)
    return ExemplarStore(examples=examples, texts=texts, embeddings=embeddings, encoder=encoder, model_name=model_name)


def select_exemplars(
    premise: str,
    hypothesis: str,
    store: ExemplarStore,
    k: int = 3,
) -> list[Any]:
    from sentence_transformers import util

    if not store.examples:
        return []

    query_text = f"Premise: {premise}\nHypothesis: {hypothesis}"
    query_embedding = store.encoder.encode(query_text, convert_to_tensor=True, normalize_embeddings=True)
    similarity = util.cos_sim(query_embedding, store.embeddings)[0]
    top_k = similarity.topk(min(k, len(store.examples)))
    return [store.examples[index] for index in top_k.indices.tolist()]


def build_dynamic_few_shot_prompt(
    premise: str,
    hypothesis: str,
    store: ExemplarStore,
    *,
    k: int = 3,
    label_names: Sequence[str] = LABELS,
    include_reasoning: bool = False,
) -> str:
    selected_exemplars = select_exemplars(premise, hypothesis, store, k=k)
    return build_few_shot_prompt(
        premise,
        hypothesis,
        selected_exemplars,
        label_names=label_names,
        include_reasoning=include_reasoning,
    )


def make_dynamic_few_shot_predictor(
    client: Any,
    store: ExemplarStore,
    *,
    model: str = "gpt-4o-mini",
    temperature: float = 0.0,
    max_tokens: int = 8,
    k: int = 3,
    label_names: Sequence[str] = LABELS,
    include_reasoning: bool = False,
) -> Callable[[str, str], PredictionResult]:
    def predict(premise: str, hypothesis: str) -> PredictionResult:
        prompt = build_dynamic_few_shot_prompt(
            premise,
            hypothesis,
            store,
            k=k,
            label_names=label_names,
            include_reasoning=include_reasoning,
        )
        raw_text, usage, _ = _make_llm_prediction(
            client,
            prompt,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return PredictionResult(label=normalize_label(raw_text), raw_text=raw_text, prompt=prompt, usage=usage, extra={"strategy": "dynamic_few_shot", "k": k})

    return predict


def make_cot_predictor(
    client: Any,
    *,
    model: str = "gpt-4o-mini",
    temperature: float = 0.2,
    max_tokens: int = 256,
    label_names: Sequence[str] = LABELS,
) -> Callable[[str, str], PredictionResult]:
    def predict(premise: str, hypothesis: str) -> PredictionResult:
        prompt = build_cot_prompt(premise, hypothesis, label_names=label_names)
        raw_text, usage, _ = _make_llm_prediction(
            client,
            prompt,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return PredictionResult(label=normalize_label(raw_text), raw_text=raw_text, prompt=prompt, usage=usage, extra={"strategy": "cot"})

    return predict


def make_self_consistency_predictor(
    client: Any,
    *,
    model: str = "gpt-4o-mini",
    samples: int = 5,
    temperature: float = 0.7,
    max_tokens: int = 256,
    label_names: Sequence[str] = LABELS,
) -> Callable[[str, str], PredictionResult]:
    def predict(premise: str, hypothesis: str) -> PredictionResult:
        prompt = build_self_consistency_prompt(premise, hypothesis, label_names=label_names)
        response = call_chat_completion(
            client,
            prompt,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            n=samples,
        )
        texts = _response_texts(response)
        labels = [normalize_label(text) for text in texts]
        voted_label = majority_vote(labels)
        usage = usage_to_dict(getattr(response, "usage", None))
        extra = {"strategy": "self_consistency", "votes": dict(Counter(labels)), "sample_count": samples}
        return PredictionResult(label=voted_label, raw_text="\n\n".join(texts), prompt=prompt, usage=usage, extra=extra)

    return predict


def make_tot_predictor(
    client: Any,
    *,
    model: str = "gpt-4o-mini",
    branch_count: int = 3,
    branch_temperature: float = 0.7,
    judge_temperature: float = 0.0,
    branch_max_tokens: int = 256,
    judge_max_tokens: int = 128,
    label_names: Sequence[str] = LABELS,
) -> Callable[[str, str], PredictionResult]:
    def predict(premise: str, hypothesis: str) -> PredictionResult:
        brainstorm_prompt = build_tot_brainstorm_prompt(
            premise,
            hypothesis,
            branch_count=branch_count,
            label_names=label_names,
        )
        brainstorm_text, brainstorm_usage, brainstorm_response = _make_llm_prediction(
            client,
            brainstorm_prompt,
            model=model,
            temperature=branch_temperature,
            max_tokens=branch_max_tokens,
        )

        score_prompt = build_tot_score_prompt(
            premise,
            hypothesis,
            branches_text=brainstorm_text,
            label_names=label_names,
        )
        score_text, score_usage, score_response = _make_llm_prediction(
            client,
            score_prompt,
            model=model,
            temperature=judge_temperature,
            max_tokens=judge_max_tokens,
        )

        label = normalize_label(score_text)
        if label == "unknown":
            label = normalize_label(brainstorm_text)

        usage = aggregate_usage([brainstorm_usage, score_usage])
        extra = {
            "strategy": "tot",
            "branch_count": branch_count,
            "brainstorm": brainstorm_text,
            "score_text": score_text,
            "brainstorm_response": brainstorm_response,
            "score_response": score_response,
        }
        return PredictionResult(label=label, raw_text=score_text, prompt=score_prompt, usage=usage, extra=extra)

    return predict


def evaluate_strategy(
    dataset: Iterable[Any],
    predictor: Callable[[str, str], Any],
    *,
    strategy_name: str,
    label_names: Sequence[str] = LABELS,
    premise_key: str = "premise",
    hypothesis_key: str = "hypothesis",
    label_key: str = "label",
    limit: int | None = None,
) -> EvaluationResult:
    examples = list(dataset)
    if limit is not None:
        examples = examples[:limit]

    y_true: list[str] = []
    y_pred: list[str] = []
    usages: list[Any | None] = []

    for example in examples:
        premise = _clean_text(_get_value(example, premise_key, ""))
        hypothesis = _clean_text(_get_value(example, hypothesis_key, ""))
        true_label = normalize_label(_get_value(example, label_key, None))

        result = _coerce_prediction_result(predictor(premise, hypothesis))
        predicted_label = normalize_label(result.label)

        y_true.append(true_label)
        y_pred.append(predicted_label)
        usages.append(result.usage)

    metrics = compute_classification_metrics(y_true, y_pred, labels=label_names)
    usage_summary = aggregate_usage(usages)
    n_samples = len(y_true)
    correct_predictions = sum(1 for truth, pred in zip(y_true, y_pred) if truth == pred)

    average_prompt_tokens = usage_summary["prompt_tokens"] / n_samples if n_samples else 0.0
    average_completion_tokens = usage_summary["completion_tokens"] / n_samples if n_samples else 0.0
    average_total_tokens = usage_summary["total_tokens"] / n_samples if n_samples else 0.0
    tokens_per_accuracy = _safe_ratio(average_total_tokens, metrics["accuracy"])
    tokens_per_correct = _safe_ratio(usage_summary["total_tokens"], correct_predictions)

    return EvaluationResult(
        strategy=strategy_name,
        accuracy=metrics["accuracy"],
        macro_f1=metrics["macro_f1"],
        n_samples=n_samples,
        correct_predictions=correct_predictions,
        total_prompt_tokens=usage_summary["prompt_tokens"],
        total_completion_tokens=usage_summary["completion_tokens"],
        total_tokens=usage_summary["total_tokens"],
        average_prompt_tokens=average_prompt_tokens,
        average_completion_tokens=average_completion_tokens,
        average_total_tokens=average_total_tokens,
        tokens_per_accuracy=tokens_per_accuracy,
        tokens_per_correct=tokens_per_correct,
    )


def evaluate_strategies(
    dataset: Iterable[Any],
    strategies: dict[str, Callable[[str, str], Any]],
    *,
    label_names: Sequence[str] = LABELS,
    premise_key: str = "premise",
    hypothesis_key: str = "hypothesis",
    label_key: str = "label",
    limit: int | None = None,
) -> list[EvaluationResult]:
    return [
        evaluate_strategy(
            dataset,
            predictor,
            strategy_name=name,
            label_names=label_names,
            premise_key=premise_key,
            hypothesis_key=hypothesis_key,
            label_key=label_key,
            limit=limit,
        )
        for name, predictor in strategies.items()
    ]


def build_default_nli_strategy_suite(
    client: Any,
    few_shot_examples: Sequence[Any] | None = None,
    exemplar_store: ExemplarStore | None = None,
    *,
    model: str = "gpt-4o-mini",
) -> dict[str, Callable[[str, str], PredictionResult]]:
    strategies: dict[str, Callable[[str, str], PredictionResult]] = {
        "zero_shot": make_zero_shot_predictor(client, model=model),
        "cot": make_cot_predictor(client, model=model),
        "self_consistency": make_self_consistency_predictor(client, model=model),
        "tot": make_tot_predictor(client, model=model),
    }

    if few_shot_examples is not None:
        strategies["few_shot"] = make_few_shot_predictor(client, few_shot_examples, model=model)

    if exemplar_store is not None:
        strategies["dynamic_few_shot"] = make_dynamic_few_shot_predictor(client, exemplar_store, model=model)

    return strategies


def _example_usage() -> None:
    premise = "A man is playing a guitar on a stage."
    hypothesis = "Someone is performing music in public."

    print(build_zero_shot_prompt(premise, hypothesis))
    print()
    print(build_cot_prompt(premise, hypothesis))


def main() -> None:
    parser = argparse.ArgumentParser(description="Prompt builders and evaluation helpers for NLI.")
    parser.add_argument("--example", action="store_true", help="Print example zero-shot and CoT prompts.")
    args = parser.parse_args()

    if args.example:
        _example_usage()
        return

    print("Import this module to use the prompt builders, exemplar selector, and evaluation helpers.")
    print("Run with --example to print sample prompts.")


if __name__ == "__main__":
    main()
