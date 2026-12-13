from __future__ import annotations

import argparse
import csv
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
from scipy.sparse import csr_matrix, vstack
from scipy.special import expit, logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction import FeatureHasher
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split

from extract_prices import (
    NONE,
    VERTICALS,
    Candidate,
    Dialogue,
    baseline,
    extract_candidates,
    metrics,
    read_dialogues,
    value_of,
)
from features import feature_rows

SEED = 2761
MODEL_NAMES = ("logistic", "trees", "stack", "ensemble", "pairwise")


@dataclass(frozen=True, slots=True)
class Dataset:
    dialogues: list[Dialogue]
    spans: list[str]
    candidates: list[Candidate]
    group: np.ndarray
    boundaries: np.ndarray
    sparse: csr_matrix
    dense: np.ndarray
    targets: np.ndarray
    strata: np.ndarray

    @classmethod
    def from_dialogues(cls, dialogues: list[Dialogue], *, contextual: bool = False) -> Dataset:
        spans, candidates, dense, targets, groups, counts = [], [], [], [], [], []

        def dictionaries():
            for index, dialogue in enumerate(dialogues):
                extracted = extract_candidates(dialogue)
                counts.append(len(extracted))
                for candidate, (numbers, words) in zip(
                    extracted, feature_rows(dialogue, extracted, contextual=contextual), strict=True
                ):
                    span = candidate.span(dialogue.messages[candidate.message].text)
                    candidates.append(candidate)
                    spans.append(span)
                    dense.append(numbers)
                    targets.append(dialogue.target != NONE and dialogue.target == span)
                    groups.append(index)
                    yield words

        hasher = FeatureHasher(
            n_features=2**19, alternate_sign=True, input_type="dict", dtype=np.float32
        )
        sparse = hasher.transform(dictionaries())
        strata = np.array([f"{d.vertical}:{d.target != NONE}" for d in dialogues])
        return cls(
            dialogues,
            spans,
            candidates,
            np.asarray(groups),
            np.r_[0, np.cumsum(counts)],
            sparse,
            np.asarray(dense, dtype=np.float32),
            np.asarray(targets, dtype=np.int8),
            strata,
        )

    def rows(self, dialogues: np.ndarray) -> np.ndarray:
        selected = np.zeros(len(self.dialogues), dtype=bool)
        selected[dialogues] = True
        return np.flatnonzero(selected[self.group])

    def bounds(self, index: int) -> tuple[int, int]:
        return int(self.boundaries[index]), int(self.boundaries[index + 1])


def report(name: str, scores: dict) -> None:
    print(name, json.dumps(scores, ensure_ascii=False, sort_keys=True), flush=True)


def logistic(dataset: Dataset, rows: np.ndarray, strength: float = 0.22) -> LogisticRegression:
    model = LogisticRegression(C=strength, solver="liblinear", max_iter=200, random_state=SEED)
    model.fit(dataset.sparse[rows], dataset.targets[rows])
    return model


def trees(
    features: np.ndarray, labels: np.ndarray, seed: int, stacked: bool = False
) -> HistGradientBoostingClassifier:
    model = HistGradientBoostingClassifier(
        max_iter=270 if stacked else 335,
        max_leaf_nodes=15 if stacked else 24,
        min_samples_leaf=32 if stacked else 26,
        learning_rate=0.045,
        l2_regularization=4,
        early_stopping=False,
        random_state=seed,
    )
    return model.fit(features, labels)


def with_group_features(dataset: Dataset, probabilities: np.ndarray) -> np.ndarray:
    result = np.zeros((len(probabilities), 17), dtype=np.float32)
    for index, dialogue in enumerate(dataset.dialogues):
        first, last = dataset.bounds(index)
        if first == last or np.isnan(probabilities[first]):
            continue
        scores = probabilities[first:last]
        spans = dataset.spans[first:last]
        candidates = dataset.candidates[first:last]
        best: dict[str, float] = {}
        by_message: dict[int, float] = {}
        values = [value_of(span, dialogue.vertical) for span in spans]
        for span, candidate, score in zip(spans, candidates, scores, strict=True):
            best[span] = max(best.get(span, 0), score)
            by_message[candidate.message] = max(by_message.get(candidate.message, 0), score)
        ranked = sorted(best.items(), key=lambda item: -item[1])
        distinct = [score for _, score in ranked]
        best_value = max(values)
        for offset, (score, span, candidate, value) in enumerate(
            zip(scores, spans, candidates, values, strict=True)
        ):
            alternate = next((p for key, p in ranked if key != span), 0)
            result[first + offset] = [
                score,
                distinct[0],
                distinct[1] if len(distinct) > 1 else 0,
                score - alternate,
                score - best[span],
                score - by_message[candidate.message],
                len(best),
                sum(p > 0.5 for p in best.values()),
                sum(p > score for p in best.values()),
                sum(p > 0.2 for p in best.values()),
                np.mean(scores),
                np.std(scores),
                sum(p for key, p in best.items() if key != span),
                math.log1p(value) - math.log1p(best_value),
                max((p for p, v in zip(scores, values, strict=True) if v > value), default=0),
                max((p for p, v in zip(scores, values, strict=True) if v < value), default=0),
                max(
                    (
                        p
                        for p, c in zip(scores, candidates, strict=True)
                        if (c.message, c.outer_start) != (candidate.message, candidate.outer_start)
                    ),
                    default=0,
                ),
            ]
    return np.column_stack((dataset.dense, result))


def fit_pairwise(dataset: Dataset, indices: np.ndarray) -> LogisticRegression:
    positive_rows, negative_rows, weights = [], [], []
    for index in indices:
        first, last = dataset.bounds(index)
        rows = np.arange(first, last)
        positive = rows[dataset.targets[rows] == 1]
        negative = rows[dataset.targets[rows] == 0]
        if not len(positive) or not len(negative):
            continue
        pair_count = len(positive) * len(negative)
        positive_rows.extend(np.repeat(positive, len(negative)))
        negative_rows.extend(np.tile(negative, len(positive)))
        weights.extend([1 / pair_count**0.5] * pair_count)
    differences = dataset.sparse[positive_rows] - dataset.sparse[negative_rows]
    labels = np.r_[np.ones(len(weights)), np.zeros(len(weights))]
    model = LogisticRegression(
        C=0.065, solver="liblinear", fit_intercept=False, max_iter=200, random_state=SEED
    )
    return model.fit(
        vstack((differences, -differences), format="csr"), labels, sample_weight=weights * 2
    )


def rerank(dataset: Dataset, probabilities: np.ndarray, ranking: np.ndarray) -> np.ndarray:
    logits = logit(np.clip(probabilities, 1e-6, 1 - 1e-6))
    for index in range(len(dataset.dialogues)):
        first, last = dataset.bounds(index)
        if last - first < 2:
            continue
        values = ranking[first:last]
        eligible = probabilities[first:last] >= max(0.04, 0.25 * probabilities[first:last].max())
        if eligible.sum() < 2:
            continue
        adjustment = np.clip(values - values[eligible].mean(), -3, 3)
        logits[first:last] += 0.30 * adjustment
    return expit(logits)


@dataclass(frozen=True, slots=True)
class Models:
    linear: LogisticRegression
    tree: HistGradientBoostingClassifier
    stack: HistGradientBoostingClassifier
    ranker: LogisticRegression

    def score(self, dataset: Dataset) -> dict[str, np.ndarray]:
        linear = self.linear.predict_proba(dataset.sparse)[:, 1]
        direct = self.tree.predict_proba(dataset.dense)[:, 1]
        stack = self.stack.predict_proba(with_group_features(dataset, linear))[:, 1]
        ensemble = 0.70 * stack + 0.20 * direct + 0.10 * linear
        return {
            "logistic": linear,
            "trees": direct,
            "stack": stack,
            "ensemble": ensemble,
            "pairwise": rerank(dataset, ensemble, self.ranker.decision_function(dataset.sparse)),
        }


def fit(dataset: Dataset, indices: np.ndarray, folds: int) -> Models:
    rows = dataset.rows(indices)
    oof = np.full(len(dataset.targets), np.nan, dtype=np.float32)
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=SEED)
    for fit_index, predict_index in splitter.split(indices, dataset.strata[indices]):
        train_rows = dataset.rows(indices[fit_index])
        prediction_rows = dataset.rows(indices[predict_index])
        model = logistic(dataset, train_rows)
        oof[prediction_rows] = model.predict_proba(dataset.sparse[prediction_rows])[:, 1]
    stack = trees(with_group_features(dataset, oof)[rows], dataset.targets[rows], SEED, stacked=True)
    return Models(
        logistic(dataset, rows),
        trees(dataset.dense[rows], dataset.targets[rows], SEED),
        stack,
        fit_pairwise(dataset, indices),
    )


def best_spans(dataset: Dataset, scores: np.ndarray, indices: np.ndarray) -> list[tuple[str, float]]:
    best = []
    for index in indices:
        first, last = dataset.bounds(index)
        if first == last:
            best.append((NONE, -1.0))
            continue
        winner = first + int(np.argmax(scores[first:last]))
        best.append((dataset.spans[winner], float(scores[winner])))
    return best


def calibrate(dialogues: list[Dialogue], best: list[tuple[str, float]]) -> dict[str, float]:
    thresholds = {}
    for category in VERTICALS:
        order = sorted(
            (
                (score, span == d.target)
                for d, (span, score) in zip(dialogues, best, strict=True)
                if d.vertical == category and span != NONE
            ),
            reverse=True,
        )
        positives = sum(d.vertical == category and d.target != NONE for d in dialogues)
        true_positives, best_score, threshold = 0, 0.0, 1.01
        for index, (score, correct) in enumerate(order, start=1):
            true_positives += correct
            f1 = 2 * true_positives / (positives + index)
            if f1 > best_score and (index == len(order) or order[index][0] != score):
                best_score, threshold = f1, score
        thresholds[category] = threshold
    return thresholds


def choose(
    dialogues: list[Dialogue], best: list[tuple[str, float]], thresholds: dict[str, float]
) -> list[str]:
    return [
        span if score >= thresholds[d.vertical] else NONE
        for d, (span, score) in zip(dialogues, best, strict=True)
    ]


def save(output: Path, dialogues: list[Dialogue], predictions: list[str]) -> None:
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("chat_id", "target_price"))
        writer.writerows((d.chat_id, price) for d, price in zip(dialogues, predictions, strict=True))


def coverage(dataset: Dataset) -> dict[str, dict[str, int]]:
    output = {vertical: {"covered": 0, "positive": 0} for vertical in VERTICALS}
    for i, dialogue in enumerate(dataset.dialogues):
        count = output[dialogue.vertical]
        if dialogue.target != NONE:
            first, last = dataset.bounds(i)
            count["positive"] += 1
            count["covered"] += int(dataset.targets[first:last].any())
    return output


def run(args: argparse.Namespace) -> None:
    val_dialogues = read_dialogues(args.data, "val")
    test_dialogues = read_dialogues(args.data, "test") if args.output else []
    rule_predictions = [baseline(d, extract_candidates(d)) for d in val_dialogues]
    report("baseline", metrics(val_dialogues, rule_predictions))
    if args.baseline:
        if args.output:
            save(
                args.output, test_dialogues, [baseline(d, extract_candidates(d)) for d in test_dialogues]
            )
        return

    train = Dataset.from_dialogues(read_dialogues(args.data, "train"))
    val = Dataset.from_dialogues(val_dialogues)
    report("validation_candidate_coverage", coverage(val))
    train_indices = np.arange(len(train.dialogues))
    core_indices, calibration_indices = train_test_split(
        train_indices,
        test_size=0.22,
        random_state=SEED,
        stratify=train.strata,
    )
    calibration_dialogues = [train.dialogues[index] for index in calibration_indices]
    models = fit(train, core_indices, args.folds)
    calibration_scores = models.score(train)
    thresholds = {}
    for name in MODEL_NAMES:
        calibration_best = best_spans(train, calibration_scores[name], calibration_indices)
        thresholds[name] = calibrate(calibration_dialogues, calibration_best)
        report(
            f"calibration_{name}",
            metrics(
                calibration_dialogues, choose(calibration_dialogues, calibration_best, thresholds[name])
            ),
        )
    report("thresholds", thresholds)

    if args.no_refit:
        final_models = models
    else:
        final_models = fit(train, train_indices, args.folds)
    val_indices = np.arange(len(val_dialogues))
    val_scores = final_models.score(val)
    validation_predictions = {}
    validation_metrics = {}
    for name in MODEL_NAMES:
        predictions = choose(
            val_dialogues, best_spans(val, val_scores[name], val_indices), thresholds[name]
        )
        validation_predictions[name] = predictions
        validation_metrics[name] = metrics(val_dialogues, predictions)
        report(f"validation_{name}", validation_metrics[name])
    selected = args.model
    if selected == "auto":
        selected = max(MODEL_NAMES, key=lambda name: validation_metrics[name]["macro"])
    if args.validation_output:
        save(args.validation_output, val_dialogues, validation_predictions[selected])
    if args.output:
        test = Dataset.from_dialogues(test_dialogues)
        test_indices = np.arange(len(test_dialogues))
        predictions = choose(
            test_dialogues,
            best_spans(test, final_models.score(test)[selected], test_indices),
            thresholds[selected],
        )
        save(args.output, test_dialogues, predictions)
        report(
            "submission",
            {"model": selected, "rows": len(predictions), "prices": sum(p != NONE for p in predictions)},
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Извлечение предложений покупателя из чатов Авито")
    parser.add_argument("--data", type=Path, default=Path("Данные_для_кандидатов.zip"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--validation-output", type=Path)
    parser.add_argument("--model", choices=("auto", *MODEL_NAMES), default="auto")
    parser.add_argument("--folds", type=int, default=4)
    parser.add_argument("--no-refit", action="store_true")
    parser.add_argument("--baseline", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
