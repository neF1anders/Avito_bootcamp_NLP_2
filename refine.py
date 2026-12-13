from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split

from dialogue_intent import intent_scores
from extract_prices import NONE, VERTICALS, Dialogue, metrics, read_dialogues, value_of
from solve import SEED, Dataset, best_spans, calibrate, choose, report, save

ROUND_TWO_WEIGHTS = (0.125, 0.125, 0.25, 0.125, 0.375)
SPLITS = ("cal", "val", "test")
BOOTSTRAP_SEED = 8237


@dataclass(frozen=True, slots=True)
class Split:
    dataset: Dataset
    indices: np.ndarray
    scores: tuple[np.ndarray, ...]

    @property
    def dialogues(self) -> list[Dialogue]:
        return [self.dataset.dialogues[index] for index in self.indices]


def neural_scores(folder: Path) -> tuple[np.ndarray, ...]:
    with np.load(folder / "scores.npz") as arrays:
        return arrays["calibration"], arrays["validation"], np.load(folder / "test-scores.npy")


def load_splits(args: argparse.Namespace) -> tuple[Split, ...]:
    paths = (
        args.artifacts / "classic.npz",
        args.artifacts / "context.npz",
        args.artifacts / "rubert",
        args.artifacts / "rubert-tuned",
        args.artifacts / "rubert-long",
    )
    with np.load(paths[0]) as plain, np.load(paths[1]) as context:
        sources = [tuple(scores[f"{split}_stack"] for split in SPLITS) for scores in (plain, context)]
    sources.extend(neural_scores(path) for path in paths[2:])
    if args.modern:
        sources.append(neural_scores(args.modern))
    if args.refit:
        sources.append(neural_scores(args.refit))
    if args.pair:
        sources.append(neural_scores(args.pair))
    outputs = []
    for split, arrays in zip(("train", "val", "test"), zip(*sources, strict=True), strict=True):
        dataset = Dataset.from_dialogues(read_dialogues(args.data, split))
        indices = np.arange(len(dataset.dialogues))
        if split == "train":
            _, indices = train_test_split(
                indices, test_size=0.22, random_state=SEED, stratify=dataset.strata
            )
        length = len(dataset.targets)
        if any(array.shape != (length,) for array in arrays):
            raise ValueError(f"Размер оценок модели расходится с числом кандидатов для {split}")
        rows = dataset.rows(indices)
        if any(not np.isfinite(array[rows]).all() for array in arrays):
            raise ValueError(f"Не все кандидаты получили оценки для {split}")
        outputs.append(Split(dataset, indices, arrays))
    return tuple(outputs)


def logits(values: np.ndarray) -> np.ndarray:
    return logit(np.clip(values, 1e-5, 1 - 1e-5))


def mix(arrays: tuple[np.ndarray, ...], weights: tuple[float, ...]) -> np.ndarray:
    return expit(
        sum(weight * logits(source) for source, weight in zip(arrays, weights, strict=True) if weight)
    )


def bootstrapped_thresholds(
    dialogues: list[Dialogue], best: list[tuple[str, float]]
) -> dict[str, float]:
    generator = np.random.default_rng(BOOTSTRAP_SEED)
    limits = {}
    for category in VERTICALS:
        values = [
            (score, span, d.target)
            for d, (span, score) in zip(dialogues, best, strict=True)
            if d.vertical == category
        ]
        values.sort(key=lambda item: -item[0])
        probabilities = np.array([score for score, _, _ in values])
        actual = np.array([target != NONE for _, _, target in values], dtype=np.int32)
        predicted = np.array([span != NONE for _, span, _ in values], dtype=np.int32)
        correct = np.array([span == target != NONE for _, span, target in values], dtype=np.int32)
        thresholds = np.r_[1.01, probabilities]
        sample = generator.multinomial(len(values), np.full(len(values), 1 / len(values)), size=400)
        precision_counts = np.cumsum(sample * predicted, axis=1)
        recall_counts = (sample * actual).sum(axis=1, keepdims=True)
        exact_counts = np.cumsum(sample * correct, axis=1)
        scores = 2 * exact_counts / np.maximum(precision_counts + recall_counts, 1)
        scores[:, np.r_[probabilities[:-1] == probabilities[1:], False] | (predicted == 0)] = -1
        selected = thresholds[np.argmax(np.column_stack((np.zeros(len(sample)), scores)), axis=1)]
        limits[category] = float(np.median(selected))
    return limits


def price_agreement(split: Split, aggregate: np.ndarray) -> tuple[list[str], np.ndarray, np.ndarray]:
    spans, features, labels = [], [], []
    dataset = split.dataset
    for index in split.indices:
        first, last = dataset.bounds(index)
        dialogue = dataset.dialogues[index]
        prices = dataset.spans[first:last]
        scores = aggregate[first:last]
        category = [float(dialogue.vertical == name) for name in VERTICALS]
        if not prices:
            spans.append(NONE)
            features.append([*category, *([0.0] * (12 + 5 * len(split.scores)))])
            labels.append(0)
            continue
        winner = int(np.argmax(scores))
        span = prices[winner]
        other = np.array([price != span for price in prices])
        second = float(scores[other].max()) if other.any() else 0.0
        c = dataset.candidates[first + winner]
        length = len(dialogue.messages)
        aggregate_features = [
            float(logits(scores[winner])),
            float(scores[winner] - second),
            float(scores[winner]),
            second,
            np.log1p(len(set(prices))),
            np.log1p(length),
            c.message / max(1, length - 1),
            np.log1p(value_of(span, dialogue.vertical)),
            np.log1p(len(span)),
            np.log1p(sum(price == span for price in prices)),
            len({candidate.message for candidate in dataset.candidates[first:last]}) / length,
            float(c.kind in ("word", "word_number", "compound")),
        ]
        sources = []
        for model in split.scores:
            local = model[first:last]
            best_this_span = local[~other].max()
            alternative = local[other].max() if other.any() else 0.0
            sources.extend(
                (
                    float(logits(best_this_span)),
                    float(best_this_span - alternative),
                    float(local[winner]),
                    float(local.max()),
                    float(alternative > best_this_span),
                )
            )
        features.append([*category, *aggregate_features, *sources])
        spans.append(span)
        labels.append(int(span == dialogue.target))
    return spans, np.asarray(features), np.asarray(labels)


def verified_best(
    splits: tuple[Split, ...], scores: tuple[np.ndarray, ...], *, fraction: float
) -> tuple[list[tuple[str, float]], ...]:
    prepared = tuple(price_agreement(split, score) for split, score in zip(splits, scores, strict=True))
    features = prepared[0][1]
    labels = prepared[0][2]
    strata = splits[0].dataset.strata[splits[0].indices]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=BOOTSTRAP_SEED)
    heldout = np.zeros(len(labels))
    eligible = np.array([span != NONE for span in prepared[0][0]])

    def fit(indices: np.ndarray) -> LogisticRegression:
        rows = indices[eligible[indices]]
        return LogisticRegression(C=0.25, solver="liblinear").fit(features[rows], labels[rows])

    for train, validation in cv.split(features, strata):
        heldout[validation] = fit(train).predict_proba(features[validation])[:, 1]
    model = fit(np.arange(len(labels)))
    confidence = (heldout, *(model.predict_proba(info[1])[:, 1] for info in prepared[1:]))
    result = []
    for split, score, values, info in zip(splits, scores, confidence, prepared, strict=True):
        original = np.array([value for _, value in best_spans(split.dataset, score, split.indices)])
        mixed = expit((1 - fraction) * logits(original) + fraction * logits(values))
        result.append(
            [
                (span, float(p)) if span != NONE else (span, -1.0)
                for span, p in zip(info[0], mixed, strict=True)
            ]
        )
    return tuple(result)


@dataclass(frozen=True, slots=True)
class ListwiseExample:
    spans: list[str]
    numeric: np.ndarray
    offset: np.ndarray
    target: int


def listwise_examples(split: Split, aggregate: np.ndarray) -> list[ListwiseExample]:
    examples = []
    dataset = split.dataset
    for index in split.indices:
        first, last = dataset.bounds(index)
        dialogue = dataset.dialogues[index]
        category = [float(dialogue.vertical == name) for name in VERTICALS]
        representatives = {}
        for row in range(first, last):
            span = dataset.spans[row]
            incumbent = representatives.get(span)
            if incumbent is None or aggregate[row] > aggregate[incumbent]:
                representatives[span] = row
        spans = [NONE, *representatives]
        rows = list(representatives.values())
        if not rows:
            examples.append(
                ListwiseExample(spans, np.zeros((1, 17 + len(split.scores) * 3)), np.zeros(1), 0)
            )
            continue
        probabilities = aggregate[rows]
        values = [np.log1p(value_of(span, dialogue.vertical)) for span in spans[1:]]
        winning = float(probabilities.max())
        count = np.log1p(len(rows))
        size = max(1, len(dialogue.messages))
        numeric = [
            [
                *category,
                1.0,
                0.0,
                float(logits(winning)),
                winning,
                count,
                np.log1p(size),
                *([0.0] * 7),
                *([0.0] * (3 * len(split.scores))),
            ]
        ]
        for row, probability, value in zip(rows, probabilities, values, strict=True):
            candidate = dataset.candidates[row]
            item = [
                *category,
                0.0,
                float(logits(probability)),
                float(logits(winning)),
                float(probability - winning),
                count,
                np.log1p(size),
                value,
                value - max(values),
                candidate.message / size,
                np.log1p(candidate.end - candidate.start),
                float(candidate.kind in ("full", "word")),
                float(candidate.end == candidate.outer_end),
                float(sum(candidate.message == dataset.candidates[r].message for r in rows) > 1),
            ]
            for source in split.scores:
                scores = source[rows]
                item.extend(
                    (
                        float(logits(source[row])),
                        float(source[row] - scores.max()),
                        float(source[row] >= scores.max()),
                    )
                )
            numeric.append(item)
        offset = np.r_[0.0, 0.65 * logits(probabilities)]
        target = spans.index(dialogue.target) if dialogue.target in representatives else 0
        examples.append(ListwiseExample(spans, np.asarray(numeric), offset, target))
    return examples


def fit_listwise(examples: list[ListwiseExample]) -> np.ndarray:
    x = np.concatenate([item.numeric for item in examples])
    offsets = np.concatenate([item.offset for item in examples])
    sizes = np.array([len(item.spans) for item in examples])
    groups = np.repeat(np.arange(len(examples)), sizes)
    starts = np.r_[0, np.cumsum(sizes[:-1])]
    target = starts + np.array([item.target for item in examples])

    def objective(coefficients: np.ndarray) -> tuple[float, np.ndarray]:
        utilities = offsets + x @ coefficients
        maxima = np.maximum.reduceat(utilities, starts)
        relative = utilities - maxima[groups]
        masses = np.exp(relative)
        totals = np.add.reduceat(masses, starts)
        loss = np.mean(np.log(totals) - relative[target]) + 0.008 * coefficients @ coefficients
        gradient = masses / totals[groups]
        gradient[target] -= 1.0
        return float(loss), x.T @ gradient / len(examples) + 0.016 * coefficients

    return minimize(objective, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B").x


def rank_dialogue(example: ListwiseExample, weights: np.ndarray) -> tuple[str, float]:
    if len(example.spans) == 1:
        return NONE, -1.0
    scorers = example.offset + example.numeric @ weights
    best = 1 + int(np.argmax(scorers[1:]))
    normalized = np.exp(scorers - scorers.max())
    return example.spans[best], float(normalized[best] / normalized.sum())


def listwise_ranking(
    splits: tuple[Split, ...], aggregate: tuple[np.ndarray, ...]
) -> tuple[list[tuple[str, float]], ...]:
    calibration, val, test = (
        listwise_examples(split, scores) for split, scores in zip(splits, aggregate, strict=True)
    )
    eligible = splits[0].dataset.strata[splits[0].indices]
    earlier = [(NONE, -1.0)] * len(calibration)
    kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=BOOTSTRAP_SEED)
    for train_indices, valid_indices in kfold.split(eligible, eligible):
        coefficients = fit_listwise([calibration[i] for i in train_indices])
        for index in valid_indices:
            earlier[index] = rank_dialogue(calibration[index], coefficients)
    coefficients = fit_listwise(calibration)
    return (
        earlier,
        [rank_dialogue(item, coefficients) for item in val],
        [rank_dialogue(item, coefficients) for item in test],
    )


def with_dialogue_intent(
    ranked: tuple[list[tuple[str, float]], ...], intent: tuple[np.ndarray, ...]
) -> tuple[list[tuple[str, float]], ...]:
    result = []
    for items, present in zip(ranked, intent, strict=True):
        probabilities = np.asarray([p for _, p in items])
        confidence = expit(0.80 * logits(probabilities) + 0.20 * logits(present))
        result.append(
            [
                (span, float(q)) if span != NONE else (NONE, -1.0)
                for (span, _), q in zip(items, confidence, strict=True)
            ]
        )
    return tuple(result)


def context_weighted_modern(
    splits: tuple[Split, ...], reference_weights: tuple[float, ...]
) -> tuple[list[tuple[str, float]], ...]:
    results = []
    for split in splits:
        round_two = mix(split.scores, reference_weights)
        length = np.array([len(d.messages) for d in split.dataset.dialogues])
        weight = np.where(length[split.dataset.group] >= 9, 0.50, 0.15)
        aggregate = expit((1 - weight) * logits(round_two) + weight * logits(split.scores[5]))
        results.append(best_spans(split.dataset, aggregate, split.indices))
    return tuple(results)


def crossfit_score_scales(splits: tuple[Split, ...]) -> tuple[tuple[np.ndarray, ...], ...]:
    calibration, val, test = splits
    calibrated = [[np.full_like(source, np.nan) for source in split.scores] for split in splits]
    for vertical in VERTICALS:
        indices = np.array(
            [i for i in calibration.indices if calibration.dataset.dialogues[i].vertical == vertical]
        )
        strata = calibration.dataset.strata[indices]
        val_rows, test_rows = (
            split.dataset.rows(
                np.array([i for i in split.indices if split.dataset.dialogues[i].vertical == vertical])
            )
            for split in (val, test)
        )
        kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=BOOTSTRAP_SEED)
        for model, probabilities in enumerate(calibration.scores):

            def fit(rows: np.ndarray, source: np.ndarray) -> LogisticRegression:
                labels = calibration.dataset.targets[rows]
                size = np.bincount(calibration.dataset.group[rows])
                weights = 1 / np.sqrt(size[calibration.dataset.group[rows]])
                return LogisticRegression(C=0.5, solver="liblinear").fit(
                    logits(source[rows])[:, None], labels, sample_weight=weights
                )

            for train, heldout in kfold.split(indices, strata):
                rows = calibration.dataset.rows(indices[heldout])
                estimator = fit(calibration.dataset.rows(indices[train]), probabilities)
                calibrated[0][model][rows] = estimator.predict_proba(
                    logits(probabilities[rows])[:, None]
                )[:, 1]
            estimator = fit(calibration.dataset.rows(indices), probabilities)
            for number, (split, rows) in enumerate(
                zip((val, test), (val_rows, test_rows), strict=True), 1
            ):
                source = split.scores[model][rows]
                calibrated[number][model][rows] = estimator.predict_proba(logits(source)[:, None])[:, 1]
    return tuple(tuple(sources) for sources in calibrated)


def rank_rescaled(
    splits: tuple[Split, ...],
    calibrated: tuple[tuple[np.ndarray, ...], ...],
    weights: tuple[float, ...],
    *,
    mean_probability: bool = False,
) -> tuple[list[tuple[str, float]], ...]:
    ranked = []
    for split, estimates in zip(splits, calibrated, strict=True):
        if mean_probability:
            scores = sum(w * p for w, p in zip(weights, estimates, strict=True) if w)
        else:
            scores = mix(estimates, weights)
        ranked.append(best_spans(split.dataset, scores, split.indices))
    return tuple(ranked)


def evaluate(
    splits: tuple[Split, ...],
    output: Path,
    *,
    use_intent: bool,
    use_modern: bool,
    use_refit: bool,
    use_pair: bool,
) -> None:
    reference_weights = ROUND_TWO_WEIGHTS + (0.0,) * (int(use_modern) + int(use_refit))
    methods = {"round2_raw": reference_weights}
    if use_modern:
        methods.update(
            {
                "modern_raw": (0.0, 0.0, 0.0, 0.0, 0.0, 1.0),
                "modern_25": (*[0.75 * weight for weight in ROUND_TWO_WEIGHTS], 0.25),
                "modern_50": (*[0.50 * weight for weight in ROUND_TWO_WEIGHTS], 0.50),
                "modern_75": (*[0.25 * weight for weight in ROUND_TWO_WEIGHTS], 0.75),
            }
        )
        if use_refit:
            methods = {
                name: weights if name == "round2_raw" else (*weights, 0.0)
                for name, weights in methods.items()
            }
    if use_refit:
        tail = (0.0,) if use_modern else ()
        short = ROUND_TWO_WEIGHTS[:-1]
        methods.update(
            {
                "refit_skip_old_long": (*short, 0.0, *tail, 0.375),
                "refit_with_old_long": (*short, 0.1875, *tail, 0.1875),
            }
        )
        if use_modern:
            methods["refit_modern_blend"] = (
                *[0.75 * weight for weight in short],
                0.140625,
                0.25,
                0.140625,
            )
    if use_pair:
        methods = {name: (*weights, 0.0) for name, weights in methods.items()}
        baseline = methods["round2_raw"][:-1]
        methods.update(
            {
                "pair_raw": (*[0.0] * len(baseline), 1.0),
                "pair_25": (*[0.75 * w for w in baseline], 0.25),
                "pair_50": (*[0.50 * w for w in baseline], 0.50),
            }
        )
        if use_modern:
            combined = [0.60 * w for w in baseline]
            combined[5] = 0.15
            methods["pair_modern_blend"] = (*combined, 0.25)
        reference_weights = methods["round2_raw"]
    candidates = {}
    intent = intent_scores(splits) if use_intent else None
    for name, weights in methods.items():
        aggregate = tuple(mix(split.scores, weights) for split in splits)
        ranked = tuple(
            best_spans(split.dataset, values, split.indices)
            for split, values in zip(splits, aggregate, strict=True)
        )
        candidates[name] = (ranked, calibrate)
        candidates[name + "_stable"] = (ranked, bootstrapped_thresholds)
        if name in ("round2_raw", "modern_50"):
            candidates[name + "_gate"] = (
                verified_best(splits, aggregate, fraction=0.55),
                bootstrapped_thresholds,
            )
            candidates[name + "_ranking"] = (
                listwise_ranking(splits, aggregate),
                bootstrapped_thresholds,
            )
            if intent is not None:
                candidates[name + "_intent"] = (
                    with_dialogue_intent(ranked, intent),
                    bootstrapped_thresholds,
                )
    if use_modern:
        ranked = context_weighted_modern(splits, reference_weights)
        candidates["modern_context_weighted"] = (ranked, bootstrapped_thresholds)
    if len(methods) > 1:
        rescaled = crossfit_score_scales(splits)
        weights = (0.60 * np.asarray(reference_weights, dtype=np.float64)).tolist()
        for index in range(5, len(weights)):
            weights[index] = 0.40 / (len(weights) - 5)
        candidates["round2_rescaled"] = (
            rank_rescaled(splits, rescaled, reference_weights),
            bootstrapped_thresholds,
        )
        candidates["all_rescaled"] = (
            rank_rescaled(splits, rescaled, tuple(weights)),
            bootstrapped_thresholds,
        )
        candidates["all_mean_probability"] = (
            rank_rescaled(splits, rescaled, tuple(weights), mean_probability=True),
            bootstrapped_thresholds,
        )
    records = {}
    dialogues = tuple(split.dialogues for split in splits)
    for name, (ranked, calibration) in candidates.items():
        threshold = calibration(dialogues[0], ranked[0])
        cal, val, test = (
            choose(items, winners, threshold) for items, winners in zip(dialogues, ranked, strict=True)
        )
        val_scores = metrics(dialogues[1], val)
        train_scores = metrics(dialogues[0], cal)
        report(
            name,
            {
                "calibration": train_scores,
                "validation": val_scores,
                "threshold": threshold,
                "test_priced": {
                    v: sum(
                        d.vertical == v and p != NONE for d, p in zip(dialogues[2], test, strict=True)
                    )
                    for v in VERTICALS
                },
            },
        )
        records[name] = (val_scores["macro"], val, test)
    winner = max(records, key=lambda name: records[name][0])
    best_new = max((name for name in records if name != "round2_raw"), key=lambda name: records[name][0])
    report("challenger", {"method": best_new, "validation_macro": records[best_new][0]})
    value, val, test = records[winner]
    report("winner", {"method": winner, "validation_macro": value})
    save(output, dialogues[2], test)
    save(output.with_name("validation-" + output.name), dialogues[1], val)


def main() -> None:
    parser = argparse.ArgumentParser(description="Сравнение моделей и порогов для выбора суммы")
    parser.add_argument("--data", type=Path, default=Path("Данные_для_кандидатов.zip"))
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--modern", type=Path)
    parser.add_argument("--refit", type=Path)
    parser.add_argument("--pair", type=Path)
    parser.add_argument("--dialogue-intent", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    evaluate(
        load_splits(args),
        args.output,
        use_intent=args.dialogue_intent,
        use_modern=bool(args.modern),
        use_refit=bool(args.refit),
        use_pair=bool(args.pair),
    )


if __name__ == "__main__":
    main()
