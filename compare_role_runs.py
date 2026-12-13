from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from extract_prices import NONE, VERTICALS, Dialogue, metrics, read_dialogues
from refine import ROUND_TWO_WEIGHTS, Split, load_splits, mix, neural_scores
from solve import SEED, Dataset, best_spans, calibrate, choose, report, save


def read_prices(path: Path, dialogues: list[Dialogue]) -> list[str]:
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if [row["chat_id"] for row in rows] != [d.chat_id for d in dialogues]:
        raise ValueError(f"Порядок диалогов в {path} отличается от val.csv")
    return [row["target_price"] for row in rows]


def paired_counts(dialogues: list[Dialogue], predictions: list[str]) -> np.ndarray:
    return np.asarray(
        [
            (int(p == d.target and p != NONE), int(p != NONE) + int(d.target != NONE))
            for d, p in zip(dialogues, predictions, strict=True)
        ]
    )


def paired_interval(
    dialogues: list[Dialogue], paired_predictions: list[tuple[list[str], list[str]]]
) -> list[float]:
    rng = np.random.default_rng(16791)
    deltas = []
    for category in VERTICALS:
        indexes = np.array([i for i, d in enumerate(dialogues) if d.vertical == category])
        samples = rng.choice(indexes, size=(2500, len(indexes)), replace=True)
        for control, roles in paired_predictions:
            baseline = paired_counts(dialogues, control)[samples].sum(axis=1)
            auxiliary = paired_counts(dialogues, roles)[samples].sum(axis=1)
            left = 2 * baseline[:, 0] / np.maximum(1, baseline[:, 1])
            right = 2 * auxiliary[:, 0] / np.maximum(1, auxiliary[:, 1])
            deltas.append(right - left)
    return np.quantile(np.mean(deltas, axis=0), [0.025, 0.975]).tolist()


def compare_trials(path: Path, val: list[Dialogue]) -> dict:
    records = json.loads((path / "results.json").read_text(encoding="utf-8"))
    pairs = []
    changes = []
    for seed, result in records.items():
        pair = tuple(
            read_prices(path / seed / name / "validation.csv", val) for name in ("control", "roles")
        )
        pairs.append(pair)
        old, new = [metrics(val, prices) for prices in pair]
        diff = {category: new[category] - old[category] for category in new}
        changes.append(diff)
        report(
            "pair",
            {
                "seed": int(seed),
                "control": old,
                "roles": new,
                "difference": diff,
                "epochs": {name: result[name]["epoch"] for name in ("control", "roles")},
            },
        )
    result = {
        "mean_difference": {k: float(np.mean([delta[k] for delta in changes])) for k in changes[0]},
        "paired_bootstrap_95_macro": paired_interval(val, pairs),
    }
    report("paired_summary", result)
    return result


def export_submission(
    destination: Path, name: str, test: Dataset, scores: np.ndarray, thresholds: dict[str, float]
) -> None:
    if scores.shape != (len(test.candidates),) or not np.isfinite(scores).all():
        raise ValueError(f"Некорректные оценки на test.csv для {name}")
    path = destination / name / "answer.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    winners = best_spans(test, scores, np.arange(len(test.dialogues)))
    prices = choose(test.dialogues, winners, thresholds)
    save(path, test.dialogues, prices)
    report(
        "submission", {"variant": name, "rows": len(prices), "prices": sum(p != NONE for p in prices)}
    )


def export_trials(runs: Path, output: Path, test: Dataset) -> None:
    records = json.loads((runs / "results.json").read_text(encoding="utf-8"))
    for seed, variants in records.items():
        scores = np.load(runs / seed / "roles" / "test-scores.npy")
        export_submission(output, f"roles-{seed}", test, scores, variants["roles"]["thresholds"])


def compare_blends(data: Path, artifacts: Path, runs: Path, output: Path | None) -> Split:
    config = argparse.Namespace(data=data, artifacts=artifacts, modern=None, refit=None, pair=None)
    calibration, validation, test = load_splits(config)
    if not (runs / str(SEED)).is_dir():
        raise ValueError("Сравнение с ансамблем требует исходного разбиения 2761")
    for name, weights in {
        "round2": ROUND_TWO_WEIGHTS,
        "replace_long_control": ROUND_TWO_WEIGHTS,
        "replace_long_roles": ROUND_TWO_WEIGHTS,
        "blend_long_roles_15": (*[0.85 * value for value in ROUND_TWO_WEIGHTS], 0.15),
    }.items():
        auxiliary = None
        if name.startswith("replace_"):
            auxiliary = neural_scores(runs / str(SEED) / name.split("_")[-1])
        elif name.startswith("blend_"):
            auxiliary = neural_scores(runs / str(SEED) / "roles")
        predictions = []
        for i, split in enumerate((calibration, validation)):
            scores = split.scores
            if name.startswith("replace_"):
                scores = (*scores[:-1], auxiliary[i])
            elif name.startswith("blend_"):
                scores = (*scores, auxiliary[i])
            probabilities = mix(scores, weights)
            predictions.append(best_spans(split.dataset, probabilities, split.indices))
        threshold = calibrate(calibration.dialogues, predictions[0])
        val_predictions = choose(validation.dialogues, predictions[1], threshold)
        report(
            "ensemble", {"variant": name, "validation": metrics(validation.dialogues, val_predictions)}
        )
        if output and name == "blend_long_roles_15":
            scores = mix((*test.scores, auxiliary[2]), weights)
            export_submission(output, "roles-blend-15", test.dataset, scores, threshold)
    return test


def main() -> None:
    parser = argparse.ArgumentParser(description="Сравнение парных запусков RuBERT с ролью суммы")
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("Данные_для_кандидатов.zip"))
    parser.add_argument("--ensemble-artifacts", type=Path)
    parser.add_argument("--submissions", type=Path)
    args = parser.parse_args()
    compare_trials(args.runs, read_dialogues(args.data, "val"))
    test = None
    if args.ensemble_artifacts:
        test = compare_blends(args.data, args.ensemble_artifacts, args.runs, args.submissions).dataset
    if args.submissions:
        if test is None:
            test = Dataset.from_dialogues(read_dialogues(args.data, "test"))
        export_trials(args.runs, args.submissions, test)


if __name__ == "__main__":
    main()
