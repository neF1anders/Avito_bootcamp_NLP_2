from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split

from extract_prices import metrics, read_dialogues
from solve import SEED, Dataset, best_spans, calibrate, choose, fit, report, save


def compare(data: Path, output: Path, mode: str) -> None:
    train = Dataset.from_dialogues(read_dialogues(data, "train"), contextual=mode == "context")
    val = Dataset.from_dialogues(read_dialogues(data, "val"), contextual=mode == "context")
    test = Dataset.from_dialogues(read_dialogues(data, "test"), contextual=mode == "context")
    indices = np.arange(len(train.dialogues))
    core, calibration = train_test_split(
        indices, test_size=0.22, random_state=SEED, stratify=train.strata
    )
    trained_core = fit(train, core, 4)
    cal = trained_core.score(train)
    trained_full = fit(train, indices, 4)
    val_scores, test_scores = trained_full.score(val), trained_full.score(test)
    cal_dialogues = [train.dialogues[i] for i in calibration]
    for name in cal:
        threshold = calibrate(cal_dialogues, best_spans(train, cal[name], calibration))
        prediction = choose(
            val.dialogues, best_spans(val, val_scores[name], np.arange(len(val.dialogues))), threshold
        )
        report(f"{mode}_{name}", metrics(val.dialogues, prediction))
    np.savez_compressed(
        output,
        **{
            f"{split}_{name}": values
            for split, scores in (("cal", cal), ("val", val_scores), ("test", test_scores))
            for name, values in scores.items()
        },
    )


def logits(scores: np.ndarray) -> np.ndarray:
    return logit(np.clip(scores, 1e-5, 1 - 1e-5))


def load_scores(args: argparse.Namespace) -> dict[str, tuple[np.ndarray, ...]]:
    classic, context = np.load(args.classic), np.load(args.context)
    scores = {
        "stack": tuple(classic[f"{split}_stack"] for split in ("cal", "val", "test")),
        "context": tuple(context[f"{split}_stack"] for split in ("cal", "val", "test")),
    }
    for name, folder in (
        ("rubert", args.neural),
        ("rubert_tuned", args.second_neural),
        ("rubert_long", args.long_neural),
    ):
        if folder:
            with np.load(folder / "scores.npz") as trained:
                scores[name] = (
                    trained["calibration"],
                    trained["validation"],
                    np.load(folder / "test-scores.npy"),
                )
    return scores


def fusion_features(dataset: Dataset, sources: list[np.ndarray]) -> np.ndarray:
    sources = [np.nan_to_num(score) for score in sources]
    result = [dataset.dense[:, :4]]
    for values in sources:
        maximum = np.zeros(len(values))
        for i in range(len(dataset.dialogues)):
            start, end = dataset.bounds(i)
            if start < end:
                maximum[start:end] = values[start:end].max()
        score = logits(values)
        result.extend(
            [score[:, None], (values - maximum)[:, None], dataset.dense[:, :4] * score[:, None]]
        )
    return np.column_stack(result)


def learned_fusion(
    methods: dict[str, tuple[np.ndarray, ...]],
    datasets: tuple[Dataset, Dataset, Dataset],
    calibration: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    train, _, _ = datasets
    cal_x, val_x, test_x = (
        fusion_features(dataset, [source[split] for source in methods.values()])
        for split, dataset in enumerate(datasets)
    )
    cal_predictions = np.full(len(train.targets), np.nan)
    splitter = StratifiedKFold(n_splits=4, shuffle=True, random_state=9229)

    def fitted(rows: np.ndarray) -> LogisticRegression:
        return LogisticRegression(C=0.2, solver="liblinear").fit(cal_x[rows], train.targets[rows])

    for train_indices, predict_indices in splitter.split(calibration, train.strata[calibration]):
        train_rows = train.rows(calibration[train_indices])
        predict_rows = train.rows(calibration[predict_indices])
        cal_predictions[predict_rows] = fitted(train_rows).predict_proba(cal_x[predict_rows])[:, 1]
    model = fitted(train.rows(calibration))
    return cal_predictions, model.predict_proba(val_x)[:, 1], model.predict_proba(test_x)[:, 1]


def blend(data: Path, path: Path, methods: dict[str, tuple[np.ndarray, ...]]) -> None:
    train, val, test = (
        Dataset.from_dialogues(read_dialogues(data, split)) for split in ("train", "val", "test")
    )
    _, calibration = train_test_split(
        np.arange(len(train.dialogues)), test_size=0.22, random_state=SEED, stratify=train.strata
    )
    choices = {
        "stack": (1.0, 0.0, 0.0),
        "context": (0.0, 1.0, 0.0),
        "rubert": (0.0, 0.0, 1.0),
        "classical_blend": (0.5, 0.5, 0.0),
        "hybrid25": (0.375, 0.375, 0.25),
        "hybrid50": (0.25, 0.25, 0.50),
        "hybrid75": (0.125, 0.125, 0.75),
    }
    if "rubert_tuned" in methods:
        choices = {name: (*weights, 0.0) for name, weights in choices.items()}
        choices.update(
            {
                "rubert_tuned": (0.0, 0.0, 0.0, 1.0),
                "rubert_blend": (0.0, 0.0, 0.5, 0.5),
                "mixed_blend": (0.125, 0.125, 0.375, 0.375),
            }
        )
    if "rubert_long" in methods:
        choices = {name: (*weights, 0.0) for name, weights in choices.items()}
        classical = (0.125, 0.125)
        if "rubert_tuned" in methods:
            choices["rubert_long"] = (0.0, 0.0, 0.0, 0.0, 1.0)
            choices["long_blend"] = (*classical, 0.25, 0.125, 0.375)
            choices["three_ruberts"] = (0.0, 0.0, 0.4, 0.2, 0.4)
        else:
            choices["rubert_long"] = (0.0, 0.0, 0.0, 1.0)
            choices["long_blend"] = (*classical, 0.375, 0.375)
    cal_dialogues = [train.dialogues[index] for index in calibration]
    evaluated = {}
    blends = {}
    for name, weights in choices.items():
        blends[name] = tuple(
            expit(
                sum(
                    weight * logits(method[split])
                    for weight, method in zip(weights, methods.values(), strict=True)
                    if weight
                )
            )
            for split in range(3)
        )
    blends["learned_fusion"] = learned_fusion(methods, (train, val, test), calibration)
    for name, (cal, validation, testing) in blends.items():
        calibration_best = best_spans(train, cal, calibration)
        threshold = calibrate(cal_dialogues, calibration_best)
        cal_pred = choose(cal_dialogues, calibration_best, threshold)
        val_pred = choose(
            val.dialogues, best_spans(val, validation, np.arange(len(val.dialogues))), threshold
        )
        test_pred = choose(
            test.dialogues, best_spans(test, testing, np.arange(len(test.dialogues))), threshold
        )
        scores = metrics(val.dialogues, val_pred)
        cv = metrics(cal_dialogues, cal_pred)
        evaluated[name] = (scores, cv, test_pred, val_pred)
        report(
            name,
            {"validation": scores, "calibration": cv, "prices": sum(p != "NONE" for p in test_pred)},
        )
    choice = max(evaluated, key=lambda name: evaluated[name][0]["macro"])
    report("winner", {"name": choice, "scores": evaluated[choice][0]})
    save(path, test.dialogues, evaluated[choice][2])
    save(path.with_name("validation-" + path.name), val.dialogues, evaluated[choice][3])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("Данные_для_кандидатов.zip"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("classic", "context", "blend"), required=True)
    parser.add_argument("--classic", type=Path)
    parser.add_argument("--context", type=Path)
    parser.add_argument("--neural", type=Path)
    parser.add_argument("--second-neural", type=Path)
    parser.add_argument("--long-neural", type=Path)
    args = parser.parse_args()
    if args.mode == "blend":
        blend(args.data, args.output, load_scores(args))
    else:
        compare(args.data, args.output, args.mode)


if __name__ == "__main__":
    main()
