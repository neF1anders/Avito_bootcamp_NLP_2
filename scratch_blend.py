from __future__ import annotations

import argparse
from pathlib import Path

from extract_prices import NONE, metrics
from refine import (
    ROUND_TWO_WEIGHTS,
    Split,
    bootstrapped_thresholds,
    crossfit_score_scales,
    load_splits,
    mix,
    neural_scores,
)
from solve import best_spans, calibrate, choose, report, save


def ensemble(args: argparse.Namespace) -> None:
    original = load_splits(args)
    extra = [neural_scores(args.scratch), neural_scores(args.distilled)]
    splits = tuple(
        Split(split.dataset, split.indices, (*split.scores, *(source[i] for source in extra)))
        for i, split in enumerate(original)
    )
    weights = {
        "round2": (*ROUND_TWO_WEIGHTS, 0.0, 0.0),
        "scratch": (0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0),
        "distilled": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0),
        "scratch_15": (*[0.85 * w for w in ROUND_TWO_WEIGHTS], 0.15, 0.0),
        "distilled_15": (*[0.85 * w for w in ROUND_TWO_WEIGHTS], 0.0, 0.15),
        "scratch_mix_20": (*[0.80 * w for w in ROUND_TWO_WEIGHTS], 0.10, 0.10),
        "scratch_mix_40": (*[0.60 * w for w in ROUND_TWO_WEIGHTS], 0.20, 0.20),
    }
    scaled = crossfit_score_scales(splits)
    evaluated = {}
    for name, mixture in weights.items():
        scale_choices = (False,) if name in ("round2", "scratch", "distilled") else (False, True)
        for normalize in scale_choices:
            label = name + "_rescaled" if normalize else name
            sources = scaled if normalize else tuple(split.scores for split in splits)
            ranked = tuple(
                best_spans(split.dataset, mix(rows, mixture), split.indices)
                for split, rows in zip(splits, sources, strict=True)
            )
            threshold_fn = bootstrapped_thresholds if normalize else calibrate
            threshold = threshold_fn(splits[0].dialogues, ranked[0])
            cal, val, test = (
                choose(split.dialogues, predictions, threshold)
                for split, predictions in zip(splits, ranked, strict=True)
            )
            evaluated[label] = (metrics(splits[1].dialogues, val), val, test)
            report(
                label,
                {
                    "calibration": metrics(splits[0].dialogues, cal),
                    "validation": evaluated[label][0],
                    "test_priced": sum(p != NONE for p in test),
                },
            )
    winner = max(evaluated, key=lambda name: evaluated[name][0]["macro"])
    challenger = max(
        (name for name in evaluated if name != "round2"), key=lambda name: evaluated[name][0]["macro"]
    )
    report("winner", {"method": winner, "scores": evaluated[winner][0]})
    report("challenger", {"method": challenger, "scores": evaluated[challenger][0]})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save(args.output, splits[2].dialogues, evaluated[winner][2])
    save(
        args.output.with_name("validation-" + args.output.name),
        splits[1].dialogues,
        evaluated[winner][1],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Сравнение самописных трансформеров в ансамбле")
    parser.add_argument("--data", type=Path, default=Path("Данные_для_кандидатов.zip"))
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--distilled", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.modern = args.refit = args.pair = None
    ensemble(args)


if __name__ == "__main__":
    main()
