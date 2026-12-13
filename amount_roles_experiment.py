from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.nn import functional as F

from extract_prices import metrics, read_dialogues
from solve import SEED, Dataset, best_spans, calibrate, choose, report, save
from transformer import NeuralData, PriceEncoder, WordPieces, predict

ROLES = ("offer", "seller_quote", "discount", "delivery", "quantity", "other")
SKIP = -1


class RoleEncoder(PriceEncoder):
    def __init__(self, weights: Path, dense_dim: int) -> None:
        super().__init__(weights, dense_dim)
        hidden = self.words.embedding_dim
        self.role_head = nn.Sequential(nn.Linear(2 * hidden, 96), nn.GELU(), nn.Linear(96, len(ROLES)))

    def price_and_text(
        self, ids: torch.Tensor, focus: torch.Tensor, dense: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        encoded = self.encode(ids, focus)
        inputs = torch.cat((encoded, self.context(dense)), dim=-1)
        return self.head(inputs).squeeze(-1), encoded


def annotations(path: Path, dataset: Dataset) -> np.ndarray:
    targets = np.full(len(dataset.candidates), SKIP, dtype=np.int64)
    used = set()
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            dialogue, message, start, end = (
                int(row[key]) for key in ("train_row", "message", "start", "end")
            )
            if not 0 <= dialogue < len(dataset.dialogues):
                raise ValueError(f"Номер диалога вне train.csv: {dialogue}")
            if dialogue in used:
                raise ValueError(f"Повторная разметка диалога {dialogue}")
            used.add(dialogue)
            first, last = dataset.bounds(dialogue)
            matched = [
                i
                for i in range(first, last)
                if (c := dataset.candidates[i]).message == message and c.start == start and c.end == end
            ]
            if len(matched) != 1:
                raise ValueError(
                    f"В диалоге {dialogue} не найден однозначный фрагмент {message}:{start}:{end}"
                )
            if row["role"] != "skip":
                targets[matched[0]] = ROLES.index(row["role"])
    report("annotation", {"reviewed": len(used), **role_counts(targets)})
    return targets


def role_counts(targets: np.ndarray) -> dict[str, int]:
    count = Counter(int(item) for item in targets if item != SKIP)
    return {role: count.get(index, 0) for index, role in enumerate(ROLES)}


def setup_optimizer(
    model: RoleEncoder, steps: int
) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR]:
    encoder = list(model.layers.parameters()) + list(model.norm.parameters())
    heads = (
        list(model.context.parameters())
        + list(model.head.parameters())
        + list(model.role_head.parameters())
    )
    optimizer = torch.optim.AdamW([{"params": encoder, "lr": 1.7e-4}, {"params": heads, "lr": 6e-4}])
    warmup = max(1, steps // 12)

    def factor(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        progress = min(1.0, (step - warmup) / max(1, steps - warmup))
        return 0.2 + 0.4 * (1 + math.cos(math.pi * progress))

    return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


@dataclass(frozen=True, slots=True)
class TrainingSplit:
    train: NeuralData
    validation: NeuralData
    test: NeuralData
    train_rows: np.ndarray
    calibration: np.ndarray
    role_labels: np.ndarray
    seed: int


def class_weights(targets: np.ndarray, device: torch.device) -> torch.Tensor:
    labels = targets[targets != SKIP]
    counts = np.bincount(labels, minlength=len(ROLES))
    inverse = 1 / np.sqrt(np.maximum(1, counts))
    return torch.as_tensor(inverse / inverse.mean(), dtype=torch.float32, device=device)


def train_epoch(
    model: RoleEncoder,
    split: TrainingSplit,
    batches: list[np.ndarray],
    device: torch.device,
    optimizer: torch.optim.Optimizer,
    schedule: torch.optim.lr_scheduler.LambdaLR,
    scaler: torch.amp.GradScaler,
    role_weights: torch.Tensor,
    role_strength: float,
) -> tuple[float, int]:
    model.train()
    batch_losses = []
    uses = 0
    for batch in batches:
        ids, focus, dense, targets, weights = split.train.tensors(batch, device)
        roles = split.role_labels[batch]
        role_rows = np.flatnonzero(roles != SKIP)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            price, text = model.price_and_text(ids, focus, dense)
            loss = F.binary_cross_entropy_with_logits(price, targets, weight=weights)
            if role_strength and len(role_rows):
                indices = torch.as_tensor(role_rows, device=device)
                labels = torch.as_tensor(roles[role_rows], device=device)
                auxiliary = F.cross_entropy(model.role_head(text[indices]), labels, weight=role_weights)
                loss = loss + role_strength * auxiliary
                uses += len(role_rows)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        schedule.step()
        batch_losses.append(loss.detach())
    return float(torch.stack(batch_losses).mean().item()), uses


@torch.no_grad()
def role_on_calibration(
    model: RoleEncoder,
    split: TrainingSplit,
    device: torch.device,
    batch_size: int,
) -> dict[str, float]:
    calibration_rows = split.train.dataset.rows(split.calibration)
    rows = calibration_rows[split.role_labels[calibration_rows] != SKIP]
    counters = Counter()
    model.eval()
    for batch in split.train.batches(rows, batch_size):
        ids, focus, _, _, _ = split.train.tensors(batch, device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            roles = model.role_head(model.encode(ids, focus)).argmax(dim=-1).cpu().numpy()
        for actual, predicted in zip(split.role_labels[batch], roles, strict=True):
            counters[(int(actual), "positive")] += 1
            counters[(int(actual), "predicted")] += actual == predicted
    return {
        label: round(counters[(i, "predicted")] / counters[(i, "positive")], 4)
        for i, label in enumerate(ROLES)
        if counters[(i, "positive")]
    }


def scored(data: NeuralData, probabilities: np.ndarray, thresholds: dict[str, float]) -> list[str]:
    dialogues = data.dataset.dialogues
    return choose(
        dialogues, best_spans(data.dataset, probabilities, np.arange(len(dialogues))), thresholds
    )


def trial(
    args: argparse.Namespace,
    split: TrainingSplit,
    device: torch.device,
    mode: str,
) -> dict:
    torch.manual_seed(split.seed)
    model = RoleEncoder(args.weights, split.train.dense.shape[1]).to(device)
    torch.manual_seed(split.seed + 1)
    batches = [
        split.train.batches(split.train_rows, args.batch, split.seed + epoch)
        for epoch in range(1, args.epochs + 1)
    ]
    optimizer, schedule = setup_optimizer(model, sum(map(len, batches)))
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    role_weights = class_weights(split.role_labels[split.train_rows], device)
    calibration_rows = split.train.dataset.rows(split.calibration)
    calibration = [split.train.dataset.dialogues[i] for i in split.calibration]
    all_validation = np.arange(len(split.validation.dataset.targets))
    output = args.artifacts / str(split.seed) / mode
    output.mkdir(parents=True, exist_ok=True)
    best = -1.0
    selected = {}
    for epoch, epoch_batches in enumerate(batches, 1):
        loss, count = train_epoch(
            model,
            split,
            epoch_batches,
            device,
            optimizer,
            schedule,
            scaler,
            role_weights,
            args.strength if mode == "roles" else 0.0,
        )
        cal_scores = predict(model, split.train, calibration_rows, device, args.batch)
        cal_best = best_spans(split.train.dataset, cal_scores, split.calibration)
        thresholds = calibrate(calibration, cal_best)
        cal_metrics = metrics(calibration, choose(calibration, cal_best, thresholds))
        val_scores = predict(model, split.validation, all_validation, device, args.batch)
        predictions = scored(split.validation, val_scores, thresholds)
        val_metrics = metrics(split.validation.dataset.dialogues, predictions)
        report(
            "epoch",
            {
                "seed": split.seed,
                "mode": mode,
                "epoch": epoch,
                "loss": loss,
                "aux_rows": count,
                "calibration": cal_metrics,
                "validation": val_metrics,
            },
        )
        if cal_metrics["macro"] > best:
            best = cal_metrics["macro"]
            selected = {
                "epoch": epoch,
                "calibration": cal_metrics,
                "validation": val_metrics,
                "thresholds": thresholds,
            }
            torch.save(model.state_dict(), output / "checkpoint.pt")
            np.savez_compressed(output / "scores.npz", calibration=cal_scores, validation=val_scores)
            save(output / "validation.csv", split.validation.dataset.dialogues, predictions)
    model.load_state_dict(torch.load(output / "checkpoint.pt", weights_only=True, map_location=device))
    test_probs = predict(
        model, split.test, np.arange(len(split.test.dataset.targets)), device, args.batch
    )
    np.save(output / "test-scores.npy", test_probs)
    if mode == "roles":
        selected["role_recall"] = role_on_calibration(model, split, device, args.batch)
    report("selected", {"seed": split.seed, "mode": mode, **selected})
    return selected


def run(args: argparse.Namespace) -> None:
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    report("environment", {"device": str(device), "torch": torch.__version__})
    tokenizer = WordPieces(args.weights / "vocab.txt")
    train, val, test = (
        NeuralData.build(
            Dataset.from_dialogues(read_dialogues(args.data, name)), tokenizer, extended=True
        )
        for name in ("train", "val", "test")
    )
    labels = annotations(args.annotations, train.dataset)
    results = {}
    for seed in args.seeds:
        fit, calibration = train_test_split(
            np.arange(len(train.dataset.dialogues)),
            test_size=0.22,
            random_state=seed,
            stratify=train.dataset.strata,
        )
        split = TrainingSplit(train, val, test, train.dataset.rows(fit), calibration, labels, seed)
        report(
            "split",
            {
                "seed": seed,
                "train_dialogues": len(fit),
                "calibration_dialogues": len(calibration),
                "train_roles": role_counts(labels[split.train_rows]),
                "calibration_roles": role_counts(labels[train.dataset.rows(calibration)]),
            },
        )
        results[str(seed)] = {mode: trial(args, split, device, mode) for mode in ("control", "roles")}
    (args.artifacts / "results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if device.type == "cuda":
        report("cuda", {"peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 1024**2)})


def main() -> None:
    parser = argparse.ArgumentParser(description="Парное сравнение RuBERT с разметкой ролей суммы")
    parser.add_argument("--data", type=Path, default=Path("Данные_для_кандидатов.zip"))
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, default=Path("experiments/amount_roles.csv"))
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=(SEED, 6187))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--strength", type=float, default=0.30)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
