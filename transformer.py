from __future__ import annotations

import argparse
import json
import math
import re
import struct
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Protocol

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.nn import functional as F

from extract_prices import VERTICALS, mask_placeholders, metrics, read_dialogues
from features import neighboring_sellers
from solve import SEED, Dataset, best_spans, calibrate, choose, report, save

WORDS = re.compile(r"[^\W_]+|[^\w\s]|_")


class Tokenizer(Protocol):
    cls: int
    sep: int
    mask: int
    pad: int

    def encode(self, text: str) -> list[int]: ...


class WordPieces:
    def __init__(self, vocabulary: Path) -> None:
        self.ids = {
            word: i for i, word in enumerate(vocabulary.read_text(encoding="utf-8").splitlines())
        }
        self.unknown = self.ids["[UNK]"]
        self.cls = self.ids["[CLS]"]
        self.sep = self.ids["[SEP]"]
        self.mask = self.ids["[MASK]"]
        self.pad = self.ids["[PAD]"]
        self.word = lru_cache(maxsize=65536)(self._word)

    def _word(self, token: str) -> tuple[int, ...]:
        if len(token) > 50:
            return (self.unknown,)
        if token in self.ids:
            return (self.ids[token],)
        pieces = []
        start = 0
        while start < len(token):
            for stop in range(len(token), start, -1):
                part = token[start:stop] if start == 0 else "##" + token[start:stop]
                if part in self.ids:
                    pieces.append(self.ids[part])
                    start = stop
                    break
            else:
                return (self.unknown,)
        return tuple(pieces)

    def encode(self, text: str) -> list[int]:
        return [piece for token in WORDS.findall(text) for piece in self.word(token)]


class ModernTokenizer:
    def __init__(self, weights: Path) -> None:
        from transformers import AutoTokenizer

        self.backend = AutoTokenizer.from_pretrained(weights, local_files_only=True)
        self.cls = self.backend.cls_token_id
        self.sep = self.backend.sep_token_id
        self.mask = self.backend.mask_token_id
        self.pad = self.backend.pad_token_id

    def encode(self, text: str) -> list[int]:
        return self.backend.encode(text, add_special_tokens=False, verbose=False)


def safe_tensors(path: Path) -> dict[str, torch.Tensor]:
    with path.open("rb") as stream:
        header_size = struct.unpack("<Q", stream.read(8))[0]
        header = json.loads(stream.read(header_size))
        data = bytearray(stream.read())
    types = {"F32": torch.float32, "I64": torch.int64, "F16": torch.float16}
    return {
        name: torch.frombuffer(memoryview(data)[start:end], dtype=types[spec["dtype"]]).reshape(
            spec["shape"]
        )
        for name, spec in header.items()
        if name != "__metadata__"
        for start, end in (spec["data_offsets"],)
    }


class EncoderLayer(nn.Module):
    def __init__(self, config: dict) -> None:
        super().__init__()
        hidden = config["hidden_size"]
        self.heads = config["num_attention_heads"]
        self.qkv = nn.Linear(hidden, 3 * hidden)
        self.attention = nn.Linear(hidden, hidden)
        self.attention_norm = nn.LayerNorm(hidden, eps=config["layer_norm_eps"])
        self.up = nn.Linear(hidden, config["intermediate_size"])
        self.down = nn.Linear(config["intermediate_size"], hidden)
        self.output_norm = nn.LayerNorm(hidden, eps=config["layer_norm_eps"])
        self.dropout = nn.Dropout(config["hidden_dropout_prob"])

    def load_bert(self, weights: dict[str, torch.Tensor], prefix: str) -> None:
        def assign(module: nn.Module, source: str) -> None:
            module.load_state_dict(
                {key: weights[f"{prefix}.{source}.{key}"] for key in ("weight", "bias")}
            )

        self.qkv.load_state_dict(
            {
                key: torch.cat(
                    [
                        weights[f"{prefix}.attention.self.{part}.{key}"]
                        for part in ("query", "key", "value")
                    ]
                )
                for key in ("weight", "bias")
            }
        )
        assign(self.attention, "attention.output.dense")
        assign(self.attention_norm, "attention.output.LayerNorm")
        assign(self.up, "intermediate.dense")
        assign(self.down, "output.dense")
        assign(self.output_norm, "output.LayerNorm")

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        batch, length, hidden = x.shape
        q, k, v = (
            part.reshape(batch, length, self.heads, hidden // self.heads).transpose(1, 2)
            for part in self.qkv(x).chunk(3, dim=-1)
        )
        attended = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, dropout_p=0.1 if self.training else 0
        )
        projected = self.attention(attended.transpose(1, 2).reshape(batch, length, hidden))
        x = self.attention_norm(x + self.dropout(projected))
        return self.output_norm(x + self.dropout(self.down(F.gelu(self.up(x)))))


class PriceEncoder(nn.Module):
    def __init__(self, model: Path, dense_dim: int) -> None:
        super().__init__()
        cfg = json.loads((model / "config.json").read_text())
        weights = safe_tensors(model / "model.safetensors")
        hidden = cfg["hidden_size"]
        self.words = nn.Embedding.from_pretrained(
            weights["bert.embeddings.word_embeddings.weight"], freeze=True
        )
        self.positions = nn.Embedding.from_pretrained(
            weights["bert.embeddings.position_embeddings.weight"], freeze=True
        )
        self.segments = nn.Embedding.from_pretrained(
            weights["bert.embeddings.token_type_embeddings.weight"], freeze=True
        )
        self.norm = nn.LayerNorm(hidden, eps=cfg["layer_norm_eps"])
        self.norm.load_state_dict(
            {key: weights[f"bert.embeddings.LayerNorm.{key}"] for key in ("weight", "bias")}
        )
        self.dropout = nn.Dropout(cfg["hidden_dropout_prob"])
        self.layers = nn.ModuleList(EncoderLayer(cfg) for _ in range(cfg["num_hidden_layers"]))
        for i, layer in enumerate(self.layers):
            layer.load_bert(weights, f"bert.encoder.layer.{i}")
        self.context = nn.Sequential(nn.Linear(dense_dim, 80), nn.LayerNorm(80), nn.GELU())
        self.head = nn.Sequential(
            nn.Linear(2 * hidden + 80, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Dropout(0.13),
            nn.Linear(192, 1),
        )

    def encode(self, ids: torch.Tensor, focus: torch.Tensor) -> torch.Tensor:
        x = (
            self.words(ids)
            + self.positions(torch.arange(ids.shape[1], device=ids.device))
            + self.segments.weight[0]
        )
        x = self.dropout(self.norm(x))
        mask = ids[:, None, None, :] != 0
        for layer in self.layers:
            x = layer(x, mask)
        center = x[torch.arange(len(ids), device=ids.device), focus]
        return torch.cat((x[:, 0], center), dim=-1)

    def forward(self, ids: torch.Tensor, focus: torch.Tensor, dense: torch.Tensor) -> torch.Tensor:
        inputs = torch.cat((self.encode(ids, focus), self.context(dense)), dim=-1)
        return self.head(inputs).squeeze(-1)


class ModernPriceEncoder(nn.Module):
    def __init__(self, weights: Path, dense_dim: int, frozen_layers: int) -> None:
        super().__init__()
        from transformers import AutoModel

        self.encoder = AutoModel.from_pretrained(
            weights, local_files_only=True, attn_implementation="sdpa", reference_compile=False
        )
        self.encoder.embeddings.requires_grad_(False)
        for layer in self.encoder.layers[:frozen_layers]:
            layer.requires_grad_(False)
        self.pad_id = self.encoder.config.pad_token_id
        width = self.encoder.config.hidden_size
        self.context = nn.Sequential(nn.Linear(dense_dim, 80), nn.LayerNorm(80), nn.GELU())
        self.head = nn.Sequential(
            nn.Linear(2 * width + 80, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Dropout(0.13),
            nn.Linear(192, 1),
        )

    def forward(self, ids: torch.Tensor, focus: torch.Tensor, dense: torch.Tensor) -> torch.Tensor:
        x = self.encoder(input_ids=ids, attention_mask=ids != self.pad_id).last_hidden_state
        center = x[torch.arange(len(ids), device=ids.device), focus]
        return self.head(torch.cat((x[:, 0], center, self.context(dense)), dim=-1)).squeeze(-1)


@dataclass(frozen=True, slots=True)
class NeuralData:
    dataset: Dataset
    ids: np.ndarray
    lengths: np.ndarray
    focus: np.ndarray
    dense: np.ndarray
    weight: np.ndarray

    @classmethod
    def build(cls, dataset: Dataset, tokenizer: Tokenizer, *, extended: bool = False) -> NeuralData:
        product_names = ("товар", "автомобиль", "недвижимость", "услуга")
        genre = {
            category: tokenizer.encode(label)
            for category, label in zip(VERTICALS, product_names, strict=True)
        }
        width = 192 if extended else 120
        ids = np.full((len(dataset.candidates), width), tokenizer.pad, dtype=np.int32)
        lengths = np.empty(len(ids), dtype=np.int32)
        focus = np.empty(len(ids), dtype=np.int64)
        weight = np.ones(len(ids), dtype=np.float32)
        for i, dialogue in enumerate(dataset.dialogues):
            first, last = dataset.bounds(i)
            if first == last:
                continue
            messages = [mask_placeholders(m.text) for m in dialogue.messages]
            spelled = [
                tokenizer.encode(("Продавец: " if m.side else "Покупатель: ") + t[:480])
                for m, t in zip(dialogue.messages, messages, strict=True)
            ]
            if extended:
                seller_before, seller_after = neighboring_sellers(dialogue, messages)
            stem = [tokenizer.cls, *genre[dialogue.vertical], tokenizer.sep]
            for row in range(first, last):
                candidate = dataset.candidates[row]
                msg = candidate.message
                text = messages[msg]
                left = tokenizer.encode(text[max(0, candidate.start - 350) : candidate.start])[-26:]
                right = tokenizer.encode(text[candidate.end : candidate.end + 350])[:23]
                amount = tokenizer.encode(dataset.spans[row])[:12]
                previous = spelled[msg - 1][:17] if msg else []
                following = spelled[msg + 1][:13] if msg + 1 < len(messages) else []
                opening = spelled[0][:18] if msg > 1 else []
                price = [tokenizer.mask, *amount, tokenizer.mask]
                encoded = stem + left + price + right + [tokenizer.sep] + previous + [tokenizer.sep]
                encoded += following + [tokenizer.sep] + opening
                if extended:
                    seller_context = (
                        tokenizer.encode("Ранее продавец: " + seller_before[msg])[:30],
                        tokenizer.encode("Затем продавец: " + seller_after[msg])[:30],
                    )
                    for seller in seller_context:
                        encoded += [tokenizer.sep, *seller]
                encoded = encoded[: width - 1] + [tokenizer.sep]
                ids[row, : len(encoded)] = encoded
                lengths[row] = len(encoded)
                focus[row] = len(stem) + len(left)
            if dialogue.vertical == "Services":
                weight[first:last] = np.where(dataset.targets[first:last], 2.0, 1.2)
        return cls(dataset, ids, lengths, focus, np.log1p(dataset.dense), weight)

    def batches(self, rows: np.ndarray, size: int, seed: int | None = None) -> list[np.ndarray]:
        generator = np.random.default_rng(seed)
        if seed is not None:
            rows = generator.permutation(rows)
        buckets = np.array_split(rows, max(1, math.ceil(len(rows) / (size * 32))))
        ordered = [bucket[np.argsort(self.lengths[bucket] // 8, kind="stable")] for bucket in buckets]
        batches = [
            bucket[start : start + size] for bucket in ordered for start in range(0, len(bucket), size)
        ]
        if seed is not None:
            generator.shuffle(batches)
        return batches

    def dialogue_batches(self, rows: np.ndarray, size: int, seed: int) -> list[np.ndarray]:
        generator = np.random.default_rng(seed)
        boundaries = np.flatnonzero(np.diff(self.dataset.group[rows])) + 1
        groups = np.split(rows, boundaries)
        order = generator.permutation(len(groups))
        batches = []
        for bucket in np.array_split(order, max(1, math.ceil(len(order) / 192))):
            ordered = sorted(
                (groups[index] for index in bucket), key=lambda group: self.lengths[group].max()
            )
            batch = []
            for group in ordered:
                if batch and len(batch) + len(group) > size:
                    batches.append(np.asarray(batch))
                    batch = []
                for start in range(0, len(group), size):
                    chunk = group[start : start + size]
                    if len(chunk) == size:
                        batches.append(chunk)
                    else:
                        batch.extend(chunk)
            if batch:
                batches.append(np.asarray(batch))
        generator.shuffle(batches)
        return batches

    def tensors(self, rows: np.ndarray, device: torch.device) -> tuple[torch.Tensor, ...]:
        width = min(self.ids.shape[1], math.ceil(self.lengths[rows].max() / 8) * 8)
        return tuple(
            torch.as_tensor(values, device=device)
            for values in (
                self.ids[rows, :width],
                self.focus[rows],
                self.dense[rows],
                self.dataset.targets[rows].astype(np.float32),
                self.weight[rows],
            )
        )


@torch.no_grad()
def predict(
    model: nn.Module, data: NeuralData, rows: np.ndarray, device: torch.device, size: int
) -> np.ndarray:
    model.eval()
    output = np.full(len(data.ids), np.nan, dtype=np.float32)
    for batch in data.batches(rows, size):
        ids, focus, dense, _, _ = data.tensors(batch, device)
        with torch.autocast(device.type, dtype=precision(model, device), enabled=device.type == "cuda"):
            score = model(ids, focus, dense)
        output[batch] = score.float().sigmoid().cpu().numpy()
    return output


def train_epoch(
    model: nn.Module,
    data: NeuralData,
    batches: list[np.ndarray],
    device: torch.device,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LambdaLR,
    scaler: torch.amp.GradScaler,
    pairwise_weight: float = 0.0,
) -> float:
    model.train()
    losses = []
    for batch in batches:
        ids, focus, dense, y, weight = data.tensors(batch, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=precision(model, device), enabled=device.type == "cuda"):
            logits = model(ids, focus, dense)
            loss = F.binary_cross_entropy_with_logits(logits, y, weight=weight)
            if pairwise_weight:
                groups = torch.as_tensor(data.dataset.group[batch], device=device)
                pairs = (groups[:, None] == groups[None, :]) & (y[:, None] > y[None, :])
                difference = logits.float()[None, :] - logits.float()[:, None]
                ranking = (F.softplus(difference) * pairs).sum() / pairs.sum().clamp(min=1)
                loss = loss + pairwise_weight * ranking
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        losses.append(loss.detach())
    return float(torch.stack(losses).mean().item())


def precision(model: nn.Module, device: torch.device) -> torch.dtype:
    if (
        isinstance(model, ModernPriceEncoder)
        and device.type == "cuda"
        and torch.cuda.is_bf16_supported()
    ):
        return torch.bfloat16
    return torch.float16


def indices(dataset: Dataset) -> tuple[np.ndarray, np.ndarray]:
    return train_test_split(
        np.arange(len(dataset.dialogues)), test_size=0.22, random_state=SEED, stratify=dataset.strata
    )


def training(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}", flush=True)
    tokenizer = (
        ModernTokenizer(args.weights)
        if args.encoder == "modernbert"
        else WordPieces(args.weights / "vocab.txt")
    )
    train = NeuralData.build(
        Dataset.from_dialogues(read_dialogues(args.data, "train")),
        tokenizer,
        extended=args.extended_context,
    )
    core, calibration = indices(train.dataset)
    train_rows, calibration_rows = train.dataset.rows(core), train.dataset.rows(calibration)
    reference_scores = None
    if args.calibration_reference:
        with np.load(args.calibration_reference / "scores.npz") as reference:
            reference_scores = reference["calibration"]
        if (
            reference_scores.shape != train.dataset.targets.shape
            or not np.isfinite(reference_scores[calibration_rows]).all()
        ):
            raise ValueError("Калибровочные оценки не совпадают с исходной отложенной выборкой")
        train_rows = np.arange(len(train.ids))
    val = NeuralData.build(
        Dataset.from_dialogues(read_dialogues(args.data, "val")),
        tokenizer,
        extended=args.extended_context,
    )
    cal_dialogues = [train.dataset.dialogues[i] for i in calibration]
    val_indices = np.arange(len(val.dataset.dialogues))
    val_rows = np.arange(len(val.ids))
    if args.encoder == "modernbert":
        model = ModernPriceEncoder(args.weights, train.dense.shape[1], args.freeze_layers).to(device)
        encoder = [parameter for parameter in model.encoder.parameters() if parameter.requires_grad]
        encoder_lr = 8e-5
    else:
        model = PriceEncoder(args.weights, train.dense.shape[1]).to(device)
        encoder = list(model.layers.parameters()) + list(model.norm.parameters())
        encoder_lr = 1.7e-4
    head = list(model.context.parameters()) + list(model.head.parameters())
    parameters = [{"params": encoder, "lr": encoder_lr}, {"params": head, "lr": 6e-4}]
    if args.train_embeddings and isinstance(model, PriceEncoder):
        model.words.weight.requires_grad_(True)
        parameters.append({"params": list(model.words.parameters()), "lr": 3e-5})
    optimizer = torch.optim.AdamW(parameters)
    batches_by_epoch = [
        train.dialogue_batches(train_rows, args.batch, args.seed + epoch)
        if args.pairwise_weight
        else train.batches(train_rows, args.batch, args.seed + epoch)
        for epoch in range(1, args.epochs + 1)
    ]
    steps = (
        sum(len(batches) for batches in batches_by_epoch)
        if args.pairwise_weight
        else math.ceil(len(train_rows) / args.batch) * args.epochs
    )
    warmup = max(1, steps // 12)

    def lr_factor(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        return 0.2 + 0.8 * (1 + math.cos(math.pi * min(1.0, (step - warmup) / (steps - warmup)))) / 2

    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    scaler = torch.amp.GradScaler(
        device.type, enabled=device.type == "cuda" and precision(model, device) == torch.float16
    )
    best_score = -1.0
    for epoch, batches in enumerate(batches_by_epoch, 1):
        loss = train_epoch(
            model,
            train,
            batches,
            device,
            optimizer,
            schedule,
            scaler,
            args.pairwise_weight,
        )
        if reference_scores is not None and epoch != args.epochs:
            report(f"epoch_{epoch}", {"loss": loss})
            continue
        cal_scores = (
            reference_scores
            if reference_scores is not None
            else predict(model, train, calibration_rows, device, args.batch)
        )
        best = best_spans(train.dataset, cal_scores, calibration)
        thresholds = calibrate(cal_dialogues, best)
        cal_metrics = metrics(cal_dialogues, choose(cal_dialogues, best, thresholds))
        v_scores = predict(model, val, val_rows, device, args.batch)
        val_predictions = choose(
            val.dataset.dialogues, best_spans(val.dataset, v_scores, val_indices), thresholds
        )
        report(
            f"epoch_{epoch}",
            {
                "loss": loss,
                "calibration": cal_metrics,
                "validation": metrics(val.dataset.dialogues, val_predictions),
            },
        )
        if cal_metrics["macro"] > best_score:
            best_score = cal_metrics["macro"]
            torch.save(model.state_dict(), args.artifacts / "checkpoint.pt")
            np.savez_compressed(
                args.artifacts / "scores.npz", calibration=cal_scores, validation=v_scores
            )
            save(args.artifacts / "validation.csv", val.dataset.dialogues, val_predictions)
    if args.output:
        model.load_state_dict(
            torch.load(args.artifacts / "checkpoint.pt", map_location=device, weights_only=True)
        )
        test = NeuralData.build(
            Dataset.from_dialogues(read_dialogues(args.data, "test")),
            tokenizer,
            extended=args.extended_context,
        )
        test_scores = predict(model, test, np.arange(len(test.ids)), device, args.batch)
        scores = np.load(args.artifacts / "scores.npz")
        thresholds = calibrate(
            cal_dialogues, best_spans(train.dataset, scores["calibration"], calibration)
        )
        save(
            args.output,
            test.dataset.dialogues,
            choose(
                test.dataset.dialogues,
                best_spans(test.dataset, test_scores, np.arange(len(test.dataset.dialogues))),
                thresholds,
            ),
        )
        np.save(args.artifacts / "test-scores.npy", test_scores)
    if device.type == "cuda":
        report("cuda_memory_mib", {"peak_allocated": round(torch.cuda.max_memory_allocated() / 1024**2)})


def main() -> None:
    parser = argparse.ArgumentParser(description="Дообучение RuBERT для поиска цены в чате")
    parser.add_argument("--data", type=Path, default=Path("Данные_для_кандидатов.zip"))
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=56)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--train-embeddings", action="store_true")
    parser.add_argument("--encoder", choices=("rubert", "modernbert"), default="rubert")
    parser.add_argument("--freeze-layers", type=int, default=4)
    parser.add_argument("--extended-context", action="store_true")
    parser.add_argument("--calibration-reference", type=Path)
    parser.add_argument("--pairwise-weight", type=float, default=0.0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    args.artifacts.mkdir(parents=True, exist_ok=True)
    training(args)


if __name__ == "__main__":
    main()
