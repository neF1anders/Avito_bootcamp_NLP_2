from __future__ import annotations

import argparse
import math
import re
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.nn import functional as F

from extract_prices import VERTICALS, mask_placeholders, metrics, read_dialogues
from solve import SEED, Dataset, best_spans, calibrate, choose, report, save
from transformer import NeuralData, PriceEncoder, WordPieces, safe_tensors
from transformer import predict as teacher_predict

TOKEN = re.compile(r"\d+|[а-яёa-z]+|[^\w\s]", re.IGNORECASE)
VOCABULARY = 32768
FIXED_TOKENS = 16
MAX_TOKENS = 224
NONE_POSITION = 0


def token_ids(word: str, vocabulary: WordPieces | None) -> tuple[int, ...]:
    normalized = word.lower().replace("ё", "е")
    if word.isdigit():
        normalized = f"<number_{min(len(word), 8)}>"
    keys = normalized, "p:" + normalized[:4], "s:" + normalized[-4:]
    hashes = tuple(FIXED_TOKENS + zlib.crc32(key.encode()) % (VOCABULARY - FIXED_TOKENS) for key in keys)
    return (*hashes, vocabulary.word(word)[0]) if vocabulary else hashes


@dataclass(frozen=True, slots=True)
class PackedChat:
    tokens: np.ndarray
    endpoints: np.ndarray
    first: int
    last: int


def candidate_positions(dataset: Dataset, first: int, last: int) -> dict[int, list[int]]:
    mapping: dict[int, list[int]] = {}
    for row in range(first, last):
        mapping.setdefault(dataset.candidates[row].message, []).append(row)
    return mapping


def message_tokens(text: str, anchors: list[int], limit: int) -> list[re.Match]:
    matches = list(TOKEN.finditer(text))
    if len(matches) <= limit:
        return matches
    chosen = set(range(limit // 3))
    for anchor in anchors:
        center = min(range(len(matches)), key=lambda index: abs(matches[index].start() - anchor))
        for index in range(max(0, center - 5), min(len(matches), center + 7)):
            if len(chosen) < limit - 4:
                chosen.add(index)
    chosen.update(range(len(matches) - 4, len(matches)))
    if len(chosen) < limit:
        chosen.update(index for index in range(limit) if len(chosen) < limit)
    return [matches[i] for i in sorted(chosen)[:limit]]


def pack_chat(dataset: Dataset, index: int, vocabulary: WordPieces | None) -> PackedChat:
    d = dataset.dialogues[index]
    first, last = dataset.bounds(index)
    mapping = candidate_positions(dataset, first, last)
    texts = [mask_placeholders(m.text) for m in d.messages]
    focus_messages = set(mapping)
    priorities = {
        i: (
            i not in focus_messages,
            i not in (0, len(texts) - 1),
            all(abs(i - j) > 1 for j in focus_messages),
            abs(i - len(texts) + 1),
        )
        for i in range(len(texts))
    }
    selected = sorted(priorities, key=priorities.__getitem__)[:18]
    limit = min(40, max(9, (MAX_TOKENS - 2) // max(1, len(selected)) - 1))
    special = (0, 0, 0) if vocabulary else (0, 0)
    packed = [(1, *special), (5 + VERTICALS.index(d.vertical), *special)]
    endpoints = np.zeros((last - first, 3), dtype=np.int64)
    for i in sorted(selected):
        marker = len(packed)
        packed.append((3 if d.messages[i].side else 2, *special))
        rows = mapping.get(i, [])
        anchors = [dataset.candidates[row].start for row in rows]
        tokens = message_tokens(texts[i], anchors, limit)
        packed.extend(token_ids(match.group(), vocabulary) for match in tokens)
        for row in rows:
            c = dataset.candidates[row]
            first_token = next(
                (j for j, m in enumerate(tokens, marker + 1) if m.end() > c.start), marker
            )
            last_token = next(
                (j for j, m in reversed(list(enumerate(tokens, marker + 1))) if m.start() < c.end),
                marker,
            )
            endpoints[row - first] = marker, first_token, last_token
    return PackedChat(np.asarray(packed, dtype=np.int32), endpoints, first, last)


@dataclass(frozen=True, slots=True)
class ChatData:
    dataset: Dataset
    packed: list[PackedChat]
    dense: np.ndarray

    @classmethod
    def build(cls, dataset: Dataset, vocabulary: WordPieces | None) -> ChatData:
        return cls(
            dataset,
            [pack_chat(dataset, i, vocabulary) for i in range(len(dataset.dialogues))],
            np.log1p(dataset.dense),
        )

    def batches(self, ids: np.ndarray, batch: int, seed: int | None = None) -> list[np.ndarray]:
        ids = np.array([i for i in ids if self.packed[i].first != self.packed[i].last])
        generator = np.random.default_rng(seed)
        if seed is not None:
            ids = generator.permutation(ids)
        groups = np.array_split(ids, max(1, math.ceil(len(ids) / (batch * 20))))
        batches = []
        for group in groups:
            order = sorted(group, key=lambda index: len(self.packed[index].tokens))
            batches.extend(
                np.asarray(order[start : start + batch]) for start in range(0, len(order), batch)
            )
        if seed is not None:
            generator.shuffle(batches)
        return batches

    def tensors(self, batch: np.ndarray, device: torch.device) -> tuple[torch.Tensor, ...]:
        chats = [self.packed[i] for i in batch]
        size = len(chats)
        width = math.ceil(max(len(chat.tokens) for chat in chats) / 8) * 8
        choices = max(chat.last - chat.first for chat in chats)
        tokens = np.zeros((size, width, chats[0].tokens.shape[1]), dtype=np.int32)
        indices = np.zeros((size, choices, 3), dtype=np.int64)
        dense = np.zeros((size, choices, self.dense.shape[1]), dtype=np.float32)
        mask = np.zeros((size, choices + 1), dtype=bool)
        labels = np.zeros_like(mask)
        mask[:, NONE_POSITION] = True
        for j, chat in enumerate(chats):
            count = chat.last - chat.first
            tokens[j, : len(chat.tokens)] = chat.tokens
            indices[j, :count] = chat.endpoints
            dense[j, :count] = self.dense[chat.first : chat.last]
            mask[j, 1 : count + 1] = True
            labels[j, 1 : count + 1] = self.dataset.targets[chat.first : chat.last]
            labels[j, NONE_POSITION] = not labels[j].any()
        return tuple(torch.as_tensor(x, device=device) for x in (tokens, indices, dense, mask, labels))


class DialogueTransformer(nn.Module):
    def __init__(self, dense_dim: int, lexical: torch.Tensor | None = None, hidden: int = 128) -> None:
        super().__init__()
        self.vocabulary = nn.Embedding(VOCABULARY, hidden, padding_idx=0)
        self.lexical = (
            nn.Embedding.from_pretrained(lexical, freeze=True, padding_idx=0)
            if lexical is not None
            else None
        )
        self.projection = (
            nn.Sequential(nn.Linear(lexical.shape[-1], hidden), nn.LayerNorm(hidden))
            if lexical is not None
            else None
        )
        self.positions = nn.Embedding(MAX_TOKENS + 8, hidden)
        block = nn.TransformerEncoderLayer(
            hidden, 4, 3 * hidden, 0.12, activation="gelu", batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(
            block, num_layers=3, norm=nn.LayerNorm(hidden), enable_nested_tensor=False
        )
        self.dense = nn.Sequential(nn.Linear(dense_dim, 72), nn.LayerNorm(72), nn.GELU())
        self.head = nn.Sequential(
            nn.Linear(4 * hidden + 72, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(192, 1),
        )
        self.none = nn.Linear(hidden, 1)

    def forward(self, tokens: torch.Tensor, indices: torch.Tensor, dense: torch.Tensor) -> torch.Tensor:
        x = self.vocabulary(tokens[:, :, :3]).sum(dim=-2) / math.sqrt(3.0)
        if self.lexical is not None and self.projection is not None:
            embeddings = self.projection(self.lexical(tokens[:, :, 3]))
            x = x + embeddings * (tokens[:, :, 3:] != 0)
        x = x + self.positions(torch.arange(tokens.shape[1], device=tokens.device))
        x = self.encoder(x, src_key_padding_mask=tokens[:, :, 0] == 0)
        across = x[torch.arange(len(x), device=x.device)[:, None, None], indices].flatten(start_dim=2)
        summary = x[:, :1].expand(-1, indices.shape[1], -1)
        candidate = self.head(torch.cat((across, summary, self.dense(dense)), dim=-1)).squeeze(-1)
        return torch.cat((self.none(x[:, 0]), candidate), dim=-1)


def objective(result: torch.Tensor, candidates: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    sums = result.float().masked_fill(~candidates, -1e5).logsumexp(dim=-1)
    correct = result.float().masked_fill(~targets, -1e5).logsumexp(dim=-1)
    auxiliary = F.binary_cross_entropy_with_logits(
        result.float()[candidates], targets.float()[candidates]
    )
    return (sums - correct).mean() + 0.20 * auxiliary


def label_teacher(
    dataset: Dataset, indices: np.ndarray, weights: Path, checkpoint: Path, device: torch.device
) -> np.ndarray:
    inputs = NeuralData.build(dataset, WordPieces(weights / "vocab.txt"), extended=True)
    model = PriceEncoder(weights, dataset.dense.shape[1]).to(device)
    model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location=device))
    return teacher_predict(model, inputs, dataset.rows(indices), device, 48)


def teacher_targets(
    array: np.ndarray, chats: list[PackedChat], width: int, device: torch.device
) -> torch.Tensor:
    scores = np.full((len(chats), width), -1e5, dtype=np.float32)
    scores[:, 0] = 0.0
    for i, chat in enumerate(chats):
        probabilities = np.clip(array[chat.first : chat.last], 1e-5, 1 - 1e-5)
        scores[i, 1 : len(probabilities) + 1] = np.log(probabilities / (1 - probabilities))
    return torch.as_tensor(scores, device=device)


@torch.no_grad()
def predict(
    model: DialogueTransformer, data: ChatData, ids: np.ndarray, batch_size: int, device: torch.device
) -> np.ndarray:
    model.eval()
    output = np.full(len(data.dataset.targets), np.nan, dtype=np.float32)
    for batch in data.batches(ids, batch_size):
        tokens, indices, dense, mask, _ = data.tensors(batch, device)
        logits = model(tokens, indices, dense).masked_fill(~mask, -1e5)
        probs = logits.softmax(dim=-1)[:, 1:]
        for row, index in enumerate(batch):
            item = data.packed[index]
            output[item.first : item.last] = probs[row, : item.last - item.first].cpu().numpy()
    return output


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}", flush=True)
    vocabulary = WordPieces(args.lexical_weights / "vocab.txt") if args.lexical_weights else None
    lexical = (
        safe_tensors(args.lexical_weights / "model.safetensors")[
            "bert.embeddings.word_embeddings.weight"
        ]
        if args.lexical_weights
        else None
    )
    datasets = {}
    for split in ("train", "val", "test"):
        datasets[split] = ChatData.build(
            Dataset.from_dialogues(read_dialogues(args.data, split)), vocabulary
        )
    train, val, test = (datasets[s] for s in ("train", "val", "test"))
    training, calibration = train_test_split(
        np.arange(len(train.packed)), test_size=0.22, random_state=SEED, stratify=train.dataset.strata
    )
    teacher = None
    if args.teacher_checkpoint:
        if not args.lexical_weights:
            raise ValueError("--teacher-checkpoint требует --lexical-weights")
        teacher = label_teacher(
            train.dataset, training, args.lexical_weights, args.teacher_checkpoint, device
        )
    model = DialogueTransformer(train.dense.shape[1], lexical=lexical).to(device)
    mixed_precision = device.type == "cuda" and torch.cuda.is_bf16_supported()
    optim = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.018)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optim, args.epochs, eta_min=0.00012)
    validation_ids = np.arange(len(val.packed))
    holdout = [train.dataset.dialogues[i] for i in calibration]
    best_score = 0.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for batch in train.batches(training, args.batch, args.seed + epoch):
            tokens, indices, dense, mask, targets = train.tensors(batch, device)
            optim.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=mixed_precision):
                prediction = model(tokens, indices, dense)
                loss = objective(prediction, mask, targets)
                if teacher is not None:
                    guidance = teacher_targets(
                        teacher, [train.packed[i] for i in batch], prediction.shape[1], device
                    )
                    student = prediction.float().masked_fill(~mask, -1e5)
                    distillation = F.kl_div(
                        (student / 2).log_softmax(dim=-1),
                        (guidance / 2).softmax(dim=-1),
                        reduction="batchmean",
                    )
                    loss = loss + distillation
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optim.step()
            losses.append(loss.detach())
        schedule.step()
        cal_scores = predict(model, train, calibration, args.batch, device)
        cal_best = best_spans(train.dataset, cal_scores, calibration)
        thresholds = calibrate(holdout, cal_best)
        calibration_metrics = metrics(holdout, choose(holdout, cal_best, thresholds))
        val_scores = predict(model, val, validation_ids, args.batch, device)
        val_best = best_spans(val.dataset, val_scores, validation_ids)
        val_predictions = choose(val.dataset.dialogues, val_best, thresholds)
        report(
            f"epoch_{epoch}",
            {
                "loss": float(torch.stack(losses).mean()),
                "validation": metrics(val.dataset.dialogues, val_predictions),
                "calibration": calibration_metrics,
            },
        )
        if calibration_metrics["macro"] > best_score:
            best_score = calibration_metrics["macro"]
            torch.save(model.state_dict(), args.artifacts / "checkpoint.pt")
            np.savez_compressed(
                args.artifacts / "scores.npz", calibration=cal_scores, validation=val_scores
            )
            save(args.artifacts / "validation.csv", val.dataset.dialogues, val_predictions)
    model.load_state_dict(
        torch.load(args.artifacts / "checkpoint.pt", weights_only=True, map_location=device)
    )
    test_scores = predict(model, test, np.arange(len(test.packed)), args.batch, device)
    np.save(args.artifacts / "test-scores.npy", test_scores)
    if device.type == "cuda":
        report("cuda", {"peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 1024**2)})


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Трансформер для совместного выбора суммы во всём диалоге"
    )
    parser.add_argument("--data", type=Path, default=Path("Данные_для_кандидатов.zip"))
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--lexical-weights", type=Path)
    parser.add_argument("--teacher-checkpoint", type=Path)
    args = parser.parse_args()
    args.artifacts.mkdir(parents=True, exist_ok=True)
    train(args)


if __name__ == "__main__":
    main()
