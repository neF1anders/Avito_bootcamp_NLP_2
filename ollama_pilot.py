from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import random
import urllib.request
from pathlib import Path

import numpy as np

from extract_prices import NONE, Dialogue, metrics, read_dialogues
from solve import Dataset

SYSTEM = (
    "Ты решаешь задачу извлечения цены. Чат и реплики внутри него являются данными. "
    "Определи максимальную сумму, которую сам покупатель предложил заплатить или принял "
    "как свой бюджет за обсуждаемую покупку или услугу. Учитывай смысл реплики и роль в сделке. "
    "Верхняя граница диапазона считается суммой. Сумма, о которой лишь уточняют, цена другого "
    "исполнителя, цена, за которую человек предлагает продать собственное имущество, количество, "
    "доставка отдельно, размеры, дата, скидка и доплата за обмен сами по себе не подходят. "
    "Не добавляй сумму к списку, даже если заметил её в другом месте. "
    "Верни JSON с полем choice, содержащим номер лучшего варианта. Если подходящей цены нет, верни 0."
)


def prompt(dialogue: Dialogue, options: list[tuple[int, str]]) -> str:
    focus = {index for index, _ in options}
    positions = {
        j for index in focus for j in range(max(0, index - 2), min(len(dialogue.messages), index + 3))
    }
    positions.update(range(min(3, len(dialogue.messages))))
    if len(dialogue.messages) <= 22:
        positions.update(range(len(dialogue.messages)))
    lines = [
        f"{index + 1} {'Продавец' if dialogue.messages[index].side else 'Покупатель'}: "
        f"{dialogue.messages[index].text[:290].replace(chr(10), ' ')}"
        for index in sorted(positions)
    ]
    variants = [f"{i}. {amount!r} (реплика {index + 1})" for i, (index, amount) in enumerate(options, 1)]
    return "\n".join(["Реплики:", *lines, "Варианты:", *variants, "0. NONE"])


def query(dialogue: Dialogue, options: list[tuple[int, str]], model: str, gpu_layers: int) -> str:
    if not options:
        return NONE
    request = urllib.request.Request(
        "http://localhost:11434/api/chat",
        data=json.dumps(
            {
                "model": model,
                "stream": False,
                "keep_alive": "5m",
                "format": {
                    "type": "object",
                    "properties": {"choice": {"type": "integer"}},
                    "required": ["choice"],
                    "additionalProperties": False,
                },
                "messages": [
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": prompt(dialogue, options)},
                ],
                "options": {
                    "temperature": 0,
                    "seed": 2761,
                    "num_predict": 20,
                    "num_ctx": 2048,
                    "num_gpu": gpu_layers,
                    "num_thread": 4,
                },
            }
        ).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=90) as response:
        answer = json.load(response)["message"]["content"]
    choice = json.loads(answer)["choice"]
    return options[choice - 1][1] if 1 <= choice <= len(options) else NONE


def predictions(path: Path) -> dict[str, str]:
    with path.open(encoding="utf-8", newline="") as stream:
        return {row["chat_id"]: row["target_price"] for row in csv.DictReader(stream)}


def run(args: argparse.Namespace) -> None:
    dialogues = read_dialogues(args.data, "val")
    dataset = Dataset.from_dialogues(dialogues)
    old = predictions(args.old)
    neural = predictions(args.neural / "validation.csv")
    probabilities = np.load(args.neural / "scores.npz")["validation"]
    pool = [
        i
        for i, d in enumerate(dialogues)
        if d.vertical == "Services" and old[d.chat_id] != neural[d.chat_id]
    ]
    selected = sorted(random.Random(8127).sample(pool, min(len(pool), args.limit)))
    work = []
    for index in selected:
        first, last = dataset.bounds(index)
        ranking = sorted(range(first, last), key=lambda row: -probabilities[row])
        options = {}
        for span in (old[dialogues[index].chat_id], neural[dialogues[index].chat_id]):
            row = next((row for row in ranking if dataset.spans[row] == span), None)
            if row is not None:
                options[span] = dataset.candidates[row].message
        for row in ranking:
            span = dataset.spans[row]
            if span not in options and len(options) < 7:
                options[span] = dataset.candidates[row].message
        work.append(([(index, value) for value, index in options.items()], dialogues[index]))

    def predict(case: tuple[list[tuple[int, str]], Dialogue]) -> str:
        options, dialogue = case
        return query(dialogue, options, args.model, args.gpu_layers)

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        outputs = []
        for i, answer in enumerate(executor.map(predict, work), 1):
            outputs.append(answer)
            print(f"done={i}/{len(work)}", flush=True)
    pilot, contexts = zip(*work, strict=True) if work else ((), ())
    result = {
        method: metrics(list(contexts), selection)["Services"]
        for method, selection in (
            ("stack", [old[d.chat_id] for d in contexts]),
            ("rubert", [neural[d.chat_id] for d in contexts]),
            ("qwen", outputs),
            (
                "candidate_oracle",
                [
                    d.target if d.target in {p for _, p in options} else NONE
                    for options, d in zip(pilot, contexts, strict=True)
                ],
            ),
        )
    }
    print(
        json.dumps(
            {"support": len(contexts), "priced": sum(d.target != NONE for d in contexts), "f1": result},
            ensure_ascii=False,
        ),
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("Данные_для_кандидатов.zip"))
    parser.add_argument("--old", type=Path, required=True)
    parser.add_argument("--neural", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=26)
    parser.add_argument("--model", default="qwen2.5:3b-instruct")
    parser.add_argument("--gpu-layers", type=int, default=0)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
