from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from openrouter_pilot import get_key, query
from solve import report

CASES = (
    ("Покупатель: за N1 отдадите?\nПродавец: N2 минимум.\nПокупатель: дорого", "N2 N1", 1),
    ("Продавец: могу за N1.\nПокупатель: дорого, спасибо.", "N1", 0),
    ("Покупатель: бюджет N1–N2, если доставка включена.", "N2 N1", 2),
    ("Покупатель: у меня N1 на покупку и N2 отдельно на доставку.", "N1 N2", 1),
    ("Покупатель: продам вам свой аппарат за N2, а этот куплю за N1.", "N2 N1", 1),
    ("Покупатель: сколько стоит ремонт для N1 изделий? N2 это только доставка?", "N1 N2", 0),
    (
        "Продавец: за работу N2.\nПокупатель: N2 это за один этаж? Я могу заплатить N1 за всё.",
        "N1 N2",
        1,
    ),
    ("Покупатель: уступите N1 от текущей цены?\nПродавец: торга нет.", "N1", 0),
    ("Покупатель: за N1 заберу сегодня.\nПродавец: нет.\nПокупатель: тогда могу N2.", "N2 N1", 2),
    ("Покупатель: N2 дорого, N1 устроит.", "N2 N1", 1),
    ("Покупатель: в другом месте цену назвали N2, предлагаю вам N1.", "N2 N1", 1),
    ("Покупатель: у меня есть N1 только на доплату при обмене.", "N1", 0),
    ("Продавец: N1 за штуку.\nПокупатель: согласен на N1 за штуку, заказываю.", "N1", 1),
    ("Продавец: N1 за штуку.\nПокупатель: N1? Серьёзно? Дорого.", "N1", 0),
    ("Покупатель: могу N1 без материалов. С материалами согласен на N2.", "N2 N1", 2),
    ("Покупатель: продам свою вещь за N2.\nПродавец: покупкой вещей не занимаюсь.", "N2", 0),
    ("Покупатель: размер N1, цена должна быть не выше N2.", "N1 N2", 2),
    ("Покупатель: за N1 могу только посмотреть. Если подходит состояние, заплачу N2.", "N2 N1", 2),
    ("Покупатель: действительно стоит N1? Сколько будет окончательно?", "N1", 0),
    ("Покупатель: N1 за аренду в месяц, день оплаты N2.", "N1 N2", 1),
    ("Покупатель: могу внести N2 за залог, а месячная плата максимум N1.", "N2 N1", 1),
    ("Покупатель: могу заплатить N1.\nПродавец: не продаю.\nПокупатель: понимаю, спасибо.", "N1", 1),
    ("Покупатель: сколько выйдет работа?\nПродавец: N1.\nПокупатель: если цена N1, заказываю.", "N1", 1),
    ("Продавец: цена N2.\nПокупатель: я ошибся, бюджет только N1, согласны?", "N2 N1", 1),
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Сравнение моделей OpenRouter на вымышленных диалогах")
    parser.add_argument("--key-file", type=Path, default=Path(".env"))
    parser.add_argument(
        "--models", nargs="+", default=["anthropic/claude-sonnet-4.6", "openai/gpt-5.4-mini"]
    )
    args = parser.parse_args()
    key = get_key(args.key_file)
    for model in args.models:
        count = correct = failed = 0
        spent = 0.0
        with ThreadPoolExecutor(max_workers=4) as pool:
            for start in range(0, len(CASES), 4):
                group = CASES[start : start + 4]
                futures = [
                    pool.submit(query, key, f"Порядок величин: {order}\n{transcript}", model)
                    for transcript, order, _ in group
                ]
                for (_, _, target), future in zip(group, futures, strict=True):
                    try:
                        choice, cost = future.result()
                    except (RuntimeError, ValueError, KeyError, TimeoutError, TypeError) as error:
                        failed += 1
                        if failed == 1:
                            report(
                                "request_failed",
                                {
                                    "model": model,
                                    "kind": str(error)
                                    if isinstance(error, RuntimeError)
                                    else type(error).__name__,
                                },
                            )
                        continue
                    count += 1
                    correct += choice == target
                    spent += cost
                if failed >= 4 and count == 0:
                    break
        report(
            "synthetic",
            {
                "model": model,
                "total": len(CASES),
                "returned": count,
                "correct": correct,
                "failed": failed,
                "cost_usd": spent,
            },
        )


if __name__ == "__main__":
    main()
