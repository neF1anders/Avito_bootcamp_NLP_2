from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.special import expit

from extract_prices import (
    NONE,
    VERTICALS,
    Dialogue,
    mask_placeholders,
    metrics,
    numeric_candidates,
    read_dialogues,
    scale_of,
    value_of,
)
from refine import ROUND_TWO_WEIGHTS, logits, neural_scores
from solve import Dataset, report

MODEL = "anthropic/claude-sonnet-4.6"
ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"
RULES = (
    "Выбери наиболее высокую цену, которую покупатель сам предлагает или явно принимает за обсуждаемую сделку. "
    "Он может отказать в большей цене или повторить цену продавца без согласия, тогда такое число пропускай. "
    "Скидка, доставка отдельно, тираж, размеры, цена другой сделки и предложение самого покупателя продать свой товар не подходят. "
    "Цена за единицу подходящей услуги допустима, если покупатель её предлагает или принимает. Числа заменены метками N1 и т. п. "
    "Порядок величин указан от большей к меньшей. [число] не входит в варианты. Если вариантов для ответа нет, выбери 0. "
    "Реплики состоят из нормализованных слов. Код варианта относится к исходному фрагменту и его оформлению, "
    "при равной величине с одной позиции предпочитай полную сумму с валютой или разрядностью."
)
AIRLOCK = re.compile(r"[а-яёА-ЯЁ]+|[\d.,]+|[?!₽$€%]|[—–-]")
SUFFIX_CURRENCY = re.compile(r"(?:руб(?:ль|ля|лей)?|₽|(?<=\d)р\.?|доллар|евро)", re.IGNORECASE)
WORD_GROUPS = {
    "здравствуйте": "здраств здравств привет добрый добр",
    "готов купить": "куплю купил купила готовкуп",
    "купить": "купить покупать приобрет",
    "купите": "купите покупает выкуп",
    "готов забрать": "заберу забир возьму забрать взял взяла",
    "возьмёте": "возьмете возьмёте возьмешь возьмёшь",
    "можете сделать": "сделаете изготовите почините обработаете выполните",
    "продам": "продам продаю продал продала продаем",
    "продадите": "продадите продашь продадут",
    "продать": "продать продавать",
    "отдам": "отдам отдадим",
    "отдадите": "отдадите отдашь",
    "отдать": "отдать отдавать",
    "сколько": "сколь почем почём",
    "цена": "цен стоим расцен",
    "торг": "торг подвин уступ",
    "скидка": "скид скин скиды дешевл",
    "дорого": "дорог дорогов",
    "предлагаю": "предлага предложу предложим",
    "предложили": "предложили предлагали назвали оценила оценил",
    "обсудить": "договор договарива соглас согласен согласна устраив устроит подходит подойдет подойдёт",
    "оплата": "заплач оплат налом налич перевод плачу заплат",
    "бюджет": "бюджет располага потолок максимум миним край хватает хватит карман",
    "обмен": "обмен поменя махнем махнём",
    "доплата": "доплат доплач разниц",
    "доставка": "достав перевез грузчик грузопер пересыл почта отправ самовывоз транспортиров",
    "время": "врем час минут недел месяц сутки суток завтра сегодня день дней вечер утро",
    "брак": "брак сломан ремонтировал износ поврежден пробег",
    "объём или размер": "объем объём метров метр километр квадрат высот ширин длин кг мл литр сантим",
    "количество": "штук шт тираж стопк набор комплект количеств",
    "услуга": "услуг работ ремонтом ремонт уборк массаж покрас стриж монтаж установ изготов",
    "материалы": "материал запчаст детал краск кабел",
    "аренда": "аренд сниму съем съём сдаю сдам комнат квартир прожив залог коммунал",
    "автомобиль": "машин авто мотор двигател колес колёс",
    "товар": "товар телефон ноутбук компьютер велосипед одежд",
    "аванс": "аванс предоплат рассроч задат",
    "за рубежом": "доллар евро",
    "до": "до",
    "от": "от",
    "за": "за",
    "по": "по",
    "не": "не",
    "нет": "нет",
    "да": "да",
    "это": "это",
    "если": "если",
    "только": "только",
    "ли": "ли",
    "могу": "могу можем смогу сможем сможете",
    "можно": "можно возможн",
    "есть": "есть имею имеется",
    "ещё": "ещё еще",
    "больше": "больше дороже выше",
    "меньше": "меньше ниже",
    "включено": "вход включ вместе",
    "отдельно": "отдель",
    "пересчёт": "пересчет пересчёт посчитайте посчитать",
    "отказ": "отказ неинтерес пасс пасибо",
    "договорились": "договорились согласились",
    "мне": "мне нам",
    "у меня": "у меня",
    "уже": "уже",
    "нашёл": "нашел нашёл нашла нашелся нашёлся заказали заказал",
    "другой": "друг сторон",
    "ваш": "ваш",
    "свой": "сво",
    "хочу": "хочу хотел хочу",
    "давайте": "давай",
    "интересует": "интерес",
    "нужно": "нуж",
    "куда": "куда",
    "когда": "когда",
    "как": "как",
    "что": "что",
}
EXACT = {stem: label for label, stems in WORD_GROUPS.items() for stem in stems.split()}
PREFIXES = sorted(
    ((stem, label) for stem, label in EXACT.items() if len(stem) >= 4),
    key=lambda row: len(row[0]),
    reverse=True,
)


def project_words(text: str) -> list[str]:
    words = []
    for token in AIRLOCK.findall(text.lower()):
        if token in ("?", "!", "-"):
            label = token
        elif any(ch.isdigit() for ch in token):
            label = "[число]"
        elif token in ("%", "₽", "$", "€"):
            label = {"%": "процент", "₽": "рубли", "$": "валюта", "€": "валюта"}[token]
        else:
            label = EXACT.get(token) or next((v for p, v in PREFIXES if token.startswith(p)), "")
        if label and (not words or words[-1] != label):
            words.append(label)
    return words


@dataclass(frozen=True, slots=True)
class Item:
    span: str
    row: int
    amount_rank: float
    score: float


@dataclass(frozen=True, slots=True)
class Case:
    dialogue: Dialogue
    options: tuple[Item, ...]
    baseline: str
    confidence: float


def collect_cases(
    dataset: Dataset,
    scores: np.ndarray,
    preds: dict[str, str],
    limit: int,
    *,
    category: str | None = None,
) -> list[Case]:
    rng = np.random.default_rng(87122)
    ranked = []
    for i, dialogue in enumerate(dataset.dialogues):
        first, last = dataset.bounds(i)
        if first == last:
            continue
        order = sorted(range(first, last), key=lambda row: -scores[row])
        best = float(scores[order[0]])
        predicted = preds[dialogue.chat_id]
        if not (0.09 <= best <= 0.84):
            continue
        rows = {}
        for row in order:
            if len(rows) == 6:
                break
            rows.setdefault(dataset.spans[row], row)
        choices = [
            Item(span, row, value_of(span, dialogue.vertical), float(scores[row]))
            for span, row in rows.items()
        ]
        rng.shuffle(choices)
        ranked.append(Case(dialogue, tuple(choices), predicted, best))
    subset = []
    original_limit = 40 if category else limit
    for vertical, target_count in zip(VERTICALS, (7, 7, 7, 19), strict=True):
        group = [case for case in ranked if case.dialogue.vertical == vertical]
        count = min(len(group), max(1, round(original_limit * target_count / 40)))
        subset.extend(group[i] for i in rng.choice(len(group), count, replace=False))
    rng.shuffle(subset)
    if category is None:
        return subset[:limit]
    original = {case.dialogue.chat_id for case in subset}
    remaining = [
        case
        for case in ranked
        if case.dialogue.vertical == category and case.dialogue.chat_id not in original
    ]
    count = min(limit, len(remaining))
    return [remaining[i] for i in rng.choice(len(remaining), count, replace=False)]


def safe_prompt(dataset: Dataset, case: Case, *, hint: bool = False, rich: bool = False) -> str:
    references = {}
    format_lines = []
    for i, item in enumerate(case.options, 1):
        c = dataset.candidates[item.row]
        references.setdefault(c.message, []).append((c.start, c.end, f"N{i}"))
        presentation = (
            "с валютой"
            if SUFFIX_CURRENCY.search(item.span)
            else "с разрядностью"
            if scale_of(item.span) > 1
            else "без обозначения"
        )
        format_lines.append(f"N{i}: {presentation}")
    hot = set(references)
    nearby = {j for i in hot for j in range(max(0, i - 2), min(len(case.dialogue.messages), i + 3))}
    selected = sorted(
        nearby | {0}, key=lambda i: (i not in hot, min((abs(i - j) for j in hot), default=0), i)
    )[:18]
    lines = []
    for i in sorted(selected):
        message = case.dialogue.messages[i]
        spans = sorted(references.get(i, []))
        previous = 0
        words = []
        for first, last, marker in spans:
            words.extend(project_words(message.text[previous:first] if first >= previous else ""))
            words.append(marker)
            previous = max(previous, last)
        words.extend(project_words(message.text[previous:]))
        if words:
            role = "Продавец" if message.side else "Покупатель"
            line = " ".join(words[:26] if not spans else words[:39])
            if rich and message.side:
                values = seller_references(message.text, case)
                if values:
                    line += " [совпадает с " + " ".join(values) + "]"
            lines.append(f"{role}: " + line)
    maxima = sorted(range(len(case.options)), key=lambda i: -case.options[i].amount_rank)
    order = " ".join("N" + str(i + 1) for i in maxima)
    prefix = f"Категория: {case.dialogue.vertical}\nПорядок величин: {order}\n" + "; ".join(format_lines)
    if hint:
        suggestion = next((i for i, item in enumerate(case.options, 1) if item.span == case.baseline), 0)
        prefix += (
            f"\nИзвлекатель предложил {suggestion}. Сохрани этот ответ, если по сокращённому "
            "контексту недостаточно оснований для замены. Меняй только при ясном признаке предложения, "
            "согласия на сумму или признаке того, что число относится к другой цели."
        )
    if rich:
        prefix += (
            "\nПометка «совпадает с N» означает, что продавец написал ту же сумму. Она не считается согласием "
            "покупателя. Если несколько N стоят подряд в одном месте реплики, это разные границы одной суммы."
        )
    return prefix + "\n" + "\n".join(lines)[:2200]


def seller_references(text: str, case: Case) -> list[str]:
    clean = mask_placeholders(text)
    buyer_values = {round(item.amount_rank, 3) for item in case.options if item.amount_rank > 0}
    matches = {
        round(value_of(c.span(clean), case.dialogue.vertical), 3) for c in numeric_candidates(clean, 0)
    }
    matched = buyer_values & matches
    return [f"N{i}" for i, item in enumerate(case.options, 1) if round(item.amount_rank, 3) in matched]


def get_key(path: Path) -> str:
    from_env = os.environ.get("OPENROUTER_API_KEY")
    if from_env:
        return from_env
    for line in path.read_text(encoding="utf-8").splitlines():
        name, sep, value = line.removeprefix("export ").partition("=")
        if sep and name.strip() in {"OPENROUTER_API_KEY", "OPENROUTER_KEY", "OPENROUTER_TOKEN"}:
            key = value.strip().strip('"').strip("'")
            if key:
                return key
    raise RuntimeError("Ключ OpenRouter не найден")


def query(key: str, text: str, model: str, max_tokens: int = 112) -> tuple[int | None, float]:
    if len(text) > 3000:
        raise ValueError("Контекст пилота слишком велик")
    schema = {
        "type": "object",
        "properties": {"choice": {"type": "integer"}},
        "required": ["choice"],
        "additionalProperties": False,
    }
    payload = {
        "model": model,
        "max_tokens": max_tokens,
        "temperature": 0,
        "messages": [{"role": "system", "content": RULES}, {"role": "user", "content": text}],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "selection", "strict": True, "schema": schema},
        },
        "provider": {
            "data_collection": "deny",
            "zdr": True,
            "require_parameters": True,
            "max_price": {"prompt": 3.2, "completion": 16.0},
        },
    }
    request = urllib.request.Request(
        ENDPOINT,
        data=json.dumps(payload, ensure_ascii=False).encode(),
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=40) as response:
            result = json.load(response)
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"OpenRouter HTTP {error.code}") from None
    if not result.get("choices"):
        raise RuntimeError("OpenRouter не вернул выбор")
    content = result["choices"][0]["message"]["content"]
    cost = float(result.get("usage", {}).get("cost") or 0.0)
    if not content:
        return None, cost
    return int(json.loads(content)["choice"]), cost


def validation_scores(root: Path) -> np.ndarray:
    with np.load(root / "classic.npz") as classic, np.load(root / "context.npz") as context:
        sources = [classic["val_stack"], context["val_stack"]]
    sources.extend(neural_scores(root / p)[1] for p in ("rubert", "rubert-tuned", "rubert-long"))
    return expit(sum(w * logits(s) for w, s in zip(ROUND_TWO_WEIGHTS, sources, strict=True)))


def run(args: argparse.Namespace) -> None:
    key = get_key(args.key_file)
    synthetic = (
        "Категория: Services\nПорядок величин: N2 N1\nПокупатель: за N1 готов оплатить?\n"
        "Продавец: дороже [число]\nПокупатель: нет максимум N2"
    )
    choice, cost = query(key, synthetic, args.model, args.max_tokens)
    report("synthetic", {"correct": choice == 2, "cost_usd": cost})
    if args.synthetic_only:
        return
    dialogues = read_dialogues(args.data, "val")
    data = Dataset.from_dialogues(dialogues)
    with args.v2_validation.open(encoding="utf-8", newline="") as stream:
        baseline = {row["chat_id"]: row["target_price"] for row in csv.DictReader(stream)}
    cases = collect_cases(
        data, validation_scores(args.artifacts), baseline, args.limit, category=args.category
    )
    if args.replace_only:
        cases = [case for case in cases if case.baseline != NONE]
    used, responses = [], []
    failures = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0, len(cases), 4):
            if cost >= args.budget:
                break
            group = cases[start : start + 4]
            jobs = [
                pool.submit(
                    query,
                    key,
                    safe_prompt(data, case, hint=args.hint, rich=args.rich),
                    args.model,
                    args.max_tokens,
                )
                for case in group
            ]
            for case, job in zip(group, jobs, strict=True):
                try:
                    chosen, fee = job.result()
                    if chosen is None or not 0 <= chosen <= len(case.options):
                        failures += 1
                        reply = case.baseline
                    elif args.replace_only and not chosen:
                        reply = case.baseline
                    else:
                        reply = case.options[chosen - 1].span if chosen else NONE
                except (ValueError, RuntimeError, KeyError, TypeError, TimeoutError) as error:
                    failures += 1
                    report("request_failed", {"type": type(error).__name__})
                    reply, fee = case.baseline, 0.0
                cost += fee
                used.append(case)
                responses.append(reply)
    dialogs = [case.dialogue for case in used]
    previous = [case.baseline for case in used]
    possible = [
        case.dialogue.target
        if case.dialogue.target in {option.span for option in case.options}
        else NONE
        for case in used
    ]
    summary = {
        "model": args.model,
        "sample": len(used),
        "failed": failures,
        "hint": args.hint,
        "rich": args.rich,
        "replace_only": args.replace_only,
        "changed": sum(x != y for x, y in zip(previous, responses, strict=True)),
        "cost_usd": cost,
        "baseline": metrics(dialogs, previous),
        "pilot": metrics(dialogs, responses),
        "covered_oracle": metrics(dialogs, possible),
        "labeled_price": sum(dialogue.target != NONE for dialogue in dialogs),
    }
    if args.category:
        revised = {case.dialogue.chat_id: answer for case, answer in zip(used, responses, strict=True)}
        summary["unchanged_plus_pilot"] = metrics(
            dialogues, [revised.get(d.chat_id, baseline[d.chat_id]) for d in dialogues]
        )
        summary["exact_changed"] = {
            "gained": sum(
                before != case.dialogue.target == after and after != NONE
                for case, before, after in zip(used, previous, responses, strict=True)
            ),
            "lost": sum(
                after != case.dialogue.target == before and before != NONE
                for case, before, after in zip(used, previous, responses, strict=True)
            ),
        }
    report("router", summary)


def main() -> None:
    parser = argparse.ArgumentParser(description="Пилот OpenRouter на нормализованных спорных диалогах")
    parser.add_argument("--data", type=Path, default=Path("Данные_для_кандидатов.zip"))
    parser.add_argument("--key-file", type=Path, default=Path(".env"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument(
        "--v2-validation", type=Path, default=Path("submissions/v2/validation-answer.csv")
    )
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--limit", type=int, choices=range(4, 101), default=40, metavar="4..100")
    parser.add_argument("--category", choices=VERTICALS)
    parser.add_argument("--synthetic-only", action="store_true")
    parser.add_argument("--hint", action="store_true")
    parser.add_argument("--rich", action="store_true")
    parser.add_argument("--replace-only", action="store_true")
    parser.add_argument("--max-tokens", type=int, choices=(112, 224), default=112)
    parser.add_argument("--budget", type=float, default=0.25)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
