from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path

NONE = "NONE"
VERTICALS = ("Goods", "Transport", "Realty", "Services")
SPACE = r"[ \t\u00a0\u202f\u2009]"
CURRENCY = (
    r"(?:руб(?:л(?:ей|я|ь))?\.?|р(?:уб)?\.?|₽|\$|€|(?:usd|eur|rub)(?![а-яa-z])|доллар(?:ов|а)?|евро)"
)
MILLION = (
    r"(?:миллион(?:ов|а)?|мильон(?:ов|а)?|миль|мил|млн|мл|м|лям(?:ов|а)?|лимон(?:ов|а)?|мульт(?:ов|а)?)"
)
SCALE = rf"(?:тысяч(?:ами|ей|у|и|а)?|тысч\.?|тыщ(?:у|и|а)?|т\.?{SPACE}*р(?:уб)?\.?|тыс\.?|т\.?|[kк]|млрд\.?|миллиард(?:ов|а)?|{MILLION}\.?|штук(?:и|у)?|косар(?:ей|я|ь))"
NUMBER = r"(?:\d{1,7}(?:[.,’\' \u00a0\u202f\u2009]\d{3})+|\d+(?:[.,’\']\d+)?)"
WORD = r"(?:одиннадцать|двенадцать|тринадцать|четырнадцать|пятнадцать|шестнадцать|семнадцать|восемнадцать|девятнадцать|двадцать|тридцать|сорок|пятьдесят|шестьдесят|семьдесят|восемьдесят|девяносто|двести|триста|четыреста|пятьсот|шестьсот|семьсот|восемьсот|девятьсот|сто|десять|девять|восемь|семь|шесть|пять|четыре|три|дв[ае]|од(?:ин|ну|на)|полторы|полтора|пол)"
WORD_UNIT = r"(?:сот(?:ен|ни|ню|ня|ку|ки|ка)|тыс(?:яч(?:у|и|а)?)?|млн|миллион(?:ов|а)?|лям(?:а|ов)?|лимон(?:а|ов)?|штук(?:у|и)?|косар(?:ей|я|ь)|[тк])"
SLANG = r"(?:полтинник(?:а|ов)?|сот(?:ен|ни|ню|ня|ку|ки|ка)|косар(?:ей|я|ь)|тысяч(?:у|и|а)?|миллион(?:ов|а)?|лям(?:а|ов)?|лимон(?:а|ов)?|четвертак|пят(?:ёр|ер)к(?:а|у|и)|десятк(?:а|у|и)|двушк(?:а|у|и)|трешк(?:а|у|и)|трёшк(?:а|у|и)|полляма|полмиллиона|полтыщи|полтысячи|тыщ(?:у|и|а)?)"
DIGITS = re.compile(NUMBER)
SUFFIXES = re.compile(
    rf"(?:[.,]{SPACE}*)?{SPACE}*(?:(?:{SCALE})(?![а-яёa-z])(?:{SPACE}*(?:{CURRENCY})(?![а-яёa-z]))?|(?:{CURRENCY})(?![а-яёa-z]))",
    re.IGNORECASE,
)
UNITS = re.compile(rf"{SPACE}+(?:{WORD_UNIT}|{CURRENCY})(?![а-яёa-z])", re.IGNORECASE)
WORDS = re.compile(rf"(?<![\w-])(?:{WORD}(?:{SPACE}+{WORD}){{0,3}}|{SLANG})(?![\w-])", re.IGNORECASE)
AMOUNT_TAIL = re.compile(
    rf"(?:(?<=\d)[–—-]{SPACE}*{NUMBER}|{SPACE}+{NUMBER})(?!\d)(?:{SUFFIXES.pattern})?", re.IGNORECASE
)
MILLION_TAIL = re.compile(
    rf"{SPACE}*(?:{NUMBER}|{WORD}(?:{SPACE}+{WORD}){{0,2}})(?!\w)(?:{SUFFIXES.pattern})?", re.IGNORECASE
)
PRICE_TAIL = re.compile(
    rf"{SPACE}*(?:(?:/|за{SPACE}+|в{SPACE}+)мес(?:яц)?\b|\+{SPACE}*(?:ку|к/у|сч[её]тчики)\b)",
    re.IGNORECASE,
)
PREFIX = re.compile(r"[$₽€][ \u00a0\u202f]*$")
PLACEHOLDER = re.compile(r"<[A-Z_]+(?:[^<>]{0,35})?>|\\u[0-9a-fA-F]{4}")
TOKEN = re.compile(r"[a-zа-яё]+|\d+|[^\w\s]")
MONEY = re.compile(
    r"\b(?:за|до|бюджет\w*|максимум|цена|предлага\w*|предлож\w*|забер\w*|отдад\w*|отдашь|торг\w*|устро\w*|договор\w*|куп\w*|налич\w*|уступ\w*|готов\w*)\b"
)
OFF_TOPIC = re.compile(
    r"\b(?:достав\w*|скидк\w*|доплат\w*|обмен\w*|км|кг|год\w*|метр\w*|этаж\w*|час\w*|площад\w*|размер\w*|пробег\w*)\b"
)
GREETING = re.compile(
    r"^\s*(?:(?:здра[а-яё]*|привет\w*|добр\w*\s+(?:день|утро|вечер|суток|времени\s+суток)|вечер\s+добр\w*|салам\w*|здарова)[ !.,)\n\t]*)+",
    re.IGNORECASE,
)
SCALE_THOUSAND = re.compile(r"(?<![а-яё])(?:тыс|[kк]|т(?:\.?р)?|штук|косар|тыщ)", re.IGNORECASE)
SCALE_MILLION = re.compile(rf"(?<![а-яё]){MILLION}(?![а-яё])", re.IGNORECASE)
SCALE_BILLION = re.compile(r"миллиард|млрд", re.IGNORECASE)
WORD_VALUES = dict(
    zip(
        [
            "один",
            "одна",
            "одну",
            "два",
            "две",
            "три",
            "четыре",
            "пять",
            "шесть",
            "семь",
            "восемь",
            "девять",
            "десять",
            "одиннадцать",
            "двенадцать",
            "тринадцать",
            "четырнадцать",
            "пятнадцать",
            "шестнадцать",
            "семнадцать",
            "восемнадцать",
            "девятнадцать",
            "двадцать",
            "тридцать",
            "сорок",
            "пятьдесят",
            "шестьдесят",
            "семьдесят",
            "восемьдесят",
            "девяносто",
            "сто",
            "двести",
            "триста",
            "четыреста",
            "пятьсот",
            "шестьсот",
            "семьсот",
            "восемьсот",
            "девятьсот",
        ],
        [1, 1, 1, 2, *range(2, 20), *range(20, 100, 10), *range(100, 1000, 100)],
        strict=True,
    )
) | {"пол": 0.5, "полтора": 1.5, "полторы": 1.5}


@dataclass(frozen=True, slots=True)
class Message:
    side: bool
    text: str


@dataclass(frozen=True, slots=True)
class Dialogue:
    chat_id: str
    vertical: str
    messages: tuple[Message, ...]
    target: str = NONE


@dataclass(frozen=True, slots=True)
class Candidate:
    message: int
    start: int
    end: int
    outer_start: int
    outer_end: int
    kind: str

    def span(self, message: str) -> str:
        return message[self.start : self.end]


def read_dialogues(path: Path, split: str) -> list[Dialogue]:
    def parse(rows: csv.DictReader) -> list[Dialogue]:
        return [
            Dialogue(
                row["chat_id"],
                row["vertical"],
                tuple(Message(item["side"], item["text"] or "") for item in json.loads(row["payload"])),
                row.get("target", NONE),
            )
            for row in rows
        ]

    if path.is_dir():
        with (path / f"{split}.csv").open(encoding="utf-8", newline="") as stream:
            return parse(csv.DictReader(stream))
    import io
    import zipfile

    with (
        zipfile.ZipFile(path) as archive,
        archive.open(f"{split}.csv") as raw,
        io.TextIOWrapper(raw, encoding="utf-8", newline="") as stream,
    ):
        return parse(csv.DictReader(stream))


def mask_placeholders(text: str) -> str:
    return PLACEHOLDER.sub(lambda m: " " * len(m.group()), text)


def numeric_candidates(text: str, index: int) -> list[Candidate]:
    result = []
    for match in DIGITS.finditer(text):
        start, end = match.span()
        prefix = PREFIX.search(text[max(0, start - 8) : start])
        outer_start = start if prefix is None else start - len(prefix.group())
        suffix = SUFFIXES.match(text, end)
        outer_end = end if suffix is None else suffix.end()
        spans = {(outer_start, outer_end): "full"}
        if (start, end) not in spans:
            spans[start, end] = "number"
        if suffix and suffix.group().endswith("."):
            spans[outer_start, outer_end - 1] = "no_dot"
        if suffix:
            currency = re.search(rf"{SPACE}+(?:{CURRENCY})$", suffix.group(), re.IGNORECASE)
            if currency:
                before_currency = end + currency.start()
                if before_currency > end:
                    spans[outer_start, before_currency] = "no_currency"
        if outer_end == end:
            joined = AMOUNT_TAIL.match(text, end)
            if joined and re.match(r"[–—-]", joined.group()):
                spans[outer_start, joined.end()] = "range"
        elif SCALE_MILLION.search(text[end:outer_end]):
            joined = MILLION_TAIL.match(text, outer_end)
            if joined:
                spans[outer_start, joined.end()] = "compound"
        tail = PRICE_TAIL.match(text, outer_end)
        if tail:
            spans[outer_start, tail.end()] = "price_tail"
        for (left, right), kind in spans.items():
            result.append(Candidate(index, left, right, outer_start, outer_end, kind))
    return result


def word_candidates(text: str, index: int) -> list[Candidate]:
    result = []
    for match in WORDS.finditer(text):
        start, end = match.span()
        suffix = UNITS.match(text, end)
        outer_end = suffix.end() if suffix else end
        result.append(Candidate(index, start, outer_end, start, outer_end, "word"))
        if suffix:
            result.append(Candidate(index, start, end, start, outer_end, "word_number"))
            currency = re.compile(rf"{SPACE}+{CURRENCY}(?![а-яёa-z])", re.IGNORECASE).match(
                text, outer_end
            )
            if currency:
                result.append(
                    Candidate(index, start, currency.end(), start, currency.end(), "word_currency")
                )
        elif scale_of(match.group()) >= 1000:
            joined = MILLION_TAIL.match(text, end)
            if joined:
                result.append(Candidate(index, start, joined.end(), start, joined.end(), "compound"))
    return result


def extract_candidates(dialogue: Dialogue) -> list[Candidate]:
    candidates = []
    for index, message in enumerate(dialogue.messages):
        if message.side:
            continue
        text = mask_placeholders(message.text)
        candidates.extend(numeric_candidates(text, index))
        candidates.extend(word_candidates(text, index))
    return candidates


def scale_of(text: str) -> int:
    if SCALE_BILLION.search(text):
        return 10**9
    if SCALE_MILLION.search(text):
        return 10**6
    if SCALE_THOUSAND.search(text):
        return 1000
    if re.search(r"сот", text, re.IGNORECASE):
        return 100
    return 1


def value_of(text: str, vertical: str = "") -> float:
    digits = DIGITS.search(text)
    scale = scale_of(text[digits.end() :] if digits else text)
    if digits:
        token = re.sub(r"[ \u00a0\u202f\u2009]", "", digits.group())
        if re.fullmatch(r"\d{1,7}(?:[.,’']\d{3})+", token):
            token = re.sub(r"[.,’']", "", token)
        value = float(re.sub(r"[,’']", ".", token))
    else:
        value = sum(
            WORD_VALUES.get(word.lower(), 0) for word in re.findall("[а-яё]+", text, re.IGNORECASE)
        )
        value = value or (0.5 if text.lower().startswith("пол") else 1)
    if scale == 1 and digits and not re.search(CURRENCY, text[digits.end() :], re.IGNORECASE):
        if vertical in ("Transport", "Realty") and value < 10000:
            scale = (
                10**6
                if digits and value < 20 and ("." in digits.group() or "," in digits.group())
                else 1000
            )
        if vertical == "Goods" and value < 20:
            scale = 1000
    return value * scale


def baseline(dialogue: Dialogue, candidates: list[Candidate]) -> str:
    accepted = []
    for c in candidates:
        if c.kind not in ("full", "word"):
            continue
        message = dialogue.messages[c.message].text
        left = GREETING.sub("", message[: c.outer_start].lower())
        right = message[c.outer_end :].lower()
        near_left = left[-60:]
        near_right = right[:50]
        if re.match(
            r"\s*(?:кг|км|мм|см|шт|метр\w*|этаж\w*|год\w*|час\w*|минут\w*|[хx×:]\s*\d)\b", near_right
        ):
            continue
        if OFF_TOPIC.search(near_left[-25:]) or re.match(r"\s*(?:не устроит|дорого)", near_right):
            continue
        after_offer = re.search(
            r"\b(?:за|до|максимум|бюджет|предлагаю|предложу|есть|только|давай(?:те)?|устроит|могу)\W*(?:всего\s+)?$",
            near_left,
        )
        before_offer = re.match(
            r"^[\s,.)!?]*(?:(?:не|сразу|сегодня|завтра|прямо сейчас)\s+){0,2}(?:забер|забир|отдад|отдашь|договор|продад|продашь|купл|устро|готов|подойд|возьм|рассмотр|налич)",
            near_right,
        )
        bare_amount = not left.strip(" \t\n,:!?()") and not right.strip(" \t\n,:!?()")
        if after_offer or before_offer or bare_amount:
            span = c.span(message)
            accepted.append((value_of(span, dialogue.vertical), c.kind == "full", -c.message, span))
    return max(accepted)[-1] if accepted else NONE


def metrics(dialogues: list[Dialogue], predictions: list[str]) -> dict[str, float]:
    counts = {vertical: [0, 0, 0] for vertical in VERTICALS}
    for dialogue, prediction in zip(dialogues, predictions, strict=True):
        count = counts[dialogue.vertical]
        count[0] += prediction != NONE
        count[1] += dialogue.target != NONE
        count[2] += prediction != NONE and prediction == dialogue.target
    result = {
        vertical: 2 * correct / (predicted + actual) if predicted + actual else 0.0
        for vertical, (predicted, actual, correct) in counts.items()
    }
    return {"macro": sum(result.values()) / len(VERTICALS), **result}
