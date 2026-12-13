from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from itertools import pairwise

from extract_prices import (
    GREETING,
    MONEY,
    OFF_TOPIC,
    TOKEN,
    Candidate,
    Dialogue,
    mask_placeholders,
    scale_of,
    value_of,
)

CONTEXT_PATTERNS = {
    "offer": r"предлож|предлага|забер|забир|отдад|отдашь|договор|продад|продашь|купил|куплю|купить|возьму|возьм[её]те|соглас|возм|рассмотр|подойд[её]т|устроит|готов",
    "budget": r"бюджет|максимум|край\b|на руках|потян|располага|могу|есть только|только есть|хватит|предел|не больше|не дороже",
    "bargain": r"торг|уступ|скин|скиды|сниз|дешевл|подвин|последн[яю]|минимал|цен[аеуы]|дорог",
    "conditional": r"\b(?:если|если что|в случае|когда|сможете|можно|возможно|может|давайте|давай|реально|вариант|интересно)\b",
    "discount": r"скид|скин|доплат|обмен|аванс|залог|разниц",
    "delivery": r"достав|пересыл|почт|курьер|самовывоз|комисси|транспортн",
    "physical": r"километр|квадрат|сантиметр|кг\b|км\b|мм\b|см\b|этаж|площад|пробег|\b(?:м[²2]|кв\.?|размер|год|года|году)\b",
    "time": r"\b(?:[чc]|час\w*|минут\w*|месяц\w*|недел\w*|сегодня|завтра|вечер\w*|утра|пятниц\w*)\b",
    "count": r"\b(?:штук\w*|шт|комплект\w*|упаков\w*|челове\w*|чел|комнат\w*|пар\w*|групп\w*)\b",
    "accept": r"соглас|договорились|берите|забирайте|подходит|по рукам|приезжайте|устраивает",
    "reject": r"дорого|не интерес|не актуал|не продам|нет,|не смогу|отказ|маловато|мало|дороже",
    "location": r"адрес|улиц|дом[ае]?\b|квартир|подъезд|метро|остановк|офис|район|находит",
    "payment": r"налич|оплат|перевод|деньги|\bруб\w*|\bр\b|₽|\bсумм[аеуы]",
    "range_high": r"(?:\bдо|[–—-])\s*$",
    "range_low": r"^\s*(?:до\b|[–—-])",
    "question": r"\?|❓",
    "preposition": r"\b(?:за|до|от|по|на|в|с|к)\s*$",
}
PATTERNS = {name: re.compile(pattern) for name, pattern in CONTEXT_PATTERNS.items()}
CANDIDATE_KINDS = (
    "full",
    "number",
    "no_dot",
    "no_currency",
    "word",
    "word_number",
    "range",
    "compound",
    "price_tail",
    "word_currency",
)
TOKEN_SHAPE = re.compile(r"\d+")
SPACE_RUN = re.compile(r"\s+")
SELLER_PRICE = re.compile(r"\d+(?:[., ]\d+)*")
PUNCTUATION = re.compile(r"[\s,.!?()❓…:;]+")
INTENTS = {
    "budget": r"бюджет|располага|потолок|максимум|сумма на руках|заплат|потян",
    "offer": r"(?:могу|готов|давайте|давай|смогу).{0,35}(?:взять|забра|куп|заплат)|отдад|договор",
    "seller_role": r"продам|хочу продать|не нужен|выкупите|выкупить|купите у|могу отдать|возьмете|возьмёте",
    "other_quote": r"(?:где-то|в другом|в другом месте|мне|мне тут|нам|уже).{0,50}(?:предложи|назва|наш[её]л|купил|заказа)",
    "rejection": r"дорого|не потян|не устро|не подходит|нет возможности|отказ|за такие деньги",
    "quantity": r"\b(?:шт(?:ук[аи]?)?|тираж|штук|экземпляр\w*|слайд\w*|карточк\w*|копи[ийя])\b",
    "units": r"\b(?:кг|км|мм|см|мл|м²|кв\.?|час\w*|сутк\w*|минут\w*|дней|метр\w*)\b",
    "service": r"цен[ауе]|стоимост|тариф|ценник|ремонт|изготов|работ[аыуе]|материал|покрыт|достав|установ|консульт",
    "offer_reply": r"соглас|договорились|за столько|за такую сумму|не смогу|не возьм|маловато|без торга",
}
INTENT_PATTERNS = {name: re.compile(pattern) for name, pattern in INTENTS.items()}
CLAUSE_BOUNDARY = re.compile(r"(?<!\d)[.!?;\n]|[.!?;\n](?!\d)")
QUANTITY_SUFFIX = re.compile(r"^[\s.)]*(?:шт|штук|мл|кг|км|мм|см|карточ[ке]|экземпляр|слайд)(?:\b|[.])")


@dataclass(frozen=True, slots=True)
class Context:
    text: str
    left: str
    right: str
    previous: str
    following: str

    @classmethod
    def for_candidate(cls, dialogue: Dialogue, candidate: Candidate, texts: list[str]) -> Context:
        index = candidate.message
        message = texts[index]
        previous = (
            ("s " if dialogue.messages[index - 1].side else "b ") + texts[index - 1] if index else ""
        )
        following = (
            ("s " if dialogue.messages[index + 1].side else "b ") + texts[index + 1]
            if index + 1 < len(texts)
            else ""
        )
        return cls(message, message[: candidate.start], message[candidate.end :], previous, following)


def normalized(text: str) -> str:
    return SPACE_RUN.sub(" ", TOKEN_SHAPE.sub("0", text.lower().replace("ё", "е"))).strip()


def signature(text: str) -> str:
    return TOKEN_SHAPE.sub(lambda match: str(min(len(match.group()), 8)), text.lower())


def compact_ratio(numerator: int, denominator: int) -> float:
    return numerator / max(denominator, 1)


def lexical_features(context: Context, span: str, vertical: str) -> dict[str, float]:
    result = {}

    def add(template: str, value: str) -> None:
        result[template + "=" + value] = 1.0

    def word_ngrams(template: str, tokens: list[str], limit: int) -> None:
        for width in range(1, limit + 1):
            for first in range(len(tokens) - width + 1):
                add(template, " ".join(tokens[first : first + width]))

    left = normalized(GREETING.sub("", context.left))
    right = normalized(context.right)
    left_tokens = TOKEN.findall(left)
    right_tokens = TOKEN.findall(right)
    add("amount_shape", signature(span))
    add("amount_key", span.lower())
    add("category_shape", vertical + ":" + signature(span))
    for side, text, words in (
        ("left", left[-55:], left_tokens[-9:]),
        ("right", right[:55], right_tokens[:9]),
    ):
        word_ngrams(side, words, 3)
        for width in (3, 4, 5):
            for offset in range(len(text) - width + 1):
                add(f"{side}_char{width}", text[offset : offset + width])
    for width in range(1, 7):
        add(f"left_edge{width}", " ".join(left_tokens[-width:]))
        add(f"right_edge{width}", " ".join(right_tokens[:width]))
        add(f"joint{width}", " ".join(left_tokens[-width:] + ["<price>"] + right_tokens[:width]))
    for width in (2, 3, 4, 5, 6, 8, 12, 16):
        add(f"left_end{width}", left[-width:])
        add(f"right_start{width}", right[:width])
    for template, text in (("prev", context.previous), ("next", context.following)):
        words = TOKEN.findall(normalized(text)[:240])
        word_ngrams(template, words, 2)
    return result


def dense_features(
    dialogue: Dialogue,
    candidates: list[Candidate],
    texts: list[str],
) -> list[tuple[list[float], dict[str, float]]]:
    original = [dialogue.messages[c.message].text for c in candidates]
    spans = [c.span(message) for c, message in zip(candidates, original, strict=True)]
    values = [value_of(span, dialogue.vertical) for span in spans]
    repetition = Counter(spans)
    positions = Counter((c.message, c.outer_start) for c in candidates)
    distinct_positions = sorted(positions)
    message_positions = Counter(message for message, _ in distinct_positions)
    message_count = len(dialogue.messages)
    speaker_changes = sum(a.side != b.side for a, b in zip(dialogue.messages, dialogue.messages[1:]))
    seller_messages = [text for m, text in zip(dialogue.messages, texts, strict=True) if m.side]
    seller_values = {
        value_of(match.group(), dialogue.vertical)
        for text in seller_messages
        for match in SELLER_PRICE.finditer(text)
    }
    result = []
    for c, span, value in zip(candidates, spans, values, strict=True):
        context = Context.for_candidate(dialogue, c, texts)
        local_left = GREETING.sub("", context.left)
        key = (c.message, c.outer_start)
        left_to_price = c.start == c.outer_start
        right_to_price = c.end >= c.outer_end
        features = (
            [
                float(dialogue.vertical == category)
                for category in ("Goods", "Transport", "Realty", "Services")
            ]
            + [float(c.kind == kind) for kind in CANDIDATE_KINDS]
            + [
                len(span),
                len(context.text),
                len(context.left),
                len(context.right),
                len(local_left),
                len(TOKEN.findall(local_left)),
                len(TOKEN.findall(context.right)),
                sum(char.isdigit() for char in span),
                sum(char.isalpha() for char in span),
                float(any(char.isspace() for char in span)),
                float("," in span),
                float("." in span),
                float(bool(re.search(r"[₽$€]", span))),
                math.log10(scale_of(span)),
                math.log1p(value),
                float(c.start > 0 and context.left[-1].isalnum()),
                float(bool(context.right and context.right[0].isalnum())),
                left_to_price,
                right_to_price,
                c.outer_end - c.outer_start,
                float(span.endswith(".")),
                float(not PUNCTUATION.sub("", local_left)),
                float(not PUNCTUATION.sub("", context.right)),
                compact_ratio(c.start, len(context.text)),
                c.message,
                message_count - c.message - 1,
                compact_ratio(c.message, message_count - 1),
                message_count,
                speaker_changes,
                len(seller_messages),
                len(candidates),
                len(distinct_positions),
                positions[key],
                message_positions[c.message],
                distinct_positions.index(key),
                repetition[span],
                math.log1p(max(values, default=0.0)),
                compact_ratio(sum(other <= value for other in values), len(values)),
                float(value in seller_values),
                float(any(span.lower() in msg for msg in seller_messages)),
                bool(MONEY.search(local_left[-50:] + " " + context.right[:50])),
                bool(OFF_TOPIC.search(local_left[-25:] + " " + context.right[:25])),
                len(context.previous),
                len(context.following),
                context.previous.startswith("s "),
                context.following.startswith("s "),
            ]
        )
        for fragment in (
            local_left[-20:],
            local_left[-65:],
            context.right[:22],
            context.right[:65],
            context.previous[:230],
            context.following[:230],
        ):
            features.extend(float(bool(pattern.search(fragment))) for pattern in PATTERNS.values())
        sparse = lexical_features(context, span, dialogue.vertical)
        for index, feature in enumerate(features):
            if index < 14:
                if feature:
                    sparse[f"indicator={index}"] = 1.0
            elif feature:
                bucket = round(math.log1p(abs(feature)) * 2)
                sparse[f"bucket={index}:{bucket}"] = 1.0
                sparse[f"category_bucket={dialogue.vertical}:{index}:{bucket}"] = 1.0
        result.append((features, sparse))
    return result


def feature_rows(
    dialogue: Dialogue, candidates: list[Candidate], *, contextual: bool = False
) -> list[tuple[list[float], dict[str, float]]]:
    texts = [mask_placeholders(message.text).lower() for message in dialogue.messages]
    features = dense_features(dialogue, candidates, texts)
    if not contextual or not candidates:
        return features
    for (flags, terms), (numbers, words) in zip(
        conversation_features(dialogue, candidates, texts), features, strict=True
    ):
        numbers.extend(flags)
        words.update(terms)
    return features


def neighboring_sellers(dialogue: Dialogue, texts: list[str]) -> tuple[list[str], list[str]]:
    def closest(reverse: bool) -> list[str]:
        last = ""
        neighbors = [""] * len(texts)
        order = range(len(texts) - 1, -1, -1) if reverse else range(len(texts))
        for index in order:
            neighbors[index] = last
            if dialogue.messages[index].side and texts[index].strip():
                last = texts[index][:420]
        return neighbors

    return closest(False), closest(True)


def conversation_features(
    dialogue: Dialogue, candidates: list[Candidate], texts: list[str]
) -> list[tuple[list[float], dict[str, float]]]:
    previous, following = neighboring_sellers(dialogue, texts)
    opening = " ".join(
        text[:250]
        for message, text in zip(dialogue.messages[:4], texts[:4], strict=True)
        if not message.side
    )
    result = []
    for c in candidates:
        current = texts[c.message]
        left = CLAUSE_BOUNDARY.split(current[max(0, c.start - 160) : c.start])[-1]
        right = CLAUSE_BOUNDARY.split(current[c.end : c.end + 160])[0]
        span = c.span(current)
        previous_text, following_text = previous[c.message], following[c.message]
        sections = {
            "clause": left + " amount " + right,
            "opening": opening,
            "previous_seller": previous_text,
            "following_seller": following_text,
        }
        sparse = {}
        dense = [
            len(left),
            len(right),
            len(previous_text),
            len(following_text),
            float(bool(QUANTITY_SUFFIX.match(current[c.outer_end :]))),
            float(bool(QUANTITY_SUFFIX.match(right))),
            float(bool(span and re.search(r"(?<!\d)" + re.escape(span) + r"(?!\d)", previous_text))),
            float(bool(span and re.search(r"(?<!\d)" + re.escape(span) + r"(?!\d)", following_text))),
        ]
        for source, text in sections.items():
            for name, pattern in INTENT_PATTERNS.items():
                hit = bool(pattern.search(text))
                dense.append(float(hit))
                if hit:
                    sparse[f"{source}_intent={name}"] = 1.0
                    sparse[f"{dialogue.vertical}_{source}_intent={name}"] = 1.0
            words = TOKEN.findall(normalized(text))
            for word in words:
                sparse[f"{source}_term={word}"] = 1.0
            for before, after in pairwise(words):
                sparse[f"{source}_pair={before} {after}"] = 1.0
        result.append((dense, sparse))
    return result
