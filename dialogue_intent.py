from __future__ import annotations

import re

import numpy as np
from sklearn.feature_extraction import FeatureHasher
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from extract_prices import NONE, TOKEN, Dialogue, mask_placeholders
from features import INTENT_PATTERNS, normalized
from solve import SEED

CURRENCY_PATTERN = re.compile(r"\d[.,\d\s]*\s*(?:тыс\b|руб\b|млн\b|[рRкk]\b|₽)", re.IGNORECASE)
HAS_NUMBER = re.compile(r"\d")


def dialogue_features(dialogue: Dialogue) -> dict[str, float]:
    features = {f"vertical:{dialogue.vertical}": 1.0}
    counts = [0, 0]
    number_counts = [0, 0]
    for turn in (
        *range(min(10, len(dialogue.messages))),
        *range(max(10, len(dialogue.messages) - 8), len(dialogue.messages)),
    ):
        message = dialogue.messages[turn]
        side = int(message.side)
        role = "seller" if side else "buyer"
        prefix = "opening" if turn < 2 else "later"
        original = mask_placeholders(message.text)
        words = TOKEN.findall(normalized(original[:520]))
        counts[side] += 1
        number_counts[side] += bool(HAS_NUMBER.search(original))
        for source, value in (
            (role, float(bool(CURRENCY_PATTERN.search(original)))),
            (role + ":" + prefix, float(bool(HAS_NUMBER.search(original)))),
        ):
            if value:
                features[f"{source}:money_or_number"] = value
        for name, pattern in INTENT_PATTERNS.items():
            if pattern.search(original.lower()):
                features[f"{role}:intent:{name}"] = 1.0
                features[f"{dialogue.vertical}:{role}:intent:{name}"] = 1.0
        for width in range(1, 4):
            for start in range(len(words) - width + 1):
                phrase = " ".join(words[start : start + width])
                features[f"{role}:{phrase}"] = 1.0
                if width < 3:
                    features[f"{role}:{prefix}:{phrase}"] = 1.0
    for side in (0, 1):
        features[f"turns:{side}:{min(counts[side], 8)}"] = 1.0
        features[f"with_number:{side}:{min(number_counts[side], 5)}"] = 1.0
    return features


def intent_scores(splits) -> tuple[np.ndarray, ...]:
    train, _, _ = splits
    hasher = FeatureHasher(n_features=2**19, alternate_sign=True, input_type="dict", dtype=np.float32)
    training = hasher.transform(dialogue_features(d) for d in train.dataset.dialogues)
    labels = np.array([d.target != NONE for d in train.dataset.dialogues])
    fit, _ = train_test_split(
        np.arange(len(labels)), test_size=0.22, random_state=SEED, stratify=train.dataset.strata
    )
    model = LogisticRegression(C=0.36, solver="liblinear", max_iter=200, random_state=SEED)
    model.fit(training[fit], labels[fit])
    predictions = [model.predict_proba(training[train.indices])[:, 1]]
    for split in splits[1:]:
        features = hasher.transform(dialogue_features(d) for d in split.dialogues)
        predictions.append(model.predict_proba(features)[:, 1])
    return tuple(predictions)
