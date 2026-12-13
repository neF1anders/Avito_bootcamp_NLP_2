#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

# Воспроизведение основного решения (раунд 2).
command -v uv >/dev/null || { echo 'Не найден uv' >&2; exit 1; }
for file in pyproject.toml uv.lock transformer.py compare.py 'Данные_для_кандидатов.zip' \
  pretrained/rubert-tiny2/config.json pretrained/rubert-tiny2/vocab.txt \
  pretrained/rubert-tiny2/model.safetensors; do
  [[ -f "$file" ]] || { echo "Не найден файл: $file" >&2; exit 1; }
done

uv sync --locked

mkdir -p artifacts submissions/v2
uv run --with torch python transformer.py \
  --weights pretrained/rubert-tiny2 --artifacts artifacts/rubert --output artifacts/rubert.csv
uv run --with torch python transformer.py \
  --weights pretrained/rubert-tiny2 --artifacts artifacts/rubert-tuned \
  --epochs 5 --batch 48 --seed 6239 --train-embeddings --output artifacts/rubert-tuned.csv
uv run --with torch python transformer.py \
  --weights pretrained/rubert-tiny2 --artifacts artifacts/rubert-long \
  --batch 48 --extended-context --output artifacts/rubert-long.csv
OMP_NUM_THREADS=3 uv run --locked python compare.py --mode classic --output artifacts/classic.npz
OMP_NUM_THREADS=3 uv run --locked python compare.py --mode context --output artifacts/context.npz
uv run --locked python compare.py --mode blend --classic artifacts/classic.npz \
  --context artifacts/context.npz --neural artifacts/rubert --second-neural artifacts/rubert-tuned \
  --long-neural artifacts/rubert-long --output submissions/v2/answer.csv

echo 'Готово: submissions/v2/answer.csv'
