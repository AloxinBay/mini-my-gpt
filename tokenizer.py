"""
BPE-токенизатор с нуля. Учится на корпусе текстов и кодит/декодит строки в id.

Алгоритм Byte-Pair Encoding:
1. Разбиваем весь текст на байты
2. Считаем самые частые пары соседних токенов
3. Сливаем самую частую пару в новый токен
4. Повторяем пока не наберём словарь нужного размера
"""
from __future__ import annotations

import json
import os
import pickle
from collections import Counter
from pathlib import Path

from tqdm import tqdm


class BPETokenizer:
    def __init__(self) -> None:
        self.merges: dict[tuple[int, int], int] = {}   # пара -> новый id
        self.vocab: dict[int, bytes] = {}              # id -> байты
        self.special_tokens: dict[str, int] = {}

    # ---------- Обучение ----------

    def train(self, text: str, vocab_size: int, verbose: bool = True) -> None:
        assert vocab_size >= 256, "vocab_size должен быть >= 256 (базовые байты)"

        # Стартуем с 256 байт
        ids = list(text.encode("utf-8"))
        num_merges = vocab_size - 256

        merges: dict[tuple[int, int], int] = {}
        vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}

        iterator = range(num_merges)
        if verbose:
            iterator = tqdm(iterator, desc="BPE training")

        for i in iterator:
            stats = self._get_stats(ids)
            if not stats:
                break
            top_pair = max(stats, key=stats.get)
            new_id = 256 + i
            ids = self._merge(ids, top_pair, new_id)
            merges[top_pair] = new_id
            vocab[new_id] = vocab[top_pair[0]] + vocab[top_pair[1]]

        self.merges = merges
        self.vocab = vocab

    @staticmethod
    def _get_stats(ids: list[int]) -> Counter:
        counts: Counter = Counter()
        for a, b in zip(ids, ids[1:]):
            counts[(a, b)] += 1
        return counts

    @staticmethod
    def _merge(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
        out: list[int] = []
        i = 0
        n = len(ids)
        while i < n:
            if i < n - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
                out.append(new_id)
                i += 2
            else:
                out.append(ids[i])
                i += 1
        return out

    # ---------- Кодирование / декодирование ----------

    def encode(self, text: str) -> list[int]:
        ids = list(text.encode("utf-8"))
        # Применяем все слияния по очереди — приоритет у самых ранних (самых частых)
        while len(ids) >= 2:
            stats = self._get_stats(ids)
            # Берём пару с наименьшим merge-индексом среди тех, что есть в merges
            pair = min(stats, key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            ids = self._merge(ids, pair, self.merges[pair])
        return ids

    def decode(self, ids: list[int]) -> str:
        parts = []
        for i in ids:
            if i in self.vocab:
                parts.append(self.vocab[i])
            elif i in {v for v in self.special_tokens.values()}:
                parts.append(b"")  # спецтокены не показываем
        data = b"".join(parts)
        return data.decode("utf-8", errors="replace")

    @property
    def vocab_size(self) -> int:
        return len(self.vocab) + len(self.special_tokens)

    # ---------- Сохранение / загрузка ----------

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(
                {
                    "merges": self.merges,
                    "vocab": self.vocab,
                    "special_tokens": self.special_tokens,
                },
                f,
            )
        # Дублируем merges в читаемом виде для дебага
        meta_path = path.with_suffix(".json")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "vocab_size": self.vocab_size,
                    "num_merges": len(self.merges),
                    "special_tokens": self.special_tokens,
                },
                f,
                indent=2,
                ensure_ascii=False,
            )

    def load(self, path: str | Path) -> None:
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.merges = data["merges"]
        self.vocab = data["vocab"]
        self.special_tokens = data.get("special_tokens", {})


# ---------- Скрипт обучения ----------

def main() -> None:
    project = Path(__file__).parent
    data_dir = project / "data"
    examples_dir = project / "examples"

    # Собираем весь текст из data/ и examples/
    chunks: list[str] = []

    for d in (data_dir, examples_dir):
        if not d.exists():
            continue
        for p in d.rglob("*"):
            if p.is_file() and p.suffix in {".py", ".txt", ".md"}:
                try:
                    chunks.append(p.read_text(encoding="utf-8"))
                except UnicodeDecodeError:
                    continue

    if not chunks:
        raise SystemExit("Нет данных в data/ и examples/. Запусти collect_data.py или положи .py файлы.")

    text = "\n\n".join(chunks)
    print(f"Собрано {len(chunks)} файлов, общий размер: {len(text)/1024:.1f} KB")

    tok = BPETokenizer()
    tok.train(text, vocab_size=8000, verbose=True)

    out = project / "checkpoints" / "tokenizer.pkl"
    tok.save(out)
    print(f"Токенизатор сохранён: {out}")
    print(f"Размер словаря: {tok.vocab_size}")

    # Тест round-trip
    sample = chunks[0][:200]
    ids = tok.encode(sample)
    back = tok.decode(ids)
    print(f"\nТест:\nИсходник: {sample[:80]!r}")
    print(f"Токенов:  {len(ids)} (символов: {len(sample)})")
    print(f"Совпадает: {back == sample}")


if __name__ == "__main__":
    main()
