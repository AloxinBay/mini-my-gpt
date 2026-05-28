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


DEFAULT_SPECIAL_TOKENS = [
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|end|>",
    "<|pad|>",
]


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

    def add_special_tokens(self, tokens: list[str] | None = None) -> dict[str, int]:
        """
        Регистрирует спецтокены поверх обычного словаря.
        Их id идут сразу после последнего BPE-id, чтобы не пересекаться.
        """
        tokens = tokens or DEFAULT_SPECIAL_TOKENS
        next_id = (max(self.vocab.keys()) + 1) if self.vocab else 256
        for t in tokens:
            if t in self.special_tokens:
                continue
            self.special_tokens[t] = next_id
            # Кладём в vocab байтовое представление, чтобы decode мог их пропустить
            self.vocab[next_id] = t.encode("utf-8")
            next_id += 1
        return self.special_tokens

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

    def _encode_chunk(self, text: str) -> list[int]:
        """Кодирование сырого текста без учёта спецтокенов."""
        ids = list(text.encode("utf-8"))
        while len(ids) >= 2:
            stats = self._get_stats(ids)
            pair = min(stats, key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            ids = self._merge(ids, pair, self.merges[pair])
        return ids

    def encode(self, text: str, allow_special: bool = True) -> list[int]:
        """
        Если allow_special=True — спецтокены вида <|user|> распознаются как один id,
        а не разбиваются на байты. Это нужно для чат-разметки.
        """
        if not allow_special or not self.special_tokens:
            return self._encode_chunk(text)

        # Разбиваем текст по спецтокенам, кодируем куски обычным BPE,
        # вставляя между ними id спецтокенов
        import re

        pattern = "(" + "|".join(re.escape(t) for t in self.special_tokens) + ")"
        parts = re.split(pattern, text)

        out: list[int] = []
        for part in parts:
            if not part:
                continue
            if part in self.special_tokens:
                out.append(self.special_tokens[part])
            else:
                out.extend(self._encode_chunk(part))
        return out

    def decode(self, ids: list[int], skip_special: bool = False) -> str:
        special_ids = set(self.special_tokens.values())
        special_inv = {v: k for k, v in self.special_tokens.items()}

        parts: list[bytes] = []
        for i in ids:
            if i in special_ids:
                if skip_special:
                    continue
                parts.append(special_inv[i].encode("utf-8"))
            elif i in self.vocab:
                parts.append(self.vocab[i])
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

    # Те же расширения, что и в dataset.py
    code_exts = {
        ".py", ".txt", ".md",
        ".js", ".mjs", ".ts", ".tsx", ".jsx",
        ".java", ".php",
        ".html", ".htm", ".css", ".scss",
        ".sql", ".json", ".yaml", ".yml", ".xml",
        ".c", ".h", ".cpp", ".hpp",
        ".go", ".rs", ".rb", ".kt", ".swift",
    }

    for d in (data_dir, examples_dir):
        if not d.exists():
            continue
        for p in d.rglob("*"):
            if p.is_file() and p.suffix.lower() in code_exts:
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
    tok.add_special_tokens()  # регистрируем <|user|>, <|assistant|>, <|end|> и т.д.

    out = project / "checkpoints" / "tokenizer.pkl"
    tok.save(out)
    print(f"Токенизатор сохранён: {out}")
    print(f"Размер словаря: {tok.vocab_size}")
    print(f"Спецтокены: {tok.special_tokens}")

    # Тест round-trip
    sample = chunks[0][:200]
    ids = tok.encode(sample)
    back = tok.decode(ids)
    print(f"\nТест:\nИсходник: {sample[:80]!r}")
    print(f"Токенов:  {len(ids)} (символов: {len(sample)})")
    print(f"Совпадает: {back == sample}")


if __name__ == "__main__":
    main()
