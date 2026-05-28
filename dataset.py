"""
Датасет для тренировки. Берёт текст, токенизирует, режет на блоки нужной длины.
Целевая последовательность сдвинута на 1 токен — это и есть задача LM (предсказать следующий токен).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from tokenizer import BPETokenizer


class CodeDataset(Dataset):
    def __init__(self, token_ids: np.ndarray, block_size: int) -> None:
        self.data = token_ids
        self.block_size = block_size

    def __len__(self) -> int:
        # Сколько уникальных стартовых позиций можно взять
        return max(0, len(self.data) - self.block_size - 1)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        chunk = self.data[idx : idx + self.block_size + 1]
        x = torch.from_numpy(chunk[:-1].astype(np.int64))
        y = torch.from_numpy(chunk[1:].astype(np.int64))
        return x, y


def build_dataset(
    sources: list[Path],
    tokenizer: BPETokenizer,
    block_size: int,
    cache_path: Path | None = None,
) -> CodeDataset:
    """Читаем все файлы, токенизируем, склеиваем в один длинный массив id."""
    if cache_path and cache_path.exists():
        print(f"Загружаю токены из кэша: {cache_path}")
        ids = np.load(cache_path)
        return CodeDataset(ids, block_size)

    # Поддерживаемые расширения для pretrain-корпуса.
    # Сюда легко добавить ещё языков — токенизатор работает на байтах, ему всё равно.
    CODE_EXTS = {
        ".py", ".txt", ".md",                            # Python и текст
        ".js", ".mjs", ".ts", ".tsx", ".jsx",            # JavaScript/TypeScript
        ".java",                                         # Java
        ".php",                                          # PHP
        ".html", ".htm", ".css", ".scss",                # Web
        ".sql",                                          # SQL
        ".json", ".yaml", ".yml", ".xml",                # сопутствующие
        ".c", ".h", ".cpp", ".hpp",                      # бонус: C/C++
        ".go", ".rs", ".rb", ".kt", ".swift",            # бонус: Go, Rust и др.
    }

    all_ids: list[int] = []
    files: list[Path] = []
    for src in sources:
        if src.is_file():
            files.append(src)
        elif src.is_dir():
            for p in src.rglob("*"):
                if p.is_file() and p.suffix.lower() in CODE_EXTS:
                    files.append(p)

    print(f"Токенизирую {len(files)} файлов...")
    for p in files:
        try:
            text = p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        all_ids.extend(tokenizer.encode(text))
        # Разделитель между файлами: байт 0xFF (255) — он редко встречается в коде
        all_ids.append(255)

    arr = np.array(all_ids, dtype=np.int32)
    print(f"Всего токенов: {len(arr):,}")

    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, arr)
        print(f"Кэш сохранён: {cache_path}")

    return CodeDataset(arr, block_size)
