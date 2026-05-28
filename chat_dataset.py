"""
Датасет диалогов для fine-tune.

Формат входного файла — JSON Lines (.jsonl):
    {"system": "...", "messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}, ...]}

Поле system опционально. Допускается несколько user/assistant ходов в одном диалоге.

Каждая строка превращается в обучающий пример с маской лосса (см. chat_format.py),
короткие примеры паддятся до block_size, длинные обрезаются с начала.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.utils.data import Dataset

from chat_format import (
    DEFAULT_SYSTEM,
    IGNORE_INDEX,
    build_training_example,
    split_for_lm,
)
from tokenizer import BPETokenizer


def load_dialogs(paths: list[Path]) -> list[dict]:
    """Читает .jsonl файлы (или директории с ними) и возвращает список диалогов."""
    files: list[Path] = []
    for p in paths:
        if p.is_file() and p.suffix.lower() in {".jsonl", ".json"}:
            files.append(p)
        elif p.is_dir():
            files.extend(sorted(p.rglob("*.jsonl")))
    dialogs: list[dict] = []
    for f in files:
        with open(f, "r", encoding="utf-8") as fh:
            for line_no, line in enumerate(fh, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as e:
                    print(f"  ! {f.name}:{line_no} битый JSON ({e})")
                    continue
                if "messages" not in obj or not obj["messages"]:
                    continue
                dialogs.append(obj)
    return dialogs


class ChatDataset(Dataset):
    """
    Каждый элемент — пара (x, y), где y маскирован IGNORE_INDEX везде, кроме токенов ответа.
    """

    def __init__(
        self,
        dialogs: list[dict],
        tokenizer: BPETokenizer,
        block_size: int,
        pad_id: int | None = None,
    ) -> None:
        self.block_size = block_size
        self.pad_id = pad_id if pad_id is not None else tokenizer.special_tokens.get("<|pad|>", 0)
        self.examples: list[tuple[list[int], list[int]]] = []

        for d in dialogs:
            # Используем явную проверку: если ключа нет — DEFAULT_SYSTEM,
            # если "" — оставляем пустым (тогда system-блок не вставляется вообще)
            system = d["system"] if "system" in d else DEFAULT_SYSTEM
            messages = d["messages"]
            ex = build_training_example(tokenizer, messages, system=system, block_size=block_size + 1)
            x, y = split_for_lm(ex)
            if not x:
                continue
            # Паддим до block_size
            if len(x) < block_size:
                pad_len = block_size - len(x)
                x = x + [self.pad_id] * pad_len
                y = y + [IGNORE_INDEX] * pad_len
            else:
                x = x[:block_size]
                y = y[:block_size]
            self.examples.append((x, y))

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        x, y = self.examples[idx]
        return (
            torch.tensor(x, dtype=torch.long),
            torch.tensor(y, dtype=torch.long),
        )
