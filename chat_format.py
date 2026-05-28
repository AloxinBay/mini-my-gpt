"""
Формат чата для MiniCoderGPT.

Диалог разворачивается в одну строку токенов с разделителями ролей:

    <|system|>{сообщение системы}<|end|>
    <|user|>{вопрос}<|end|>
    <|assistant|>{ответ}<|end|>
    <|user|>...<|end|>
    <|assistant|>...<|end|>

Для тренировки нужно, чтобы лосс считался ТОЛЬКО на токенах ассистента:
модель учится отвечать, а не повторять реплики пользователя. Для этого
в обучающих таргетах пользовательские/системные токены заменяются на -100
(ignore_index в cross_entropy).
"""
from __future__ import annotations

from dataclasses import dataclass

from tokenizer import BPETokenizer

IGNORE_INDEX = -100

DEFAULT_SYSTEM = (
    "Ты — дружелюбный ассистент-программист. "
    "Отвечай кратко, по делу. Если просят код — давай рабочий пример с пояснением."
)


@dataclass
class ChatExample:
    input_ids: list[int]    # вход модели
    labels: list[int]       # таргеты (с IGNORE_INDEX там, где не считаем лосс)


def _ensure_special_tokens(tok: BPETokenizer) -> None:
    needed = ["<|system|>", "<|user|>", "<|assistant|>", "<|end|>"]
    missing = [t for t in needed if t not in tok.special_tokens]
    if missing:
        raise RuntimeError(
            f"В токенизаторе не зарегистрированы спецтокены: {missing}. "
            "Перезапусти `python tokenizer.py`, чтобы добавить их."
        )


def render_dialog(
    tok: BPETokenizer,
    messages: list[dict],
    system: str | None = None,
    add_assistant_prefix: bool = False,
) -> list[int]:
    """
    Превращает список сообщений [{role, content}, ...] в плоский список id.

    Если add_assistant_prefix=True, в конце добавляется '<|assistant|>' без содержимого —
    модели остаётся только догенерировать ответ. Используется при инференсе в чате.
    """
    _ensure_special_tokens(tok)
    sys_id = tok.special_tokens["<|system|>"]
    user_id = tok.special_tokens["<|user|>"]
    asst_id = tok.special_tokens["<|assistant|>"]
    end_id = tok.special_tokens["<|end|>"]

    ids: list[int] = []
    if system:
        ids.append(sys_id)
        ids.extend(tok.encode(system, allow_special=False))
        ids.append(end_id)

    for m in messages:
        role = m["role"]
        content = m.get("content", "")
        if role == "system":
            ids.append(sys_id)
        elif role == "user":
            ids.append(user_id)
        elif role == "assistant":
            ids.append(asst_id)
        else:
            raise ValueError(f"Неизвестная роль: {role}")
        ids.extend(tok.encode(content, allow_special=False))
        ids.append(end_id)

    if add_assistant_prefix:
        ids.append(asst_id)
    return ids


def build_training_example(
    tok: BPETokenizer,
    messages: list[dict],
    system: str | None = None,
    block_size: int | None = None,
) -> ChatExample:
    """
    Готовит один обучающий пример с маской лосса.
    Лосс считается только на токенах внутри блоков <|assistant|>...<|end|>.
    """
    _ensure_special_tokens(tok)
    sys_id = tok.special_tokens["<|system|>"]
    user_id = tok.special_tokens["<|user|>"]
    asst_id = tok.special_tokens["<|assistant|>"]
    end_id = tok.special_tokens["<|end|>"]

    input_ids: list[int] = []
    labels: list[int] = []

    def add(piece: list[int], train: bool) -> None:
        input_ids.extend(piece)
        if train:
            labels.extend(piece)
        else:
            labels.extend([IGNORE_INDEX] * len(piece))

    if system:
        add([sys_id], train=False)
        add(tok.encode(system, allow_special=False), train=False)
        add([end_id], train=False)

    for m in messages:
        role = m["role"]
        content_ids = tok.encode(m.get("content", ""), allow_special=False)
        is_assistant = role == "assistant"
        role_id = {"system": sys_id, "user": user_id, "assistant": asst_id}[role]

        # Маркер роли модель не должна предсказывать — он часть промпта
        add([role_id], train=False)
        # А вот сам ответ ассистента и завершающий <|end|> — да, должна
        add(content_ids, train=is_assistant)
        add([end_id], train=is_assistant)

    if block_size is not None and len(input_ids) > block_size:
        # Обрезаем с начала, оставляя последний кусок диалога —
        # это сохраняет хотя бы один полный ответ ассистента в окне
        input_ids = input_ids[-block_size:]
        labels = labels[-block_size:]

    return ChatExample(input_ids=input_ids, labels=labels)


def split_for_lm(example: ChatExample) -> tuple[list[int], list[int]]:
    """
    Сдвиг на 1 для LM-обучения:
        x = input_ids[:-1]
        y = labels[1:]
    """
    if len(example.input_ids) < 2:
        return [], []
    x = example.input_ids[:-1]
    y = example.labels[1:]
    return x, y
