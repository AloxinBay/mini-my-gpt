"""
Мини-тесты ключевых частей чат-пайплайна.
Запуск: python test_chat_pipeline.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

from chat_format import IGNORE_INDEX, build_training_example, render_dialog, split_for_lm
from tokenizer import BPETokenizer


def test_special_tokens_round_trip(tok: BPETokenizer) -> None:
    s = "<|user|>привет<|end|><|assistant|>привет ответ<|end|>"
    ids = tok.encode(s)
    # Должны быть отдельные id для спецтокенов, а не разбитые байты
    sp = tok.special_tokens
    assert ids[0] == sp["<|user|>"], f"первый id должен быть <|user|>, получили {ids[0]}"
    assert sp["<|end|>"] in ids, "<|end|> должен присутствовать"
    assert sp["<|assistant|>"] in ids
    back = tok.decode(ids)
    assert back == s, f"round-trip сломан:\nбыло: {s!r}\nстало: {back!r}"
    # skip_special должен убрать маркеры
    clean = tok.decode(ids, skip_special=True)
    assert "<|user|>" not in clean
    assert "привет" in clean
    print("OK: спецтокены кодируются/декодируются корректно")


def test_loss_mask_only_on_assistant(tok: BPETokenizer) -> None:
    msgs = [
        {"role": "user", "content": "вопрос"},
        {"role": "assistant", "content": "ответ"},
    ]
    ex = build_training_example(tok, msgs, system="sys")
    # Где-то должны быть IGNORE_INDEX (системный + пользовательский блоки)
    assert any(l == IGNORE_INDEX for l in ex.labels), "должен быть хоть один маскированный токен"
    # И где-то — настоящие id (ответ ассистента)
    assert any(l != IGNORE_INDEX and l >= 0 for l in ex.labels), "должны быть тренируемые токены"

    # Маркер роли <|assistant|> сам не тренируется (это часть промпта)
    asst_id = tok.special_tokens["<|assistant|>"]
    asst_positions = [i for i, t in enumerate(ex.input_ids) if t == asst_id]
    for pos in asst_positions:
        assert ex.labels[pos] == IGNORE_INDEX, "маркер роли не должен входить в лосс"

    # Но токены ВНУТРИ ответа — должны
    end_id = tok.special_tokens["<|end|>"]
    last_asst = asst_positions[-1]
    # ищем следующий end_id после последнего assistant
    end_after = next(i for i in range(last_asst + 1, len(ex.input_ids)) if ex.input_ids[i] == end_id)
    inside = ex.labels[last_asst + 1 : end_after + 1]
    assert all(l != IGNORE_INDEX for l in inside), "содержимое ответа должно тренироваться"
    print("OK: маска лосса корректна (учим только ответы ассистента)")


def test_render_with_assistant_prefix(tok: BPETokenizer) -> None:
    msgs = [{"role": "user", "content": "hi"}]
    ids = render_dialog(tok, msgs, system="sys", add_assistant_prefix=True)
    # Последний id должен быть <|assistant|>, без следующего <|end|> —
    # модели предстоит догенерировать ответ
    assert ids[-1] == tok.special_tokens["<|assistant|>"], "должен заканчиваться на <|assistant|>"
    print("OK: render_dialog добавляет <|assistant|> в конец для инференса")


def test_split_for_lm() -> None:
    from chat_format import ChatExample

    ex = ChatExample(input_ids=[1, 2, 3, 4, 5], labels=[-100, -100, 30, 40, 50])
    x, y = split_for_lm(ex)
    assert x == [1, 2, 3, 4]
    assert y == [-100, 30, 40, 50]
    print("OK: split_for_lm сдвигает на 1 для language modeling")


def test_chat_dataset_padding() -> None:
    from chat_dataset import ChatDataset

    tok = BPETokenizer()
    tok.load("checkpoints/tokenizer.pkl")

    # Намеренно делаем диалог короче block_size, и явно даём system="",
    # чтобы DEFAULT_SYSTEM не использовался и место для паддинга было
    dialogs = [
        {"system": "", "messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "ok"},
        ]},
    ]
    ds = ChatDataset(dialogs, tok, block_size=128)
    assert len(ds) == 1
    x, y = ds[0]
    assert x.shape == (128,), f"x shape wrong: {x.shape}"
    assert y.shape == (128,), f"y shape wrong: {y.shape}"
    # Хвост должен быть IGNORE_INDEX (паддинг не тренируется)
    assert y[-1].item() == IGNORE_INDEX, "паддинг должен быть маскирован в labels"
    # И в y должны быть реальные id (ответ ассистента)
    assert (y != IGNORE_INDEX).sum().item() > 0
    print("OK: ChatDataset правильно паддит и маскирует")


def test_model_forward_with_ignored_targets() -> None:
    from model import GPTConfig, MiniCoderGPT

    cfg = GPTConfig(vocab_size=300, block_size=16, n_layer=1, n_head=2, n_embd=32, dropout=0.0)
    model = MiniCoderGPT(cfg)
    x = torch.randint(0, 300, (2, 16))
    y = torch.randint(0, 300, (2, 16))
    # Замаскируем половину — лосс должен быть конечным
    y[:, :8] = -100
    _, loss = model(x, y)
    assert loss is not None and torch.isfinite(loss), f"лосс должен быть конечным, получили {loss}"
    print(f"OK: модель учитывает ignore_index=-100, loss={loss.item():.3f}")


def main() -> None:
    if not Path("checkpoints/tokenizer.pkl").exists():
        print("Сначала обучи токенизатор: python tokenizer.py")
        sys.exit(1)
    tok = BPETokenizer()
    tok.load("checkpoints/tokenizer.pkl")

    if "<|user|>" not in tok.special_tokens:
        print("Токенизатор без чат-спецтокенов. Перезапусти `python tokenizer.py`.")
        sys.exit(1)

    test_special_tokens_round_trip(tok)
    test_loss_mask_only_on_assistant(tok)
    test_render_with_assistant_prefix(tok)
    test_split_for_lm()
    test_chat_dataset_padding()
    test_model_forward_with_ignored_targets()
    print("\nВсе тесты прошли.")


if __name__ == "__main__":
    main()
