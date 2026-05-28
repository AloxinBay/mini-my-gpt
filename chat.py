"""
Интерактивный чат с обученной моделью.

Запуск:
    python chat.py
    python chat.py --temp 0.7 --top-k 50
    python chat.py --max-tokens 300
    python chat.py --checkpoint checkpoints/chat_000800.pt
    python chat.py --once "Напиши функцию для сортировки списка"

Команды внутри чата:
    /clear  — очистить историю
    /system <текст> — задать новое system-сообщение
    /quit   — выход
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from chat_format import DEFAULT_SYSTEM, render_dialog
from model import GPTConfig, MiniCoderGPT
from tokenizer import BPETokenizer


def find_latest_checkpoint(ckpt_dir: Path) -> Path | None:
    """
    Предпочитаем chat_*.pt (после fine-tune на диалогах).
    Если их нет — берём последний model_*.pt (только pretrain), но предупреждаем.
    """
    if not ckpt_dir.exists():
        return None
    chat_files = sorted(ckpt_dir.glob("chat_*.pt"), key=lambda p: p.stat().st_mtime)
    if chat_files:
        return chat_files[-1]
    base_files = sorted(ckpt_dir.glob("model_*.pt"), key=lambda p: p.stat().st_mtime)
    return base_files[-1] if base_files else None


@torch.no_grad()
def stream_assistant_reply(
    model: MiniCoderGPT,
    tok: BPETokenizer,
    prompt_ids: list[int],
    device: str,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    stop_id: int,
) -> str:
    """
    Генерируем ответ ассистента токен за токеном, печатая буфер по мере того,
    как из него получается валидный UTF-8. Останавливаемся на <|end|>.
    """
    model.eval()
    block = model.config.block_size

    if len(prompt_ids) > block:
        prompt_ids = prompt_ids[-block:]
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    generated: list[int] = []
    buf = b""
    out_text = ""

    for _ in range(max_new_tokens):
        idx_cond = idx if idx.size(1) <= block else idx[:, -block:]
        logits, _ = model(idx_cond)
        logits = logits[:, -1, :] / max(temperature, 1e-8)

        if top_k:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = float("-inf")

        probs = F.softmax(logits, dim=-1)
        next_id = int(torch.multinomial(probs, num_samples=1).item())

        if next_id == stop_id:
            break

        generated.append(next_id)
        idx = torch.cat([idx, torch.tensor([[next_id]], device=device)], dim=1)

        # Печать частями, аккуратно с UTF-8 (один токен — это байты, могут разрезать символ)
        piece = tok.vocab.get(next_id, b"")
        # Спецтокены не показываем
        if next_id in set(tok.special_tokens.values()):
            continue
        buf += piece
        try:
            text = buf.decode("utf-8")
            print(text, end="", flush=True)
            out_text += text
            buf = b""
        except UnicodeDecodeError:
            # Подождём следующего токена, который дополнит мультибайтовый символ
            continue

    if buf:
        text = buf.decode("utf-8", errors="replace")
        print(text, end="", flush=True)
        out_text += text

    print()  # перевод строки после ответа
    return out_text


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--temp", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--max-tokens", type=int, default=300)
    parser.add_argument("--system", type=str, default=DEFAULT_SYSTEM)
    parser.add_argument("--once", type=str, default=None, help="Задать один вопрос и выйти")
    parser.add_argument("--no-history", action="store_true", help="Не помнить предыдущие сообщения")
    args = parser.parse_args()

    project = Path(__file__).parent
    ckpt_dir = project / "checkpoints"

    device = "cuda" if torch.cuda.is_available() else "cpu"

    tok = BPETokenizer()
    tok_path = ckpt_dir / "tokenizer.pkl"
    if not tok_path.exists():
        raise SystemExit("Нет токенизатора. Запусти `python tokenizer.py`")
    tok.load(tok_path)

    needed = ["<|user|>", "<|assistant|>", "<|end|>"]
    if any(t not in tok.special_tokens for t in needed):
        raise SystemExit(
            "В токенизаторе нет чат-спецтокенов. Перезапусти `python tokenizer.py` "
            "и затем `python train_chat.py`."
        )

    ckpt_path = Path(args.checkpoint) if args.checkpoint else find_latest_checkpoint(ckpt_dir)
    if ckpt_path is None:
        raise SystemExit("Не нашёл чекпоинт. Сначала обучи модель: python train.py && python train_chat.py")

    if ckpt_path.name.startswith("model_"):
        print("⚠ Найден только pretrain-чекпоинт (без fine-tune на диалогах).")
        print("  Качество диалога будет низким. Запусти `python train_chat.py` для fine-tune.\n")

    print(f"Загружаю {ckpt_path.name}...")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    config = GPTConfig(**ckpt["config"])
    model = MiniCoderGPT(config).to(device)
    model.load_state_dict(ckpt["model"], strict=False)
    model.eval()

    stop_id = tok.special_tokens["<|end|>"]
    system = args.system
    history: list[dict] = []  # [{"role": "user"/"assistant", "content": "..."}]

    def respond(user_text: str) -> str:
        messages = (history if not args.no_history else []) + [
            {"role": "user", "content": user_text}
        ]
        prompt_ids = render_dialog(tok, messages, system=system, add_assistant_prefix=True)
        print("Бот: ", end="", flush=True)
        reply = stream_assistant_reply(
            model,
            tok,
            prompt_ids,
            device=device,
            max_new_tokens=args.max_tokens,
            temperature=args.temp,
            top_k=args.top_k,
            stop_id=stop_id,
        )
        return reply.strip()

    # Один вопрос → ответ → выход
    if args.once is not None:
        reply = respond(args.once)
        return

    # Интерактивный REPL
    print("\n" + "=" * 60)
    print("MiniCoderGPT — чат. Команды: /clear, /system <текст>, /quit")
    print("=" * 60 + "\n")

    while True:
        try:
            user_text = input("Вы: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not user_text:
            continue
        if user_text in ("/quit", "/exit"):
            break
        if user_text == "/clear":
            history.clear()
            print("(история очищена)\n")
            continue
        if user_text.startswith("/system "):
            system = user_text[len("/system "):].strip() or DEFAULT_SYSTEM
            print(f"(system обновлён: {system!r})\n")
            continue

        reply = respond(user_text)
        history.append({"role": "user", "content": user_text})
        history.append({"role": "assistant", "content": reply})

        # Ограничиваем историю, чтобы не вылезти за контекст модели
        # (грубая эвристика: суммарно не больше 8 последних сообщений)
        if len(history) > 8:
            history[:] = history[-8:]


if __name__ == "__main__":
    main()
