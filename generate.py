"""
Генерация кода обученной моделью.

Запуск:
    python generate.py --prompt "def fibonacci("
    python generate.py --prompt "class LinkedList:" --tokens 200 --temp 0.8
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from model import GPTConfig, MiniCoderGPT
from tokenizer import BPETokenizer


def find_latest_checkpoint(ckpt_dir: Path) -> Path | None:
    if not ckpt_dir.exists():
        return None
    files = sorted(ckpt_dir.glob("model_*.pt"), key=lambda p: p.stat().st_mtime)
    return files[-1] if files else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", type=str, default="def ", help="Начало кода")
    parser.add_argument("--tokens", type=int, default=150, help="Сколько новых токенов сгенерировать")
    parser.add_argument("--temp", type=float, default=0.8, help="Температура (0.7-1.0 норм)")
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--checkpoint", type=str, default=None, help="Путь к чекпоинту")
    args = parser.parse_args()

    project = Path(__file__).parent
    ckpt_dir = project / "checkpoints"

    device = "cuda" if torch.cuda.is_available() else "cpu"

    tok = BPETokenizer()
    tok.load(ckpt_dir / "tokenizer.pkl")

    ckpt_path = Path(args.checkpoint) if args.checkpoint else find_latest_checkpoint(ckpt_dir)
    if ckpt_path is None:
        raise SystemExit("Не нашёл чекпоинт. Сначала обучи модель: python train.py")

    print(f"Загружаю {ckpt_path.name}...")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    config = GPTConfig(**ckpt["config"])
    model = MiniCoderGPT(config).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    ids = tok.encode(args.prompt)
    if not ids:
        ids = [0]
    x = torch.tensor([ids], dtype=torch.long, device=device)

    print("\n" + "=" * 60)
    print(args.prompt, end="", flush=True)

    out = model.generate(x, max_new_tokens=args.tokens, temperature=args.temp, top_k=args.top_k)
    new_ids = out[0].tolist()[len(ids):]
    print(tok.decode(new_ids))
    print("=" * 60)


if __name__ == "__main__":
    main()
