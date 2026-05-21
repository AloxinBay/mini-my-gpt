"""
Тренировочный цикл.

Особенности:
- Автоматически подгружает последний чекпоинт и продолжает обучение (это и есть "умнение")
- Сохраняет каждые N шагов
- Считает train + validation loss
- Работает на CPU и GPU

Запуск:
    python train.py
    python train.py --epochs 5 --batch-size 16
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, random_split

from dataset import build_dataset
from model import GPTConfig, MiniCoderGPT
from tokenizer import BPETokenizer


def get_lr(step: int, warmup: int, max_steps: int, max_lr: float, min_lr: float) -> float:
    """Косинусный шедулер с прогревом."""
    if step < warmup:
        return max_lr * (step + 1) / warmup
    if step >= max_steps:
        return min_lr
    decay_ratio = (step - warmup) / max(1, max_steps - warmup)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (max_lr - min_lr)


def find_latest_checkpoint(ckpt_dir: Path) -> Path | None:
    if not ckpt_dir.exists():
        return None
    files = sorted(ckpt_dir.glob("model_*.pt"), key=lambda p: p.stat().st_mtime)
    return files[-1] if files else None


@torch.no_grad()
def evaluate(model: MiniCoderGPT, loader: DataLoader, device: str, max_batches: int = 20) -> float:
    model.eval()
    losses = []
    for i, (x, y) in enumerate(loader):
        if i >= max_batches:
            break
        x, y = x.to(device), y.to(device)
        _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return float(np.mean(losses)) if losses else float("nan")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--n-layer", type=int, default=4)
    parser.add_argument("--n-head", type=int, default=4)
    parser.add_argument("--n-embd", type=int, default=192)
    parser.add_argument("--save-every", type=int, default=500, help="Сохранять чекпоинт каждые N шагов")
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--reset", action="store_true", help="Не подгружать прошлый чекпоинт")
    args = parser.parse_args()

    project = Path(__file__).parent
    ckpt_dir = project / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Устройство: {device}")

    # На CPU используем все ядра и BF16/Float32-оптимизации
    if device == "cpu":
        torch.set_num_threads(max(1, torch.get_num_threads()))
        try:
            # Включаем oneDNN ускорение если доступно
            torch.backends.mkldnn.enabled = True
        except Exception:
            pass

    # 1. Токенизатор
    tok_path = ckpt_dir / "tokenizer.pkl"
    if not tok_path.exists():
        raise SystemExit("Сначала обучи токенизатор: python tokenizer.py")
    tok = BPETokenizer()
    tok.load(tok_path)
    print(f"Токенизатор загружен. Словарь: {tok.vocab_size}")

    # 2. Датасет
    sources = [project / "data", project / "examples"]
    sources = [s for s in sources if s.exists()]
    cache = ckpt_dir / "tokens.npy"
    full_ds = build_dataset(sources, tok, args.block_size, cache_path=cache)
    if len(full_ds) < 10:
        raise SystemExit("Слишком мало данных. Положи .py файлы в examples/ или запусти collect_data.py")

    # Разделяем 95/5 на train/val
    val_size = max(1, int(len(full_ds) * 0.05))
    train_size = len(full_ds) - val_size
    train_ds, val_ds = random_split(full_ds, [train_size, val_size], generator=torch.Generator().manual_seed(42))

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, drop_last=True)
    print(f"Train: {len(train_ds):,} примеров, Val: {len(val_ds):,}")

    # 3. Модель
    config = GPTConfig(
        vocab_size=tok.vocab_size,
        block_size=args.block_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
    )
    model = MiniCoderGPT(config).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1)

    start_step = 0
    if not args.reset:
        latest = find_latest_checkpoint(ckpt_dir)
        if latest is not None:
            ckpt = torch.load(latest, map_location=device, weights_only=False)
            try:
                model.load_state_dict(ckpt["model"])
                optimizer.load_state_dict(ckpt["optimizer"])
                start_step = ckpt.get("step", 0)
                print(f"Продолжаем с чекпоинта {latest.name} (step={start_step})")
            except Exception as e:
                print(f"Не удалось загрузить чекпоинт ({e}), стартуем с нуля")

    # 4. Тренировка
    max_steps = args.epochs * len(train_loader)
    warmup = min(100, max_steps // 20)
    print(f"Всего шагов: {max_steps}, прогрев: {warmup}")

    step = start_step
    t0 = time.time()
    for epoch in range(args.epochs):
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)

            lr = get_lr(step, warmup, start_step + max_steps, args.lr, args.lr * 0.1)
            for g in optimizer.param_groups:
                g["lr"] = lr

            _, loss = model(x, y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            if step % 20 == 0:
                dt = time.time() - t0
                print(f"epoch {epoch+1}/{args.epochs} step {step:5d}  loss {loss.item():.4f}  lr {lr:.2e}  ({dt:.1f}s)")

            if step > 0 and step % args.eval_every == 0:
                val_loss = evaluate(model, val_loader, device)
                print(f"  >>> val_loss {val_loss:.4f}")

            if step > 0 and step % args.save_every == 0:
                save_path = ckpt_dir / f"model_{step:06d}.pt"
                torch.save(
                    {
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "config": config.__dict__,
                        "step": step,
                    },
                    save_path,
                )
                print(f"  >>> сохранено: {save_path.name}")

            step += 1

    # Финальное сохранение
    save_path = ckpt_dir / f"model_{step:06d}.pt"
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "config": config.__dict__,
            "step": step,
        },
        save_path,
    )
    val_loss = evaluate(model, val_loader, device)
    print(f"\nГотово. Финальный val_loss: {val_loss:.4f}")
    print(f"Веса: {save_path}")


if __name__ == "__main__":
    main()
