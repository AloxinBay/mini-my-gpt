"""
Тренировочный цикл (pretrain на коде).

Особенности:
- Автоматически подгружает последний чекпоинт и продолжает обучение
- Сохраняет каждые N шагов
- Считает train + validation loss
- На GPU: mixed precision (FP16/BF16), gradient accumulation, опционально torch.compile
- Пресеты под Colab T4 (--preset colab) и слабое железо (--preset cpu)

Запуск:
    python train.py
    python train.py --preset colab            # на Colab T4 — выжимает 15GB VRAM
    python train.py --epochs 10 --batch-size 64
"""
from __future__ import annotations

import argparse
import math
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, random_split

from dataset import build_dataset
from model import GPTConfig, MiniCoderGPT
from tokenizer import BPETokenizer


# Пресеты гиперпараметров под разное железо.
# Под T4 (15GB VRAM) с FP16 модель ~85M параметров и batch 32x256 идёт без OOM.
PRESETS = {
    "cpu": dict(
        epochs=3, batch_size=16, block_size=128,
        n_layer=4, n_head=4, n_embd=192, lr=5e-4,
        grad_accum=1, compile=False, dtype="float32",
    ),
    "colab": dict(
        epochs=15, batch_size=32, block_size=256,
        n_layer=8, n_head=8, n_embd=512, lr=3e-4,
        grad_accum=2, compile=True, dtype="float16",
    ),
}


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
def evaluate(model: MiniCoderGPT, loader: DataLoader, device: str, autocast_ctx, max_batches: int = 20) -> float:
    model.eval()
    losses = []
    for i, (x, y) in enumerate(loader):
        if i >= max_batches:
            break
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with autocast_ctx:
            _, loss = model(x, y)
        if torch.isfinite(loss):
            losses.append(loss.item())
    model.train()
    return float(np.mean(losses)) if losses else float("nan")


def resolve_preset(args: argparse.Namespace, device: str) -> dict:
    """Если --preset не задан, выбираем cpu/colab автоматически."""
    if args.preset:
        return PRESETS[args.preset]
    return PRESETS["colab" if device == "cuda" else "cpu"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", choices=list(PRESETS.keys()), default=None,
                        help="cpu|colab — гиперпараметры по умолчанию")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--block-size", type=int, default=None)
    parser.add_argument("--n-layer", type=int, default=None)
    parser.add_argument("--n-head", type=int, default=None)
    parser.add_argument("--n-embd", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None,
                        help="Шагов аккумуляции градиента; эффективный batch = batch_size * grad_accum")
    parser.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default=None)
    parser.add_argument("--compile", action="store_true", help="Включить torch.compile (требует совместимый GPU)")
    parser.add_argument("--no-compile", action="store_true", help="Отключить torch.compile из пресета")
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--reset", action="store_true", help="Не подгружать прошлый чекпоинт")
    args = parser.parse_args()

    project = Path(__file__).parent
    ckpt_dir = project / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Устройство: {device}")
    if device == "cuda":
        gpu = torch.cuda.get_device_properties(0)
        print(f"GPU: {gpu.name}, VRAM {gpu.total_memory/1e9:.1f} GB")

    # Применяем пресет, потом override-ы из CLI
    preset = resolve_preset(args, device)
    epochs = args.epochs or preset["epochs"]
    batch_size = args.batch_size or preset["batch_size"]
    block_size = args.block_size or preset["block_size"]
    n_layer = args.n_layer or preset["n_layer"]
    n_head = args.n_head or preset["n_head"]
    n_embd = args.n_embd or preset["n_embd"]
    lr = args.lr or preset["lr"]
    grad_accum = args.grad_accum or preset["grad_accum"]
    dtype_name = args.dtype or preset["dtype"]
    use_compile = (args.compile or preset["compile"]) and not args.no_compile

    # На CPU FP16 не даёт ускорения и часто ломает loss → принудительно float32
    if device == "cpu" and dtype_name != "float32":
        print(f"  (на CPU dtype={dtype_name} не имеет смысла, переключаюсь на float32)")
        dtype_name = "float32"

    print(f"Пресет: epochs={epochs} batch={batch_size} block={block_size} "
          f"n_layer={n_layer} n_head={n_head} n_embd={n_embd}")
    print(f"        lr={lr} grad_accum={grad_accum} dtype={dtype_name} compile={use_compile}")

    # Оптимизации работы с GPU
    if device == "cuda":
        torch.set_float32_matmul_precision("high")  # TF32 на Ampere+, ускоряет matmul без потери качества
        torch.backends.cudnn.benchmark = True

    # Mixed precision: autocast + GradScaler (только для float16; bfloat16 не нуждается в скейлере)
    dtype_map = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
    pt_dtype = dtype_map[dtype_name]
    use_amp = device == "cuda" and pt_dtype != torch.float32
    autocast_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=pt_dtype) if use_amp else nullcontext()
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and pt_dtype == torch.float16))

    # 1. Токенизатор
    tok_path = ckpt_dir / "tokenizer.pkl"
    if not tok_path.exists():
        raise SystemExit("Сначала обучи токенизатор: python tokenizer.py")
    tok = BPETokenizer()
    tok.load(tok_path)
    if "<|user|>" not in tok.special_tokens:
        print("В токенизаторе нет чат-спецтокенов, добавляю...")
        tok.add_special_tokens()
        tok.save(tok_path)
    print(f"Токенизатор: vocab={tok.vocab_size}")

    # 2. Датасет
    sources = [project / "data", project / "examples"]
    sources = [s for s in sources if s.exists()]
    cache = ckpt_dir / f"tokens_b{block_size}.npy"
    full_ds = build_dataset(sources, tok, block_size, cache_path=cache)
    if len(full_ds) < 10:
        raise SystemExit("Слишком мало данных. Положи .py файлы в examples/ или запусти collect_data.py")

    val_size = max(1, int(len(full_ds) * 0.05))
    train_size = len(full_ds) - val_size
    train_ds, val_ds = random_split(
        full_ds, [train_size, val_size], generator=torch.Generator().manual_seed(42)
    )

    pin = device == "cuda"
    workers = 2 if device == "cuda" else 0
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, drop_last=True,
        pin_memory=pin, num_workers=workers, persistent_workers=workers > 0,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, drop_last=True,
        pin_memory=pin, num_workers=workers, persistent_workers=workers > 0,
    )
    print(f"Train: {len(train_ds):,} примеров, Val: {len(val_ds):,}")

    # 3. Модель
    config = GPTConfig(
        vocab_size=tok.vocab_size,
        block_size=block_size,
        n_layer=n_layer,
        n_head=n_head,
        n_embd=n_embd,
    )
    model = MiniCoderGPT(config).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1)

    start_step = 0
    if not args.reset:
        latest = find_latest_checkpoint(ckpt_dir)
        if latest is not None:
            try:
                ckpt = torch.load(latest, map_location=device, weights_only=False)
                model.load_state_dict(ckpt["model"])
                optimizer.load_state_dict(ckpt["optimizer"])
                start_step = ckpt.get("step", 0)
                print(f"Продолжаем с {latest.name} (step={start_step})")
            except Exception as e:
                print(f"Не удалось загрузить чекпоинт ({e}), стартуем с нуля")

    # torch.compile может дать ~1.3-1.8x на T4
    if use_compile:
        try:
            print("Компилирую модель (torch.compile)...")
            model = torch.compile(model, mode="reduce-overhead")
        except Exception as e:
            print(f"  torch.compile упал: {e} — продолжаю без компиляции")

    # 4. Тренировка
    steps_per_epoch = max(1, len(train_loader))
    max_steps = epochs * steps_per_epoch
    warmup = min(200, max(20, max_steps // 20))
    print(f"Шагов всего: {max_steps}, прогрев: {warmup}, эффективный batch: {batch_size * grad_accum}")

    step = start_step
    t0 = time.time()
    optimizer.zero_grad(set_to_none=True)
    accum_counter = 0
    accum_loss = 0.0

    for epoch in range(epochs):
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            cur_lr = get_lr(step, warmup, start_step + max_steps, lr, lr * 0.1)
            for g in optimizer.param_groups:
                g["lr"] = cur_lr

            with autocast_ctx:
                _, loss = model(x, y)
                loss = loss / grad_accum

            scaler.scale(loss).backward() if scaler.is_enabled() else loss.backward()
            accum_loss += loss.item() * grad_accum
            accum_counter += 1

            if accum_counter >= grad_accum:
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)

                if step % 20 == 0:
                    dt = time.time() - t0
                    avg_loss = accum_loss / max(1, accum_counter)
                    mem = ""
                    if device == "cuda":
                        mem = f"  mem {torch.cuda.memory_allocated()/1e9:.1f}GB"
                    print(f"epoch {epoch+1}/{epochs} step {step:5d}  "
                          f"loss {avg_loss:.4f}  lr {cur_lr:.2e}  ({dt:.1f}s){mem}")
                accum_loss = 0.0
                accum_counter = 0

                if step > 0 and step % args.eval_every == 0:
                    val_loss = evaluate(model, val_loader, device, autocast_ctx)
                    print(f"  >>> val_loss {val_loss:.4f}")

                if step > 0 and step % args.save_every == 0:
                    save_path = ckpt_dir / f"model_{step:06d}.pt"
                    # При torch.compile state_dict оборачивается префиксом — берём _orig_mod если есть
                    raw_model = getattr(model, "_orig_mod", model)
                    torch.save(
                        {
                            "model": raw_model.state_dict(),
                            "optimizer": optimizer.state_dict(),
                            "config": config.__dict__,
                            "step": step,
                        },
                        save_path,
                    )
                    print(f"  >>> сохранено: {save_path.name}")

                step += 1

    # Финальное сохранение
    raw_model = getattr(model, "_orig_mod", model)
    save_path = ckpt_dir / f"model_{step:06d}.pt"
    torch.save(
        {
            "model": raw_model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "config": config.__dict__,
            "step": step,
        },
        save_path,
    )
    val_loss = evaluate(model, val_loader, device, autocast_ctx)
    print(f"\nГотово. Финальный val_loss: {val_loss:.4f}")
    print(f"Веса: {save_path}")


if __name__ == "__main__":
    main()
