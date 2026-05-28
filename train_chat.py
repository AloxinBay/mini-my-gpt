"""
Fine-tuning модели на диалогах.

Идея двухстадийного обучения:
  1) `python train.py`        — pretrain на коде из examples/ и data/.
  2) `python train_chat.py`   — supervised fine-tune на диалогах из dialogs/*.jsonl.

Лосс считается ТОЛЬКО на токенах ответов ассистента (через маску IGNORE_INDEX),
поэтому модель учится отвечать, а не зеркалить вопросы.

На GPU автоматически включается mixed precision (FP16) и большой batch.

Запуск:
    python train_chat.py
    python train_chat.py --preset colab
    python train_chat.py --epochs 25 --batch-size 32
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

from chat_dataset import ChatDataset, load_dialogs
from model import GPTConfig, MiniCoderGPT
from tokenizer import BPETokenizer


PRESETS = {
    "cpu": dict(epochs=8, batch_size=8, lr=1e-4, grad_accum=1, dtype="float32", compile=False),
    "colab": dict(epochs=25, batch_size=16, lr=5e-5, grad_accum=2, dtype="float16", compile=True),
}


def get_lr(step: int, warmup: int, max_steps: int, max_lr: float, min_lr: float) -> float:
    if step < warmup:
        return max_lr * (step + 1) / warmup
    if step >= max_steps:
        return min_lr
    decay_ratio = (step - warmup) / max(1, max_steps - warmup)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (max_lr - min_lr)


def find_latest_checkpoint(ckpt_dir: Path, pattern: str = "model_*.pt") -> Path | None:
    if not ckpt_dir.exists():
        return None
    files = sorted(ckpt_dir.glob(pattern), key=lambda p: p.stat().st_mtime)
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
    if args.preset:
        return PRESETS[args.preset]
    return PRESETS["colab" if device == "cuda" else "cpu"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", choices=list(PRESETS.keys()), default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--block-size", type=int, default=None, help="По умолчанию из чекпоинта")
    parser.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default=None)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--dialogs", nargs="+", default=["dialogs"])
    parser.add_argument("--save-every", type=int, default=200)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--from-scratch", action="store_true")
    parser.add_argument("--base-checkpoint", type=str, default=None)
    args = parser.parse_args()

    project = Path(__file__).parent
    ckpt_dir = project / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Устройство: {device}")
    if device == "cuda":
        gpu = torch.cuda.get_device_properties(0)
        print(f"GPU: {gpu.name}, VRAM {gpu.total_memory/1e9:.1f} GB")

    preset = resolve_preset(args, device)
    epochs = args.epochs or preset["epochs"]
    batch_size = args.batch_size or preset["batch_size"]
    lr = args.lr or preset["lr"]
    grad_accum = args.grad_accum or preset["grad_accum"]
    dtype_name = args.dtype or preset["dtype"]
    use_compile = (args.compile or preset["compile"]) and not args.no_compile

    if device == "cpu" and dtype_name != "float32":
        dtype_name = "float32"

    if device == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = True

    dtype_map = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
    pt_dtype = dtype_map[dtype_name]
    use_amp = device == "cuda" and pt_dtype != torch.float32
    autocast_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=pt_dtype) if use_amp else nullcontext()
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and pt_dtype == torch.float16))

    print(f"Пресет: epochs={epochs} batch={batch_size} lr={lr} "
          f"grad_accum={grad_accum} dtype={dtype_name} compile={use_compile}")

    # 1. Токенизатор
    tok_path = ckpt_dir / "tokenizer.pkl"
    if not tok_path.exists():
        raise SystemExit("Сначала обучи токенизатор: python tokenizer.py")
    tok = BPETokenizer()
    tok.load(tok_path)
    if "<|user|>" not in tok.special_tokens:
        print("Добавляю чат-спецтокены в токенизатор...")
        tok.add_special_tokens()
        tok.save(tok_path)
    print(f"Токенизатор: vocab={tok.vocab_size}, спецтокены={list(tok.special_tokens.keys())}")

    # 2. Базовый чекпоинт
    base_path = Path(args.base_checkpoint) if args.base_checkpoint else find_latest_checkpoint(ckpt_dir)
    if base_path is None and not args.from_scratch:
        raise SystemExit("Нет pretrain-чекпоинта. Сначала запусти `python train.py` или используй --from-scratch")

    if base_path:
        print(f"Загружаю базовые веса: {base_path.name}")
        ckpt = torch.load(base_path, map_location=device, weights_only=False)
        config_dict = ckpt["config"]
        config_dict["vocab_size"] = tok.vocab_size
        if args.block_size:
            config_dict["block_size"] = args.block_size
        config = GPTConfig(**config_dict)
        model = MiniCoderGPT(config).to(device)

        state = ckpt["model"]
        own = model.state_dict()
        for key, val in list(state.items()):
            if key in own and own[key].shape != val.shape:
                if key.endswith("tok_emb.weight") or key.endswith("head.weight"):
                    new = own[key].clone()
                    rows = min(val.shape[0], new.shape[0])
                    new[:rows] = val[:rows]
                    state[key] = new
                else:
                    print(f"  ! Пропускаю {key}: shape {val.shape} != {own[key].shape}")
                    del state[key]
        model.load_state_dict(state, strict=False)
    else:
        config = GPTConfig(vocab_size=tok.vocab_size, block_size=args.block_size or 256)
        model = MiniCoderGPT(config).to(device)

    block_size = config.block_size

    # 3. Датасет диалогов
    dialog_paths = [Path(p) for p in args.dialogs]
    dialog_paths = [p if p.is_absolute() else project / p for p in dialog_paths]
    dialogs = load_dialogs(dialog_paths)
    if not dialogs:
        raise SystemExit(f"Не нашёл диалогов в: {dialog_paths}")
    print(f"Диалогов загружено: {len(dialogs)}")

    full_ds = ChatDataset(dialogs, tok, block_size=block_size)
    if len(full_ds) < 4:
        raise SystemExit(f"Слишком мало примеров: {len(full_ds)}")

    val_size = max(1, int(len(full_ds) * 0.1))
    train_size = len(full_ds) - val_size
    train_ds, val_ds = random_split(
        full_ds, [train_size, val_size], generator=torch.Generator().manual_seed(42)
    )

    pin = device == "cuda"
    workers = 2 if device == "cuda" else 0
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, drop_last=False,
        pin_memory=pin, num_workers=workers, persistent_workers=workers > 0,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, drop_last=False,
        pin_memory=pin, num_workers=workers, persistent_workers=workers > 0,
    )
    print(f"Train: {len(train_ds)}, Val: {len(val_ds)}, block_size: {block_size}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1)

    if use_compile:
        try:
            print("Компилирую модель (torch.compile)...")
            model = torch.compile(model, mode="reduce-overhead")
        except Exception as e:
            print(f"  torch.compile упал: {e} — продолжаю без компиляции")

    steps_per_epoch = max(1, len(train_loader))
    max_steps = epochs * steps_per_epoch
    warmup = min(50, max(5, max_steps // 10))
    print(f"Шагов всего: {max_steps}, прогрев: {warmup}, эффективный batch: {batch_size * grad_accum}")

    step = 0
    t0 = time.time()
    optimizer.zero_grad(set_to_none=True)
    accum_counter = 0
    accum_loss = 0.0

    for epoch in range(epochs):
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            cur_lr = get_lr(step, warmup, max_steps, lr, lr * 0.1)
            for g in optimizer.param_groups:
                g["lr"] = cur_lr

            with autocast_ctx:
                _, loss = model(x, y)
                loss = loss / grad_accum

            (scaler.scale(loss) if scaler.is_enabled() else loss).backward()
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

                if step % 10 == 0:
                    dt = time.time() - t0
                    avg = accum_loss / max(1, accum_counter)
                    mem = f"  mem {torch.cuda.memory_allocated()/1e9:.1f}GB" if device == "cuda" else ""
                    print(f"epoch {epoch+1}/{epochs}  step {step:4d}  "
                          f"loss {avg:.4f}  lr {cur_lr:.2e}  ({dt:.1f}s){mem}")
                accum_loss = 0.0
                accum_counter = 0

                if step > 0 and step % args.eval_every == 0:
                    val_loss = evaluate(model, val_loader, device, autocast_ctx)
                    print(f"  >>> val_loss {val_loss:.4f}")

                if step > 0 and step % args.save_every == 0:
                    save_path = ckpt_dir / f"chat_{step:06d}.pt"
                    raw_model = getattr(model, "_orig_mod", model)
                    torch.save(
                        {
                            "model": raw_model.state_dict(),
                            "optimizer": optimizer.state_dict(),
                            "config": config.__dict__,
                            "step": step,
                            "kind": "chat",
                        },
                        save_path,
                    )
                    print(f"  >>> сохранено: {save_path.name}")

                step += 1

    raw_model = getattr(model, "_orig_mod", model)
    save_path = ckpt_dir / f"chat_{step:06d}.pt"
    torch.save(
        {
            "model": raw_model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "config": config.__dict__,
            "step": step,
            "kind": "chat",
        },
        save_path,
    )
    val_loss = evaluate(model, val_loader, device, autocast_ctx)
    print(f"\nГотово. Финальный val_loss: {val_loss:.4f}")
    print(f"Чат-веса: {save_path}")
    print("\nЗапусти диалог:  python chat.py")


if __name__ == "__main__":
    main()
