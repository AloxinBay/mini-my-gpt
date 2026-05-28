"""
MiniCoderGPT — decoder-only трансформер с нуля.
Архитектура близка к GPT-2: causal self-attention + feedforward + layernorm.
"""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 8000
    block_size: int = 256        # длина контекста
    n_layer: int = 6             # количество трансформер-блоков
    n_head: int = 6              # количество голов внимания
    n_embd: int = 384            # размер эмбеддинга
    dropout: float = 0.1
    bias: bool = True
    grad_checkpoint: bool = False  # экономит память за счёт пересчёта активаций (для больших моделей)


class CausalSelfAttention(nn.Module):
    """Многоголовое self-attention с маской (нижний треугольник)."""

    def __init__(self, config: GPTConfig):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head

        # Один линейный слой выдаёт сразу Q, K, V
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)

        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

        # Causal mask: токен видит только себя и прошлое
        mask = torch.tril(torch.ones(config.block_size, config.block_size))
        self.register_buffer("mask", mask.view(1, 1, config.block_size, config.block_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.size()
        qkv = self.c_attn(x)                       # (B, T, 3C)
        q, k, v = qkv.split(self.n_embd, dim=2)

        # (B, n_head, T, head_dim)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        # На GPU используем F.scaled_dot_product_attention — он сам выбирает
        # Flash Attention или memory-efficient kernel и сильно быстрее ручного matmul.
        # На CPU фолбек на ручную реализацию.
        if x.is_cuda:
            y = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=None,
                dropout_p=self.attn_dropout.p if self.training else 0.0,
                is_causal=True,
            )
        else:
            att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
            att = F.softmax(att, dim=-1)
            att = self.attn_dropout(att)
            y = att @ v

        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.resid_dropout(self.c_proj(y))
        return y


class FeedForward(nn.Module):
    """MLP в каждом блоке: линейный -> GELU -> линейный."""

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.gelu(self.fc(x))
        x = self.dropout(self.proj(x))
        return x


class Block(nn.Module):
    """Один трансформер-блок: Attention + FFN с residual connections."""

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln2 = nn.LayerNorm(config.n_embd)
        self.ffn = FeedForward(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pre-norm: норма ДО подблока, потом residual
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


class MiniCoderGPT(nn.Module):
    """Полная decoder-only GPT модель."""

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config

        self.tok_emb = nn.Embedding(config.vocab_size, config.n_embd)
        self.pos_emb = nn.Embedding(config.block_size, config.n_embd)
        self.drop = nn.Dropout(config.dropout)

        self.blocks = nn.ModuleList([Block(config) for _ in range(config.n_layer)])
        self.ln_f = nn.LayerNorm(config.n_embd)
        self.head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # Привязываем веса эмбеддинга и выходного слоя (weight tying — экономит параметры)
        self.head.weight = self.tok_emb.weight

        self.apply(self._init_weights)

        # Считаем параметры
        n_params = sum(p.numel() for p in self.parameters())
        print(f"Создана модель MiniCoderGPT: {n_params/1e6:.2f}M параметров")

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        B, T = idx.size()
        assert T <= self.config.block_size, f"Контекст {T} больше {self.config.block_size}"

        pos = torch.arange(0, T, dtype=torch.long, device=idx.device).unsqueeze(0)
        tok = self.tok_emb(idx)        # (B, T, C)
        p = self.pos_emb(pos)          # (1, T, C)
        x = self.drop(tok + p)

        for block in self.blocks:
            if self.config.grad_checkpoint and self.training:
                # Пересчитываем активации в backward — экономит память за счёт компьюта (~30% RAM)
                x = torch.utils.checkpoint.checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
        x = self.ln_f(x)
        logits = self.head(x)          # (B, T, vocab)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-100,
            )
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        stop_ids: list[int] | None = None,
    ) -> torch.Tensor:
        """
        Авторегрессионная генерация: семплируем по одному токену.
        Если задан stop_ids — генерация прерывается, как только хоть один из этих id выпал.
        """
        self.eval()
        stop_set = set(stop_ids) if stop_ids else None
        for _ in range(max_new_tokens):
            # Обрезаем контекст если он превысил block_size
            idx_cond = idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-8)

            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")

            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)

            if stop_set is not None and int(next_id.item()) in stop_set:
                break
        return idx
