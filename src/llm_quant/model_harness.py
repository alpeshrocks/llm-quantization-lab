"""Deterministic tiny PyTorch decoder-only transformer with injected activation outliers."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

import torch
import torch.nn as nn
import torch.nn.functional as F

CalibrationDomain = Literal["prose", "code_tool", "outlier"]


def configure_threads(max_threads: int = 4) -> None:
    """Cap PyTorch intra-op CPU threads to avoid oversubscribing laptop cores."""
    if max_threads <= 0:
        raise ValueError(f"max_threads must be positive, got {max_threads}")
    torch.set_num_threads(max_threads)


@runtime_checkable
class LinearLayerProvider(Protocol):
    """Protocol implemented by model harnesses exposing quantizable linear layers."""

    def named_quantizable_linears(self) -> list[tuple[str, nn.Linear]]: ...


@dataclass(frozen=True)
class TinyModelConfig:
    """Architecture parameters for `TinyOutlierLM`."""

    vocab_size: int = 256
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 4
    d_ff: int = 256
    max_seq_len: int = 128
    outlier_channels: tuple[int, ...] = (3, 19, 47, 91)
    outlier_scale: float = 18.0
    seed: int = 42


class RMSNorm(nn.Module):
    """Root-mean-square layer normalization."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


class CausalSelfAttention(nn.Module):
    """Minimal multi-head causal self-attention."""

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(float(self.head_dim))
        mask = torch.triu(
            torch.ones((seq_len, seq_len), dtype=torch.bool, device=x.device),
            diagonal=1,
        )
        scores = scores.masked_fill(mask, float("-inf"))
        attn = F.softmax(scores, dim=-1)
        out = (attn @ v).transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        proj = self.o_proj(out)
        assert isinstance(proj, torch.Tensor)
        return proj


class MLP(nn.Module):
    """Two-layer GELU feed-forward network."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.down_proj(F.gelu(self.up_proj(x)))
        assert isinstance(out, torch.Tensor)
        return out


class TransformerBlock(nn.Module):
    """Pre-norm decoder block with deterministic outlier-channel amplification."""

    def __init__(self, cfg: TinyModelConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg.d_model, cfg.n_heads)
        self.mlp_norm = RMSNorm(cfg.d_model)
        self.mlp = MLP(cfg.d_model, cfg.d_ff)

        gain = torch.ones(cfg.d_model, dtype=torch.float32)
        for ch in cfg.outlier_channels:
            if 0 <= ch < cfg.d_model:
                gain[ch] = cfg.outlier_scale
        self.register_buffer("outlier_gain", gain)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gain: torch.Tensor = self.outlier_gain  # type: ignore[assignment]
        h = self.attn_norm(x) * gain
        x = x + self.attn(h)
        h2 = self.mlp_norm(x) * gain
        x = x + self.mlp(h2)
        assert isinstance(x, torch.Tensor)
        return x


class TinyOutlierLM(nn.Module):
    """Small deterministic decoder-only transformer for offline CPU quantization tests."""

    def __init__(self, config: TinyModelConfig | None = None) -> None:
        super().__init__()
        self.config = config or TinyModelConfig()
        gen = torch.Generator(device="cpu").manual_seed(self.config.seed)

        self.token_emb = nn.Embedding(self.config.vocab_size, self.config.d_model)
        self.pos_emb = nn.Embedding(self.config.max_seq_len, self.config.d_model)
        self.blocks = nn.ModuleList(
            [TransformerBlock(self.config) for _ in range(self.config.n_layers)]
        )
        self.final_norm = RMSNorm(self.config.d_model)
        self.lm_head = nn.Linear(self.config.d_model, self.config.vocab_size, bias=False)

        with torch.no_grad():
            for module in self.modules():
                if isinstance(module, nn.Linear):
                    bound = 1.0 / math.sqrt(float(module.in_features))
                    module.weight.copy_(
                        torch.randn(module.weight.shape, generator=gen, dtype=torch.float32) * bound
                    )
                elif isinstance(module, nn.Embedding):
                    module.weight.copy_(
                        torch.randn(module.weight.shape, generator=gen, dtype=torch.float32) * 0.2
                    )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        if input_ids.ndim != 2:
            raise ValueError(f"input_ids must be 2D [batch, seq_len], got {tuple(input_ids.shape)}")
        _, seq_len = input_ids.shape
        if seq_len > self.config.max_seq_len:
            raise ValueError(f"seq_len {seq_len} exceeds max_seq_len {self.config.max_seq_len}")
        pos = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
        x = self.token_emb(input_ids) + self.pos_emb(pos)
        for block in self.blocks:
            x = block(x)
        x = self.final_norm(x)
        out = self.lm_head(x)
        assert isinstance(out, torch.Tensor)
        return out

    def named_quantizable_linears(self) -> list[tuple[str, nn.Linear]]:
        """Return ordered `(name, nn.Linear)` pairs excluding the embedding table."""
        items: list[tuple[str, nn.Linear]] = []
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                items.append((name, module))
        return items

    def param_count(self) -> int:
        """Return total number of parameters in the model."""
        return sum(p.numel() for p in self.parameters())

    def clone_state(self) -> dict[str, torch.Tensor]:
        """Snapshot all parameters for deterministic restore after in-place quantization."""
        return {name: param.detach().clone() for name, param in self.named_parameters()}

    def restore_state(self, snapshot: dict[str, torch.Tensor]) -> None:
        """Restore parameters from a snapshot produced by `clone_state()`."""
        with torch.no_grad():
            for name, param in self.named_parameters():
                if name in snapshot:
                    param.copy_(snapshot[name])

    def capture_layer_inputs(
        self,
        input_ids: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Run one forward pass and record flattened `[n_tokens, in_features]` per linear layer."""
        captured: dict[str, torch.Tensor] = {}
        hooks = []

        for name, module in self.named_quantizable_linears():

            def _make_hook(layer_name: str):  # type: ignore[no-untyped-def]
                def _hook(_mod: nn.Module, inp: tuple[torch.Tensor, ...]) -> None:
                    tensor = inp[0].detach().to(dtype=torch.float32)
                    captured[layer_name] = tensor.reshape(-1, tensor.shape[-1]).clone()

                return _hook

            hooks.append(module.register_forward_pre_hook(_make_hook(name)))

        try:
            with torch.no_grad():
                self.forward(input_ids)
        finally:
            for handle in hooks:
                handle.remove()

        return captured


def generate_synthetic_tokens(
    domain: CalibrationDomain,
    *,
    batch_size: int = 8,
    seq_len: int = 32,
    vocab_size: int = 256,
    seed: int = 42,
) -> torch.Tensor:
    """Generate deterministic token batches representing distinct calibration distributions."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    if domain == "prose":
        # Smooth low-ID vocabulary concentrated in the lower half of the token space.
        half = max(vocab_size // 2, 16)
        return torch.randint(0, half, (batch_size, seq_len), generator=gen, dtype=torch.long)
    if domain == "code_tool":
        # Structured alternating syntax/JSON/identifier tokens concentrated in upper IDs.
        half = max(vocab_size // 2, 16)
        base = torch.randint(half, vocab_size, (batch_size, seq_len), generator=gen)
        delimiters = torch.tensor([1, 2, 3, 4, 5, 6], dtype=torch.long)
        mask = torch.arange(seq_len) % 4 == 0
        base[:, mask] = delimiters[torch.arange(int(mask.sum().item())) % len(delimiters)]
        return base
    if domain == "outlier":
        # Balanced random tokens spanning the full vocabulary.
        return torch.randint(0, vocab_size, (batch_size, seq_len), generator=gen, dtype=torch.long)
    raise ValueError(f"Unknown calibration domain: {domain!r}")


def generate_outlier_matrix(
    *,
    n_samples: int = 256,
    out_features: int = 128,
    in_features: int = 128,
    outlier_channels: tuple[int, ...] = (3, 19, 47, 91),
    outlier_scale: float = 25.0,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate synthetic `(weight, activations)` with axis-aligned activation outliers."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    w = torch.randn((out_features, in_features), generator=gen, dtype=torch.float32) * (
        1.0 / math.sqrt(float(in_features))
    )
    x = torch.randn((n_samples, in_features), generator=gen, dtype=torch.float32)
    for ch in outlier_channels:
        if 0 <= ch < in_features:
            x[:, ch] = x[:, ch] * outlier_scale
    return w, x


def load_optional_hf_model(model_id: str) -> object:
    """Optional loader for HuggingFace checkpoints when `transformers` is installed.

    Raises `ImportError` with explicit instructions when optional Colab dependencies are absent.
    """
    try:
        from transformers import AutoModelForCausalLM  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "Loading HuggingFace checkpoints requires optional dependency 'transformers'. "
            "Install with: uv sync --extra colab"
        ) from exc
    return AutoModelForCausalLM.from_pretrained(model_id)
