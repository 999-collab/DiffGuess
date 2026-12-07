"""DiffGuess Transformer backbone with registered LayerNorm and gated cluster fusion."""

from dataclasses import dataclass
import math
from typing import Optional, Tuple

import torch
import torch.nn as nn

from .vocab import PAD_ID, VOCAB_SIZE


@dataclass
class ModelConfig:
    """Hyperparameters matching the paper specification."""

    vocab_size: int = VOCAB_SIZE
    d_model: int = 128
    d_ff: int = 1024
    n_heads: int = 8
    n_layers: int = 3
    dropout: float = 0.2
    pe_dropout: float = 0.1
    max_len: int = 32

    @property
    def d_k(self) -> int:
        return self.d_model // self.n_heads

    @property
    def d_v(self) -> int:
        return self.d_model // self.n_heads


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding."""

    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000) -> None:
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)  # [max_len, 1, d_model]
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply positional encoding to x of shape [seq_len, batch_size, d_model]."""
        x = x + self.pe[: x.size(0), :]
        return self.dropout(x)


def get_attn_pad_mask(seq_q: torch.Tensor, seq_k: torch.Tensor) -> torch.Tensor:
    """Return boolean padding mask [batch_size, len_q, len_k]."""
    batch_size, len_q = seq_q.size()
    _, len_k = seq_k.size()
    pad_mask = seq_k.eq(PAD_ID).unsqueeze(1)
    return pad_mask.expand(batch_size, len_q, len_k)


def get_attn_subsequence_mask(seq: torch.Tensor) -> torch.Tensor:
    """Return boolean causal mask [batch_size, tgt_len, tgt_len]."""
    batch_size, tgt_len = seq.size()
    sub_mask = torch.triu(
        torch.ones((tgt_len, tgt_len), dtype=torch.bool, device=seq.device),
        diagonal=1,
    )
    return sub_mask.unsqueeze(0).expand(batch_size, tgt_len, tgt_len)


class ScaledDotProductAttention(nn.Module):
    """Scaled dot-product attention."""

    def __init__(self, d_k: int) -> None:
        super().__init__()
        self.scale = math.sqrt(d_k)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        scores = torch.matmul(q, k.transpose(-1, -2)) / self.scale
        scores = scores.masked_fill(attn_mask.bool(), -1e9)
        attn = torch.softmax(scores, dim=-1)
        context = torch.matmul(attn, v)
        return context, attn


class MultiHeadAttention(nn.Module):
    """Multi-head attention with properly registered LayerNorm parameters."""

    def __init__(self, d_model: int, n_heads: int, d_k: int, d_v: int, dropout: float) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.d_k = d_k
        self.d_v = d_v
        self.W_Q = nn.Linear(d_model, d_k * n_heads, bias=False)
        self.W_K = nn.Linear(d_model, d_k * n_heads, bias=False)
        self.W_V = nn.Linear(d_model, d_v * n_heads, bias=False)
        self.fc = nn.Linear(n_heads * d_v, d_model, bias=False)
        self.dropout = nn.Dropout(p=dropout)
        self.attention = ScaledDotProductAttention(d_k)
        self.layer_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        input_q: torch.Tensor,
        input_k: torch.Tensor,
        input_v: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        residual = input_q
        batch_size = input_q.size(0)

        q = self.W_Q(input_q).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        k = self.W_K(input_k).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        v = self.W_V(input_v).view(batch_size, -1, self.n_heads, self.d_v).transpose(1, 2)

        mask = attn_mask.unsqueeze(1).expand(batch_size, self.n_heads, attn_mask.size(1), attn_mask.size(2))
        context_heads, attn = self.attention(q, k, v, mask)
        context = context_heads.transpose(1, 2).contiguous().view(batch_size, -1, self.n_heads * self.d_v)
        output = self.dropout(self.fc(context))
        return self.layer_norm(output + residual), attn, context


class PoswiseFeedForwardNet(nn.Module):
    """Position-wise 1x1 conv feed-forward network with registered LayerNorm."""

    def __init__(self, d_model: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv1d(in_channels=d_ff, out_channels=d_model, kernel_size=1)
        self.dropout = nn.Dropout(p=dropout)
        self.layer_norm = nn.LayerNorm(d_model)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        residual = inputs
        x = inputs.transpose(1, 2)
        x = self.conv2(self.relu(self.conv1(x)))
        output = self.dropout(x.transpose(1, 2))
        return self.layer_norm(output + residual)


class EncoderLayer(nn.Module):
    """Single Transformer encoder layer."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.enc_self_attn = MultiHeadAttention(cfg.d_model, cfg.n_heads, cfg.d_k, cfg.d_v, cfg.dropout)
        self.pos_ffn = PoswiseFeedForwardNet(cfg.d_model, cfg.d_ff, cfg.dropout)

    def forward(self, enc_inputs: torch.Tensor, enc_self_attn_mask: torch.Tensor):
        enc_outputs, attn, _ = self.enc_self_attn(enc_inputs, enc_inputs, enc_inputs, enc_self_attn_mask)
        enc_outputs = self.pos_ffn(enc_outputs)
        return enc_outputs, attn


class DecoderLayer(nn.Module):
    """Single Transformer decoder layer."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.dec_self_attn = MultiHeadAttention(cfg.d_model, cfg.n_heads, cfg.d_k, cfg.d_v, cfg.dropout)
        self.dec_enc_attn = MultiHeadAttention(cfg.d_model, cfg.n_heads, cfg.d_k, cfg.d_v, cfg.dropout)
        self.pos_ffn = PoswiseFeedForwardNet(cfg.d_model, cfg.d_ff, cfg.dropout)

    def forward(
        self,
        dec_inputs: torch.Tensor,
        enc_outputs: torch.Tensor,
        dec_self_attn_mask: torch.Tensor,
        dec_enc_attn_mask: torch.Tensor,
    ):
        dec_outputs, dec_self_attn, _ = self.dec_self_attn(dec_inputs, dec_inputs, dec_inputs, dec_self_attn_mask)
        dec_outputs, dec_enc_attn, context = self.dec_enc_attn(dec_outputs, enc_outputs, enc_outputs, dec_enc_attn_mask)
        dec_outputs = self.pos_ffn(dec_outputs)
        return dec_outputs, dec_self_attn, dec_enc_attn, context


class Encoder(nn.Module):
    """Character-level Transformer encoder."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.src_emb = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=PAD_ID)
        self.pos_emb = PositionalEncoding(cfg.d_model, dropout=cfg.pe_dropout, max_len=max(cfg.max_len + 8, 128))
        self.layers = nn.ModuleList([EncoderLayer(cfg) for _ in range(cfg.n_layers)])
        self.dropout = nn.Dropout(p=cfg.dropout)

    def forward(self, enc_inputs: torch.Tensor):
        enc_outputs = self.dropout(self.src_emb(enc_inputs))
        enc_outputs = self.pos_emb(enc_outputs.transpose(0, 1)).transpose(0, 1)
        enc_self_attn_mask = get_attn_pad_mask(enc_inputs, enc_inputs)
        enc_self_attns = []
        for layer in self.layers:
            enc_outputs, enc_self_attn = layer(enc_outputs, enc_self_attn_mask)
            enc_self_attns.append(enc_self_attn)
        return enc_outputs, enc_self_attns


class GatedFusionLayer(nn.Module):
    """Gated fusion injecting cluster differential centroid into decoder hidden states.

    g_t = sigmoid(W_g [H_dec; mu_i])
    c(mu_i) = tanh(W_c mu_i)
    H_fused = H_dec + g_t * c(mu_i)
    """

    def __init__(self, d_model: int, dropout: float) -> None:
        super().__init__()
        self.W_g = nn.Linear(2 * d_model, d_model, bias=True)
        self.W_c = nn.Linear(d_model, d_model, bias=True)
        self.dropout = nn.Dropout(p=dropout)
        nn.init.constant_(self.W_g.bias, 1.0)

    def forward(self, h_dec: torch.Tensor, centroid: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size, seq_len, d_model = h_dec.size()
        centroid_exp = centroid.unsqueeze(1).expand(batch_size, seq_len, d_model)
        gate = torch.sigmoid(self.W_g(torch.cat([h_dec, centroid_exp], dim=-1)))
        proj = self.dropout(torch.tanh(self.W_c(centroid_exp)))
        return h_dec + gate * proj, gate


class Decoder(nn.Module):
    """Character-level Transformer decoder with optional gated cluster conditioning."""

    def __init__(self, cfg: ModelConfig, use_cluster_fusion: bool = False) -> None:
        super().__init__()
        self.use_cluster_fusion = use_cluster_fusion
        self.tgt_emb = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=PAD_ID)
        self.pos_emb = PositionalEncoding(cfg.d_model, dropout=cfg.pe_dropout, max_len=max(cfg.max_len + 8, 128))
        self.layers = nn.ModuleList([DecoderLayer(cfg) for _ in range(cfg.n_layers)])
        self.dropout = nn.Dropout(p=cfg.dropout)
        self.gated_fusion = GatedFusionLayer(cfg.d_model, cfg.dropout) if use_cluster_fusion else None
        self.projection = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

    def forward(
        self,
        dec_inputs: torch.Tensor,
        enc_inputs: torch.Tensor,
        enc_outputs: torch.Tensor,
        cluster_diff: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        dec_outputs = self.dropout(self.tgt_emb(dec_inputs))
        dec_outputs = self.pos_emb(dec_outputs.transpose(0, 1)).transpose(0, 1)

        dec_self_pad_mask = get_attn_pad_mask(dec_inputs, dec_inputs)
        dec_sub_mask = get_attn_subsequence_mask(dec_inputs)
        dec_self_mask = dec_self_pad_mask | dec_sub_mask
        dec_enc_mask = get_attn_pad_mask(dec_inputs, enc_inputs)

        for layer in self.layers:
            dec_outputs, _, _, _ = layer(dec_outputs, enc_outputs, dec_self_mask, dec_enc_mask)

        gate_weights = None
        if self.use_cluster_fusion and self.gated_fusion is not None and cluster_diff is not None:
            dec_outputs, gate_weights = self.gated_fusion(dec_outputs, cluster_diff)

        logits = self.projection(dec_outputs)
        log_probs = torch.log_softmax(logits, dim=-1)
        return log_probs, gate_weights


class DiffGuessModel(nn.Module):
    """Full DiffGuess model combining shared Encoder and cluster-conditioned Decoder."""

    def __init__(self, cfg: Optional[ModelConfig] = None, use_cluster_fusion: bool = False) -> None:
        super().__init__()
        self.cfg = cfg or ModelConfig()
        self.encoder = Encoder(self.cfg)
        self.decoder = Decoder(self.cfg, use_cluster_fusion=use_cluster_fusion)

    def forward(
        self,
        enc_inputs: torch.Tensor,
        dec_inputs: torch.Tensor,
        cluster_diff: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        enc_outputs, _ = self.encoder(enc_inputs)
        return self.decoder(dec_inputs, enc_inputs, enc_outputs, cluster_diff=cluster_diff)
