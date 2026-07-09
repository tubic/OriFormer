# -*- coding: utf-8 -*-
"""
model.py
"""

import math
from typing import Optional

import torch
import torch.nn as nn
from transformers import AutoModelForMaskedLM


# ---- Positional Encodings ----

class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 20000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)
        return x + self.pe[:, :min(seq_len, self.pe.size(1)), :]


class LearnablePositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 200):
        super().__init__()
        self.pe = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)
        return x + self.pe[:, :min(seq_len, self.pe.size(1)), :]


# ---- Building Blocks ----

class TransformerBlock(nn.Module):
    def __init__(self, dim: int, nhead: int, mlp_ratio: float = 4.0,
                 dropout: float = 0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, nhead, dropout=dropout,
                                          batch_first=True)
        self.ln2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(dim * mlp_ratio), dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor,
                key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.ln1(x)
        attn_out, _ = self.attn(h, h, h, key_padding_mask=key_padding_mask,
                                need_weights=False)
        x = x + attn_out
        x = x + self.mlp(self.ln2(x))
        if key_padding_mask is not None:
            x = x.masked_fill(key_padding_mask.unsqueeze(-1), 0.0)
        return x


class CrossAttentionFusion(nn.Module):
    """Fuse auxiliary tokens into query tokens via cross-attention."""

    def __init__(self, dim: int, nhead: int = 4, dropout: float = 0.1):
        super().__init__()
        self.ln_q = nn.LayerNorm(dim)
        self.ln_kv = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, nhead, dropout=dropout,
                                          batch_first=True)

    def forward(self, Q: torch.Tensor, K: Optional[torch.Tensor],
                Q_mask: Optional[torch.Tensor] = None,
                K_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if K is None or K.size(1) == 0:
            return Q
        kpm = ~K_mask if K_mask is not None else None
        out, _ = self.attn(self.ln_q(Q), self.ln_kv(K), self.ln_kv(K),
                           key_padding_mask=kpm, need_weights=False)
        out = Q + out
        if Q_mask is not None:
            out = out.masked_fill(~Q_mask.unsqueeze(-1), 0.0)
        return out


class MILAttentionPool(nn.Module):
    """Multiple-instance learning attention pooling."""

    def __init__(self, dim: int):
        super().__init__()
        self.score_fc = nn.Sequential(
            nn.Linear(dim, dim // 2), nn.Tanh(), nn.Linear(dim // 2, 1),
        )

    def forward(self, x: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        scores = self.score_fc(x).squeeze(-1)
        if mask is not None:
            scores = scores.masked_fill(~mask, float("-inf"))
        w = torch.softmax(scores, dim=1)
        return torch.bmm(w.unsqueeze(1), x).squeeze(1)


# ---- Track Encoder ----

class TrackEncoder(nn.Module):
    """Encode multi-channel epigenomic track signals into token sequences."""

    def __init__(self, num_types: int, embed_dim: int, conv_kernel: int,
                 conv_stride: int, num_layers: int, num_heads: int,
                 dropout: float, use_sinusoidal: bool = True,
                 max_len: int = 20000):
        super().__init__()
        self.num_types = num_types
        self.embed_dim = embed_dim
        self.stride = conv_stride

        if num_types > 0:
            self.type_embed = nn.Embedding(num_types, embed_dim)
            self.agg_ln = nn.LayerNorm(embed_dim)
            self.conv = nn.Conv1d(embed_dim, embed_dim, kernel_size=conv_kernel,
                                  stride=conv_stride, padding=conv_kernel // 2,
                                  bias=True)
            self.ln = nn.LayerNorm(embed_dim)
            if use_sinusoidal:
                self.pos_encoder = SinusoidalPositionalEncoding(embed_dim,
                                                                max_len=max_len)
            else:
                self.pos_encoder = LearnablePositionalEncoding(
                    embed_dim, max_len=min(max_len, 200))
            self.blocks = nn.ModuleList([
                TransformerBlock(embed_dim, nhead=num_heads, dropout=dropout)
                for _ in range(num_layers)
            ])
        else:
            self.type_embed = None
            self.blocks = None

    @staticmethod
    def make_token_mask(lengths: torch.Tensor, stride: int, T_max: int,
                        device: torch.device) -> torch.Tensor:
        tok_lengths = (lengths + stride - 1) // stride
        idx = torch.arange(T_max, device=device).unsqueeze(0)
        return idx < tok_lengths.unsqueeze(1)

    def forward(self, values: Optional[torch.Tensor],
                lengths: Optional[torch.Tensor]):
        if self.num_types == 0 or values is None:
            return None, None

        # Type embedding aggregation: [B, C, L] x [C, D] -> [B, L, D]
        tokens = torch.einsum("bcl,cd->bld", values, self.type_embed.weight)
        tokens = self.agg_ln(tokens)

        # 1-D convolution for downsampling
        tokens = self.conv(tokens.permute(0, 2, 1)).transpose(1, 2)
        tokens = self.ln(tokens)

        B, T, _ = tokens.shape
        device = tokens.device
        if lengths is None:
            mask = torch.ones(B, T, dtype=torch.bool, device=device)
        else:
            mask = self.make_token_mask(lengths.to(device), self.stride, T, device)

        tokens = self.pos_encoder(tokens)
        kpm = ~mask
        for blk in self.blocks:
            tokens = blk(tokens, key_padding_mask=kpm)

        return tokens, mask

    def expand_num_types(self, new_num_types: int):
        """Expand the type embedding table, preserving existing weights."""
        if new_num_types <= self.num_types:
            return
        old = self.type_embed.weight.data
        self.type_embed = nn.Embedding(new_num_types, self.embed_dim)
        self.type_embed.weight.data[:old.size(0)] = old
        self.num_types = new_num_types


# ---- Main Model ----

class OriFormer(nn.Module):
    """
    OriFormer integrates three modalities for ORI prediction:
      1. Nucleotide sequence (via pretrained NT backbone + Transformer encoder)
      2. Epigenomic tracks (fine-resolution 1bp and coarse-resolution 128bp)
      3. iFeatureOmega global descriptors (603-dim)
    """

    def __init__(self, nt_model_name_or_path: str, nt_trainable: bool = False,
                 embed_dim: int = 512, num_seq_layers: int = 4,
                 num_heads: int = 4, dropout: float = 0.1,
                 global_feat_dim: int = 603, num_fine_types: int = 0,
                 num_coarse_types: int = 0, num_track_layers: int = 2,
                 drop_cls_token: bool = True, max_bp_len: int = 13000):
        super().__init__()
        self.nt_model_name_or_path = nt_model_name_or_path
        self.nt_model = AutoModelForMaskedLM.from_pretrained(
            nt_model_name_or_path, trust_remote_code=True)
        for p in self.nt_model.parameters():
            p.requires_grad_(nt_trainable)

        self.drop_cls = drop_cls_token
        seq_hidden = self.nt_model.config.hidden_size
        self.max_bp_len = max_bp_len

        # Sequence branch
        self.seq_proj = nn.Linear(seq_hidden, embed_dim)
        self.seq_pos_encoder = SinusoidalPositionalEncoding(
            embed_dim, max_len=max_bp_len + 1000)
        self.seq_blocks = nn.ModuleList([
            TransformerBlock(embed_dim, nhead=num_heads, dropout=dropout)
            for _ in range(num_seq_layers)
        ])

        # Fine-resolution track branch (1bp, stride=6 for NT 6-mer tokenizer)
        self.fine_embed_dim = embed_dim // 2
        self.fine_encoder = TrackEncoder(
            num_types=num_fine_types, embed_dim=self.fine_embed_dim,
            conv_kernel=17, conv_stride=6,
            num_layers=num_track_layers, num_heads=num_heads, dropout=dropout,
            use_sinusoidal=True, max_len=max_bp_len + 1000,
        ) if num_fine_types > 0 else None

        # Coarse-resolution track branch (128bp)
        self.coarse_encoder = TrackEncoder(
            num_types=num_coarse_types, embed_dim=embed_dim,
            conv_kernel=9, conv_stride=1,
            num_layers=num_track_layers, num_heads=num_heads, dropout=dropout,
            use_sinusoidal=False, max_len=int(max_bp_len / 128) + 200,
        ) if num_coarse_types > 0 else None

        # Fusion layers
        self.coarse_to_seq = (
            CrossAttentionFusion(embed_dim, nhead=num_heads, dropout=dropout)
            if self.coarse_encoder else None
        )
        self.fine_fusion_proj = nn.Sequential(
            nn.Linear(embed_dim + self.fine_embed_dim, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim),
        ) if self.fine_encoder else None

        # Pooling and global feature projection
        self.pool = MILAttentionPool(embed_dim)
        self.global_reduced_dim = embed_dim // 2
        self.global_proj = nn.Linear(global_feat_dim, self.global_reduced_dim)
        self.global_ln = nn.LayerNorm(self.global_reduced_dim)

        # Classification head
        combined_dim = embed_dim + self.global_reduced_dim
        self.cls = nn.Sequential(
            nn.LayerNorm(combined_dim),
            nn.Linear(combined_dim, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, 1),
        )
        self.criterion = nn.BCEWithLogitsLoss()

    @staticmethod
    def _make_seq_mask(attention_mask: torch.Tensor,
                       drop_cls: bool) -> torch.Tensor:
        if drop_cls and attention_mask.size(1) > 1:
            return attention_mask[:, 1:].bool()
        return attention_mask.bool()

    @staticmethod
    def _drop_cls(x: torch.Tensor, drop_cls: bool) -> torch.Tensor:
        if drop_cls and x.size(1) > 1:
            return x[:, 1:, :]
        return x

    def forward(self, input_ids, attention_mask, global_feat,
                fine_values=None, fine_lengths=None,
                coarse_values=None, coarse_lengths=None,
                labels=None, **kwargs):
        # 1. Extract NT hidden states (average last 4 layers)
        nt_out = self.nt_model(
            input_ids=input_ids, attention_mask=attention_mask,
            output_hidden_states=True, return_dict=True,
        )
        seq_embed = torch.stack(nt_out.hidden_states[-4:], dim=0).mean(0)
        seq_embed = self._drop_cls(seq_embed, self.drop_cls)
        seq_mask = self._make_seq_mask(attention_mask, self.drop_cls)

        # 2. Sequence encoder
        seq_tokens = self.seq_pos_encoder(self.seq_proj(seq_embed))
        kpm_seq = ~seq_mask
        for blk in self.seq_blocks:
            seq_tokens = blk(seq_tokens, key_padding_mask=kpm_seq)

        # 3. Track encoders
        fine_tokens, _ = (None, None)
        coarse_tokens, coarse_tok_mask = (None, None)
        if self.fine_encoder is not None and fine_values is not None:
            fine_tokens, _ = self.fine_encoder(fine_values, fine_lengths)
        if self.coarse_encoder is not None and coarse_values is not None:
            coarse_tokens, coarse_tok_mask = self.coarse_encoder(
                coarse_values, coarse_lengths)

        # 4. Fine-track fusion (concatenation + projection)
        if self.fine_fusion_proj is not None and fine_tokens is not None:
            T_seq, T_fine = seq_tokens.size(1), fine_tokens.size(1)
            if T_seq != T_fine:
                m = min(T_seq, T_fine)
                seq_tokens = seq_tokens[:, :m, :]
                fine_tokens = fine_tokens[:, :m, :]
                seq_mask = seq_mask[:, :m]
            combined = torch.cat([seq_tokens, fine_tokens], dim=-1)
            seq_tokens = self.fine_fusion_proj(combined)

        # 5. Coarse-track fusion (cross-attention)
        if self.coarse_to_seq is not None and coarse_tokens is not None:
            seq_tokens = self.coarse_to_seq(
                seq_tokens, coarse_tokens,
                Q_mask=seq_mask, K_mask=coarse_tok_mask,
            )

        # 6. Pooling, global feature fusion, and classification
        pooled = self.pool(seq_tokens, mask=seq_mask)
        g = self.global_ln(self.global_proj(global_feat))
        logits = self.cls(torch.cat([pooled, g], dim=-1)).squeeze(-1)

        out = {"logits": logits}
        if labels is not None:
            out["loss"] = self.criterion(logits, labels.float())
        return out

    def expand_fine_types(self, new_num_types: int):
        """Expand fine-resolution track encoder to accommodate new types."""
        if self.fine_encoder is None:
            if new_num_types > 0:
                self.fine_encoder = TrackEncoder(
                    num_types=new_num_types,
                    embed_dim=self.seq_proj.out_features,
                    conv_kernel=17, conv_stride=6, num_layers=2,
                    num_heads=4, dropout=0.1, use_sinusoidal=True,
                    max_len=self.max_bp_len + 1000,
                )
                self.fine_fusion_proj = nn.Sequential(
                    nn.Linear(self.seq_proj.out_features + self.fine_embed_dim,
                              self.seq_proj.out_features),
                    nn.GELU(),
                    nn.Linear(self.seq_proj.out_features,
                              self.seq_proj.out_features),
                )
        else:
            self.fine_encoder.expand_num_types(new_num_types)

    def expand_coarse_types(self, new_num_types: int):
        """Expand coarse-resolution track encoder to accommodate new types."""
        if self.coarse_encoder is None:
            if new_num_types > 0:
                self.coarse_encoder = TrackEncoder(
                    num_types=new_num_types,
                    embed_dim=self.seq_proj.out_features,
                    conv_kernel=9, conv_stride=1, num_layers=2,
                    num_heads=4, dropout=0.1, use_sinusoidal=False,
                    max_len=int(self.max_bp_len / 128) + 200,
                )
                self.coarse_to_seq = CrossAttentionFusion(
                    self.seq_proj.out_features, nhead=4, dropout=0.1)
        else:
            self.coarse_encoder.expand_num_types(new_num_types)
