
from typing import Dict

import torch
from torch import nn

from wheat_dl.config import ModelConfig
from wheat_dl.models.blocks import (
    AdditiveTemporalAttention,
    GatedFusionModule,
    KineticsResMLP,
    MultiScaleConv1dBlock,
)


class DualBranchFusionNet(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.phy = KineticsResMLP(cfg.n_features, cfg.phy_hidden, cfg.phy_embed, cfg.dropout)
        self.conv = MultiScaleConv1dBlock(cfg.seq_in_ch, cfg.cnn_branch_ch, cfg.dropout)
        self.rnn = nn.LSTM(
            self.conv.out_ch, cfg.rnn_hidden, batch_first=True, bidirectional=True
        )
        self.seq_dim = cfg.rnn_hidden * 2
        self.attn = AdditiveTemporalAttention(self.seq_dim)
        self.seq_norm = nn.LayerNorm(self.seq_dim)
        self.fusion = GatedFusionModule(
            phy_embed=cfg.phy_embed,
            seq_dim=self.seq_dim,
            fusion_dim=cfg.fusion_dim,
            phy_mod_drop=cfg.phy_mod_drop,
            seq_mod_drop=cfg.seq_mod_drop,
        )
        self.head = nn.Sequential(
            nn.Linear(cfg.fusion_dim * 2, cfg.head_hidden),
            nn.LayerNorm(cfg.head_hidden),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.head_hidden, cfg.n_classes),
        )
        self.aux_phy_head = nn.Linear(cfg.phy_embed, cfg.n_classes)
        self.aux_seq_head = nn.Linear(self.seq_dim, cfg.n_classes)

    def forward(self, xs: torch.Tensor, xp: torch.Tensor) -> Dict[str, torch.Tensor]:
        hp = self.phy(xp)
        c_out = self.conv(xs).transpose(1, 2)
        rnn_out, _ = self.rnn(c_out)
        hs, attn_weights = self.attn(rnn_out)
        hs = self.seq_norm(hs)

        fused, gate_weights = self.fusion(hp, hs, training=self.training)
        logits = self.head(fused)
        return {
            "logits": logits,
            "aux_seq_logits": self.aux_seq_head(hs),
            "aux_phy_logits": self.aux_phy_head(hp),
            "gate_weights": gate_weights,
            "attention_weights": attn_weights,
        }

    def count_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
