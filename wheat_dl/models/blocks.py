
from typing import Optional, Tuple

import torch
from torch import nn


class KineticsResMLP(nn.Module):
    def __init__(self, n_features: int, hidden_dim: int, embed_dim: int, dropout: float) -> None:
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(n_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.res = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.out_proj = nn.Sequential(
            nn.Linear(hidden_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )

    def forward(self, xp: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(xp)
        h = h + 0.5 * self.res(h)
        return self.out_proj(h)


class MultiScaleConv1dBlock(nn.Module):
    def __init__(self, in_ch: int, branch_ch: int, dropout: float) -> None:
        super().__init__()
        self.b3 = nn.Conv1d(in_ch, branch_ch, kernel_size=3, padding=1)
        self.b7 = nn.Conv1d(in_ch, branch_ch, kernel_size=7, padding=3)
        self.b15 = nn.Conv1d(in_ch, branch_ch, kernel_size=15, padding=7)
        out_ch = branch_ch * 3
        self.stem = nn.Sequential(
            nn.BatchNorm1d(out_ch),
            nn.GELU(),
            nn.MaxPool1d(2),
        )
        self.refine = nn.Sequential(
            nn.Conv1d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm1d(out_ch),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
        )
        self.out_ch = out_ch
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.cat([self.b3(x), self.b7(x), self.b15(x)], dim=1)
        h = self.stem(h)
        return h + self.refine(h)


class AdditiveTemporalAttention(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        scores = self.net(z)
        weights = torch.softmax(scores, dim=1)
        context = torch.sum(weights * z, dim=1)
        return context, weights.squeeze(-1)


class GatedFusionModule(nn.Module):
    def __init__(
        self,
        phy_embed: int,
        seq_dim: int,
        fusion_dim: int,
        phy_mod_drop: float = 0.20,
        seq_mod_drop: float = 0.10,
    ) -> None:
        super().__init__()
        self.phy_mod_drop = float(phy_mod_drop)
        self.seq_mod_drop = float(seq_mod_drop)
        self.phy_proj = nn.Sequential(nn.Linear(phy_embed, fusion_dim), nn.LayerNorm(fusion_dim), nn.GELU())
        self.seq_proj = nn.Sequential(nn.Linear(seq_dim, fusion_dim), nn.LayerNorm(fusion_dim), nn.GELU())
        self.gate = nn.Sequential(nn.Linear(fusion_dim * 2, fusion_dim), nn.Sigmoid())

    def forward(
        self,
        hp: torch.Tensor,
        hs: torch.Tensor,
        training: Optional[bool] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        up = self.phy_proj(hp)
        us = self.seq_proj(hs)
        is_train = self.training if training is None else training
        if is_train and (self.phy_mod_drop > 0.0 or self.seq_mod_drop > 0.0):
            u_rand = torch.rand(up.size(0), 1, device=up.device)
            drop_phy = (u_rand < self.phy_mod_drop).float()
            drop_seq = (
                (u_rand >= self.phy_mod_drop) & (u_rand < self.phy_mod_drop + self.seq_mod_drop)
            ).float()
            up_used = up * (1.0 - drop_phy)
            us_used = us * (1.0 - drop_seq)
        else:
            up_used, us_used = up, us

        gate_vec = self.gate(torch.cat([up_used, us_used], dim=1))
        fused = torch.cat([gate_vec * up_used, (1.0 - gate_vec) * us_used], dim=1)
        return fused, gate_vec
