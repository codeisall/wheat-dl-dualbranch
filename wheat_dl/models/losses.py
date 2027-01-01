
from typing import Dict, Optional

import torch
from torch import nn


class DualBranchCriterion(nn.Module):
    def __init__(
        self,
        class_weights: Optional[torch.Tensor] = None,
        label_smoothing: float = 0.05,
        aux_seq_weight: float = 0.45,
        aux_phy_weight: float = 0.20,
    ) -> None:
        super().__init__()
        self.aux_seq_weight = float(aux_seq_weight)
        self.aux_phy_weight = float(aux_phy_weight)
        self.train_ce = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing)
        self.eval_ce = nn.CrossEntropyLoss(weight=class_weights)

    def forward(self, outputs: Dict[str, torch.Tensor], targets: torch.Tensor) -> torch.Tensor:
        loss = self.train_ce(outputs["logits"], targets)
        if self.aux_seq_weight > 0.0:
            loss = loss + self.aux_seq_weight * self.train_ce(outputs["aux_seq_logits"], targets)
        if self.aux_phy_weight > 0.0:
            loss = loss + self.aux_phy_weight * self.train_ce(outputs["aux_phy_logits"], targets)
        return loss

    def eval_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> float:
        """Compute unsmoothed class-weighted validation cross-entropy loss."""
        return float(self.eval_ce(logits, targets).item())
