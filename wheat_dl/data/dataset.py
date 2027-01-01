
from typing import Optional, Tuple

import torch
from torch.utils.data import Dataset


class DLTrajectoryDataset(Dataset):
    def __init__(
        self,
        sequences: torch.Tensor,
        descriptors: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        seq_noise: float = 0.0,
        phy_noise: float = 0.0,
        training: bool = False,
    ) -> None:
        self.sequences = sequences.to(dtype=torch.float32)
        self.descriptors = descriptors.to(dtype=torch.float32)
        self.labels = labels.to(dtype=torch.long) if labels is not None else None
        self.seq_noise = float(seq_noise)
        self.phy_noise = float(phy_noise)
        self.training = bool(training)

    def __len__(self) -> int:
        return self.sequences.size(0)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, ...]:
        seq = self.sequences[idx]
        phy = self.descriptors[idx]
        if self.training:
            if self.seq_noise > 0:
                seq = seq + torch.randn_like(seq) * self.seq_noise
            if self.phy_noise > 0:
                phy = phy + torch.randn_like(phy) * self.phy_noise
        if self.labels is not None:
            return seq, phy, self.labels[idx]
        return seq, phy
