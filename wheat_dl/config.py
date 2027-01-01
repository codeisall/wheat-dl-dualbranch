
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List

import yaml


@dataclass
class DataConfig:
    label_col: str = "class"
    points: int = 200
    dt: float = 0.1
    exclude_cols: List[str] = field(default_factory=list)
    seq_noise: float = 0.03
    phy_noise: float = 0.02

    def validate(self) -> None:
        if self.points <= 0:
            raise ValueError("data.points must be positive.")
        if self.dt <= 0:
            raise ValueError("data.dt must be positive.")
        if self.seq_noise < 0 or self.phy_noise < 0:
            raise ValueError("Noise standard deviations must be non-negative.")


@dataclass
class ModelConfig:
    seq_in_ch: int = 3
    n_features: int = 22
    n_classes: int = 4
    cnn_branch_ch: int = 8
    rnn_hidden: int = 24
    phy_hidden: int = 48
    phy_embed: int = 32
    fusion_dim: int = 32
    head_hidden: int = 32
    dropout: float = 0.25
    phy_mod_drop: float = 0.20
    seq_mod_drop: float = 0.10

    def validate(self) -> None:
        if self.n_classes < 2:
            raise ValueError("model.n_classes must be at least 2.")
        if self.phy_mod_drop + self.seq_mod_drop >= 1.0:
            raise ValueError("Sum of modality dropout probabilities must be < 1.0.")


@dataclass
class TrainConfig:
    epochs: int = 140
    patience: int = 22
    batch_size: int = 16
    lr: float = 0.0012
    weight_decay: float = 0.001
    label_smoothing: float = 0.05
    aux_seq_weight: float = 0.45
    aux_phy_weight: float = 0.20
    grad_clip: float = 1.0
    class_weighted: bool = True
    seed: int = 42
    threads: int = 4

    def validate(self) -> None:
        if self.epochs <= 0 or self.batch_size <= 0 or self.patience <= 0:
            raise ValueError("epochs, batch_size, and patience must be positive.")
        if self.lr <= 0:
            raise ValueError("train.lr must be positive.")


@dataclass
class EvalConfig:
    outer_folds: int = 5
    inner_folds: int = 5
    split_seed: int = 42
    bootstrap_n: int = 2000

    def validate(self) -> None:
        if self.outer_folds < 2:
            raise ValueError("eval.outer_folds must be at least 2.")
        if self.inner_folds < 1:
            raise ValueError("eval.inner_folds must be at least 1.")
        if self.bootstrap_n < 0:
            raise ValueError("eval.bootstrap_n must be non-negative.")


@dataclass
class ExperimentConfig:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    def validate(self) -> None:
        self.data.validate()
        self.model.validate()
        self.train.validate()
        self.eval.validate()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "data": self.data.__dict__.copy(),
            "model": self.model.__dict__.copy(),
            "train": self.train.__dict__.copy(),
            "eval": self.eval.__dict__.copy(),
        }


def load_config(path: str | Path) -> ExperimentConfig:
    cfg_path = Path(path)
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    cfg = ExperimentConfig(
        data=DataConfig(**raw.get("data", {})),
        model=ModelConfig(**raw.get("model", {})),
        train=TrainConfig(**raw.get("train", {})),
        eval=EvalConfig(**raw.get("eval", {})),
    )
    cfg.validate()
    return cfg
