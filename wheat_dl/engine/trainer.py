
import copy
from typing import Dict, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from wheat_dl.config import ExperimentConfig
from wheat_dl.data.dataset import DLTrajectoryDataset
from wheat_dl.data.preprocessing import LeakageFreePreprocessor
from wheat_dl.models.dual_branch import DualBranchFusionNet
from wheat_dl.models.losses import DualBranchCriterion
from wheat_dl.utils.metrics import compute_classification_metrics
from wheat_dl.utils.reproducibility import seed_all


class FoldTrainer:
    def __init__(self, cfg: ExperimentConfig) -> None:
        self.cfg = cfg

    @staticmethod
    def _class_weights(y_train: np.ndarray, n_classes: int) -> torch.Tensor:
        counts = np.bincount(y_train, minlength=n_classes).astype(np.float64)
        weights = len(y_train) / (n_classes * np.maximum(counts, 1.0))
        return torch.tensor(weights, dtype=torch.float32)

    def fit(
        self,
        xs_train: np.ndarray,
        xp_train: np.ndarray,
        y_train: np.ndarray,
        xs_val: np.ndarray,
        xp_val: np.ndarray,
        y_val: np.ndarray,
        seed: int,
    ) -> Tuple[DualBranchFusionNet, LeakageFreePreprocessor, int]:
        """Fit preprocessor and network strictly on the training split."""
        seed_all(seed)
        cfg = self.cfg

        preprocessor = LeakageFreePreprocessor()
        ts_tr, tp_tr = preprocessor.fit_transform(xs_train, xp_train)
        ts_va, tp_va = preprocessor.transform(xs_val, xp_val)

        seq_tr_t = torch.tensor(ts_tr, dtype=torch.float32)
        phy_tr_t = torch.tensor(tp_tr, dtype=torch.float32)
        y_tr_t = torch.tensor(y_train, dtype=torch.long)

        seq_va_t = torch.tensor(ts_va, dtype=torch.float32)
        phy_va_t = torch.tensor(tp_va, dtype=torch.float32)
        y_va_t = torch.tensor(y_val, dtype=torch.long)

        drop_last = len(y_train) % cfg.train.batch_size == 1
        loader = DataLoader(
            DLTrajectoryDataset(
                seq_tr_t,
                phy_tr_t,
                y_tr_t,
                seq_noise=cfg.data.seq_noise,
                phy_noise=cfg.data.phy_noise,
                training=True,
            ),
            batch_size=cfg.train.batch_size,
            shuffle=True,
            drop_last=drop_last,
            generator=torch.Generator().manual_seed(seed),
        )

        model = DualBranchFusionNet(cfg.model)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=cfg.train.epochs, eta_min=1e-5
        )
        cw = self._class_weights(y_train, cfg.model.n_classes) if cfg.train.class_weighted else None
        criterion = DualBranchCriterion(
            class_weights=cw,
            label_smoothing=cfg.train.label_smoothing,
            aux_seq_weight=cfg.train.aux_seq_weight,
            aux_phy_weight=cfg.train.aux_phy_weight,
        )

        best_key = None
        best_state = None
        best_epoch = 0
        patience_cnt = 0

        for epoch in range(1, cfg.train.epochs + 1):
            model.train()
            for seq_b, phy_b, y_b in loader:
                optimizer.zero_grad()
                outputs = model(seq_b, phy_b)
                loss = criterion(outputs, y_b)
                loss.backward()
                if cfg.train.grad_clip > 0:
                    nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
                optimizer.step()
            scheduler.step()

            model.eval()
            with torch.no_grad():
                va_out = model(seq_va_t, phy_va_t)
                v_loss = criterion.eval_loss(va_out["logits"], y_va_t)
                v_pred = torch.softmax(va_out["logits"], dim=1).cpu().numpy().argmax(axis=1)
                v_metrics = compute_classification_metrics(y_val, v_pred)
                key = (-v_loss, v_metrics["macro_f1"])

            if best_key is None or key > best_key:
                best_key = key
                best_state = copy.deepcopy(model.state_dict())
                best_epoch = epoch
                patience_cnt = 0
            else:
                patience_cnt += 1
                if patience_cnt >= cfg.train.patience:
                    break

        model.load_state_dict(best_state)
        return model, preprocessor, best_epoch

    @staticmethod
    def predict(
        model: DualBranchFusionNet,
        preprocessor: LeakageFreePreprocessor,
        sequences: np.ndarray,
        descriptors: np.ndarray,
    ) -> Dict[str, np.ndarray]:
        """Run evaluation-mode inference returning probabilities, gate means, and attention."""
        ts, tp = preprocessor.transform(sequences, descriptors)
        model.eval()
        with torch.no_grad():
            outputs = model(torch.tensor(ts, dtype=torch.float32), torch.tensor(tp, dtype=torch.float32))
            probs = torch.softmax(outputs["logits"], dim=1).cpu().numpy()
            gate_mean = outputs["gate_weights"].mean(dim=1).cpu().numpy()
            attn = outputs["attention_weights"].cpu().numpy()
        return {"probs": probs, "gate_mean": gate_mean, "attention": attn}
