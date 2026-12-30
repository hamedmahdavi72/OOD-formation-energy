"""PyTorch Lightning training/evaluation wrapper with global DDP metric gathering."""

from __future__ import annotations

import lightning as L
import numpy as np
import torch
from lightning.pytorch.utilities import grad_norm
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def _compute_regression_metrics(preds: np.ndarray, targets: np.ndarray) -> dict[str, float]:
    mae = float(mean_absolute_error(targets, preds))
    mse = float(mean_squared_error(targets, preds))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(targets, preds)) if targets.size >= 2 and np.var(targets) > 0 else float("nan")
    return {"mae": mae, "mse": mse, "rmse": rmse, "r2": r2}


class LightningWrapper(L.LightningModule):
    def __init__(self, model, optimizer, scheduler, general_params: dict):
        super().__init__()
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.general_params = general_params
        self.log_grad_norms = bool(general_params.get("log_grad_norms", False))

        self.val_targets: list[torch.Tensor] = []
        self.val_predictions: list[torch.Tensor] = []
        self.test_targets: list[torch.Tensor] = []
        self.test_predictions: list[torch.Tensor] = []
        self.last_val_metrics: dict[str, float] = {}
        self.last_test_metrics: dict[str, float] = {}

    def _gather_concat(self, tensors: list[torch.Tensor]) -> tuple[np.ndarray, int]:
        local = torch.cat(tensors, dim=0).detach()
        if self.trainer is not None and self.trainer.world_size > 1:
            gathered = self.all_gather(local)
            # all_gather prepends world_size dim; flatten across ranks cleanly.
            flat = gathered.reshape(-1)
        else:
            flat = local
        arr = flat.cpu().numpy()
        return arr, int(arr.size)

    def training_step(self, batch, batch_idx):
        loss = self.model.loss_fn(batch)
        batch_size = int(batch.num_graphs) if hasattr(batch, "num_graphs") else None
        self.log(
            "train_loss",
            loss,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            batch_size=batch_size,
            sync_dist=True,
        )
        return loss

    def validation_step(self, batch, batch_idx):
        pred = self.model.predict(batch).detach()
        target = self.model.get_targets(batch).detach()
        self.val_predictions.append(pred)
        self.val_targets.append(target)

    def on_validation_epoch_end(self):
        if not self.val_predictions:
            return
        preds, _ = self._gather_concat(self.val_predictions)
        targets, _ = self._gather_concat(self.val_targets)
        metrics = _compute_regression_metrics(preds, targets)
        self.last_val_metrics = metrics

        # Already globally gathered across ranks -> exact global MAE, MSE, RMSE, and R^2.
        self.log("val_mae_mean", metrics["mae"], prog_bar=True, sync_dist=False)
        self.log("val_mse_mean", metrics["mse"], sync_dist=False)
        self.log("val_rmse_mean", metrics["rmse"], sync_dist=False)
        self.log("val_r2_mean", metrics["r2"], prog_bar=True, sync_dist=False)
        self.val_targets.clear()
        self.val_predictions.clear()

    def test_step(self, batch, batch_idx):
        pred = self.model.predict(batch).detach()
        target = self.model.get_targets(batch).detach()
        self.test_predictions.append(pred)
        self.test_targets.append(target)

    def on_test_epoch_end(self):
        if not self.test_predictions:
            return
        preds, _ = self._gather_concat(self.test_predictions)
        targets, _ = self._gather_concat(self.test_targets)
        metrics = _compute_regression_metrics(preds, targets)
        self.last_test_metrics = metrics

        self.log("test_mae_mean", metrics["mae"], sync_dist=False)
        self.log("test_mse_mean", metrics["mse"], sync_dist=False)
        self.log("test_rmse_mean", metrics["rmse"], sync_dist=False)
        self.log("test_r2_mean", metrics["r2"], sync_dist=False)
        self.test_targets.clear()
        self.test_predictions.clear()

    def configure_optimizers(self):
        return {
            "optimizer": self.optimizer,
            "lr_scheduler": {
                "scheduler": self.scheduler,
                "interval": "epoch",
                "frequency": 1,
            },
        }

    def on_before_optimizer_step(self, optimizer):
        if self.log_grad_norms:
            norms = grad_norm(self.model, norm_type=2)
            self.log_dict(norms)
