"""Experiment runner with ID validation checkpointing, separate test eval, and result saving."""

from __future__ import annotations

import os
import subprocess
import sys
from copy import deepcopy

import lightning as L
import torch
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.strategies import DDPStrategy
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

current = os.path.dirname(os.path.realpath(__file__))
parent = os.path.dirname(current)
if parent not in sys.path:
    sys.path.append(parent)

from dataset import init_data
from lightning_trainer import LightningWrapper
from model_wrapper import get_model_wrapper
from utils import parse_model_specs, save_json

if torch.cuda.is_available():
    torch.set_float32_matmul_precision("medium")


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", parent, "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"


def _build_scheduler(optimizer, epochs: int, warmup_epochs: int):
    if warmup_epochs > 0 and epochs > warmup_epochs:
        warmup = LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_epochs)
        cosine = CosineAnnealingLR(optimizer, T_max=max(1, epochs - warmup_epochs))
        return SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[warmup_epochs])
    return CosineAnnealingLR(optimizer, T_max=max(1, epochs))


class Experiment:
    """Runs registered model configurations on a dataset split, checkpoints on ID validation,
    evaluates once on the held-out test set, and persists JSON results to `save_directory`.
    """

    def __init__(
        self,
        model_params: dict,
        general_params: dict,
        dataset_config: dict,
        experiment_name: str,
        runs_no: int = 1,
        save_directory: str = "./results/",
    ):
        self.experiment_name = experiment_name
        self.general_params = general_params
        self.model_params = model_params
        self.save_directory = save_directory
        self.runs_no = runs_no
        self.dataset_config = dataset_config
        self._registered_models = general_params["registered_models"]

    def run(self) -> list[dict]:
        all_results: list[dict] = []
        os.makedirs(self.save_directory, exist_ok=True)
        base_init_seed = int(self.general_params.get("init_seed", self.general_params["seed"]))
        split_seed = int(self.general_params.get("split_seed", self.general_params["seed"]))
        accelerator = self.general_params.get("accelerator", "auto")
        devices = int(self.general_params.get("device_no", 1))
        strategy = (
            DDPStrategy(find_unused_parameters=True)
            if devices > 1 and accelerator in ("gpu", "cuda")
            else "auto"
        )

        for run_number in range(self.runs_no):
            run_seed = base_init_seed + run_number
            print(f"\nExperiment run {run_number} (split_seed={split_seed}, init_seed={run_seed})")

            for model_specs in self._registered_models:
                L.seed_everything(run_seed, workers=True)
                model_specs_dict = parse_model_specs(model_specs)
                model_name = model_specs_dict["model_name"]

                train_loader, val_loader, test_loader, dataset_statistics = init_data(
                    self.dataset_config, self.general_params, model_name, run_seed=run_seed
                )

                model = get_model_wrapper(
                    deepcopy(self.model_params), model_specs_dict, dataset_statistics
                )
                lr = float(self.general_params[model_name]["lr"])
                epochs = int(self.general_params[model_name]["epochs"])
                warmup_epochs = int(self.general_params.get("warmup_steps", 0))
                optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
                scheduler = _build_scheduler(optimizer, epochs=epochs, warmup_epochs=warmup_epochs)

                lightning_model = LightningWrapper(model, optimizer, scheduler, self.general_params)
                save_tag = self._get_save_string(model_specs, run_number)
                root_dir = os.path.join(self.general_params["logs_dir"], save_tag)
                ckpt_cb = ModelCheckpoint(
                    monitor="val_mae_mean",
                    mode="min",
                    save_top_k=1,
                    save_last=True,
                    filename="best-{epoch}-{val_mae_mean:.4f}",
                )
                lr_monitor = LearningRateMonitor(logging_interval="epoch")

                trainer = L.Trainer(
                    devices=devices,
                    accelerator=accelerator,
                    default_root_dir=root_dir,
                    log_every_n_steps=int(self.general_params.get("log_every_n_steps", 10)),
                    gradient_clip_val=float(self.general_params.get("max_grad_norm", 2.5)),
                    accumulate_grad_batches=int(self.general_params[model_name]["accumulate_grad_batches"]),
                    detect_anomaly=False,
                    max_epochs=epochs,
                    callbacks=[ckpt_cb, lr_monitor],
                    strategy=strategy,
                    enable_checkpointing=True,
                )
                if trainer.logger is not None:
                    trainer.logger.log_hyperparams(
                        {
                            "model_specs": model_specs,
                            "split_seed": split_seed,
                            "init_seed": run_seed,
                            "train_dataset_size": len(train_loader.dataset),
                            "val_dataset_size": len(val_loader.dataset),
                            "test_dataset_size": len(test_loader.dataset),
                            "energy_mean": dataset_statistics["mean"],
                            "energy_std": dataset_statistics["std"],
                        }
                    )

                trainer.fit(lightning_model, train_loader, val_loader)
                test_results = trainer.test(
                    lightning_model,
                    dataloaders=test_loader,
                    ckpt_path="best" if ckpt_cb.best_model_path else None,
                )
                test_metrics = test_results[0] if test_results else {}
                record = {
                    "experiment_name": self.experiment_name,
                    "model_specs": model_specs,
                    "run_number": run_number,
                    "split_seed": split_seed,
                    "init_seed": run_seed,
                    "git_commit": _git_commit(),
                    "train_size": len(train_loader.dataset),
                    "val_size": len(val_loader.dataset),
                    "test_size": len(test_loader.dataset),
                    "dataset_statistics": dataset_statistics,
                    "best_val_mae": float(ckpt_cb.best_model_score) if ckpt_cb.best_model_score is not None else None,
                    "best_model_path": ckpt_cb.best_model_path,
                    "test_metrics": test_metrics,
                }
                all_results.append(record)

                out_dir = os.path.join(self.save_directory, self.experiment_name)
                os.makedirs(out_dir, exist_ok=True)
                save_json(record, os.path.join(out_dir, f"{model_specs}_run{run_number}.json"))

        return all_results

    def _get_save_string(self, model_specs: str, run_number: int) -> str:
        return f"{self.experiment_name}_{model_specs}_{run_number}"
