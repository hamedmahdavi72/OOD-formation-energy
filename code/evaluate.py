"""CLI entry point for ID and OOD formation-energy experiments."""

from __future__ import annotations

import argparse
import os
import os.path as osp
import sys

current = os.path.dirname(os.path.realpath(__file__))
parent = os.path.dirname(current)
if parent not in sys.path:
    sys.path.append(parent)

from experiment import Experiment
from utils import (
    deduplicate_elements_list,
    get_dataset_config,
    get_experiment_name,
    load_json,
    save_json,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run ID or OOD crystal formation-energy experiments.")
    parser.add_argument(
        "--dataset_name",
        type=str,
        choices=["matbench_mp_gap", "matbench_mp_e_form"],
        default="matbench_mp_e_form",
    )
    parser.add_argument("--configs_directory", type=str, default="./experiments_configs/")
    parser.add_argument("--results_directory", type=str, default="./results/")
    parser.add_argument("--datasets_directory", type=str, default="./data")
    parser.add_argument(
        "--excluded_elements_list",
        nargs="+",
        type=int,
        default=None,
        help="Atomic numbers (1..94) to exclude from training in OOD experiments.",
    )
    parser.add_argument(
        "--experiment_type",
        type=str,
        choices=["iid", "ood-list", "ood-list-train-iid", "ood-list-train-iid-scaled"],
        default="iid",
    )
    parser.add_argument(
        "--model_type",
        "--registered_models",
        dest="registered_models",
        nargs="+",
        type=str,
        default=None,
        help="One or more model specs (e.g., mace mace-onehot mace-mlp-2 schnet schnet-mlp-2).",
    )
    parser.add_argument("--runs_no", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--val_ratio", type=float, default=None)
    parser.add_argument("--split_seed", type=int, default=None)
    parser.add_argument("--init_seed", type=int, default=None)
    parser.add_argument("--device_no", type=int, default=None)
    parser.add_argument("--accelerator", type=str, default=None)
    parser.add_argument("--max_samples", type=int, default=None)
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    model_params = load_json(osp.join(args.configs_directory, "model.json"))
    general_params = load_json(osp.join(args.configs_directory, "general.json"))

    if args.registered_models:
        general_params["registered_models"] = args.registered_models
    if args.epochs is not None:
        for key in ("schnet", "dimenet", "dimenetplusplus", "mace"):
            if key in general_params:
                general_params[key]["epochs"] = args.epochs
    if args.split_seed is not None:
        general_params["split_seed"] = args.split_seed
    if args.init_seed is not None:
        general_params["init_seed"] = args.init_seed
    if args.device_no is not None:
        general_params["device_no"] = args.device_no
    if args.accelerator is not None:
        general_params["accelerator"] = args.accelerator

    val_ratio = args.val_ratio if args.val_ratio is not None else float(general_params.get("val_ratio", 0.1))
    excluded = deduplicate_elements_list(args.excluded_elements_list)

    dataset_config = get_dataset_config(
        args.datasets_directory,
        args.dataset_name,
        args.experiment_type,
        excluded_elements_list=excluded,
        val_ratio=val_ratio,
        max_samples=args.max_samples,
    )
    experiment_name = get_experiment_name(args.experiment_type, excluded_elements_list=excluded)

    print(f"experiment_type={args.experiment_type}, excluded_elements={excluded}, models={general_params['registered_models']}")
    experiment = Experiment(
        model_params=model_params,
        general_params=general_params,
        dataset_config=dataset_config,
        experiment_name=experiment_name,
        runs_no=args.runs_no,
        save_directory=args.results_directory,
    )
    results = experiment.run()
    summary_path = osp.join(args.results_directory, experiment_name, "summary.json")
    os.makedirs(osp.dirname(summary_path), exist_ok=True)
    save_json({"results": results}, summary_path)
    print(f"Saved summary -> {summary_path}")
