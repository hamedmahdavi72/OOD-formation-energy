"""General utility functions for OOD formation energy experiments."""

from __future__ import annotations

import json
import os.path as osp
import pickle
import warnings
from functools import partial
from itertools import chain

import numpy as np
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from torch_geometric.data import Data

ELEMENTS_NO = 94
REPO_ROOT = osp.dirname(osp.abspath(__file__))

VALID_ELEMENTS_MLP_TYPES = ("mlp", "gelumlp", "glumlp", "swiglumlp")
VALID_NODE_ATTRS_MODES = ("embedding", "onehot", "elements")


def parse_model_specs(model_specs: str) -> dict:
    """Parse model specification strings such as:
    - 'mace'                  -> learned element embedding (no padding bug)
    - 'mace-onehot'           -> native one-hot atomic number attributes
    - 'mace-mlp-2'            -> 2-layer ReLU ElementsMLP
    - 'mace-gelumlp-2'        -> 2-layer GELU+LayerNorm ElementsMLP ('glumlp' accepted as legacy alias)
    - 'mace-swiglumlp-2'      -> 2-layer SwiGLU ElementsMLP
    - 'mace-mlp-2-shuffled'   -> negative control with row-shuffled elemental features
    - 'schnet', 'schnet-mlp-2', etc.
    """
    parts = model_specs.split("-")
    spec: dict = {
        "model_name": parts[0],
        "node_attrs_mode": "embedding",
        "elements_mlp_type": None,
        "elements_mlp_n_layers": None,
        "shuffle_features": False,
    }

    if len(parts) == 1:
        return spec

    if len(parts) == 2 and parts[1] == "onehot":
        spec["node_attrs_mode"] = "onehot"
        return spec

    if parts[-1] == "shuffled":
        spec["shuffle_features"] = True
        parts = parts[:-1]

    if len(parts) == 3 and parts[1] in VALID_ELEMENTS_MLP_TYPES and parts[2].isdigit():
        mlp_type = parts[1]
        if mlp_type == "glumlp":
            warnings.warn(
                "'glumlp' is a legacy alias for 'gelumlp' (GELU + LayerNorm MLP, no GLU gate).",
                DeprecationWarning,
                stacklevel=2,
            )
            mlp_type = "gelumlp"
        spec["node_attrs_mode"] = "elements"
        spec["elements_mlp_type"] = mlp_type
        spec["elements_mlp_n_layers"] = int(parts[2])
        return spec

    raise ValueError(f"model_specs string has an invalid value: {model_specs!r}")


def deduplicate_elements_list(excluded_elements_list: list[int] | None) -> list[int] | None:
    """Remove duplicate atomic numbers while preserving order, warning if duplicates existed."""
    if not excluded_elements_list:
        return excluded_elements_list
    seen: set[int] = set()
    deduped: list[int] = []
    dupes: list[int] = []
    for z in excluded_elements_list:
        if z in seen:
            dupes.append(z)
        else:
            seen.add(z)
            deduped.append(z)
    if dupes:
        warnings.warn(
            f"Duplicate atomic numbers removed from excluded_elements_list: {dupes}. "
            f"Using {len(deduped)} unique elements: {deduped}.",
            UserWarning,
            stacklevel=2,
        )
    return deduped


def save_object(obj, filename: str) -> None:
    with open(filename, "wb") as file:
        pickle.dump(obj, file, pickle.HIGHEST_PROTOCOL)


def load_object(filename: str):
    with open(filename, "rb") as file:
        return pickle.load(file)


def load_dict(address: str) -> dict:
    with open(address, "rb") as handle:
        out_dict = pickle.load(handle)
        return {int(k): v for k, v in out_dict.items()}


def save_dict(address: str, dict_struct: dict) -> None:
    with open(address, "wb") as handle:
        pickle.dump(dict_struct, handle, protocol=pickle.HIGHEST_PROTOCOL)


def load_json(address: str) -> dict:
    with open(address, encoding="utf-8") as f:
        return json.load(f)


def save_json(obj: dict, address: str) -> None:
    with open(address, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
        f.write("\n")


def split_list(lst, filter_fn):
    pos_lst, neg_lst = [], []
    for x in lst:
        if filter_fn(x):
            pos_lst.append(x)
        else:
            neg_lst.append(x)
    return pos_lst, neg_lst


def random_subset(data, subset_size):
    if subset_size < 1:
        subset_size = int(len(data) * subset_size)
    idx = torch.randperm(len(data))
    if isinstance(data, torch.Tensor):
        return data[idx[:subset_size]]
    return [data[i] for i in idx[:subset_size].tolist()]


def periodic_table_generator(
    remove_horizontal: bool = False,
    feats_path: str | None = None,
    edges_path: str | None = None,
) -> Data:
    """Load the 94 x 57 XenonPy (`preset.elements_completed`) elemental feature matrix
    and periodic-table graph edges. Paths resolve relative to the repository root so
    scripts work from any working directory.
    """
    feats_file = feats_path or osp.join(REPO_ROOT, "periodic_feats.npy")
    edges_file = edges_path or osp.join(REPO_ROOT, "periodic_edges.npy")

    feats = np.load(feats_file)
    feats_tensor = torch.tensor(feats, dtype=torch.float32)

    if edges_file and osp.exists(edges_file):
        edges_np = np.load(edges_file)
    else:
        periodic_edges = [
            [(1, 3), (3, 11), (11, 19)],
            [(4, 12), (12, 20)],
            [(3, 4), (11, 12)],
            [(2, 10)],
            [(i, i + 18) for i in chain(range(13, 19), range(19, 37), range(37, 40))],
            [(i, i + 8) for i in range(5, 11)],
            [(i, i + 32) for i in chain(range(40, 55), range(55, 63))],
            [
                (i, i + 1)
                for i in chain(
                    range(5, 10),
                    range(13, 18),
                    range(19, 36),
                    range(37, 54),
                    range(55, 86),
                    range(87, 94),
                )
            ],
        ]
        edges_list = []
        for el in periodic_edges:
            edges_list.extend(el)
        if remove_horizontal:
            edges_list = [edge for edge in edges_list if edge[1] > edge[0] + 1]
        edges_np = np.array(edges_list).transpose()

    if remove_horizontal and edges_file and osp.exists(edges_file):
        mask = edges_np[1] > edges_np[0] + 1
        edges_np = edges_np[:, mask]

    edges_tensor = torch.tensor(edges_np, dtype=torch.long) - 1
    return Data(x=feats_tensor, edge_index=edges_tensor)


def not_contains_specific_elements_list(data_atomic_numbers, checklist_atomic_numbers) -> bool:
    return all(not_contains_specific_element(data_atomic_numbers, atomic_no) for atomic_no in checklist_atomic_numbers)


def contains_specific_elements_list(data_atomic_numbers, checklist_atomic_numbers) -> bool:
    return any(contains_specific_element(data_atomic_numbers, atomic_no) for atomic_no in checklist_atomic_numbers)


def not_contains_specific_element(atomic_numbers, check_atomic_no) -> bool:
    return bool(torch.all(atomic_numbers != check_atomic_no).item())


def contains_specific_element(atomic_numbers, check_atomic_no) -> bool:
    return bool(torch.any(atomic_numbers == check_atomic_no).item())


def get_list_string(excluded_elements_list: list[int]) -> str:
    return "_".join(str(atomic_no) for atomic_no in excluded_elements_list)


def get_dataset_config(
    datasets_directory: str,
    dataset_name: str,
    experiment_type: str,
    excluded_elements_list: list[int] | None = None,
    val_ratio: float = 0.1,
    max_samples: int | None = None,
) -> dict:
    if experiment_type == "iid":
        return {
            "root": osp.join(datasets_directory, f"{dataset_name}_{experiment_type}"),
            "dataset_name": dataset_name,
            "val_ratio": val_ratio,
            "max_samples": max_samples,
        }

    if not excluded_elements_list:
        raise ValueError(f"--excluded_elements_list is required for experiment_type={experiment_type!r}")
    excluded_elements_list = deduplicate_elements_list(excluded_elements_list)
    tag = get_list_string(excluded_elements_list)

    if experiment_type == "ood-list":
        return {
            "root": osp.join(datasets_directory, f"{dataset_name}_{experiment_type}_{tag}"),
            "dataset_name": dataset_name,
            "pre_filter": partial(not_contains_specific_elements_list, checklist_atomic_numbers=excluded_elements_list),
            "test_pre_filter": partial(contains_specific_elements_list, checklist_atomic_numbers=excluded_elements_list),
            "val_ratio": val_ratio,
            "max_samples": max_samples,
        }
    if experiment_type == "ood-list-train-iid":
        return {
            "root": osp.join(datasets_directory, f"{dataset_name}_{experiment_type}_{tag}"),
            "dataset_name": dataset_name,
            "test_pre_filter": partial(contains_specific_elements_list, checklist_atomic_numbers=excluded_elements_list),
            "val_ratio": val_ratio,
            "max_samples": max_samples,
        }
    if experiment_type == "ood-list-train-iid-scaled":
        return {
            "root": osp.join(datasets_directory, f"{dataset_name}_{experiment_type}_{tag}"),
            "dataset_name": dataset_name,
            "test_pre_filter": partial(contains_specific_elements_list, checklist_atomic_numbers=excluded_elements_list),
            "scale_train_dataset": True,
            "scale_reference_filter": partial(
                not_contains_specific_elements_list, checklist_atomic_numbers=excluded_elements_list
            ),
            "val_ratio": val_ratio,
            "max_samples": max_samples,
        }
    raise ValueError(f"experiment_type is not valid: {experiment_type!r}")


def get_experiment_name(experiment_type: str, excluded_elements_list: list[int] | None = None) -> str:
    if experiment_type == "iid":
        return f"Experiment-{experiment_type}"
    if experiment_type in ("ood-list", "ood-list-train-iid", "ood-list-train-iid-scaled"):
        if not excluded_elements_list:
            raise ValueError(f"--excluded_elements_list is required for experiment_type={experiment_type!r}")
        excluded_elements_list = deduplicate_elements_list(excluded_elements_list)
        return f"Experiment-{get_list_string(excluded_elements_list)}/{experiment_type}"
    raise ValueError(f"experiment_type is not valid: {experiment_type!r}")


def compute_mean_std_energy_per_atom(
    data_loader: torch.utils.data.DataLoader,
    data_interface: str = "normal",
    divide_by_num_atoms: bool = False,
) -> tuple[float, float]:
    """Compute target mean and std over the training split.

    NOTE: `matbench_mp_e_form` (`e_form`, eV/atom) and `matbench_mp_gap` (`gap pbe`, eV)
    are ALREADY intensive quantities, so `divide_by_num_atoms` defaults to False.
    Set `divide_by_num_atoms=True` only for extensive total-energy targets.
    """
    values = []
    for batch in data_loader:
        targets = batch.energy if data_interface == "mace" else batch.y
        targets = targets.float()
        if divide_by_num_atoms:
            graph_sizes = (batch.ptr[1:] - batch.ptr[:-1]).to(targets.dtype)
            targets = targets / graph_sizes
        values.append(targets.detach().cpu())

    all_vals = torch.cat(values)
    mean = torch.mean(all_vals).item()
    std = torch.std(all_vals, unbiased=True).item() if all_vals.numel() > 1 else 1.0
    if std == 0.0:
        std = 1.0
    return mean, std


def compute_mean_std_atomic_inter_energy(
    data_loader: torch.utils.data.DataLoader,
    data_interface: str = "normal",
    divide_by_num_atoms: bool = False,
) -> tuple[float, float]:
    """Backwards-compatible alias for `compute_mean_std_energy_per_atom` (no longer double-divides)."""
    return compute_mean_std_energy_per_atom(
        data_loader=data_loader,
        data_interface=data_interface,
        divide_by_num_atoms=divide_by_num_atoms,
    )


def load_tensorboard_logs(log_dir: str) -> dict:
    event_acc = EventAccumulator(log_dir)
    event_acc.Reload()
    log_data = {}
    for tag in event_acc.Tags().get("scalars", []):
        log_data[tag] = [(e.wall_time, e.step, e.value) for e in event_acc.Scalars(tag)]
    return log_data


if __name__ == "__main__":
    data = periodic_table_generator()
    print(data)
    print(data.num_edges)
    print(data.num_nodes)
    print(np.argwhere(np.isnan(data.x.detach().cpu().numpy())))
