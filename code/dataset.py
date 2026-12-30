"""Dataset construction, filtering, splitting, and DataLoader setup."""

from __future__ import annotations

import os
import os.path as osp
import random
import sys

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
from mace import modules
from mace.data.neighborhood import get_neighborhood
from mace.tools import to_one_hot
from matminer.datasets import load_dataset
from torch_geometric.data import Batch, Data, Dataset
from torch_geometric.loader import DataLoader
from tqdm import tqdm

Batch.__len__ = lambda self: len(self.y) if hasattr(self, "y") and self.y is not None else len(self.energy)

current = os.path.dirname(os.path.realpath(__file__))
parent = os.path.dirname(current)
if parent not in sys.path:
    sys.path.append(parent)

from utils import ELEMENTS_NO, compute_mean_std_energy_per_atom, load_object, save_object

TARGET_NAMES = {
    "matbench_mp_gap": "gap pbe",
    "matbench_mp_e_form": "e_form",
}


def _seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def _is_rank_zero() -> bool:
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank() == 0
    return int(os.environ.get("LOCAL_RANK", 0)) == 0


class MaterialsBenchmark(Dataset):
    """Manages train / in-distribution validation / test splits for Matbench crystal datasets."""

    def __init__(
        self,
        root: str = "./data",
        dataset_name: str = "matbench_mp_e_form",
        train_ratio: float = 0.8,
        val_ratio: float = 0.1,
        transform=None,
        pre_transform=None,
        pre_filter=None,
        test_pre_filter=None,
        scale_reference_filter=None,
        data_interface: str = "normal",
        cutoff: float = 5.0,
        elements_no: int = ELEMENTS_NO,
        scale_train_dataset: bool = False,
        max_samples: int | None = None,
        rgen: torch.Generator | None = None,
    ):
        self._dataset = None
        self._splits = None
        self.data_interface = data_interface
        self.rgen = rgen if rgen is not None else torch.Generator().manual_seed(58)
        self.dataset_name = dataset_name
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.pre_filter_fn = pre_filter
        self.test_pre_filter = test_pre_filter
        self.scale_reference_filter = scale_reference_filter
        self.scale_train_dataset = scale_train_dataset
        self.max_samples = max_samples
        self.cutoff = cutoff
        self.elements_no = elements_no
        self._cache_tag = f"n{max_samples}" if max_samples is not None else "full"

        # Avoid duplicate download/processing across DDP ranks: rank 0 builds cache first.
        os.makedirs(root, exist_ok=True)
        super().__init__(root, transform, pre_transform, pre_filter=None)

    def _download(self) -> None:
        if _is_rank_zero():
            super()._download()
        if dist.is_available() and dist.is_initialized():
            dist.barrier()

    def _process(self) -> None:
        if _is_rank_zero():
            super()._process()
        if dist.is_available() and dist.is_initialized():
            dist.barrier()

    @property
    def dataset(self):
        if self._dataset is None:
            self._dataset = load_object(osp.join(self.processed_dir, self.processed_file_names[0]))
        return self._dataset

    @property
    def splits(self) -> tuple[int, int]:
        if self._splits is None:
            self._splits = tuple(load_object(osp.join(self.processed_dir, self.processed_file_names[1])))
        return self._splits

    @property
    def train_test_threshold(self) -> int:
        # Backwards-compatible alias pointing to end of train+val pool.
        return self.splits[1]

    def len(self) -> int:
        return len(self.dataset)

    @property
    def target_name(self) -> str:
        return TARGET_NAMES[self.dataset_name]

    @property
    def raw_file_names(self) -> list[str]:
        return [f"raw_{self._cache_tag}.pickle"]

    @property
    def processed_file_names(self) -> list[str]:
        return [
            f"{self.dataset_name}-{self.data_interface}-{self._cache_tag}.pickle",
            f"splits-{self.data_interface}-{self._cache_tag}.pickle",
        ]

    def download(self) -> None:
        dataset_raw = load_dataset(self.dataset_name)
        permutation = torch.randperm(len(dataset_raw), generator=self.rgen).tolist()
        dataset_raw = dataset_raw.iloc[permutation].reset_index(drop=True)
        if self.max_samples is not None:
            dataset_raw = dataset_raw.iloc[: self.max_samples].reset_index(drop=True)
        dataset_raw.to_pickle(osp.join(self.raw_dir, self.raw_file_names[0]))

    def process(self) -> None:
        dataset_raw = pd.read_pickle(osp.join(self.raw_dir, self.raw_file_names[0]))

        # Keep the same outer 80/20 split convention as the original codebase,
        # then carve an in-distribution validation set out of the training pool.
        raw_train_end = int(len(dataset_raw) * self.train_ratio)
        df_train_pool = dataset_raw.iloc[:raw_train_end]
        df_test_pool = dataset_raw.iloc[raw_train_end:]

        datalist_train_pool = self._df_to_datalist(df_train_pool, self.pre_filter_fn)
        datalist_test = self._df_to_datalist(df_test_pool, self.test_pre_filter)

        if self.scale_train_dataset:
            # Compute kept-fraction strictly on the TRAIN split (no test-set peeking).
            if self.scale_reference_filter is not None:
                kept_count = sum(
                    1
                    for _, row in df_train_pool.iterrows()
                    if self.scale_reference_filter(
                        torch.tensor(row["structure"].atomic_numbers, dtype=torch.int)
                    )
                )
                keep_frac = kept_count / max(len(df_train_pool), 1)
            else:
                keep_frac = 1.0
            subset_len = max(1, int(len(datalist_train_pool) * keep_frac))
            datalist_train_pool = datalist_train_pool[:subset_len]

        if self.val_ratio > 0:
            val_size = max(1, int(len(datalist_train_pool) * self.val_ratio))
            train_end = len(datalist_train_pool) - val_size
            datalist_train = datalist_train_pool[:train_end]
            datalist_val = datalist_train_pool[train_end:]
        else:
            datalist_train = datalist_train_pool
            datalist_val = []

        dataset = datalist_train + datalist_val + datalist_test
        self._dataset = dataset
        self._splits = (len(datalist_train), len(datalist_train) + len(datalist_val))
        save_object(list(self._splits), osp.join(self.processed_dir, self.processed_file_names[1]))
        save_object(self._dataset, osp.join(self.processed_dir, self.processed_file_names[0]))

    def _df_to_datalist(self, df: pd.DataFrame, df_filter=None) -> list[Data]:
        dataset: list[Data] = []
        skipped_heavy = 0
        for _, row in tqdm(df.iterrows(), total=len(df)):
            structure = row["structure"]
            atomic_numbers = torch.tensor(structure.atomic_numbers, dtype=torch.int)

            # Guard against elements outside periodic table feature matrix [1, elements_no].
            if torch.any(atomic_numbers < 1) or torch.any(atomic_numbers > self.elements_no):
                skipped_heavy += 1
                continue

            # Filter BEFORE expensive periodic neighbor-graph construction.
            if df_filter is not None and not df_filter(atomic_numbers):
                continue

            target = row[self.target_name]
            if self.data_interface == "normal":
                data = self._get_normal_format(structure, target)
            elif self.data_interface == "mace":
                data = self._get_mace_format(structure, target)
            else:
                raise ValueError(f"Unknown data_interface: {self.data_interface!r}")
            dataset.append(data)

        if skipped_heavy:
            print(f"Skipped {skipped_heavy} structures containing Z outside [1, {self.elements_no}].")
        return dataset

    def _get_normal_format(self, structure, target) -> Data:
        pos = torch.tensor(structure.cart_coords, dtype=torch.float32)
        atomic_numbers = torch.tensor(structure.atomic_numbers, dtype=torch.int)
        y = torch.tensor(float(target), dtype=torch.float32)
        return Data(pos=pos, y=y, atomic_numbers=atomic_numbers, atoms_no=len(atomic_numbers))

    def _get_mace_format(self, structure, target) -> Data:
        positions = structure.cart_coords
        indices = np.array(structure.atomic_numbers)
        cell = structure.lattice.matrix
        pbc = structure.pbc

        nb = get_neighborhood(
            positions=positions, cutoff=self.cutoff, pbc=pbc, cell=cell
        )
        # mace 0.3.6 returns (edge_index, shifts, unit_shifts); >=0.3.10 also returns cell.
        edge_index, shifts, unit_shifts = nb[0], nb[1], nb[2]
        if len(nb) >= 4:
            cell = nb[3]
        one_hot = to_one_hot(
            torch.tensor(indices - 1, dtype=torch.long).unsqueeze(-1),
            num_classes=self.elements_no,
        )
        cell_t = torch.tensor(cell, dtype=torch.get_default_dtype())
        energy = torch.tensor(float(target), dtype=torch.get_default_dtype()) if target is not None else None

        return Data(
            edge_index=torch.tensor(edge_index, dtype=torch.long),
            positions=torch.tensor(positions, dtype=torch.get_default_dtype()),
            shifts=torch.tensor(shifts, dtype=torch.get_default_dtype()),
            unit_shifts=torch.tensor(unit_shifts, dtype=torch.get_default_dtype()),
            cell=cell_t,
            node_attrs=one_hot,
            weight=torch.tensor(1.0),
            energy_weight=torch.tensor(1.0),
            forces_weight=torch.tensor(1.0),
            stress_weight=torch.tensor(1.0),
            virials_weight=torch.tensor(1.0),
            forces=None,
            energy=energy,
            stress=None,
            virials=None,
            dipole=None,
            charges=None,
            atoms_no=torch.tensor(len(indices)),
            atomic_numbers=torch.tensor(indices, dtype=torch.get_default_dtype()),
        )

    def get_splits(self) -> tuple[list[Data], list[Data], list[Data]]:
        train_end, val_end = self.splits
        return self.dataset[:train_end], self.dataset[train_end:val_end], self.dataset[val_end:]

    def get_train_test_split(self) -> tuple[list[Data], list[Data]]:
        _, val_end = self.splits
        return self.dataset[:val_end], self.dataset[val_end:]

    def get(self, idx: int) -> Data:
        if idx >= len(self):
            raise IndexError("Index is larger than the dataset size")
        return self._dataset[idx]


def init_data(dataset_config: dict, general_params: dict, model_name: str, run_seed: int | None = None):
    data_interface = "mace" if "mace" in model_name else "normal"
    split_seed = int(general_params.get("split_seed", general_params["seed"]))
    loader_seed = int(run_seed if run_seed is not None else general_params.get("init_seed", general_params["seed"]))

    dataset = MaterialsBenchmark(
        **dataset_config,
        data_interface=data_interface,
        cutoff=general_params["cutoff"],
        elements_no=ELEMENTS_NO,
        rgen=torch.Generator().manual_seed(split_seed),
    )

    train_data, val_data, test_data = dataset.get_splits()
    print(f"Dataset sizes -> train: {len(train_data)}, id_val: {len(val_data)}, test: {len(test_data)}")

    num_workers = int(general_params.get("num_loader_workers", 4))
    batch_size = int(general_params[model_name]["batch_size"])
    loader_gen = torch.Generator().manual_seed(loader_seed)

    train_loader = DataLoader(
        dataset=train_data,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=num_workers,
        worker_init_fn=_seed_worker if num_workers > 0 else None,
        generator=loader_gen,
    )
    val_loader = DataLoader(
        dataset=val_data,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
    )
    test_loader = DataLoader(
        dataset=test_data,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
    )

    dataset_statistics = {}
    dataset_statistics["mean"], dataset_statistics["std"] = compute_mean_std_energy_per_atom(
        train_loader, data_interface=data_interface, divide_by_num_atoms=False
    )
    if data_interface == "mace":
        dataset_statistics["avg_num_neighbors"] = float(modules.compute_avg_num_neighbors(train_loader))

    return train_loader, val_loader, test_loader, dataset_statistics
