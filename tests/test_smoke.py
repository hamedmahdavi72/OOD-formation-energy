"""Smoke tests verifying all Tier 1 & Tier 2 audit fixes."""

from __future__ import annotations

import os
import sys
import warnings

import numpy as np
import pytest
import torch
from torch_geometric.data import Batch, Data
from torch_geometric.loader import DataLoader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODE = os.path.join(ROOT, "code")
for p in (ROOT, CODE):
    if p not in sys.path:
        sys.path.insert(0, p)

from evaluate import build_parser
from lightning_trainer import _compute_regression_metrics
from model_wrapper import ElementsGELUMLP, ElementsGLUMLP, MaceWrapper, get_model_wrapper
from utils import (
    ELEMENTS_NO,
    compute_mean_std_atomic_inter_energy,
    compute_mean_std_energy_per_atom,
    deduplicate_elements_list,
    get_dataset_config,
    load_json,
    parse_model_specs,
    periodic_table_generator,
)


def _tiny_mace_batch(atomic_numbers_list: list[list[int]], energies: list[float]) -> Batch:
    graphs = []
    for zs, e in zip(atomic_numbers_list, energies):
        n = len(zs)
        pos = torch.tensor([[float(i) * 1.5, 0.0, 0.0] for i in range(n)], dtype=torch.float32)
        src = list(range(n - 1)) + list(range(1, n))
        dst = list(range(1, n)) + list(range(n - 1))
        if not src:
            src, dst = [0], [0]
        edge_index = torch.tensor([src, dst], dtype=torch.long)
        shifts = torch.zeros((edge_index.shape[1], 3), dtype=torch.float32)
        unit_shifts = torch.zeros((edge_index.shape[1], 3), dtype=torch.float32)
        cell = torch.eye(3, dtype=torch.float32) * 10.0
        z_t = torch.tensor(zs, dtype=torch.float32)
        one_hot = torch.nn.functional.one_hot(torch.tensor(zs, dtype=torch.long) - 1, num_classes=ELEMENTS_NO).float()
        graphs.append(
            Data(
                edge_index=edge_index,
                positions=pos,
                shifts=shifts,
                unit_shifts=unit_shifts,
                cell=cell,
                node_attrs=one_hot,
                energy=torch.tensor(e, dtype=torch.float32),
                atoms_no=torch.tensor(n),
                atomic_numbers=z_t,
            )
        )
    return Batch.from_data_list(graphs)


def _small_model_params() -> dict:
    mp = load_json(os.path.join(ROOT, "experiments_configs", "model.json"))
    mp["mace"]["num_interactions"] = 1
    mp["mace"]["hidden_irreps"] = "8x0e"
    mp["mace"]["MLP_irreps"] = "4x0e"
    mp["mace"]["radial_MLP"] = [8, 8]
    mp["mace"]["num_bessel"] = 4
    mp["mace"]["max_ell"] = 1
    mp["mace"]["correlation"] = 2
    mp["mlp_hidden_dim"] = 16
    return mp


def test_periodic_features_shape_and_ordering():
    data = periodic_table_generator()
    assert data.x.shape == (94, 57)
    assert not torch.isnan(data.x).any()
    assert torch.isfinite(data.x).all()
    # Column 3 tracks atomic weight monotonically (H=0.0, Pu=1.0, U > Np).
    w = data.x[:, 3].numpy()
    assert w[0] == pytest.approx(0.0, abs=1e-6)
    assert w[93] == pytest.approx(1.0, abs=1e-6)
    assert w[91] > w[92]  # U (238.03) > Np (237)


def test_energy_stats_not_double_divided():
    # Two crystals with different atom counts (2 vs 10) sharing exact same e_form = -2.0 and -1.0 eV/atom
    batch = _tiny_mace_batch([[1, 8], [14] * 10], [-2.0, -1.0])
    loader = DataLoader([batch[i] for i in range(batch.num_graphs)], batch_size=2)
    mean, std = compute_mean_std_energy_per_atom(loader, data_interface="mace")
    mean_alias, std_alias = compute_mean_std_atomic_inter_energy(loader, data_interface="mace")
    assert mean == pytest.approx(-1.5, abs=1e-6)
    assert std == pytest.approx(float(np.std([-2.0, -1.0], ddof=1)), abs=1e-6)
    assert (mean_alias, std_alias) == (mean, std)


def test_hydrogen_embedding_gets_nonzero_vector_and_gradient():
    stats = {"mean": -1.5, "std": 0.7, "avg_num_neighbors": 2.0}
    spec = parse_model_specs("mace")
    wrapper = get_model_wrapper(_small_model_params(), spec, stats)
    assert isinstance(wrapper, MaceWrapper)

    batch = _tiny_mace_batch([[1, 1], [1, 8]], [-0.5, -1.2])
    orig_node_attrs = batch["node_attrs"].clone()
    h_emb_before = wrapper.embeddings.weight[1].detach().clone()
    assert torch.norm(h_emb_before) > 0, "Hydrogen (Z=1) embedding must not be frozen at zero"
    assert torch.all(wrapper.embeddings.weight[0] == 0), "Padding index 0 must remain zero"

    loss = wrapper.loss_fn(batch)
    loss.backward()
    grad_h = wrapper.embeddings.weight.grad[1]
    assert grad_h is not None and torch.norm(grad_h) > 0, "Hydrogen (Z=1) must receive nonzero gradient"
    assert wrapper.embeddings.weight.grad[0].abs().sum().item() == 0.0
    # Batch["node_attrs"] must not be mutated in place
    assert torch.equal(batch["node_attrs"], orig_node_attrs)


def test_mace_onehot_and_elements_mlp_no_pos_grad():
    stats = {"mean": -1.0, "std": 0.5, "avg_num_neighbors": 2.0}
    batch = _tiny_mace_batch([[6, 8], [14, 8]], [-1.5, -2.5])
    assert not batch.positions.requires_grad

    for ms in ("mace-onehot", "mace-mlp-2", "mace-gelumlp-2", "mace-mlp-2-shuffled"):
        wrapper = get_model_wrapper(_small_model_params(), parse_model_specs(ms), stats)
        pred = wrapper.predict(batch)
        assert pred.shape == (2,)
        assert torch.isfinite(pred).all()
        assert not batch.positions.requires_grad, f"{ms} mutated positions.requires_grad when compute_force=False"


def test_elements_mlp_bounds_and_alias():
    assert ElementsGLUMLP is ElementsGELUMLP
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        spec = parse_model_specs("mace-glumlp-2")
    assert spec["elements_mlp_type"] == "gelumlp"
    assert any(issubclass(w.category, DeprecationWarning) for w in caught)

    feats = periodic_table_generator().x
    m = ElementsGELUMLP(16, 8, feats, 2)
    with pytest.raises(ValueError):
        m(torch.tensor([0, 1]))
    with pytest.raises(ValueError):
        m(torch.tensor([95]))


def test_deduplicate_elements_and_cli():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        deduped = deduplicate_elements_list([70, 69, 93, 38, 70, 67])
    assert deduped == [70, 69, 93, 38, 67]
    assert len(caught) == 1

    args = build_parser().parse_args(
        [
            "--experiment_type",
            "ood-list-train-iid-scaled",
            "--model_type",
            "mace",
            "mace-onehot",
            "mace-mlp-2",
            "--excluded_elements_list",
            "70",
            "69",
            "70",
        ]
    )
    assert args.experiment_type == "ood-list-train-iid-scaled"
    assert args.registered_models == ["mace", "mace-onehot", "mace-mlp-2"]

    cfg = get_dataset_config("./data", "matbench_mp_e_form", "ood-list-train-iid-scaled", [14, 32])
    assert cfg["scale_train_dataset"] is True
    assert cfg["scale_reference_filter"] is not None


def test_metrics_helper():
    preds = np.array([1.0, 2.0, 3.0, 4.0])
    targets = np.array([1.0, 2.0, 3.0, 5.0])
    m = _compute_regression_metrics(preds, targets)
    assert m["mae"] == pytest.approx(0.25)
    assert m["rmse"] == pytest.approx(0.5)
    assert m["r2"] < 1.0
