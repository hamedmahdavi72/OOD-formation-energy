"""Model wrappers and elemental-feature MLP modules for SchNet, DimeNet(++), and MACE."""

from __future__ import annotations

import abc
import os
import sys
from typing import Dict, Optional

import torch
import torch.nn.functional as F
from e3nn import o3
from e3nn.util.jit import compile_mode
from mace import modules
from mace.modules import MACE, ScaleShiftBlock
from mace.modules.utils import (
    get_edge_vectors_and_lengths,
    get_outputs,
    get_symmetric_displacement,
)
from mace.tools.scatter import scatter_mean, scatter_sum
from torch import nn
from torch.nn import Embedding
from torch_geometric.nn.models import DimeNet, DimeNetPlusPlus, SchNet

current = os.path.dirname(os.path.realpath(__file__))
parent = os.path.dirname(current)
if parent not in sys.path:
    sys.path.append(parent)

from utils import ELEMENTS_NO, periodic_table_generator


@compile_mode("script")
class ScaleShiftMACE(MACE):
    def __init__(
        self,
        atomic_inter_scale: float,
        atomic_inter_shift: float,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.scale_shift = ScaleShiftBlock(
            scale=atomic_inter_scale, shift=atomic_inter_shift
        )

    def forward(
        self,
        data: Dict[str, torch.Tensor],
        training: bool = False,
        compute_force: bool = True,
        compute_virials: bool = False,
        compute_stress: bool = False,
        compute_displacement: bool = False,
        compute_hessian: bool = False,
    ) -> Dict[str, Optional[torch.Tensor]]:
        need_pos_grad = (
            compute_force
            or compute_virials
            or compute_stress
            or compute_displacement
            or compute_hessian
        )
        positions = data["positions"]
        if need_pos_grad and not positions.requires_grad:
            positions = positions.detach().requires_grad_(True)
        node_attrs = data["node_attrs"]

        num_graphs = data["ptr"].numel() - 1
        displacement = torch.zeros(
            (num_graphs, 3, 3),
            dtype=positions.dtype,
            device=positions.device,
        )
        shifts = data["shifts"]
        if compute_virials or compute_stress or compute_displacement:
            positions, shifts, displacement = get_symmetric_displacement(
                positions=positions,
                unit_shifts=data["unit_shifts"],
                cell=data["cell"],
                edge_index=data["edge_index"],
                num_graphs=num_graphs,
                batch=data["batch"],
            )

        # Atomic energies (handle both mace 0.3.6 [N] and >=0.3.10 multi-head [N, H] outputs)
        node_heads = torch.zeros(
            node_attrs.shape[0], dtype=torch.long, device=node_attrs.device
        )
        raw_node_e0 = self.atomic_energies_fn(node_attrs)
        node_e0 = raw_node_e0[:, 0] if raw_node_e0.ndim == 2 else raw_node_e0
        e0 = scatter_sum(src=node_e0, index=data["batch"], dim=0, dim_size=num_graphs)

        # Embeddings
        node_feats = self.node_embedding(node_attrs)
        vectors, lengths = get_edge_vectors_and_lengths(
            positions=positions,
            edge_index=data["edge_index"],
            shifts=shifts,
        )
        edge_attrs = self.spherical_harmonics(vectors)
        radial_out = self.radial_embedding(
            lengths, node_attrs, data["edge_index"], self.atomic_numbers
        )
        if isinstance(radial_out, tuple):
            edge_feats, cutoff = radial_out
        else:
            edge_feats, cutoff = radial_out, None

        if hasattr(self, "pair_repulsion") and self.pair_repulsion:
            pair_node_energy = self.pair_repulsion_fn(
                lengths, node_attrs, data["edge_index"], self.atomic_numbers
            )
        else:
            pair_node_energy = torch.zeros_like(node_e0)

        # Interactions
        node_es_list = [pair_node_energy]
        node_feats_list = []
        for i, (interaction, product) in enumerate(
            zip(self.interactions, self.products)
        ):
            if cutoff is not None:
                node_feats, sc = interaction(
                    node_attrs=node_attrs,
                    node_feats=node_feats,
                    edge_attrs=edge_attrs,
                    edge_feats=edge_feats,
                    edge_index=data["edge_index"],
                    cutoff=cutoff,
                    first_layer=(i == 0),
                )
            else:
                node_feats, sc = interaction(
                    node_attrs=node_attrs,
                    node_feats=node_feats,
                    edge_attrs=edge_attrs,
                    edge_feats=edge_feats,
                    edge_index=data["edge_index"],
                )
            node_feats = product(
                node_feats=node_feats, sc=sc, node_attrs=node_attrs
            )
            node_feats_list.append(node_feats)

        for i, readout in enumerate(self.readouts):
            feat_idx = -1 if len(self.readouts) == 1 else i
            try:
                ro = readout(node_feats_list[feat_idx], node_heads)
            except TypeError:
                ro = readout(node_feats_list[feat_idx])
            node_es_list.append(ro[:, 0] if ro.ndim == 2 else ro.squeeze(-1))

        node_feats_out = torch.cat(node_feats_list, dim=-1)
        node_inter_es = torch.sum(torch.stack(node_es_list, dim=0), dim=0)
        try:
            node_inter_es = self.scale_shift(node_inter_es, node_heads)
        except TypeError:
            node_inter_es = self.scale_shift(node_inter_es)

        # Mean pooling for intensive per-atom targets (e.g. e_form in eV/atom)
        inter_e = scatter_mean(
            src=node_inter_es, index=data["batch"], dim=0, dim_size=num_graphs
        )

        total_energy = e0 + inter_e
        node_energy = node_e0 + node_inter_es
        if need_pos_grad:
            out_grads = get_outputs(
                energy=inter_e,
                positions=positions,
                displacement=displacement,
                cell=data["cell"],
                training=training,
                compute_force=compute_force,
                compute_virials=compute_virials,
                compute_stress=compute_stress,
                compute_hessian=compute_hessian,
            )
            forces, virials, stress, hessian = out_grads[:4]
        else:
            forces = virials = stress = hessian = None
        return {
            "energy": total_energy,
            "node_energy": node_energy,
            "interaction_energy": inter_e,
            "forces": forces,
            "virials": virials,
            "stress": stress,
            "hessian": hessian,
            "displacement": displacement,
            "node_feats": node_feats_out,
        }


model_resolver = {
    "schnet": SchNet,
    "dimenet": DimeNet,
    "dimenetplusplus": DimeNetPlusPlus,
    "mace": ScaleShiftMACE,
}

embedding_dimension_name_resolver = {
    "schnet": "hidden_channels",
    "dimenet": "hidden_channels",
    "dimenetplusplus": "hidden_channels",
    "mace": "num_elements",
}


def get_model_wrapper(all_models_params, model_specs_dict, dataset_statistics=None):
    model_name = model_specs_dict["model_name"]
    if model_name in ("schnet", "dimenet", "dimenetplusplus"):
        return PyGWrapper(all_models_params, model_specs_dict, dataset_statistics)
    if model_name in ("mace", "botnet"):
        return MaceWrapper(all_models_params, model_specs_dict, dataset_statistics)
    raise ValueError(f"Unsupported model_name: {model_name!r}")


class ModelWrapperBase(torch.nn.Module, abc.ABC):
    """Wraps SchNet, DimeNet(++), or MACE with optional elemental-feature MLP embeddings."""

    def __init__(self, all_models_params, model_specs_dict, dataset_statistics=None):
        super().__init__()
        self.model_specs_dict = model_specs_dict
        self.model_name = model_specs_dict["model_name"]
        self.model_class = model_resolver[self.model_name]
        self.model_params = dict(all_models_params[self.model_name])

        self.process_model_params(dataset_statistics)
        self.model = self.model_class(**self.model_params)

        elements_mlp = self.get_elements_mlp(model_specs_dict, all_models_params)
        if elements_mlp is not None:
            self.set_elements_mlp(elements_mlp)

    def get_elements_mlp(self, model_specs_dict, all_models_params):
        mlp_type = model_specs_dict.get("elements_mlp_type")
        if not mlp_type:
            return None
        if mlp_type == "glumlp":
            mlp_type = "gelumlp"
        mlp_layers_no = model_specs_dict["elements_mlp_n_layers"]
        periodic_data = periodic_table_generator()
        elements_feats = periodic_data.x

        if model_specs_dict.get("shuffle_features", False):
            g = torch.Generator().manual_seed(int(model_specs_dict.get("shuffle_seed", 0)))
            perm = torch.randperm(elements_feats.shape[0], generator=g)
            elements_feats = elements_feats[perm].clone()

        embedding_dim = self.get_embedding_dim(all_models_params)
        mlp_resolver = {
            "mlp": ElementsMLP,
            "gelumlp": ElementsGELUMLP,
            "swiglumlp": ElementsSwiGLUMLP,
        }
        elements_mlp = mlp_resolver[mlp_type](
            all_models_params["mlp_hidden_dim"],
            embedding_dim,
            elements_feats,
            mlp_layers_no,
        )
        print(
            f"Chosen elements model is {mlp_type} "
            f"(layers={mlp_layers_no}, shuffled={model_specs_dict.get('shuffle_features', False)})"
        )
        return elements_mlp

    @abc.abstractmethod
    def set_elements_mlp(self, elements_mlp):
        raise NotImplementedError

    @abc.abstractmethod
    def get_embedding_dim(self, all_models_params):
        raise NotImplementedError

    @abc.abstractmethod
    def process_model_params(self, dataset_statistics):
        raise NotImplementedError

    @abc.abstractmethod
    def forward(self, input_dict):
        raise NotImplementedError

    @abc.abstractmethod
    def loss_fn(self, data):
        raise NotImplementedError

    @abc.abstractmethod
    def predict(self, data):
        raise NotImplementedError

    @abc.abstractmethod
    def get_targets(self, data):
        raise NotImplementedError


class MaceWrapper(ModelWrapperBase):
    def __init__(self, all_models_params, model_specs_dict, dataset_statistics=None):
        self.elements_mlp = None
        self.node_attrs_mode = model_specs_dict.get("node_attrs_mode", "embedding")
        if model_specs_dict.get("elements_mlp_type"):
            self.node_attrs_mode = "elements"
        super().__init__(
            all_models_params,
            model_specs_dict=model_specs_dict,
            dataset_statistics=dataset_statistics,
        )
        # Reserve index 0 strictly for padding so Hydrogen (Z=1) receives a real learned embedding.
        self.embeddings = (
            Embedding(ELEMENTS_NO + 1, self.get_embedding_dim(all_models_params), padding_idx=0)
            if self.node_attrs_mode == "embedding"
            else None
        )

    def forward(self, input_dict):
        data = input_dict["data"]
        if self.node_attrs_mode == "elements":
            node_attrs = self.elements_mlp(data["atomic_numbers"].long())
        elif self.node_attrs_mode == "onehot":
            node_attrs = data["node_attrs"]
        elif self.node_attrs_mode == "embedding":
            z = data["atomic_numbers"].long()
            if torch.any(z < 1) or torch.any(z > ELEMENTS_NO):
                raise ValueError(f"atomic_numbers out of valid range [1, {ELEMENTS_NO}]")
            node_attrs = self.embeddings(z)
        else:
            raise ValueError(f"Unknown node_attrs_mode: {self.node_attrs_mode!r}")

        # Shallow dict copy avoids mutating the input PyG Batch object in place.
        mace_input = {
            "positions": data["positions"],
            "node_attrs": node_attrs,
            "ptr": data["ptr"],
            "batch": data["batch"],
            "edge_index": data["edge_index"],
            "shifts": data["shifts"],
            "unit_shifts": data["unit_shifts"],
            "cell": data["cell"],
        }
        return self.model.forward(
            mace_input, training=input_dict["training"], compute_force=False
        )["energy"]

    def loss_fn(self, data):
        targets = data.energy
        return F.l1_loss(self.forward({"data": data, "training": True}), targets)

    def predict(self, data):
        return self.forward({"data": data, "training": False})

    def get_targets(self, data):
        return data.energy

    def set_elements_mlp(self, elements_mlp):
        self.elements_mlp = elements_mlp

    def get_embedding_dim(self, all_models_params):
        return ELEMENTS_NO

    def process_model_params(self, dataset_statistics):
        if self.model_name == "mace":
            self.model_params["interaction_cls"] = modules.interaction_classes[
                self.model_params["interaction_cls"]
            ]
            self.model_params["interaction_cls_first"] = modules.interaction_classes[
                self.model_params["interaction_cls_first"]
            ]
            self.model_params["num_elements"] = ELEMENTS_NO
            self.model_params["hidden_irreps"] = o3.Irreps(self.model_params["hidden_irreps"])
            self.model_params["MLP_irreps"] = o3.Irreps(self.model_params["MLP_irreps"])
            self.model_params["gate"] = modules.gate_dict[self.model_params["gate"]]
            self.model_params["atomic_numbers"] = torch.arange(1, ELEMENTS_NO + 1)
            self.model_params["atomic_energies"] = torch.zeros(ELEMENTS_NO)
            if dataset_statistics is not None:
                self.model_params["avg_num_neighbors"] = dataset_statistics["avg_num_neighbors"]
                self.model_params["atomic_inter_scale"] = dataset_statistics["std"]
                self.model_params["atomic_inter_shift"] = dataset_statistics["mean"]
            else:
                self.model_params["atomic_inter_scale"] = 1.0
                self.model_params["atomic_inter_shift"] = 0.0


class PyGWrapper(ModelWrapperBase):
    def __init__(self, all_models_params, model_specs_dict, dataset_statistics=None):
        super().__init__(
            all_models_params,
            model_specs_dict=model_specs_dict,
            dataset_statistics=dataset_statistics,
        )

    def forward(self, input_dict):
        data = input_dict["data"]
        out = self.model.forward(data.atomic_numbers.long(), data.pos, data.batch)
        return out.squeeze(dim=-1) if out.ndim > 1 else out

    def loss_fn(self, data):
        return F.l1_loss(self.forward({"data": data}), data.y)

    def predict(self, data):
        return self.forward({"data": data})

    def get_targets(self, data):
        return data.y

    def set_elements_mlp(self, elements_mlp):
        if self.model_name == "schnet":
            self.model.embedding = elements_mlp
        elif self.model_name in ("dimenet", "dimenetplusplus"):
            self.model.emb.emb = elements_mlp

    def get_embedding_dim(self, all_models_params):
        return all_models_params[self.model_name]["hidden_channels"]

    def process_model_params(self, dataset_statistics):
        pass


class _ElementsBase(nn.Module):
    def _validate_z(self, z: torch.Tensor) -> torch.Tensor:
        z_long = z.long()
        if torch.any(z_long < 1) or torch.any(z_long > self.feat.shape[0]):
            raise ValueError(
                f"Atomic number out of range [1, {self.feat.shape[0]}]: "
                f"min={int(z_long.min())}, max={int(z_long.max())}"
            )
        return z_long


class ElementsMLP(_ElementsBase):
    def __init__(self, hidden_dim: int, output_dim: int, feat: torch.Tensor, num_layers: int):
        super().__init__()
        self.register_buffer("feat", feat.float())
        input_dim = feat.shape[1]

        layers: list[nn.Module] = []
        if num_layers == 1:
            layers.append(nn.Linear(input_dim, output_dim))
        else:
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.ReLU())
            for _ in range(num_layers - 2):
                layers.append(nn.Linear(hidden_dim, hidden_dim))
                layers.append(nn.ReLU())
            layers.append(nn.Linear(hidden_dim, output_dim))
        self.mlp = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        z_long = self._validate_z(z)
        return self.mlp(self.feat)[z_long - 1]


class ElementsGELUMLP(_ElementsBase):
    """GELU + LayerNorm MLP over elemental features (renamed from misleading `ElementsGLUMLP`)."""

    def __init__(self, hidden_dim: int, output_dim: int, feat: torch.Tensor, num_layers: int):
        super().__init__()
        self.register_buffer("feat", feat.float())
        input_dim = feat.shape[1]

        layers: list[nn.Module] = []
        if num_layers == 1:
            layers.append(nn.Linear(input_dim, output_dim))
        else:
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.GELU())
            layers.append(nn.LayerNorm(hidden_dim))
            for _ in range(num_layers - 2):
                layers.append(nn.Linear(hidden_dim, hidden_dim))
                layers.append(nn.GELU())
                layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.Linear(hidden_dim, output_dim))
        self.mlp = nn.Sequential(*layers)
        self.final_layer_norm = nn.LayerNorm(output_dim)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        z_long = self._validate_z(z)
        return self.final_layer_norm(self.mlp(self.feat))[z_long - 1]


# Backwards-compatible alias for legacy code.
ElementsGLUMLP = ElementsGELUMLP


class ElementsSwiGLUMLP(_ElementsBase):
    def __init__(self, hidden_dim: int, output_dim: int, feat: torch.Tensor, num_layers: int):
        super().__init__()
        self.register_buffer("feat", feat.float())
        input_dim = feat.shape[1]

        layers: list[nn.Module] = []
        if num_layers == 1:
            layers.append(SwiGLU(input_dim, output_dim))
        else:
            layers.append(SwiGLU(input_dim, hidden_dim))
            for _ in range(num_layers - 2):
                layers.append(SwiGLU(hidden_dim, hidden_dim))
                layers.append(nn.LayerNorm(hidden_dim))
            layers.append(SwiGLU(hidden_dim, output_dim))
        self.mlp = nn.Sequential(*layers)
        self.final_layer_norm = nn.LayerNorm(output_dim)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        z_long = self._validate_z(z)
        return self.final_layer_norm(self.mlp(self.feat))[z_long - 1]


class SwiGLU(nn.Module):
    def __init__(self, input_dim: int, output_dim: int) -> None:
        super().__init__()
        self.lin1 = nn.Linear(input_dim, output_dim, bias=False)
        self.lin2 = nn.Linear(input_dim, output_dim, bias=False)
        self.lin3 = nn.Linear(output_dim, output_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin3(F.silu(self.lin1(x)) * self.lin2(x))
