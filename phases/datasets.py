"""Dataset loaders for citation benchmarks and one social attributed graph."""

from __future__ import annotations

from typing import List, Tuple

import torch
from torch_geometric.datasets import Planetoid
from torch_geometric.datasets.facebook import FacebookPagePage
from torch_geometric.transforms import NormalizeFeatures, RandomNodeSplit

from config import DATA_ROOT, DATASET_NAME, GNN_EPOCHS


# --- Human-readable labels (for prompts & reports) ----------------------------

_CORA_CLASSES = [
    "Case_Based",
    "Genetic_Algorithms",
    "Neural_Networks",
    "Probabilistic_Methods",
    "Reinforcement_Learning",
    "Rule_Learning",
    "Theory",
]

_CITE_CLASSES = [
    "Agents",
    "Artificial_Intelligence",
    "Database",
    "Information_Retrieval",
    "Machine_Learning",
    "Human_Computer_Interaction",
]

_PUBMED_CLASSES = [
    "Diabetes_Mellitus_Experimental",
    "Diabetes_Mellitus_Type_1",
    "Diabetes_Mellitus_Type_2",
]

_FACEBOOK_CLASSES = [
    "Company",
    "Government",
    "Nonprofit",
    "TVShow",
]


def _planetoid_slug(name: str) -> str:
    return {"Cora": "Cora", "CiteSeer": "CiteSeer", "PubMed": "PubMed"}[name]


def load_graph_dataset(
    name: str | None = None,
) -> Tuple[object, "torch_geometric.data.Data", List[str], int]:
    """
    Returns (dataset, data, class_names, gnn_epochs_hint).

    * Planetoid graphs: NormalizeFeatures + built-in masks.
    * FacebookPagePage: RandomNodeSplit; large — caller may shorten GNN epochs.
    """
    name = (name or DATASET_NAME).strip()
    n = name.lower()

    if n in ("cora", "citeseer", "pubmed"):
        canon = {"cora": "Cora", "citeseer": "CiteSeer", "pubmed": "PubMed"}[n]
        root = f"{DATA_ROOT}/{_planetoid_slug(canon)}"
        ds = Planetoid(root=root, name=canon, transform=NormalizeFeatures())
        data = ds[0]
        if canon == "Cora":
            cnames = _CORA_CLASSES
        elif canon == "CiteSeer":
            cnames = _CITE_CLASSES
        else:
            cnames = _PUBMED_CLASSES
        epochs = GNN_EPOCHS
        nc = ds.num_classes
        return ds, data, cnames[:nc], epochs

    if n in ("facebookpagepage", "facebook", "facebook_page_page"):
        root = f"{DATA_ROOT}/FacebookPagePage"
        ds = FacebookPagePage(root=root)
        data = ds[0]
        split = RandomNodeSplit(num_val=0.10, num_test=0.20)
        data = split(data)
        nc = int(data.y.max().item()) + 1
        cnames = _FACEBOOK_CLASSES[:nc]
        if len(cnames) < nc:
            cnames = cnames + [f"Facebook_class_{i}" for i in range(len(cnames), nc)]
        # Large graph — default env epoch count can be heavy; hint lower.
        epochs = min(GNN_EPOCHS, 80)
        return ds, data, cnames, epochs

    raise ValueError(
        f"Unknown dataset {name!r}. Use Cora, CiteSeer, PubMed, or FacebookPagePage."
    )


def checkpoint_slug(dataset_name: str | None = None) -> str:
    name = (dataset_name or DATASET_NAME).strip().lower()
    if name in ("facebookpagepage", "facebook", "facebook_page_page"):
        return "facebook_pp"
    return name.replace(" ", "_")
