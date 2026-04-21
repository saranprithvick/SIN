# ============================================================
# Phase 1: GNN baselines (PyTorch Geometric)
# Datasets: Cora, CiteSeer, PubMed (Planetoid) or FacebookPagePage
# ============================================================

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch_geometric.nn import GATConv, GCNConv, SAGEConv
from sklearn.metrics import f1_score

from config import DATASET_NAME, SKIP_GNN_TRAIN
from datasets import checkpoint_slug, load_graph_dataset

# --- paths (always relative to this file so imports work from repo root) ---
_PHASE_DIR = Path(__file__).resolve().parent

torch.manual_seed(42)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

dataset, data, CLASS_NAMES, _GNN_EPOCHS_HINT = load_graph_dataset()
NUM_CLASSES = len(CLASS_NAMES)
data = data.to(DEVICE)

print(f"Using device: {DEVICE}")
print(f"\nDataset: {DATASET_NAME}  ({data.num_nodes} nodes, "
      f"{data.num_edges} edges, {data.num_node_features} features, "
      f"{NUM_CLASSES} classes)")
print(f"  Train / val / test: {int(data.train_mask.sum())} / "
      f"{int(data.val_mask.sum())} / {int(data.test_mask.sum())}")

SLUG = checkpoint_slug()


class GCN(torch.nn.Module):
    """2-layer Graph Convolutional Network."""

    def __init__(self, in_channels, hidden_channels, out_channels, dropout=0.5):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, out_channels)
        self.dropout = dropout

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        return x


class GAT(torch.nn.Module):
    """2-layer Graph Attention Network."""

    def __init__(
        self,
        in_channels,
        hidden_channels,
        out_channels,
        heads=8,
        dropout=0.6,
    ):
        super().__init__()
        self.conv1 = GATConv(in_channels, hidden_channels, heads=heads, dropout=dropout)
        self.conv2 = GATConv(
            hidden_channels * heads,
            out_channels,
            heads=1,
            concat=False,
            dropout=dropout,
        )
        self.dropout = dropout

    def forward(self, x, edge_index):
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.elu(self.conv1(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        return x


class GraphSAGE(torch.nn.Module):
    """2-layer GraphSAGE."""

    def __init__(self, in_channels, hidden_channels, out_channels, dropout=0.5):
        super().__init__()
        self.conv1 = SAGEConv(in_channels, hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, out_channels)
        self.dropout = dropout

    def forward(self, x, edge_index, return_embeddings=False):
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        if return_embeddings:
            return x
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        return x


def train_epoch(model, optimizer):
    model.train()
    optimizer.zero_grad()
    out = model(data.x, data.edge_index)
    loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])
    loss.backward()
    optimizer.step()
    return loss.item()


@torch.no_grad()
def get_predictions(model):
    model.eval()
    out = model(data.x, data.edge_index)
    return out.argmax(dim=1)


@torch.no_grad()
def evaluate(model):
    model.eval()
    out = model(data.x, data.edge_index)
    pred = out.argmax(dim=1)
    results = {}
    f1_results = {}
    for split, mask in (
        ("train", data.train_mask),
        ("val", data.val_mask),
        ("test", data.test_mask),
    ):
        y_true = data.y[mask].cpu()
        y_pred = pred[mask].cpu()
        acc = (y_pred == y_true).sum().item() / mask.sum().item()
        f1 = f1_score(y_true, y_pred, average="macro")
        results[split] = acc
        f1_results[split] = f1
    return results, f1_results


def run_model(model_class, model_kwargs, epochs=200, lr=0.01, wd=5e-4):
    ckpt_path = _PHASE_DIR / f"{model_class.__name__.lower()}_{SLUG}.pt"
    model = model_class(**model_kwargs).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)

    do_train = True
    if SKIP_GNN_TRAIN and ckpt_path.is_file():
        print(f"  Loading {ckpt_path.name} (SKIP_GNN_TRAIN=1)")
        model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
        do_train = False

    best_val, best_test = 0.0, 0.0
    if do_train:
        for epoch in range(1, epochs + 1):
            loss = train_epoch(model, optimizer)
            accs, _ = evaluate(model)
            if accs["val"] > best_val:
                best_val = accs["val"]
                best_test = accs["test"]
            if epoch % 50 == 0:
                print(
                    f"  Epoch {epoch:3d}  loss={loss:.4f}  "
                    f"val={accs['val']:.4f}  test={accs['test']:.4f}"
                )
        torch.save(model.state_dict(), ckpt_path)
        print(f"  Saved {ckpt_path.name}")
    else:
        accs, _ = evaluate(model)
        best_val, best_test = accs["val"], accs["test"]

    return best_val, best_test, model


common = dict(
    in_channels=data.num_node_features,
    hidden_channels=64,
    out_channels=NUM_CLASSES,
)

results = {}

print("\n--- GCN ---")
bv, bt, gcn_model = run_model(GCN, common, epochs=_GNN_EPOCHS_HINT)
results["GCN"] = bt
print(f"  Best val={bv:.4f}  Best test={bt:.4f}")

predictions = get_predictions(gcn_model)
torch.save(predictions, _PHASE_DIR / f"gcn_predictions_{SLUG}.pt")

print("\n--- GraphSAGE ---")
bv, bt, sage_model = run_model(GraphSAGE, common, epochs=_GNN_EPOCHS_HINT)
results["GraphSAGE"] = bt
print(f"  Best val={bv:.4f}  Best test={bt:.4f}")

print("\n--- GAT ---")
gat_kwargs = dict(
    in_channels=data.num_node_features,
    hidden_channels=8,
    out_channels=NUM_CLASSES,
)
bv, bt, gat_model = run_model(GAT, gat_kwargs, epochs=_GNN_EPOCHS_HINT, lr=0.005)
results["GAT"] = bt
print(f"  Best val={bv:.4f}  Best test={bt:.4f}")

print("\n" + "=" * 40)
print(f"Phase 1 Results — {DATASET_NAME} test accuracy")
print("=" * 40)
for name, acc in results.items():
    bar = "█" * max(1, min(40, int(acc * 40)))
    print(f"  {name:<12} {acc:.4f}  {bar}")
print("=" * 40)

# Backwards compatibility for prompts / older phase files
CORA_CLASSES = CLASS_NAMES


def run_phase1():
    """Returns trained GCN, PyG data object, HF dataset wrapper, metric dict."""
    return gcn_model, data, dataset, results


if __name__ == "__main__":
    print(run_phase1())
