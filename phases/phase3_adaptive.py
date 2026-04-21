# ============================================================
# Phase 3: Adaptive Node Selection
# Depends on: Phase 1 (gcn_model, data), Phase 2 (extractor,
#             SubgraphInfo)
# ============================================================

import torch
import torch.nn.functional as F
import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional, TYPE_CHECKING
from collections import Counter
from phase1_gnn import gcn_model, data, dataset, NUM_CLASSES
from phase2_subgraph import extractor, test_nodes

if TYPE_CHECKING:
    from phase2_subgraph import SubgraphInfo

# ── Guards: reload if running fresh ─────────────────────────
try:
    _ = extractor
except NameError:
    raise RuntimeError("Run Phase 1 and Phase 2 first, or reload "
                       "data + extractor from disk.")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# 3.1  NodeScore — one record per candidate node
# ============================================================

@dataclass
class NodeScore:
    """Importance score for a single node in a subgraph."""
    global_id       : int
    hop_dist        : int
    structural_score: float = 0.0
    embedding_score : float = 0.0
    label_score     : float = 0.0
    combined_score  : float = 0.0
    is_selected     : bool  = False

    def __repr__(self):
        return (f"NodeScore(id={self.global_id}, hop={self.hop_dist}, "
                f"combined={self.combined_score:.3f}, "
                f"selected={self.is_selected})")


# ============================================================
# 3.2  Scoring strategies
# ============================================================

class StructuralScorer:
    """
    Score = degree_norm * hop_decay

    Intuition: high-degree nodes carry more graph signal;
    closer nodes (lower hop) are more relevant to the target.
    """

    def __init__(self, hop_decay: float = 0.5):
        self.hop_decay = hop_decay   # score multiplied by decay^hop

    def score(self,
              info: "SubgraphInfo",
              full_data) -> Dict[int, float]:
        """
        Returns {global_node_id: structural_score}.
        Target node itself gets score 1.0 as anchor.
        """
        scores = {}
        # degree of each node in the FULL graph
        edge_src = full_data.edge_index[0]
        degree   = torch.bincount(edge_src,
                                  minlength=full_data.num_nodes).float()
        max_deg  = degree.max().item()

        for global_id, hop in info.hop_dist.items():
            if hop == 0:                          # target itself
                scores[global_id] = 1.0
                continue
            deg_norm = (degree[global_id].item() / max_deg)
            decay    = self.hop_decay ** hop
            scores[global_id] = deg_norm * decay

        return scores


# ─────────────────────────────────────────────────────────────

class EmbeddingScorer:
    """
    Score = cosine_similarity(node_embedding, target_embedding)
    using the GNN's penultimate-layer representations.

    Nodes whose learned representations are close to the target
    in embedding space tend to share the same label.
    """

    def __init__(self, gnn_model, device):
        self.model  = gnn_model
        self.device = device
        self._embeddings: Optional[torch.Tensor] = None

    def _get_all_embeddings(self, full_data) -> torch.Tensor:
        """Run GNN forward pass (layer 1 only) to get embeddings."""
        if self._embeddings is not None:
            return self._embeddings

        self.model.eval()
        with torch.no_grad():
            x   = full_data.x.to(self.device)
            ei  = full_data.edge_index.to(self.device)
            # Extract after first conv layer + relu
            emb = self.model.conv1(x, ei)
            emb = F.relu(emb)
        self._embeddings = emb.cpu()
        return self._embeddings

    def score(self,
              info: "SubgraphInfo",
              full_data) -> Dict[int, float]:
        embeddings   = self._get_all_embeddings(full_data)
        target_id    = info.target_node
        target_emb   = embeddings[target_id].unsqueeze(0)  # [1, H]

        scores = {}
        for global_id, hop in info.hop_dist.items():
            if hop == 0:
                scores[global_id] = 1.0
                continue
            node_emb = embeddings[global_id].unsqueeze(0)   # [1, H]
            sim = F.cosine_similarity(target_emb, node_emb).item()
            # Shift from [-1,1] → [0,1]
            scores[global_id] = (sim + 1.0) / 2.0

        return scores


# ─────────────────────────────────────────────────────────────

class LabelSignalScorer:
    """
    Score based on how much a neighbor's label (when known)
    informs the target's classification.

    For labeled neighbors : high score if label matches
                            target's predicted label.
    For unlabeled nodes   : score based on their neighbors'
                            label entropy (lower entropy = more
                            decisive signal).
    """

    def __init__(self, num_classes: int):
        self.num_classes = num_classes

    def score(self,
              info      : "SubgraphInfo",
              full_data ,
              pred_label: int) -> Dict[int, float]:
        """
        pred_label : predicted class for the target node
                     (use GNN's prediction as a proxy)
        """
        scores = {}
        train_mask = full_data.train_mask
        val_mask   = full_data.val_mask

        for global_id, hop in info.hop_dist.items():
            if hop == 0:
                scores[global_id] = 1.0
                continue

            known = (train_mask[global_id] or val_mask[global_id]).item()
            if known:
                # Direct label agreement with predicted class
                true_label = full_data.y[global_id].item()
                scores[global_id] = 1.0 if true_label == pred_label \
                                    else 0.3
            else:
                # Entropy of known labels in this node's 1-hop
                nb_mask = (full_data.edge_index[0] == global_id)
                nb_ids  = full_data.edge_index[1][nb_mask]
                known_nb_labels = [
                    full_data.y[n].item()
                    for n in nb_ids.tolist()
                    if (train_mask[n] or val_mask[n]).item()
                ]
                if not known_nb_labels:
                    scores[global_id] = 0.1
                    continue
                counts = Counter(known_nb_labels)
                probs  = np.array(list(counts.values()), dtype=float)
                probs /= probs.sum()
                entropy = -np.sum(probs * np.log(probs + 1e-9))
                # Low entropy → decisive signal → high score
                max_entropy = np.log(self.num_classes)
                scores[global_id] = 1.0 - (entropy / max_entropy)

        return scores


# ============================================================
# 3.3  AdaptiveNodeSelector — combines all three scorers
# ============================================================

class AdaptiveNodeSelector:
    """
    Scores every node in a SubgraphInfo using three strategies,
    combines them with configurable weights, and returns the
    top-k most decisive nodes.

    Parameters
    ----------
    gnn_model    : trained GCN (Phase 1)
    full_data    : the complete Cora Data object
    num_classes  : number of label classes
    w_structural : weight for structural scorer   (default 0.3)
    w_embedding  : weight for embedding scorer    (default 0.4)
    w_label      : weight for label signal scorer (default 0.3)
    device       : torch device
    """

    def __init__(self,
                 gnn_model,
                 full_data,
                 num_classes  : int,
                 w_structural : float = 0.3,
                 w_embedding  : float = 0.4,
                 w_label      : float = 0.3,
                 device       = torch.device("cpu")):

        assert abs(w_structural + w_embedding + w_label - 1.0) < 1e-6, \
            "Scorer weights must sum to 1.0"

        self.full_data    = full_data
        self.w_structural = w_structural
        self.w_embedding  = w_embedding
        self.w_label      = w_label

        self.struct_scorer = StructuralScorer(hop_decay=0.5)
        self.embed_scorer  = EmbeddingScorer(gnn_model, device)
        self.label_scorer  = LabelSignalScorer(num_classes)

        # Pre-compute GNN prediction for every node (used by label scorer)
        self._gnn_preds = self._precompute_gnn_preds(gnn_model,
                                                      full_data,
                                                      device)

    # ----------------------------------------------------------
    @staticmethod
    @torch.no_grad()
    def _precompute_gnn_preds(model, full_data, device) -> torch.Tensor:
        model.eval()
        out  = model(full_data.x.to(device),
                     full_data.edge_index.to(device))
        return out.argmax(dim=1).cpu()

    # ----------------------------------------------------------
    def select(self,
               info    : "SubgraphInfo",
               top_k   : int = 10,
               min_score: float = 0.0) -> List[NodeScore]:
        """
        Score all nodes in `info`, rank them, return top_k.

        Parameters
        ----------
        info      : SubgraphInfo from Phase 2
        top_k     : max nodes to keep (target always included)
        min_score : minimum combined score threshold

        Returns
        -------
        List[NodeScore] sorted descending by combined_score.
        Target node is always first.
        """
        pred_label = self._gnn_preds[info.target_node].item()

        # Run all three scorers
        s_scores = self.struct_scorer.score(info, self.full_data)
        e_scores = self.embed_scorer.score(info, self.full_data)
        l_scores = self.label_scorer.score(info, self.full_data,
                                            pred_label)
        
        def normalize(scores):
            vals = np.array(list(scores.values()))
            min_v, max_v = vals.min(), vals.max()
            return {k: (v - min_v) / (max_v - min_v + 1e-9)
                    for k, v in scores.items()}

        s_scores = normalize(s_scores)
        e_scores = normalize(e_scores)
        l_scores = normalize(l_scores)

        # Build NodeScore objects
        node_scores: List[NodeScore] = []
        for global_id, hop in info.hop_dist.items():
            ns = NodeScore(
                global_id        = global_id,
                hop_dist         = hop,
                structural_score = s_scores.get(global_id, 0.0),
                embedding_score  = e_scores.get(global_id, 0.0),
                label_score      = l_scores.get(global_id, 0.0),
            )
            ns.combined_score = (
                self.w_structural * ns.structural_score +
                self.w_embedding  * ns.embedding_score  +
                self.w_label      * ns.label_score
            )
            node_scores.append(ns)

        # Sort descending
        node_scores.sort(key=lambda ns: ns.combined_score, reverse=True)

        # Target always kept; filter rest by min_score then top_k
        target_ns = next(ns for ns in node_scores if ns.hop_dist == 0)

        one_hop = [ns for ns in node_scores if ns.hop_dist == 1]

        others = [ns for ns in node_scores
                if ns.hop_dist > 1 and ns.combined_score >= min_score]

        # Combine and remove duplicates
        combined = one_hop + others

        # Remove duplicates by global_id
        seen = set()
        unique_nodes = []
        for ns in combined:
            if ns.global_id not in seen:
                unique_nodes.append(ns)
                seen.add(ns.global_id)

        selected = [target_ns] + unique_nodes[:top_k - 1]
        for ns in selected:
            ns.is_selected = True

        return selected

    # ----------------------------------------------------------
    def select_with_stats(self,
                          info  : "SubgraphInfo",
                          top_k : int = 10) -> Tuple[List[NodeScore],
                                                      Dict]:
        """Like select() but also returns per-hop selection stats."""
        selected = self.select(info, top_k=top_k)

        all_scores = self.select(info, top_k=len(info.hop_dist))
        stats = {
            "total_nodes"    : info.num_nodes,
            "selected_nodes" : len(selected),
            "reduction_pct"  : (1 - len(selected)/info.num_nodes)*100,
            "per_hop"        : {}
        }
        for h in range(info.k + 1):
            all_h = [ns for ns in all_scores if ns.hop_dist == h]
            sel_h = [ns for ns in selected   if ns.hop_dist == h]
            stats["per_hop"][h] = {
                "total"   : len(all_h),
                "selected": len(sel_h),
                "avg_score": np.mean([ns.combined_score
                                      for ns in all_h]) if all_h else 0
            }
        return selected, stats

def build_reduced_subgraph(info, selected_nodes):
    """
    Builds a reduced subgraph from selected NodeScore objects.
    Returns:
        new_node_ids, new_edge_index
    """
    selected_ids = torch.tensor(
        [ns.global_id for ns in selected_nodes]
    )

    # Mask nodes
    node_mask = torch.isin(info.node_ids, selected_ids)
    new_node_ids = info.node_ids[node_mask]

    # Map global -> local indices
    id_map = {nid.item(): i for i, nid in enumerate(new_node_ids)}

    # Filter edges
    new_edges = []
    for i in range(info.edge_index.shape[1]):
        u = info.node_ids[info.edge_index[0, i]].item()
        v = info.node_ids[info.edge_index[1, i]].item()

        if u in id_map and v in id_map:
            new_edges.append([id_map[u], id_map[v]])

    if new_edges:
        new_edge_index = torch.tensor(new_edges).t().contiguous()
    else:
        new_edge_index = torch.empty((2, 0), dtype=torch.long)

    return new_node_ids, new_edge_index

# ============================================================
# 3.4  Instantiate & run
# ============================================================

selector = AdaptiveNodeSelector(
    gnn_model   = gcn_model,
    full_data   = data,
    num_classes = NUM_CLASSES,
    w_structural= 0.3,
    w_embedding = 0.4,
    w_label     = 0.3,
    device      = DEVICE,
)

def run_phase3(verbose: bool = True):
    """Run phase-3 demo and quality-check only when explicitly requested."""
    demo_node = test_nodes[0]
    info_2hop = extractor.extract(demo_node, k=2)

    if verbose:
        print(f"Demo node: {demo_node}  True label: {data.y[demo_node].item()}")
        print(f"Full 2-hop subgraph has {info_2hop.num_nodes} nodes\n")

    selected, stats = selector.select_with_stats(info_2hop, top_k=8)
    torch.save(selected, "adaptive_nodes.pt")

    if verbose:
        print(
            f"After adaptive selection: {stats['selected_nodes']} nodes kept "
            f"({stats['reduction_pct']:.1f}% reduction)\n"
        )
        print(f"{'Node':>6}  {'Hop':>3}  {'Struct':>6}  {'Embed':>6}  {'Label':>6}  {'Combined':>8}")
        print("-" * 48)
        for ns in selected:
            marker = " <-- TARGET" if ns.hop_dist == 0 else ""
            print(
                f"{ns.global_id:>6}  {ns.hop_dist:>3}  "
                f"{ns.structural_score:>6.3f}  {ns.embedding_score:>6.3f}  "
                f"{ns.label_score:>6.3f}  {ns.combined_score:>8.3f}{marker}"
            )

        print("\nPer-hop selection breakdown:")
        for h, hstats in stats["per_hop"].items():
            print(
                f"  hop {h}: {hstats['selected']}/{hstats['total']} kept  "
                f"avg_score={hstats['avg_score']:.3f}"
            )

    sample_nodes = data.test_mask.nonzero(as_tuple=True)[0][:100].tolist()
    high_agree = []
    low_agree = []
    for node in sample_nodes:
        info = extractor.extract(node, k=2)
        all_ns = selector.select(info, top_k=len(info.hop_dist))
        true_lbl = data.y[node].item()

        neighbors = [ns for ns in all_ns if ns.hop_dist > 0]
        if len(neighbors) < 4:
            continue

        mid = len(neighbors) // 2
        top_half = neighbors[:mid]
        bot_half = neighbors[mid:]
        high_agree.append(np.mean([data.y[ns.global_id].item() == true_lbl for ns in top_half]))
        low_agree.append(np.mean([data.y[ns.global_id].item() == true_lbl for ns in bot_half]))

    metrics = {
        "top_agreement": float(np.mean(high_agree)) if high_agree else 0.0,
        "bottom_agreement": float(np.mean(low_agree)) if low_agree else 0.0,
        "lift_pct": (
            float((np.mean(high_agree) / np.mean(low_agree) - 1) * 100)
            if high_agree and low_agree and np.mean(low_agree) > 0
            else 0.0
        ),
    }

    if verbose:
        print("\n" + "=" * 50)
        print("Batch quality check: do higher-scored nodes share")
        print("the target's label more often?")
        print("=" * 50)
        print(f"\n  Top-scored neighbors label agreement : {metrics['top_agreement']:.3f}")
        print(f"  Bottom-scored neighbors label agreement: {metrics['bottom_agreement']:.3f}")
        print(f"\n  Lift from adaptive selection: {metrics['lift_pct']:.1f}%")
        print("\nPhase 3 complete. `selector` ready for Phase 4.")

    return selector, selected, stats, metrics

# Optional: trained depth/width policies (run `python spider_rl.py` after phases 1–2)
try:
    import spider_rl as _srl

    spider_rl_extract_fn = _srl.load_spider_policy(data, DEVICE, extractor)
except Exception:
    spider_rl_extract_fn = None

if spider_rl_extract_fn is None:
    pass


if __name__ == "__main__":
    run_phase3(verbose=True)
    if spider_rl_extract_fn is None:
        print("\nSpider RL: no policy checkpoint yet — "
              "`cd phases && python spider_rl.py` after GCN training.")