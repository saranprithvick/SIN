# ============================================================
# Phase 2: Fixed-Hop Subgraph Extraction
# Depends on: Phase 1 (data object must be in memory)
# ============================================================

import torch
import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union

from torch_geometric.utils import k_hop_subgraph

from config import DATASET_NAME

# ── If running fresh (no Phase 1 in memory), reload graph ────
if "data" not in globals():
    from datasets import load_graph_dataset

    dataset, data, *_ = load_graph_dataset()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = data.to(dev)

# ============================================================
# 2.1  SubgraphInfo dataclass — carries everything downstream
# ============================================================

@dataclass
class SubgraphInfo:
    """All extracted info for one target node's k-hop subgraph."""
    target_node   : int
    k             : int

    # node indices in the ORIGINAL graph
    node_ids      : torch.Tensor       # shape [N_sub]

    # local edge index (0-indexed within subgraph)
    edge_index    : torch.Tensor       # shape [2, E_sub]

    # node features (rows match node_ids order)
    x             : torch.Tensor       # shape [N_sub, F]

    # ground-truth labels for all nodes in subgraph
    y             : torch.Tensor       # shape [N_sub]

    # hop distance from target (0 = target itself)
    hop_dist      : Dict[int, int]     # {global_node_id: hop}

    # mask pointing to the target inside node_ids
    target_mask   : torch.Tensor       # shape [N_sub], bool

    @property
    def num_nodes(self) -> int:
        return self.node_ids.shape[0]

    @property
    def num_edges(self) -> int:
        return self.edge_index.shape[1]

    @property
    def target_local_idx(self) -> int:
        """Local index of the target node within this subgraph."""
        return self.target_mask.nonzero(as_tuple=True)[0].item()

    def nodes_at_hop(self, h: int) -> List[int]:
        """Return global node IDs at exactly hop distance h."""
        return [nid for nid, dist in self.hop_dist.items() if dist == h]

    def __repr__(self) -> str:
        return (f"SubgraphInfo(target={self.target_node}, k={self.k}, "
                f"nodes={self.num_nodes}, edges={self.num_edges})")


# ============================================================
# 2.2  SubgraphExtractor
# ============================================================

class SubgraphExtractor:
    """
    Extracts fixed k-hop ego-graphs around target nodes.

    Parameters
    ----------
    data       : PyG Data object (full graph)
    max_k      : Maximum hop depth to allow (safety cap)
    cache      : Whether to cache extracted subgraphs
    """

    def __init__(self, data, max_k: int = 5, cache: bool = True):
        self.data = data
        self.max_k = max_k
        self._cache: Dict[Union[Tuple[int, int], Tuple], SubgraphInfo] = {}
        self.use_cache = cache
        self._adj: Optional[List[List[int]]] = None
        self._degree: Optional[torch.Tensor] = None

    # ----------------------------------------------------------
    def extract(self, target_node: int, k: int) -> SubgraphInfo:
        """
        Extract the k-hop subgraph around `target_node`.

        Returns a SubgraphInfo with local edge_index,
        features, labels, and per-node hop distances.
        """
        k = min(k, self.max_k)
        cache_key = (target_node, k)

        if self.use_cache and cache_key in self._cache:
            return self._cache[cache_key]

        # --- PyG k_hop_subgraph ---
        # node_ids : global IDs of all nodes in subgraph
        # edge_idx : local edge index (within subgraph)
        # mapping  : position of target_node in node_ids
        # edge_mask: which edges of original graph are included
        node_ids, edge_idx, mapping, _ = k_hop_subgraph(
            node_idx   = target_node,
            num_hops   = k,
            edge_index = self.data.edge_index,
            relabel_nodes = True,          # re-index to [0, N_sub)
            num_nodes  = self.data.num_nodes,
        )

        # --- hop distances via BFS on local edge_index --------
        hop_dist = self._bfs_hop_distances(
            local_target_idx = mapping.item(),
            edge_index       = edge_idx,
            num_nodes        = node_ids.shape[0],
        )
        # map local index -> global node id
        global_hop_dist = {
            node_ids[local_i].item(): dist
            for local_i, dist in hop_dist.items()
        }

        # --- target mask -------------------------------------
        target_mask = torch.zeros(node_ids.shape[0], dtype=torch.bool)
        target_mask[mapping.item()] = True

        info = SubgraphInfo(
            target_node = target_node,
            k           = k,
            node_ids    = node_ids,
            edge_index  = edge_idx,
            x           = self.data.x[node_ids],
            y           = self.data.y[node_ids],
            hop_dist    = global_hop_dist,
            target_mask = target_mask,
        )

        if self.use_cache:
            self._cache[cache_key] = info
        return info

    # ----------------------------------------------------------
    def _ensure_adj_degree(self) -> None:
        if self._adj is not None:
            return
        n = self.data.num_nodes
        ei = self.data.edge_index.cpu()
        adj: List[List[int]] = [[] for _ in range(n)]
        for i in range(ei.shape[1]):
            u, v = ei[0, i].item(), ei[1, i].item()
            adj[u].append(v)
            adj[v].append(u)
        deg = torch.bincount(ei[0], minlength=n) + torch.bincount(
            ei[1], minlength=n
        )
        self._adj = adj
        self._degree = deg.float()

    # ----------------------------------------------------------
    def extract_spider_bfs(
        self, target_node: int, depth: int, width_cap: int
    ) -> SubgraphInfo:
        """
        Bounded BFS subgraph for Spider **depth** (layers) and **width**
        (max neighbors admitted per expansion). Mirrors the mid-sem idea of
        adaptive neighborhood growth on social / attributed graphs.
        """
        depth = min(max(1, depth), self.max_k)
        width_cap = max(1, width_cap)
        cache_key = ("spider_bfs", target_node, depth, width_cap)
        if self.use_cache and cache_key in self._cache:
            return self._cache[cache_key]

        self._ensure_adj_degree()
        visited_order: List[int] = []
        hop_dist: Dict[int, int] = {}
        seen: set = set()

        def add_nodes(nodes: List[int], hop: int) -> None:
            for v in nodes:
                if v not in seen:
                    seen.add(v)
                    visited_order.append(v)
                    hop_dist[v] = hop

        add_nodes([target_node], 0)
        frontier = [target_node]
        assert self._degree is not None and self._adj is not None
        for h in range(1, depth + 1):
            cand: List[int] = []
            for u in frontier:
                for v in self._adj[u]:
                    if v not in seen:
                        cand.append(v)
            uniq = list(dict.fromkeys(cand))
            uniq.sort(key=lambda v: self._degree[v].item(), reverse=True)
            chosen = uniq[:width_cap]
            if not chosen:
                break
            add_nodes(chosen, h)
            frontier = chosen

        dev = self.data.x.device
        node_ids = torch.tensor(visited_order, dtype=torch.long, device=dev)
        idx_map = {nid: i for i, nid in enumerate(visited_order)}
        ei_cpu = self.data.edge_index.cpu()
        edges: List[List[int]] = []
        for i in range(ei_cpu.shape[1]):
            u, v = ei_cpu[0, i].item(), ei_cpu[1, i].item()
            if u in seen and v in seen:
                edges.append([idx_map[u], idx_map[v]])
        if edges:
            edge_index = (
                torch.tensor(edges, dtype=torch.long, device=dev).t().contiguous()
            )
        else:
            edge_index = torch.empty((2, 0), dtype=torch.long, device=dev)

        target_mask = torch.zeros(len(visited_order), dtype=torch.bool, device=dev)
        target_mask[idx_map[target_node]] = True

        info = SubgraphInfo(
            target_node=target_node,
            k=depth,
            node_ids=node_ids,
            edge_index=edge_index,
            x=self.data.x[node_ids],
            y=self.data.y[node_ids],
            hop_dist=hop_dist,
            target_mask=target_mask,
        )
        if self.use_cache:
            self._cache[cache_key] = info
        return info

    # ----------------------------------------------------------
    @staticmethod
    def _bfs_hop_distances(local_target_idx: int,
                           edge_index: torch.Tensor,
                           num_nodes: int) -> Dict[int, int]:
        """BFS from local_target_idx to get hop dist for every node."""
        # Build adjacency list (undirected)
        adj: Dict[int, List[int]] = {i: [] for i in range(num_nodes)}
        src, dst = edge_index[0].tolist(), edge_index[1].tolist()
        for u, v in zip(src, dst):
            adj[u].append(v)
            adj[v].append(u)

        dist   = {local_target_idx: 0}
        queue  = [local_target_idx]
        while queue:
            node = queue.pop(0)
            for nb in adj[node]:
                if nb not in dist:
                    dist[nb] = dist[node] + 1
                    queue.append(nb)
        return dist

    # ----------------------------------------------------------
    def extract_batch(self,
                      node_list: List[int],
                      k: int) -> List[SubgraphInfo]:
        """Extract subgraphs for a list of target nodes."""
        return [self.extract(n, k) for n in node_list]

    def cache_size(self) -> int:
        return len(self._cache)


# ============================================================
# 2.3  Instantiate & smoke-test
# ============================================================

extractor = SubgraphExtractor(data, max_k=5, cache=True)

# Pick a few test nodes (first 5 from test mask)
test_nodes = data.test_mask.nonzero(as_tuple=True)[0][:5].tolist()


# ============================================================
# 2.4  Statistics across the full test set
# ============================================================

def run_phase2(verbose: bool = True):
    """Run phase-2 smoke tests and stats when explicitly requested."""
    if verbose:
        print(f"Testing on nodes: {test_nodes}\n")

    for k in [1, 2, 3]:
        if verbose:
            print(f"── k = {k} ──────────────────────────")
        for node in test_nodes[:3]:
            info = extractor.extract(node, k)
            if verbose:
                hop_counts = {}
                for dist in info.hop_dist.values():
                    hop_counts[dist] = hop_counts.get(dist, 0) + 1
                hop_str = "  ".join(
                    f"hop{h}={hop_counts.get(h, 0)}" for h in range(k + 1)
                )
                print(f"  node {node:4d}  {info}  [{hop_str}]")
        if verbose:
            print()

    test_node_list = data.test_mask.nonzero(as_tuple=True)[0].tolist()
    sizes = []
    degrees = []
    for node in test_node_list:
        info = extractor.extract(node, k=2)
        sizes.append(info.num_nodes)
        degrees.append(len(info.nodes_at_hop(1)))

    sizes = np.array(sizes)
    degrees = np.array(degrees)
    stats = {
        "mean_nodes": float(sizes.mean()),
        "median_nodes": float(np.median(sizes)),
        "max_nodes": int(sizes.max()),
        "min_nodes": int(sizes.min()),
        "mean_degree": float(degrees.mean()),
        "median_degree": float(np.median(degrees)),
        "max_degree": int(degrees.max()),
        "min_degree": int(degrees.min()),
        "cache_size": extractor.cache_size(),
    }

    if verbose:
        print("Subgraph size statistics over test set (k=2):")
        print(
            f"  Subgraph nodes — mean: {stats['mean_nodes']:.1f}  "
            f"median: {stats['median_nodes']:.0f}  "
            f"max: {stats['max_nodes']}  min: {stats['min_nodes']}"
        )
        print(
            f"  Target degree  — mean: {stats['mean_degree']:.1f}  "
            f"median: {stats['median_degree']:.0f}  "
            f"max: {stats['max_degree']}  min: {stats['min_degree']}"
        )
        print(f"\nCache size after test set: {stats['cache_size']} entries")

    node = test_nodes[0]
    info_1 = extractor.extract(node, k=1)
    info_2 = extractor.extract(node, k=2)
    info_3 = extractor.extract(node, k=3)
    if verbose:
        print(f"\nNode {node} — subgraph growth with k:")
        print(f"  k=1  nodes={info_1.num_nodes:3d}  edges={info_1.num_edges:4d}")
        print(f"  k=2  nodes={info_2.num_nodes:3d}  edges={info_2.num_edges:4d}")
        print(f"  k=3  nodes={info_3.num_nodes:3d}  edges={info_3.num_edges:4d}")
        print(f"\n  Target local idx in k=2 subgraph: {info_2.target_local_idx}")
        print(f"  Label of target node: {data.y[node].item()} (dataset: {DATASET_NAME})")
        print(f"  1-hop neighbors: {info_2.nodes_at_hop(1)[:6]} ...")
        print(f"  2-hop neighbors (first 6): {info_2.nodes_at_hop(2)[:6]} ...")
        print("\nPhase 2 complete. `extractor` and `SubgraphInfo` ready for Phase 3.")

    return extractor, test_nodes, stats


if __name__ == "__main__":
    run_phase2(verbose=True)