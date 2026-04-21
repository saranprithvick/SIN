"""
Spider-style **depth** and **width** agents trained with REINFORCE.

Two reward modes (see `config.py`):

1. **Default (GCN surrogate):**  
   R ≈ 1[GCN correct on induced subgraph] − λ·size_norm  
   Fast; no LLM.

2. **Full pipeline (`SPIDER_RL_FULL_PIPELINE=1`):** matches the 9-step story:  
   RL → subgraph → **decisive nodes** → **text** → **backend prediction** → R = accuracy − λ·size.  
   Backend is chosen with `SPIDER_RL_REWARD_BACKEND` (`fallback`, `hf`, `openai`).

Run after Phase 1–2 (full pipeline needs phases 1–4 import chain; run from `phases/`):

  cd phases && python spider_rl.py

Full pipeline example:

  SPIDER_RL_FULL_PIPELINE=1 SPIDER_RL_REWARD_BACKEND=fallback python spider_rl.py
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, Dict, Optional

import torch
import torch.nn as nn
from torch.distributions import Categorical

from config import (
    DEPTH_CHOICES,
    SPIDER_LAMBDA,
    SPIDER_RL_EPOCHS,
    SPIDER_RL_FULL_PIPELINE,
    SPIDER_RL_NODES_PER_EPOCH,
    SPIDER_RL_REWARD_BACKEND,
    SPIDER_RL_LOG_EVERY,
    WIDTH_CHOICES,
)
from datasets import checkpoint_slug

_PHASE_DIR = Path(__file__).resolve().parent
_POLICY_NAME = lambda: f"spider_policies_{checkpoint_slug()}.pt"


class SpiderPolicy(nn.Module):
    """Two coupled logits heads over discrete depth / width buckets."""

    def __init__(self, in_dim: int, hidden: int = 96):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.depth_logits = nn.Linear(hidden, len(DEPTH_CHOICES))
        self.width_logits = nn.Linear(hidden, len(WIDTH_CHOICES))

    def forward(self, x_center: torch.Tensor):
        h = self.backbone(x_center)
        return self.depth_logits(h), self.width_logits(h)


def subgraph_accuracy_reward(
    gcn_model: nn.Module,
    info,
    true_label: int,
    lambda_compact: float,
    size_norm_div: float,
) -> torch.Tensor:
    """Scalar reward on device (no grad through GCN — frozen baseline net)."""
    gcn_model.eval()
    device = info.x.device
    with torch.no_grad():
        logits = gcn_model(info.x, info.edge_index)
        pred = logits[info.target_local_idx].argmax().item()
        acc = 1.0 if pred == true_label else 0.0
        size_pen = info.num_nodes / max(size_norm_div, 1.0)
        r = acc - lambda_compact * size_pen
    return torch.tensor(r, dtype=torch.float32, device=device)


def train_spider_policies_main() -> Optional[SpiderPolicy]:
    """Import phases 1–2 (and 3–4 if full pipeline), train policies, save checkpoint."""
    import phase1_gnn as p1
    import phase2_subgraph as p2

    device = p1.DEVICE
    data = p1.data
    gcn = p1.gcn_model
    ext = p2.extractor

    size_ref = max(40.0, float(data.num_nodes) * 0.02)

    policy = SpiderPolicy(data.num_node_features).to(device)
    opt = torch.optim.Adam(policy.parameters(), lr=3e-3)
    baseline = torch.tensor(0.0, device=device)

    train_nodes = data.train_mask.nonzero(as_tuple=True)[0]

    ckpt_path = _PHASE_DIR / _POLICY_NAME()

    meta_extra: Dict = {"reward_mode": "gcn_surrogate"}
    reward_fn = None

    if SPIDER_RL_FULL_PIPELINE:
        import phase3_adaptive as p3
        import phase4_text as p4
        from phase5_llm import FallbackBackend, HuggingFaceBackend, OpenAIBackend

        bk = SPIDER_RL_REWARD_BACKEND
        if bk in ("fallback", "fb", ""):
            rb = FallbackBackend(data, p3.selector._gnn_preds)
        elif bk in ("hf", "huggingface", "hugging_face"):
            rb = HuggingFaceBackend()
        elif bk in ("openai", "oai", "gpt"):
            rb = OpenAIBackend()
        else:
            raise ValueError(
                f"Unknown SPIDER_RL_REWARD_BACKEND={bk!r} "
                "(use fallback, hf, or openai)"
            )

        selector = p3.selector
        encoder = p4.encoder
        parser = p4.parser
        top_k = 8

        def reward_fn(info, y_true: int) -> torch.Tensor:
            with torch.no_grad():
                selected = selector.select(info, top_k=top_k)
                comps = encoder.encode(info, selected, data)
                raw, _ = rb.predict(comps, selected)
            pred_idx = parser.parse(raw)
            if pred_idx is None:
                acc = 0.0
            else:
                acc = 1.0 if pred_idx == y_true else 0.0
            size_pen = info.num_nodes / max(size_ref, 1.0)
            r = acc - SPIDER_LAMBDA * size_pen
            return torch.tensor(r, dtype=torch.float32, device=device)

        meta_extra = {
            "reward_mode": "full_pipeline",
            "reward_backend": bk or "fallback",
        }
        print(
            f"\n--- Spider RL (full pipeline reward) → {ckpt_path.name} ---\n"
            f"    backend={bk or 'fallback'}"
        )
    else:
        print(f"\n--- Spider RL training (GCN surrogate reward) → {ckpt_path.name} ---")

    slow_backend = SPIDER_RL_FULL_PIPELINE and SPIDER_RL_REWARD_BACKEND in (
        "hf",
        "huggingface",
        "hugging_face",
        "openai",
        "oai",
        "gpt",
    )

    for epoch in range(1, SPIDER_RL_EPOCHS + 1):
        perm = train_nodes[torch.randperm(train_nodes.size(0))][
            : min(SPIDER_RL_NODES_PER_EPOCH, train_nodes.size(0))
        ]
        n_perm = len(perm)
        if slow_backend:
            print(
                f"\n  Epoch {epoch}/{SPIDER_RL_EPOCHS}: {n_perm} RL steps "
                f"(each runs decisive → text → model). "
                f"HF/OpenAI is slow; first step can take minutes on CPU. "
                f"Progress every {SPIDER_RL_LOG_EVERY} steps.\n",
                flush=True,
            )
        losses = []
        t_epoch = time.perf_counter()
        for j, nid in enumerate(perm):
            if slow_backend and j % SPIDER_RL_LOG_EVERY == 0:
                print(
                    f"  epoch {epoch:3d}  step {j + 1:4d}/{n_perm} …",
                    flush=True,
                )
            nid_i = nid.item()
            x0 = data.x[nid_i].unsqueeze(0)
            y_true = data.y[nid_i].item()

            d_logits, w_logits = policy(x0)
            dist_d = Categorical(logits=d_logits)
            dist_w = Categorical(logits=w_logits)
            a_d = dist_d.sample()
            a_w = dist_w.sample()
            log_p = dist_d.log_prob(a_d) + dist_w.log_prob(a_w)

            depth = DEPTH_CHOICES[int(a_d.item())]
            width = WIDTH_CHOICES[int(a_w.item())]
            info = ext.extract_spider_bfs(nid_i, depth, width)
            if SPIDER_RL_FULL_PIPELINE:
                reward = reward_fn(info, y_true)
            else:
                reward = subgraph_accuracy_reward(
                    gcn, info, y_true, SPIDER_LAMBDA, size_ref
                )

            baseline = baseline * 0.95 + reward * 0.05
            adv = reward.detach() - baseline.detach()

            loss = -(log_p * adv)
            losses.append(loss)

        opt.zero_grad()
        stack = torch.stack(losses).mean()
        stack.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()

        ep_sec = time.perf_counter() - t_epoch
        print(
            f"  epoch {epoch:4d}  loss={stack.item():.4f}  "
            f"baseline={baseline.item():.4f}  "
            f"time={ep_sec:.1f}s",
            flush=True,
        )

    meta: Dict = {
        "depth_choices": DEPTH_CHOICES,
        "width_choices": WIDTH_CHOICES,
        "in_dim": data.num_node_features,
        "lambda": SPIDER_LAMBDA,
        **meta_extra,
    }
    torch.save(
        {"policy_state": policy.state_dict(), "meta": meta},
        ckpt_path,
    )
    print(f"Saved {ckpt_path}")
    return policy


class SpiderRLBridge:
    """Builds `SubgraphInfo` via **argmax** actions (inference)."""

    def __init__(
        self,
        policy: SpiderPolicy,
        extractor,
        data,
        device: torch.device,
    ):
        self.policy = policy
        self.extractor = extractor
        self.data = data
        self.device = device

    def __call__(self, node_id: int):
        self.policy.eval()
        with torch.no_grad():
            x0 = self.data.x[node_id].unsqueeze(0).to(self.device)
            dl, wl = self.policy(x0)
            di = dl.argmax(dim=1).item()
            wi = wl.argmax(dim=1).item()
        depth = DEPTH_CHOICES[di]
        width = WIDTH_CHOICES[wi]
        return self.extractor.extract_spider_bfs(node_id, depth, width)


def load_spider_policy(
    data, device: torch.device, extractor
) -> Optional[Callable[[int], object]]:
    path = _PHASE_DIR / _POLICY_NAME()
    if not path.is_file():
        return None
    blob = torch.load(path, map_location=device)
    meta = blob.get("meta", {})
    in_dim = meta.get("in_dim", data.num_node_features)
    pol = SpiderPolicy(in_dim).to(device)
    pol.load_state_dict(blob["policy_state"])
    print(f"Loaded Spider RL policy from {path.name}")
    return SpiderRLBridge(pol, extractor, data, device)


if __name__ == "__main__":
    import phase1_gnn  # noqa: F401  — trains GNN, defines globals
    import phase2_subgraph  # noqa: F401 — builds `extractor`

    train_spider_policies_main()
