"""
Shared configuration for the Spider / GNN pipeline.

Environment variables:
  CSD363_DATASET      Cora | CiteSeer | PubMed | FacebookPagePage (default Cora)
  CSD363_DATA_ROOT    Root folder for downloads (default /tmp/graph_data)
  SPIDER_LAMBDA       Compactness weight λ in R = acc − λ·size_norm (default 0.05)
  SPIDER_RL_EPOCHS    RL training epochs (default 80)
  SPIDER_RL_NODES     Max train nodes sampled per RL epoch (default 400)
  CSD363_EPOCHS       GNN training epochs (default 200 for citation graphs)
  SKIP_GNN_TRAIN      If "1", load GNN checkpoints only (must exist)
  SPIDER_RL_FULL_PIPELINE  If "1", RL reward = pipeline pred (decisive→text→backend) − λ·size
  SPIDER_RL_REWARD_BACKEND   fallback | hf | openai (only used when FULL_PIPELINE=1)
  SPIDER_RL_LOG_EVERY   Print progress every N samples when using hf/openai (default 10)
"""

from __future__ import annotations

import os

DATA_ROOT = os.environ.get("CSD363_DATA_ROOT", "/tmp/graph_data")
DATASET_NAME = os.environ.get("CSD363_DATASET", "Cora").strip()

SPIDER_LAMBDA = float(os.environ.get("SPIDER_LAMBDA", "0.05"))
SPIDER_RL_EPOCHS = int(os.environ.get("SPIDER_RL_EPOCHS", "80"))
SPIDER_RL_NODES_PER_EPOCH = int(os.environ.get("SPIDER_RL_NODES", "400"))

GNN_EPOCHS = int(os.environ.get("CSD363_EPOCHS", "200"))
SKIP_GNN_TRAIN = os.environ.get("SKIP_GNN_TRAIN", "").lower() in ("1", "true", "yes")

SPIDER_RL_FULL_PIPELINE = os.environ.get(
    "SPIDER_RL_FULL_PIPELINE", ""
).lower() in ("1", "true", "yes")
# Reward backend after graph→text (only when SPIDER_RL_FULL_PIPELINE=1)
SPIDER_RL_REWARD_BACKEND = os.environ.get(
    "SPIDER_RL_REWARD_BACKEND", "fallback"
).strip().lower()

SPIDER_RL_LOG_EVERY = max(1, int(os.environ.get("SPIDER_RL_LOG_EVERY", "10")))

# RL action grids (Spider-style depth agent × width agent — discrete buckets)
DEPTH_CHOICES = (1, 2, 3)
WIDTH_CHOICES = (8, 16, 32)  # max neighbors admitted per expansion layer
