# How to run the project

This pipeline lives under **`phases/`**. Scripts import each other in order (Phase 1 → … → Phase 6), so **always run Python with the working directory set to `phases/`**, or put `phases` on `PYTHONPATH`.

---

## 1. Environment

From the **project root** (`project/`):

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Use a **GPU** for faster GNN training and optional Hugging Face LLM runs; CPU works but is slower.

---

## 2. Configuration (optional)

| Variable | Meaning | Default |
|----------|---------|---------|
| `CSD363_DATASET` | `Cora`, `CiteSeer`, `PubMed`, or `FacebookPagePage` | `Cora` |
| `CSD363_DATA_ROOT` | Where datasets are downloaded | `/tmp/graph_data` |
| `CSD363_EPOCHS` | GNN training epochs | `200` |
| `SKIP_GNN_TRAIN` | If `1`, load saved GNN weights only (files must exist under `phases/`) | off |
| `SPIDER_LAMBDA` | Compactness λ in RL reward | `0.05` |
| `SPIDER_RL_EPOCHS` | RL policy training epochs | `80` |
| `SPIDER_RL_NODES` | Train nodes sampled per RL epoch | `400` |
| `SPIDER_RL_FULL_PIPELINE` | If `1`, RL reward uses **decisive nodes → text → backend prediction** (paper-style path); default uses **GCN-on-subgraph** reward only | off |
| `SPIDER_RL_REWARD_BACKEND` | With full pipeline: `fallback`, `hf`, or `openai` | `fallback` |
| `SPIDER_RL_LOG_EVERY` | Progress print every N steps when using `hf` / `openai` | `10` |

For **`hf` / `openai` RL training**, each step runs a full model forward pass: use **`SPIDER_RL_NODES=32`** (or similar) while testing — **`400` nodes × 80 epochs × FLAN-T5** can take many hours on CPU.
| `OPENAI_API_KEY` | OpenAI reward backend or Phase 5 OpenAI | — |

Example:

```bash
export CSD363_DATASET=CiteSeer
export CSD363_DATA_ROOT="$HOME/graph_data"
```

---

## 3. Full pipeline (recommended order)

Open a terminal and **cd into `phases/`**:

```bash
cd phases
```

### Step A — Phase 1: train GNN baselines and save checkpoints

```bash
python phase1_gnn.py
```

This writes checkpoints such as `gcn_<dataset_slug>.pt`, `graphsage_<dataset_slug>.pt`, `gat_<dataset_slug>.pt` in **`phases/`**.

**From project root** you can instead run only Phase 1 via:

```bash
python main.py
```

(That adds `phases/` to `sys.path` and calls `run_phase1()`.)

### Step B — Phases 2–4 (optional standalone)

They run **smoke tests and demos** when executed:

```bash
python phase2_subgraph.py
python phase3_adaptive.py
python phase4_text.py
```

Normally you do **not** need to run these separately; Phase 6 pulls them in by import.

### Step C — Spider RL policies (depth / width agents)

Run **after** Phase 1 has trained (or loaded) the GCN. Phases **2–4** are pulled in automatically when using the **full-pipeline reward**.

**Default (fast):** reward = GCN correctness on the induced subgraph + size penalty.

**Paper-style 9-step reward** (subgraph → decisive nodes → text → prediction → reward):

```bash
export SPIDER_RL_FULL_PIPELINE=1
export SPIDER_RL_REWARD_BACKEND=fallback   # or hf / openai (slow or API cost)
python spider_rl.py
```

This creates **`spider_policies_<dataset_slug>.pt`** in `phases/`. If you skip RL training, Phase 6 still runs but may skip the **Spider RL** row until this file exists.

### Step D — Phase 5: LLM demo (optional)

```bash
python phase5_llm.py
```

Uses **`BackendType.FALLBACK`** by default (no API). For Hugging Face or OpenAI, edit the backend in `phase5_llm.py` or extend the script; set `OPENAI_API_KEY` if using OpenAI.

### Step E — Phase 6: full evaluation table

```bash
python phase6_evaluation.py
```

This imports Phases 1–5 (executing their module-level code), then runs GNN baselines, heuristic vs RL (if a policy checkpoint exists), ablations, and sweeps.

---

## 4. One-line “everything” (after setup)

From **`phases/`**, with defaults (Cora, train GNN + RL + eval):

```bash
cd phases && python phase1_gnn.py && python spider_rl.py && python phase6_evaluation.py
```

To **re-evaluate without retraining** GNNs (checkpoints must already match the current `CSD363_DATASET` slug):

```bash
export SKIP_GNN_TRAIN=1
cd phases && python phase6_evaluation.py
```

---

## 5. Dataset notes

- **Planetoid** (`Cora`, `CiteSeer`, `PubMed`): downloads automatically on first run.
- **FacebookPagePage**: larger graph; first run downloads data; consider lower `CSD363_EPOCHS` (e.g. `80`) for quicker experiments.

---

## 6. Troubleshooting

- **`ModuleNotFoundError: phase1_gnn`**: Run from **`phases/`**, or `cd phases` before `python …`, or set `PYTHONPATH` to the `phases` folder.
- **No Spider RL row in Phase 6**: Train policies with `python spider_rl.py` after Phase 1, or confirm `spider_policies_<slug>.pt` exists for your current dataset.
- **Wrong checkpoints loaded**: `SKIP_GNN_TRAIN=1` requires files named with the **same** dataset slug as `CSD363_DATASET` (e.g. `gcn_cora.pt` for Cora).

---

## 7. Project layout (code)

| Path | Role |
|------|------|
| `phases/config.py` | Env-based settings |
| `phases/datasets.py` | Dataset loading |
| `phases/phase1_gnn.py` … `phase6_evaluation.py` | Pipeline phases |
| `phases/spider_rl.py` | RL training for subgraph depth/width |
| `main.py` | Entry point for Phase 1 only (from repo root) |
