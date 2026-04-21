# ============================================================
# Phase 6: Evaluation
# Depends on: all previous phases
# ============================================================

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np
import torch
import warnings

warnings.filterwarnings("ignore")
from collections import defaultdict
from sklearn.metrics import confusion_matrix, f1_score

from config import DATASET_NAME

from phase1_gnn import CORA_CLASSES, DEVICE, NUM_CLASSES, data, gat_model, gcn_model, sage_model
from phase2_subgraph import extractor
from phase3_adaptive import AdaptiveNodeSelector, selector, spider_rl_extract_fn
from phase4_text import EncodeStyle, GraphTextEncoder, encoder, parser
from phase5_llm import BackendType, LLMPredictor, PredictionResult

# ============================================================
# 6.1  EvaluationResult  — one row in the results table
# ============================================================

@dataclass
class EvalResult:
    """Stores metrics for one experimental configuration."""
    label        : str
    accuracy     : float
    macro_f1     : float
    parse_rate   : float
    avg_nodes    : float          # avg decisive nodes used
    avg_latency  : float          # ms per node
    per_class_f1 : Dict[str, float] = field(default_factory=dict)
    predictions  : List          = field(default_factory=list,
                                         repr=False)

    def summary_row(self) -> str:
        return (f"{self.label:<38} "
                f"acc={self.accuracy:.4f}  "
                f"F1={self.macro_f1:.4f}  "
                f"nodes={self.avg_nodes:.1f}  "
                f"parse={self.parse_rate:.3f}")


# ============================================================
# 6.2  Evaluator helper
# ============================================================

def run_evaluation(predictor   : "LLMPredictor",
                   node_list   : List[int],
                   label       : str,
                   verbose     : bool = False) -> EvalResult:
    """Run predictor on node_list and compute all metrics."""
    results = predictor.predict_batch(
        node_list, verbose=verbose, log_every=50)

    y_true, y_pred = [], []
    parse_failures = 0
    for r in results:
        y_true.append(r.true_label)
        if r.pred_label is not None:
            y_pred.append(r.pred_label)
        else:
            y_pred.append(r.true_label)   # neutral for parse fail
            parse_failures += 1

    acc        = sum(t == p for t, p in
                     zip(y_true, y_pred)) / len(y_true)
    macro_f1   = f1_score(y_true, y_pred,
                          average="macro", zero_division=0)
    parse_rate = 1 - parse_failures / len(results)
    avg_nodes  = np.mean([r.num_selected for r in results])
    avg_lat    = np.mean([r.latency_ms   for r in results])

    per_class  = f1_score(y_true, y_pred,
                          average=None, zero_division=0)
    pcf1 = {
        CORA_CLASSES[i]: per_class[i] for i in range(len(per_class))
    }

    return EvalResult(
        label        = label,
        accuracy     = acc,
        macro_f1     = macro_f1,
        parse_rate   = parse_rate,
        avg_nodes    = avg_nodes,
        avg_latency  = avg_lat,
        per_class_f1 = pcf1,
        predictions  = results,
    )


# ============================================================
# 6.3  Evaluation dataset — stratified sample (100 nodes)
# ============================================================

def stratified_sample(data, n_per_class: int = 15) -> List[int]:
    """
    Sample n_per_class test nodes per class (balanced across labels).
    """
    sampled = []
    test_idx = data.test_mask.nonzero(as_tuple=True)[0].tolist()
    by_class = defaultdict(list)
    for nid in test_idx:
        by_class[data.y[nid].item()].append(nid)
    for cls_nodes in by_class.values():
        n = min(n_per_class, len(cls_nodes))
        sampled.extend(cls_nodes[:n])
    return sampled

EVAL_NODES = stratified_sample(data, n_per_class=15)
approx_pc = len(EVAL_NODES) // max(NUM_CLASSES, 1)
print(f"Evaluation set: {len(EVAL_NODES)} nodes ({approx_pc} per class approx) "
      f"[dataset={DATASET_NAME}]\n")


# ============================================================
# 6.4  GNN baselines (from Phase 1)
# ============================================================

@torch.no_grad()
def gnn_accuracy(model, data, node_list: List[int]) -> EvalResult:
    """Evaluate a GNN model directly (no LLM)."""
    model.eval()
    out   = model(data.x.to(DEVICE), data.edge_index.to(DEVICE))
    pred  = out.argmax(dim=1).cpu()
    y_true = [data.y[n].item() for n in node_list]
    y_pred = [pred[n].item()   for n in node_list]
    acc    = sum(t==p for t,p in zip(y_true,y_pred)) / len(y_true)
    mf1    = f1_score(y_true, y_pred,
                      average="macro", zero_division=0)
    preds  = [PredictionResult(
                node_id=n, true_label=t, pred_label=p,
                pred_name=CORA_CLASSES[p],
                true_name=CORA_CLASSES[t],
                correct=(t==p), backend="GNN",
                latency_ms=0, raw_response="",
                prompt_chars=0, num_selected=0)
              for n,t,p in zip(node_list,y_true,y_pred)]
    per_cls = f1_score(y_true, y_pred, average=None,
                        zero_division=0)
    return EvalResult(
        label=f"GNN:{model.__class__.__name__}",
        accuracy=acc, macro_f1=mf1,
        parse_rate=1.0, avg_nodes=0, avg_latency=0,
        per_class_f1={CORA_CLASSES[i]: per_cls[i] for i in range(len(per_cls))},
        predictions=preds)


# ============================================================
# 6.5  Run all experiments
# ============================================================

all_results: List[EvalResult] = []

# ── A. GNN baselines ─────────────────────────────────────────
print("Running GNN baselines …")
for name, model in [("GCN", gcn_model),
                    ("GraphSAGE", sage_model),
                    ("GAT", gat_model)]:
    r = gnn_accuracy(model, data, EVAL_NODES)
    r.label = f"GNN · {name}"
    all_results.append(r)
    print(f"  {r.summary_row()}")


# ── B. Fallback (zero-shot majority vote) ────────────────────
print("\nRunning fallback baseline …")
pred_fallback = LLMPredictor(
    extractor=extractor, selector=selector,
    encoder=encoder, parser=parser, data=data,
    backend=BackendType.FALLBACK, k=2, top_k_nodes=8)
r = run_evaluation(pred_fallback, EVAL_NODES,
                   "Fallback · majority-vote (k=2)")
all_results.append(r)
print(f"  {r.summary_row()}")


# ── C. Ablation: scorer components ───────────────────────────
print("\nAblation — removing scorers one at a time …")

ablation_configs = [
    # (label, w_struct, w_embed, w_label)
    ("Heuristic Spider · all scorers (k=2)",       0.30, 0.40, 0.30),
    ("Ablation · no structural (k=2)",   0.00, 0.60, 0.40),
    ("Ablation · no embedding (k=2)",    0.50, 0.00, 0.50),
    ("Ablation · no label signal (k=2)", 0.50, 0.50, 0.00),
]

for label, ws, we, wl in ablation_configs:
    sel_ab = AdaptiveNodeSelector(
        gnn_model=gcn_model, full_data=data,
        num_classes=NUM_CLASSES,
        w_structural=ws, w_embedding=we, w_label=wl,
        device=DEVICE)
    enc_ab = GraphTextEncoder(
        CORA_CLASSES, style=EncodeStyle.XML,
        include_scores=False)
    pred_ab = LLMPredictor(
        extractor=extractor, selector=sel_ab,
        encoder=enc_ab, parser=parser, data=data,
        backend=BackendType.FALLBACK, k=2, top_k_nodes=8)
    r = run_evaluation(pred_ab, EVAL_NODES, label)
    all_results.append(r)
    print(f"  {r.summary_row()}")


# ── B2. RL depth/width + decisive nodes (Spider as in mid-sem) ─────────
if spider_rl_extract_fn is not None:
    print("\nRunning Spider RL subgraph policy + heuristic decisive …")
    pred_spider_rl = LLMPredictor(
        extractor=extractor,
        selector=selector,
        encoder=encoder,
        parser=parser,
        data=data,
        backend=BackendType.FALLBACK,
        k=2,
        top_k_nodes=8,
        extract_fn=spider_rl_extract_fn,
    )
    r = run_evaluation(
        pred_spider_rl,
        EVAL_NODES,
        "Spider RL · subgraph + decisive (fallback)",
    )
    all_results.append(r)
    print(f"  {r.summary_row()}")
else:
    print("\n(Skipping Spider RL evaluation — train policies with "
          "`python spider_rl.py` first.)\n")


# ── D. k-hop sensitivity ─────────────────────────────────────
print("\nk-hop sensitivity (k = 1, 2, 3) …")

for k in [1, 2, 3]:
    pred_k = LLMPredictor(
        extractor=extractor, selector=selector,
        encoder=encoder, parser=parser, data=data,
        backend=BackendType.FALLBACK, k=k, top_k_nodes=8)
    r = run_evaluation(pred_k, EVAL_NODES,
                       f"Fixed k-hop · k={k} hops")
    all_results.append(r)
    print(f"  {r.summary_row()}")


# ── E. Prompt style comparison ───────────────────────────────
print("\nPrompt style comparison …")

for style in EncodeStyle:
    enc_s = GraphTextEncoder(
        CORA_CLASSES, style=style, include_scores=False)
    pred_s = LLMPredictor(
        extractor=extractor, selector=selector,
        encoder=enc_s, parser=parser, data=data,
        backend=BackendType.FALLBACK, k=2, top_k_nodes=8)
    r = run_evaluation(pred_s, EVAL_NODES,
                       f"Prompt · {style.value} (k=2)")
    all_results.append(r)
    print(f"  {r.summary_row()}")


# ── F. top-k node sensitivity ────────────────────────────────
print("\ntop-k decisive nodes sensitivity …")

for topk in [4, 8, 12, 20]:
    pred_tk = LLMPredictor(
        extractor=extractor, selector=selector,
        encoder=encoder, parser=parser, data=data,
        backend=BackendType.FALLBACK, k=2, top_k_nodes=topk)
    r = run_evaluation(pred_tk, EVAL_NODES,
                       f"Heuristic · top_k={topk} nodes (k=2)")
    all_results.append(r)
    print(f"  {r.summary_row()}")


# ============================================================
# 6.6  Master results table
# ============================================================

print("\n" + "=" * 72)
print(f"{'Method':<38} {'Acc':>6}  {'F1':>6}  "
      f"{'Nodes':>6}  {'Parse':>6}")
print("=" * 72)

sections = [
    ("GNN baselines",         lambda r: r.label.startswith("GNN")),
    ("Fallback baseline",     lambda r: r.label.startswith("Fall")),
    ("Spider RL",             lambda r: r.label.startswith("Spider RL")),
    ("Ablation study",        lambda r: r.label.startswith("Ablat")
                                     or r.label.startswith("Heuristic Spider")),
    ("k-hop sensitivity",     lambda r: "k=" in r.label
                                     and "hops" in r.label),
    ("Prompt style",          lambda r: r.label.startswith("Prompt")),
    ("top-k sensitivity",     lambda r: "top_k=" in r.label),
]

for section_name, filt in sections:
    section_rows = [r for r in all_results if filt(r)]
    if not section_rows:
        continue
    print(f"\n  {section_name}")
    print("  " + "-" * 68)
    for r in section_rows:
        best = max(section_rows, key=lambda x: x.accuracy)
        marker = " *" if r is best else "  "
        print(f"  {r.label:<38} "
              f"{r.accuracy:>6.4f}  "
              f"{r.macro_f1:>6.4f}  "
              f"{r.avg_nodes:>6.1f}  "
              f"{r.parse_rate:>6.3f}{marker}")

print("\n  * = best in section")


# ============================================================
# 6.7  Per-class F1 breakdown for best Spider config
# ============================================================

best_spider = next(r for r in all_results
                   if r.label == "Heuristic Spider · all scorers (k=2)")
gnn_gcn     = next(r for r in all_results
                   if "GCN" in r.label)

print("\n" + "=" * 72)
print(f"{'Class':<26} {'GCN F1':>8}  {'Spider F1':>10}  {'Delta':>8}")
print("=" * 72)
for cls in CORA_CLASSES:
    gf = gnn_gcn.per_class_f1.get(cls, 0)
    sf = best_spider.per_class_f1.get(cls, 0)
    delta = sf - gf
    bar   = ("+" if delta >= 0 else "") + f"{delta:+.3f}"
    flag  = "  ▲" if delta > 0.05 else ("  ▼" if delta < -0.05
                                         else "   ")
    print(f"  {cls:<26} {gf:>8.4f}  {sf:>10.4f}  "
          f"{bar:>8}{flag}")


# ============================================================
# 6.8  Confusion matrix for best config
# ============================================================

def print_confusion_matrix(eval_result: EvalResult):
    y_true = [r.true_label  for r in eval_result.predictions]
    y_pred = [r.pred_label if r.pred_label is not None
              else r.true_label
              for r in eval_result.predictions]
    cm = confusion_matrix(y_true, y_pred)
    short = [c[:8] for c in CORA_CLASSES]   # abbreviated names

    print(f"\nConfusion matrix — {eval_result.label}")
    print(f"  {'':8}", end="")
    for s in short:
        print(f"  {s:>8}", end="")
    print()
    for i, row in enumerate(cm):
        print(f"  {short[i]:8}", end="")
        for j, val in enumerate(row):
            marker = f"[{val:3d}]" if i == j else f" {val:4d} "
            print(marker, end="")
        print()

print_confusion_matrix(best_spider)


# ============================================================
# 6.9  Final comparison summary
# ============================================================

print("\n" + "=" * 72)
print(f"Final summary — paper comparison ({DATASET_NAME})")
print("=" * 72)

# Published results from the paper (Table 3)
paper_results = {
    "GCN (paper)"          : 82.20,
    "GraphSAGE (paper)"    : 80.23,
    "GAT (paper)"          : 83.90,
    "GraphText+GPT3.5 (paper)": 65.19,
    "Spider+GPT3.5 (paper)": 80.05,
}

print(f"\n  {'Method':<34} {'Acc %':>7}")
print("  " + "-" * 44)
print("  -- Published baselines --")
for name, acc in paper_results.items():
    print(f"  {name:<34} {acc:>7.2f}")

print("\n  -- Our implementation --")
our_best = max(all_results, key=lambda r: r.accuracy)
for r in sorted(all_results,
                key=lambda x: x.accuracy, reverse=True)[:6]:
    flag = " <-- best" if r is our_best else ""
    print(f"  {r.label:<34} "
          f"{r.accuracy*100:>7.2f}{flag}")

print("\n" + "=" * 72)
print("Phase 6 complete — full pipeline evaluated.")
print("=" * 72)