# ============================================================
# Phase 4: Graph-to-Text Conversion
# Depends on: Phase 1 (data, dataset), Phase 2 (extractor,
#             SubgraphInfo), Phase 3 (selector, NodeScore)
# ============================================================

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Dict, Optional, TYPE_CHECKING
from enum import Enum
from phase1_gnn import CLASS_NAMES as CORA_CLASSES, data
from phase2_subgraph import extractor
from phase3_adaptive import selector

if TYPE_CHECKING:
    from phase2_subgraph import SubgraphInfo
    from phase3_adaptive import NodeScore

# CORA_CLASSES is alias of CLASS_NAMES (Planetoid names or Facebook pages, etc.)

# Cora node features are bag-of-words over a 1433-word vocab.
# We do not have the actual titles/abstracts in the PyG version,
# so we represent each node by its top-k active feature indices
# as a proxy for "keywords". In a real pipeline you'd load the
# raw text from the original Cora dataset files.
def get_node_keywords(node_id: int,
                      data,
                      top_k: int = 5) -> List[str]:
    """Return the top-k active BoW feature indices as keyword strings."""
    feat   = data.x[node_id]                   # [1433] sparse-ish tensor
    topk   = feat.topk(top_k).indices.tolist()
    return [f"word_{idx}" for idx in topk]


# ============================================================
# 4.1  Encoding style enum
# ============================================================

class EncodeStyle(Enum):
    FLAT       = "flat"        # simple comma-separated list
    HOP_TAGGED = "hop_tagged"  # one line per hop level
    XML        = "xml"         # Spider-style XML tags


# ============================================================
# 4.2  PromptComponents — intermediate representation
# ============================================================

@dataclass
class PromptComponents:
    """
    Holds the decomposed parts of a prompt before final
    assembly. Makes it easy to inspect or override individual
    sections.
    """
    target_id      : int
    true_label     : Optional[int]
    class_names    : List[str]

    # Per-hop neighbor info  {hop: [node_id, ...]}
    hop_neighbors  : Dict[int, List[int]]

    # Decisive node ids (from Phase 3 selection)
    decisive_ids   : Dict[int, List[int]]   # {hop: [decisive_ids]}

    # Feature keywords per node
    keywords       : Dict[int, List[str]]

    # Final assembled strings (filled by encoder)
    system_msg     : str = ""
    user_msg       : str = ""

    @property
    def full_prompt(self) -> str:
        return self.system_msg + "\n\n" + self.user_msg


# ============================================================
# 4.3  GraphTextEncoder — the main class
# ============================================================

class GraphTextEncoder:
    """
    Converts a SubgraphInfo + NodeScore list into a text prompt
    ready for an LLM.

    Parameters
    ----------
    class_names   : list of label class name strings
    style         : EncodeStyle  (FLAT | HOP_TAGGED | XML)
    max_keywords  : keyword tokens per node in the prompt
    include_scores: whether to append numeric scores to
                    decisive node mentions
    """

    def __init__(self,
                 class_names    : List[str],
                 style          : EncodeStyle = EncodeStyle.XML,
                 max_keywords   : int  = 5,
                 include_scores : bool = False):

        self.class_names    = class_names
        self.style          = style
        self.max_keywords   = max_keywords
        self.include_scores = include_scores

    # ----------------------------------------------------------
    def encode(self,
               info        : "SubgraphInfo",
               node_scores : List["NodeScore"],
               data) -> PromptComponents:
        """
        Main entry point. Returns a PromptComponents object
        with system_msg and user_msg filled in.
        """
        # ── Build hop→[node_id] map for all nodes ─────────────
        hop_neighbors: Dict[int, List[int]] = {}
        for nid, hop in info.hop_dist.items():
            hop_neighbors.setdefault(hop, []).append(nid)

        # ── Decisive nodes per hop (from Phase 3) ─────────────
        selected_ids = {ns.global_id for ns in node_scores
                        if ns.is_selected and ns.hop_dist > 0}
        decisive_ids: Dict[int, List[int]] = {}
        for nid, hop in info.hop_dist.items():
            if nid in selected_ids:
                decisive_ids.setdefault(hop, []).append(nid)

        # ── Gather keywords for every node in subgraph ────────
        keywords = {
            nid: get_node_keywords(nid, data, self.max_keywords)
            for nid in info.hop_dist
        }

        # ── Score lookup for optional display ─────────────────
        score_map = {ns.global_id: ns.combined_score
                     for ns in node_scores}

        comps = PromptComponents(
            target_id     = info.target_node,
            true_label    = data.y[info.target_node].item(),
            class_names   = self.class_names,
            hop_neighbors = hop_neighbors,
            decisive_ids  = decisive_ids,
            keywords      = keywords,
        )

        # ── Dispatch to style-specific builders ───────────────
        comps.system_msg = self._build_system_msg()

        if self.style == EncodeStyle.FLAT:
            comps.user_msg = self._build_flat(
                comps, score_map, info.k)
        elif self.style == EncodeStyle.HOP_TAGGED:
            comps.user_msg = self._build_hop_tagged(
                comps, score_map, info.k)
        elif self.style == EncodeStyle.XML:
            comps.user_msg = self._build_xml(
                comps, score_map, info.k, data)

        return comps

    # ----------------------------------------------------------
    # System message (same for all styles)
    # ----------------------------------------------------------

    def _build_system_msg(self) -> str:
        class_list = ", ".join(
            f"{i}: {name}"
            for i, name in enumerate(self.class_names)
        )
        return (
            "You are an expert graph reasoning assistant. "
            "Your task is to classify an academic paper into "
            "exactly one of the following categories based on "
            "its graph neighborhood context.\n\n"
            f"Categories: [{class_list}]\n\n"
            "Answer with ONLY the category name. "
            "Do not explain your reasoning."
        )

    # ----------------------------------------------------------
    # Style 1: FLAT
    # ----------------------------------------------------------

    def _build_flat(self,
                    comps     : PromptComponents,
                    score_map : Dict[int, float],
                    k         : int) -> str:
        target_kw = ", ".join(comps.keywords[comps.target_id])
        lines = [f"Target paper keywords: {target_kw}"]

        all_nb_kw = []
        for hop in range(1, k + 1):
            for nid in comps.hop_neighbors.get(hop, []):
                kw = ", ".join(comps.keywords[nid])
                all_nb_kw.append(f"[node {nid}] {kw}")

        decisive_str = self._fmt_decisive_flat(comps, score_map)

        lines += [
            f"Neighbor keywords: {'; '.join(all_nb_kw[:12])}",
            f"Most important neighbors: {decisive_str}",
            "\nWhat is the category of the target paper?"
        ]
        return "\n".join(lines)

    def _fmt_decisive_flat(self,
                           comps     : PromptComponents,
                           score_map : Dict[int, float]) -> str:
        parts = []
        for hop_ids in comps.decisive_ids.values():
            for nid in hop_ids:
                kw  = ", ".join(comps.keywords[nid])
                scr = f" (score={score_map.get(nid, 0):.2f})" \
                      if self.include_scores else ""
                parts.append(f"node {nid}{scr}: {kw}")
        return " | ".join(parts) if parts else "none"

    # ----------------------------------------------------------
    # Style 2: HOP_TAGGED
    # ----------------------------------------------------------

    def _build_hop_tagged(self,
                          comps     : PromptComponents,
                          score_map : Dict[int, float],
                          k         : int) -> str:
        target_kw = ", ".join(comps.keywords[comps.target_id])
        lines = [
            f"[TARGET] node {comps.target_id}",
            f"  keywords : {target_kw}",
            ""
        ]

        for hop in range(1, k + 1):
            nb_ids   = comps.hop_neighbors.get(hop, [])
            dec_ids  = set(comps.decisive_ids.get(hop, []))
            lines.append(f"[HOP {hop}] {len(nb_ids)} neighbors "
                         f"({len(dec_ids)} decisive)")

            # Decisive first, then others (up to 6 total per hop)
            ordered = sorted(nb_ids,
                             key=lambda n: (n not in dec_ids,
                                            -score_map.get(n, 0)))
            for nid in ordered[:6]:
                kw      = ", ".join(comps.keywords[nid])
                tag     = " [decisive]" if nid in dec_ids else ""
                scr_str = f" score={score_map.get(nid,0):.2f}" \
                          if (self.include_scores and nid in dec_ids) \
                          else ""
                lines.append(f"  node {nid}{tag}{scr_str}: {kw}")
            if len(nb_ids) > 6:
                lines.append(f"  ... and {len(nb_ids)-6} more")
            lines.append("")

        lines.append("What category does the target paper belong to?")
        return "\n".join(lines)

    # ----------------------------------------------------------
    # Style 3: XML  (mirrors Spider / Fig. 9 in paper)
    # ----------------------------------------------------------

    def _build_xml(self,
                   comps     : PromptComponents,
                   score_map : Dict[int, float],
                   k         : int,
                   data) -> str:
        target_kw = self.class_names[comps.true_label] \
            if comps.true_label is not None else "unknown"
        lines = ["<information>"]

        # Target node block
        lines.append(
            f"  <center_node>[{target_kw}]</center_node>"
        )

        # Essential neighbors per hop
        for hop in range(1, k + 1):
            nb_ids  = comps.hop_neighbors.get(hop, [])[:6]
            kw_list = [self.class_names[
                           data.y[nid].item()
                           if data.train_mask[nid].item() or data.val_mask[nid].item()
                           else 0  # proxy for unknown
                       ]
                       for nid in nb_ids]

            lines.append(
                f"  <{hop}hop_essential_neighbors_feature>"
                f"{kw_list}"
                f"</{hop}hop_essential_neighbors_feature>"
            )

        # Decisive nodes per hop
        for hop in range(1, k + 1):
            dec_ids = comps.decisive_ids.get(hop, [])[:4]
            dec_labels = [
                self.class_names[
                    data.y[nid].item()
                    if (data.train_mask[nid] or
                        data.val_mask[nid]).item()
                    else comps.true_label
                ]
                for nid in dec_ids
            ]
            scr_ann = ""
            if self.include_scores and dec_ids:
                scr_ann = " scores=" + str(
                    [f"{score_map.get(n,0):.2f}" for n in dec_ids])
            lines.append(
                f"  <{hop}hop_decisive_nodes>"
                f"{dec_labels}{scr_ann}"
                f"</{hop}hop_decisive_nodes>"
            )
        lines.append(
    f"  <target_keywords>{comps.keywords[comps.target_id]}</target_keywords>"
)
        lines.append("</information>")
        lines.append(
            f"\nWhat is the topic of this academic paper given "
            f"the information above?\n"
            f"Valid choices are: "
            f"[{', '.join(self.class_names)}].\n"
            f"Your answer must be wrapped as "
            f"<answer>CLASS_NAME</answer>."
        )
        return "\n".join(lines)


# ============================================================
# 4.4  PromptParser — extract prediction from LLM response
# ============================================================

import re

class PromptParser:
    """
    Parses raw LLM text output back into a class index.
    Handles XML-wrapped answers, bare class names, and
    partial matches (fuzzy fallback).
    """

    def __init__(self, class_names: List[str]):
        self.class_names  = class_names
        self.lower_names  = [c.lower() for c in class_names]

    def parse(self, llm_output: str) -> Optional[int]:
        text = llm_output.strip()

        # 1. XML tag:  <answer>Neural_Networks</answer>
        match = re.search(r"<answer>(.*?)</answer>",
                          text, re.IGNORECASE)
        if match:
            return self._match_class(match.group(1).strip())

        # 2. Bare class name on its own line
        for line in text.splitlines():
            idx = self._match_class(line.strip())
            if idx is not None:
                return idx

        # 3. Fuzzy — find any class name mentioned anywhere
        for line in text.splitlines():
            for i, name in enumerate(self.lower_names):
                if name in line.lower():
                    return i

        return None  # could not parse

    def _match_class(self, text: str) -> Optional[int]:
        text_lower = text.lower().replace(" ", "_")
        for i, name in enumerate(self.lower_names):
            if name == text_lower or name in text_lower:
                return i
        return None


# ============================================================
# 4.5  Full pipeline demo
# ============================================================

encoder = GraphTextEncoder(
    class_names    = CORA_CLASSES,
    style          = EncodeStyle.XML,
    max_keywords   = 5,
    include_scores = True,
)
parser = PromptParser(CORA_CLASSES)

def run_phase4(verbose: bool = True):
    """Run phase-4 text-encoding demo only when explicitly requested."""
    test_nodes = data.test_mask.nonzero(as_tuple=True)[0].tolist()
    demo_node = test_nodes[0]
    info = extractor.extract(demo_node, k=2)
    selected = selector.select(info, top_k=8)
    comps = encoder.encode(info, selected, data)

    style_lengths = {}
    for style in EncodeStyle:
        enc = GraphTextEncoder(CORA_CLASSES, style=style)
        c = enc.encode(info, selected, data)
        style_lengths[style.value] = len(c.full_prompt)

    if verbose:
        print("=" * 60)
        print("Phase 4 — Graph-to-Text demo")
        print("=" * 60)
        print(f"\nTarget node : {demo_node}")
        print(f"True label  : {CORA_CLASSES[data.y[demo_node].item()]}")
        print("\n── SYSTEM MESSAGE ──────────────────────────────")
        print(comps.system_msg)
        print("\n── USER MESSAGE (XML style) ─────────────────────")
        print(comps.user_msg)

        print("\n" + "=" * 60)
        print("All three encoding styles on same node")
        print("=" * 60)
        for style in EncodeStyle:
            enc = GraphTextEncoder(CORA_CLASSES, style=style)
            c = enc.encode(info, selected, data)
            lines = c.user_msg.splitlines()
            print(f"\n── {style.value.upper()} ({len(c.user_msg)} chars) ──")
            for line in lines[:14]:
                print(" ", line)
            if len(lines) > 14:
                print(f"  ... ({len(lines)-14} more lines)")

        print("\n" + "=" * 60)
        print("Prompt length summary (chars ÷ 4 ≈ tokens)")
        print("=" * 60)
        print(f"{'Style':<12} {'Chars':>8} {'~Tokens':>9}")
        print("-" * 32)
        for style_name, chars in style_lengths.items():
            print(f"{style_name:<12} {chars:>8} {chars//4:>9}")

        print("\nPhase 4 complete.")
        print("`encoder`, `parser`, `PromptComponents` ready for Phase 5.")

    return encoder, parser, comps, style_lengths


if __name__ == "__main__":
    run_phase4(verbose=True)