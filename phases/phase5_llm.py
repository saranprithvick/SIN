# ============================================================
# Phase 5: LLM-Based Prediction
# Depends on: Phases 1-4 (data, extractor, selector,
#             encoder, parser, CORA_CLASSES)
# ============================================================

import os
import time
import json
import torch
from dataclasses import dataclass, field
from typing import Callable, List, Dict, Optional, Tuple
from collections import Counter
from enum import Enum
from phase1_gnn import data
from phase2_subgraph import extractor
from phase3_adaptive import selector
from phase4_text import GraphTextEncoder,PromptParser,EncodeStyle,CORA_CLASSES

try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv() -> None:
        """No-op if python-dotenv is not installed (`pip install python-dotenv`)."""
        pass


load_dotenv()

# ============================================================
# 5.1  Prediction result container
# ============================================================
encoder = GraphTextEncoder(
    class_names=CORA_CLASSES,
    style=EncodeStyle.XML,
    max_keywords=5,
    include_scores=True
)
parser = PromptParser(CORA_CLASSES)
@dataclass
class PredictionResult:
    """One node's full prediction record."""
    node_id        : int
    true_label     : int
    pred_label     : Optional[int]     # None = parse failed
    pred_name      : Optional[str]
    true_name      : str
    correct        : bool
    backend        : str
    latency_ms     : float
    raw_response   : str
    prompt_chars   : int
    num_selected   : int               # decisive nodes used

    def __repr__(self):
        status = "CORRECT" if self.correct else "WRONG  "
        return (f"[{status}] node {self.node_id:4d} | "
                f"true={self.true_name:<22} "
                f"pred={str(self.pred_name):<22} "
                f"backend={self.backend} "
                f"({self.latency_ms:.0f}ms)")


# ============================================================
# 5.2  Backend: Rule-based fallback
# ============================================================

class FallbackBackend:
    """
    No LLM needed. Predicts by majority vote over the
    decisive neighbors' known labels.
    Falls back to GNN prediction if no labeled neighbors exist.
    """

    def __init__(self, data, gnn_preds: torch.Tensor):
        self.data      = data
        self.gnn_preds = gnn_preds   # precomputed in Phase 3

    def predict(self,
                comps    : "PromptComponents",
                selected : List["NodeScore"]) -> Tuple[str, str]:
        """Returns (raw_response_str, backend_name)."""
        votes = []
        for ns in selected:
            if ns.hop_dist == 0:
                continue
            nid = ns.global_id
            known = bool(self.data.train_mask[nid].item() or
             self.data.val_mask[nid].item())
            if known:
                votes.append(self.data.y[nid].item())

        if votes:
            pred_idx = Counter(votes).most_common(1)[0][0]
        else:
            pred_idx = self.gnn_preds[comps.target_id].item()

        class_name = comps.class_names[pred_idx]
        response   = f"<answer>{class_name}</answer>"
        return response, "fallback"


# ============================================================
# 5.3  Backend: HuggingFace (local, free on Colab T4)
# ============================================================

class HuggingFaceBackend:
    """
    Runs a local instruction-tuned model.
    Recommended: 'google/flan-t5-large'  (780 M, fits on T4)
    Optional   : 'meta-llama/Llama-2-7b-chat-hf' (needs HF token)
    """

    def __init__(self,
                 model_name : str = "google/flan-t5-large",
                 max_new_tokens: int = 32,
                 device     : str = "auto"):
        self.model_name     = model_name
        self.max_new_tokens = max_new_tokens
        self._model         = None
        self._tokenizer     = None
        self._device        = device
        # Transformers v5+ removed `text2text-generation` pipeline; T5/FLAN use .generate()
        self._use_t5_generate = False

    def _load(self):
        if self._model is not None:
            return
        print(f"Loading {self.model_name} …")
        try:
            from transformers import (AutoTokenizer,
                                      AutoModelForSeq2SeqLM,
                                      AutoModelForCausalLM,
                                      pipeline)
        except ImportError as exc:
            raise ImportError(
                "Hugging Face backend requires the `transformers` package. "
                "Install with: pip install transformers"
            ) from exc

        # `device_map="auto"` requires `accelerate`. Without it, load then .to(device).
        try:
            import accelerate  # noqa: F401
            _have_accel = True
        except ImportError:
            _have_accel = False

        use_device_map = _have_accel and self._device == "auto"
        if not use_device_map and self._device == "auto":
            _torch_dev = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        elif self._device == "auto":
            _torch_dev = None  # unused when device_map is set
        else:
            _torch_dev = torch.device(self._device)

        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_name)

        # Seq2Seq models (T5 / FLAN): use model.generate() — pipelines v5 dropped
        # `text2text-generation` as a registered task name.
        if "t5" in self.model_name.lower():
            self._use_t5_generate = True
            if use_device_map:
                self._model = AutoModelForSeq2SeqLM.from_pretrained(
                    self.model_name,
                    device_map="auto",
                )
            else:
                self._model = AutoModelForSeq2SeqLM.from_pretrained(
                    self.model_name,
                )
                self._model.to(_torch_dev)
            self._pipe = None
        else:
            # Causal LM (Llama, Mistral, etc.)
            dtype = (
                torch.float16
                if (use_device_map or _torch_dev.type == "cuda")
                else torch.float32
            )
            if use_device_map:
                self._model = AutoModelForCausalLM.from_pretrained(
                    self.model_name,
                    torch_dtype=dtype,
                    device_map="auto",
                )
                self._pipe = pipeline(
                    "text-generation",
                    model=self._model,
                    tokenizer=self._tokenizer,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,
                    temperature=1.0,
                )
            else:
                self._model = AutoModelForCausalLM.from_pretrained(
                    self.model_name,
                    torch_dtype=dtype,
                )
                self._model.to(_torch_dev)
                self._pipe = pipeline(
                    "text-generation",
                    model=self._model,
                    tokenizer=self._tokenizer,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,
                    temperature=1.0,
                    device=(
                        0 if _torch_dev.type == "cuda" else -1
                    ),
                )
        print("Model ready.", flush=True)
        if self._use_t5_generate:
            print(
                "  Note: each predict() runs T5 generate(); on CPU or with disk offload "
                "this can take minutes per call — RL training will look slow, not stuck.",
                flush=True,
            )

    def predict(self,
                comps    : "PromptComponents",
                selected : List["NodeScore"]) -> Tuple[str, str]:
        self._load()

        # Combine system + user for models that don't support
        # chat templates natively
        full_input = (
            comps.system_msg + "\n\n" + comps.user_msg
        )

        if self._use_t5_generate:
            self._model.eval()
            enc = self._tokenizer(
                full_input,
                return_tensors="pt",
                truncation=True,
                max_length=2048,
            )
            # Inputs on same device as embeddings (avoids CPU/GPU mismatch with device_map)
            emb_dev = self._model.get_input_embeddings().weight.device
            enc = {k: v.to(emb_dev) for k, v in enc.items()}
            with torch.no_grad():
                out_ids = self._model.generate(
                    **enc,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,
                )
            raw_text = self._tokenizer.decode(out_ids[0], skip_special_tokens=True)
        else:
            result = self._pipe(full_input)[0]
            raw_text = result.get("generated_text", "")
            if raw_text.startswith(full_input):
                raw_text = raw_text[len(full_input):].strip()

        return raw_text, f"hf:{self.model_name.split('/')[-1]}"


# ============================================================
# 5.4  Backend: OpenAI API
# ============================================================

class OpenAIBackend:
    """
    Calls the OpenAI Chat Completions API.
    Set OPENAI_API_KEY env variable before running.
    """

    def __init__(self,
                 model          : str   = "gpt-4o-mini",
                 temperature    : float = 0.0,
                 max_tokens     : int   = 32,
                 retry_attempts : int   = 3,
                 retry_delay    : float = 2.0):
        self.model          = model
        self.temperature    = temperature
        self.max_tokens     = max_tokens
        self.retry_attempts = retry_attempts
        self.retry_delay    = retry_delay
        self._client        = None

    def _get_client(self):
        if self._client is not None:
            return self._client
        try:
            from openai import OpenAI
            api_key = os.environ.get("OPENAI_API_KEY")
            if not api_key:
                raise ValueError(
                    "Set OPENAI_API_KEY environment variable.")
            self._client = OpenAI(api_key=api_key)
        except ImportError:
            raise ImportError("pip install openai")
        return self._client

    def predict(self,
                comps    : "PromptComponents",
                selected : List["NodeScore"]) -> Tuple[str, str]:
        client = self._get_client()

        messages = [
            {"role": "system", "content": comps.system_msg},
            {"role": "user",   "content": comps.user_msg},
        ]

        for attempt in range(self.retry_attempts):
            try:
                resp = client.chat.completions.create(
                    model       = self.model,
                    messages    = messages,
                    temperature = self.temperature,
                    max_tokens  = self.max_tokens,
                )
                raw = resp.choices[0].message.content.strip()
                return raw, f"openai:{self.model}"
            except Exception as e:
                if attempt < self.retry_attempts - 1:
                    print(f"  API error ({e}), "
                          f"retrying in {self.retry_delay}s …")
                    time.sleep(self.retry_delay)
                else:
                    raise
        return "", f"openai:{self.model}"


# ============================================================
# 5.5  LLMPredictor — unified interface
# ============================================================

class BackendType(Enum):
    FALLBACK     = "fallback"
    HUGGINGFACE  = "huggingface"
    OPENAI       = "openai"

class LLMPredictor:
    """
    Orchestrates the full per-node prediction pipeline:
      SubgraphInfo → select → encode → predict → parse

    Automatically falls back to the next available backend
    if the primary fails.

    Parameters
    ----------
    extractor   : SubgraphExtractor   (Phase 2)
    selector    : AdaptiveNodeSelector (Phase 3)
    encoder     : GraphTextEncoder    (Phase 4)
    parser      : PromptParser        (Phase 4)
    data        : full Cora Data object
    backend     : BackendType enum
    k           : hop depth for subgraph extraction
    top_k_nodes : decisive nodes passed to LLM
    """

    def __init__(self,
                 extractor   ,
                 selector    ,
                 encoder     ,
                 parser      ,
                 data        ,
                 backend     : BackendType = BackendType.FALLBACK,
                 k           : int   = 2,
                 top_k_nodes : int   = 8,
                 gnn_preds   : Optional[torch.Tensor] = None,
                 extract_fn  : Optional[Callable[[int], object]] = None):

        self.extractor    = extractor
        self.selector     = selector
        self.encoder      = encoder
        self.parser       = parser
        self.data         = data
        self.k            = k
        self.top_k_nodes  = top_k_nodes
        self.extract_fn   = extract_fn

        # Build backend stack (primary + fallback)
        assert gnn_preds is not None or hasattr(selector, "_gnn_preds"), \
            "Provide gnn_preds or ensure selector has _gnn_preds"
        self._fallback = FallbackBackend(
            data,
            gnn_preds if gnn_preds is not None
            else selector._gnn_preds
        )

        if backend == BackendType.OPENAI:
            self._primary = OpenAIBackend()
        elif backend == BackendType.HUGGINGFACE:
            self._primary = HuggingFaceBackend()
        else:
            self._primary = self._fallback   # same object, no API

    # ----------------------------------------------------------
    def predict_node(self,
                     node_id: int) -> PredictionResult:
        """Run the full pipeline for a single node."""
        t0 = time.time()

        # Phase 2 → Phase 3 → Phase 4
        if self.extract_fn is not None:
            info = self.extract_fn(node_id)
        else:
            info = self.extractor.extract(node_id, self.k)
        selected = self.selector.select(info,
                                        top_k=self.top_k_nodes)
        comps    = self.encoder.encode(info, selected, self.data)

        # Phase 5: predict
        try:
            raw, backend_name = self._primary.predict(
                comps, selected)
        except Exception as e:
            print(f"  Primary backend failed ({e}), "
                  f"using fallback.")
            raw, backend_name = self._fallback.predict(
                comps, selected)

        latency_ms = (time.time() - t0) * 1000

        # Parse response → class index
        pred_idx  = self.parser.parse(raw)
        true_idx  = self.data.y[node_id].item()
        pred_name = (CORA_CLASSES[pred_idx]
                     if pred_idx is not None else None)

        return PredictionResult(
            node_id      = node_id,
            true_label   = true_idx,
            pred_label   = pred_idx,
            pred_name    = pred_name,
            true_name    = CORA_CLASSES[true_idx],
            correct = (pred_idx is not None and pred_idx == true_idx),
            backend      = backend_name,
            latency_ms   = latency_ms,
            raw_response = raw,
            prompt_chars = len(comps.full_prompt),
            num_selected = len(selected),
        )

    # ----------------------------------------------------------
    def predict_batch(self,
                      node_list   : List[int],
                      verbose     : bool = True,
                      log_every   : int  = 10
                      ) -> List[PredictionResult]:
        """Run predict_node for every node in node_list."""
        results = []
        for i, node_id in enumerate(node_list):
            res = self.predict_node(node_id)
            results.append(res)
            if verbose and (i + 1) % log_every == 0:
                acc = sum(r.correct for r in results) / max(len(results),1)
                print(f"  [{i+1:4d}/{len(node_list)}] "
                      f"running acc={acc:.3f}  {res}")
        return results


# ============================================================
# 5.6  Run Phase 5 (only when executed as main — not on import)
# ============================================================

if __name__ == "__main__":
    print("=" * 60)
    print("Phase 5 — LLM Prediction Demo")
    print("=" * 60)

    test_nodes = data.test_mask.nonzero(as_tuple=True)[0][:5].tolist()

    predictor = LLMPredictor(
        extractor=extractor,
        selector=selector,
        encoder=encoder,
        parser=parser,
        data=data,
        backend=BackendType.FALLBACK,
        k=2,
        top_k_nodes=8,
    )

    results = predictor.predict_batch(test_nodes, verbose=True)

    print("\nResults:\n")
    for r in results:
        print(
            f"Node {r.node_id} | True: {r.true_name} | "
            f"Pred: {r.pred_name} | Correct: {r.correct}"
        )