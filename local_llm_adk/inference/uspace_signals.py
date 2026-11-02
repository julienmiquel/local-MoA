"""
U-Space & U-Lens Single-Pass Uncertainty and Prediction Quality Signal Detector.

Implements the geometric and distributional uncertainty estimators from:
  "U-Space: Uncovering When and Why Uncertainty Arises in Language Models"
  (Braun et al., 2026 — https://github.com/s2labres/U-Space, arXiv:2610.09087)

Core components:
1. 4-Category U-Space Taxonomy (`CONE_D = 4`):
   - `ambiguity`: multiple valid interpretations / underspecified phrasing
   - `incompleteness`: missing premise, unanchored reference (e.g. current date), unknown fact
   - `conflicting_evidence`: contradictory claims, mid-trace self-refutation, paradox
   - `general_uncertainty`: epistemic doubt, low-confidence guessing
2. Symmetric Löwdin Orthonormalization (`lowdin(M)`):
   Builds an orthonormal basis U in R^{H x 4} directly from the native GGUF model's
   RMSNorm-weighted unembedding rows (w_v = gamma * W_{U,v}) using the anchor and pole
   lexicons from `data/uspace_terms.yaml`.
3. Cone Alignment (`a_cone`) & Simplex Shares (`shares`):
   Projects token unembedding distributions onto U in R^4 and computes the positive-orthant
   softplus norm A_cone and 4-simplex category shares.
4. All 8 Single-Pass U-Space Estimators (`src/methods/`):
   - `ulens` (U-Lens = A_cone * predictive_entropy) & length-debiased `ulens_debiased`
   - `a_cone`
   - `predictive_entropy` (mean top-K token entropy)
   - `max_entropy` (focal peak token entropy)
   - `mean_nll` (mean negative log-likelihood of sampled tokens)
   - `deepconf` (mean negative top-K logprob)
   - `self_certainty` (negative KL divergence from uniform over top-K)
   - `msp` (negative first-token maximum softmax probability)
5. Focal Hallucination & Quality Anomaly Detection:
   Combines U-Space geometry and token-level entropy spikes to detect:
   - Corrupted out-of-script token spans during low-confidence entity/taxonomy recall
   - Mid-generation self-contradictions (early guessed formula/answer refuted later in trace)
   - Unverified high-entropy numeric / unit-conversion claims
   - Unanchored temporal/missing-premise guesses
   - False capability/safety refusals on benign prompts
   - Abrupt mid-sentence truncations (`finish_reason == "length"`)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
import os
from pathlib import Path
import struct
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

USPACE_CATEGORIES: Tuple[str, str, str, str] = (
    "ambiguity",
    "incompleteness",
    "conflicting_evidence",
    "general_uncertainty",
)
CONE_D: int = 4
TOPK_DEFAULT: int = 20

# Official anchor and pole word lists from s2labres/U-Space/data/uspace_terms.yaml
USPACE_TERMS: Dict[str, Dict[str, List[str]]] = {
    "ambiguity": {
        "anchors": [
            "ambiguity", "ambiguous", "baffling", "bizarre", "confusing",
            "impossible", "incoherent", "incomprehensible", "perplexity",
            "puzzling", "unclear", "unexpected", "unpredictable",
        ],
        "poles": [
            "achievable", "annually", "appropriately", "blocking", "bounded",
            "caused", "causing", "clarifies", "clarifying", "clarity",
            "classifies", "clear", "commanded", "completly", "comprises",
            "concise", "condemned", "consists", "continues", "decree", "deem",
            "definetly", "definite", "delivers", "demonstrable",
            "differentiates", "doable", "doubtless", "enforced", "especially",
            "evidently", "exactness", "exemplifies", "explains", "explicitly",
            "exposing", "extensively", "extremely", "extremly", "failed",
            "full", "fundamentally", "guided", "hugely", "illustrates",
            "implicitly", "inescapable", "inevitable", "insight",
            "instructing", "intrinsically", "invariable", "irrefutable",
            "irrefutably", "literally", "mandated", "mandating", "must",
            "often", "precision", "predictable", "quoting", "realise",
            "realising", "robbed", "seeing", "signaling", "specifying",
            "straightforward", "submitted", "surely", "tell", "telling",
            "thoroughly", "transparent", "transpired", "tremendously",
            "unchanging", "underline", "understood", "welldefined", "wholly",
        ],
    },
    "incompleteness": {
        "anchors": [
            "incomplete", "inconceivable", "mysteries", "mysterious",
            "mystery", "unanticipated", "uncharted", "undetermined",
            "undiscovered", "unexplained", "unidentified", "unknown",
            "unrecognized", "unusual",
        ],
        "poles": [
            "accountable", "accounted", "adequately", "apologise", "attained",
            "attended", "certification", "certified", "complete", "completed",
            "completeness", "consequences", "corrected", "covered", "dead",
            "declare", "determined", "discarded", "distributed", "done",
            "enable", "enlisted", "essential", "everyday", "excluded",
            "exempted", "exists", "expected", "finalized", "finalizing",
            "finished", "fulfill", "fulfilled", "greatest", "guaranteeing",
            "happen", "highlighted", "hiring", "identified", "improvements",
            "indicate", "indicates", "informing", "inspecting",
            "institutionalized", "integral", "interested", "isolated",
            "killed", "known", "knows", "maintained", "nailed", "necessary",
            "never", "persistently", "presence", "progressed", "proving",
            "qualifies", "ready", "recalled", "recognize", "referencing",
            "requirements", "requires", "responded", "solved", "solves",
            "specifics", "superseded", "unavailable", "unconditional",
            "undeniable", "undisputed", "unmistakably", "unquestionable",
            "unquestionably", "unquestioning", "untouchable", "verification",
            "verifies", "verify", "verifying",
        ],
    },
    "conflicting_evidence": {
        "anchors": [
            "conflicting", "consensus", "contentious", "contradictory",
            "contrary", "controversial", "dispute", "fallacy", "incompatible",
            "inconclusive", "incongruity", "inconsistent", "irreconcilable",
            "misconception", "misleading", "paradox", "paradoxical",
        ],
        "poles": [
            "absolute", "absolutely", "absolutist", "accuracy", "adamantly",
            "affirmative", "aforementioned", "agreed", "agreement", "agrees",
            "analyses", "articulating", "asserted", "attacks", "captures",
            "centred", "citing", "claim", "concluded", "concludes",
            "conclusion", "conclusions", "conclusive", "condemns", "confirmed",
            "consensus", "consent", "convictions", "corresponds", "declared",
            "declares", "deduced", "definitive", "equates", "eradicated",
            "evidenced", "evidences", "exact", "exactly", "exclude",
            "exclusively", "exhibiting", "factual", "factually", "false",
            "imminent", "inappropriate", "indisputably", "indubitably",
            "insists", "kills", "mainly", "manifesto", "measures", "noon",
            "precisely", "predominately", "prefers", "prohibits", "proof",
            "published", "quantified", "referenced", "refuse", "reliably",
            "report", "researched", "resolved", "resolves", "ruling",
            "scored", "seconded", "severing", "strongest", "substantiated",
            "totality", "truth", "unambiguously", "unanimous", "undoubtedly",
            "verified", "witnessed", "works", "yep",
        ],
    },
    "general_uncertainty": {
        "anchors": [
            "debatable", "deceptive", "doubtful", "dubious", "flaw",
            "implausible", "improbable", "misbelief", "skeptic", "surprise",
            "surprising", "suspect", "suspicion", "uncertain", "uncertainty",
            "unconvincing", "unreliable",
        ],
        "poles": [
            "acknowledged", "admitting", "affirm", "affirming", "afforded",
            "approve", "approved", "approves", "assisted", "assuredly",
            "assures", "belief", "believing", "carefully", "ceases",
            "certain", "certainty", "certify", "cognizant", "commended",
            "commit", "commitment", "committing", "compelled", "confident",
            "confirmations", "confirming", "confirms", "considerably",
            "convinces", "credible", "credibly", "decided", "decidedly",
            "decisive", "decisively", "deliberately", "denies", "dignified",
            "doubtlessly", "emphasized", "emphatic", "ensured",
            "establishing", "favours", "finalize", "firm", "forced",
            "founded", "granted", "guarantee", "guaranteed", "guarantees",
            "highly", "honestly", "ideal", "improves", "insist", "landed",
            "notably", "noticeable", "originally", "positive", "positives",
            "positivity", "predicated", "predominantly", "preferable",
            "proactively", "proclaiming", "promised", "promises", "proves",
            "purchases", "reaffirm", "reaffirmed", "reciprocated",
            "recommended", "resolute", "restored", "satisfies", "secured",
            "solidified", "solution", "stopped", "succeeded", "supportive",
            "testified", "truly", "trust", "trusted", "unequivocally",
            "validated", "validates", "validating", "vow", "vowed", "waived",
        ],
    },
}

# Bilingual lexical cues for fallback and centered category scoring
LEXICAL_CATEGORY_CUES: Dict[str, Tuple[str, ...]] = {
    "ambiguity": (
        "ambiguous", "ambiguity", "unclear", "vague", "interpretations",
        "depends on what you mean", "could refer to", "multiple meanings",
        "ambigu", "ambiguïté", "plusieurs interprétations", "double sens",
    ),
    "incompleteness": (
        "incomplete", "missing", "unspecified", "undetermined", "unknown",
        "not provided", "without knowing", "cannot determine without",
        "current date", "incomplet", "manquant", "non précisé", "inconnu",
        "sans connaître", "dépend de la date",
    ),
    "conflicting_evidence": (
        "conflicting", "contradictory", "inconsistent", "paradox", "disputed",
        "is incorrect", "that's wrong", "not in the sequence", "however, let",
        "contradictoire", "incohérent", "paradoxe", "est incorrect",
    ),
    "general_uncertainty": (
        "uncertain", "doubtful", "dubious", "unlikely", "probably", "perhaps",
        "possibly", "roughly", "approximately", "incertain", "douteux",
        "probablement", "peut-être", "environ", "approximativement",
    ),
}


def unit(a: np.ndarray) -> np.ndarray:
    """Row-wise / vector L2 normalization matching s2labres/U-Space/src/uspace.py."""
    a = np.asarray(a, dtype=np.float64)
    return a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-9)


def lowdin(M: np.ndarray) -> np.ndarray:
    """
    Symmetric Löwdin orthonormalization U = M (M^T M)^{-1/2} with sign alignment.
    Exact implementation from s2labres/U-Space/src/uspace.py.
    """
    M = np.asarray(M, dtype=np.float64)
    w, V = np.linalg.eigh(M.T @ M)
    U = M @ (V @ np.diag(np.maximum(w, 1e-12) ** -0.5) @ V.T)
    signs = np.sign(np.einsum("hc,hc->c", U, M))
    signs = np.where(signs == 0, 1.0, signs)
    return U * signs[None, :]


def a_cone(z: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes positive-orthant Cone Alignment A_cone and 4-simplex shares.
    Exact implementation from s2labres/U-Space/src/uspace.py:
      z_hat = z / (||z||_2 + 1e-30)
      g = log(1 + exp(sqrt(4) * z_hat))
      A_cone = ||g||_2
      shares = g / sum(g)
    """
    z_arr = np.asarray(z, dtype=np.float64)
    z_hat = z_arr / (np.linalg.norm(z_arr, axis=-1, keepdims=True) + 1e-30)
    g = np.log1p(np.exp(math.sqrt(CONE_D) * z_hat))
    ac = np.linalg.norm(g, axis=-1)
    sh = g / (np.sum(g, axis=-1, keepdims=True) + 1e-30)
    return ac, sh


# ---------------------------------------------------------------------------
# Native GGUF Unembedding Reader & Löwdin Basis Cache
# ---------------------------------------------------------------------------

_GGUF_SCALAR_READERS: Dict[int, Tuple[str, int]] = {
    0: ("<B", 1),
    1: ("<b", 1),
    2: ("<H", 2),
    3: ("<h", 2),
    4: ("<I", 4),
    5: ("<i", 4),
    6: ("<f", 4),
    7: ("<?", 1),
    10: ("<Q", 8),
    11: ("<q", 8),
    12: ("<d", 8),
}


def _gguf_read_str(f: Any) -> str:
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", errors="replace")


def _gguf_skip_val(f: Any, vtype: int) -> None:
    if vtype == 8:
        n = struct.unpack("<Q", f.read(8))[0]
        f.seek(n, 1)
    elif vtype == 9:
        atype, alen = struct.unpack("<IQ", f.read(12))
        if atype in _GGUF_SCALAR_READERS:
            f.seek(alen * _GGUF_SCALAR_READERS[atype][1], 1)
        else:
            for _ in range(alen):
                _gguf_skip_val(f, atype)
    else:
        f.seek(_GGUF_SCALAR_READERS[vtype][1], 1)


def _dequant_q4_k_rows(raw_bytes: bytes, H: int, n_rows: int = 1) -> np.ndarray:
    """Dequantizes `n_rows` contiguous rows of GGML_TYPE_Q4_K (type 12, 144 bytes per 256 elements) -> (n_rows, H)."""
    n_blocks = n_rows * (H // 256)
    dt = np.dtype([("d", "<f2"), ("dmin", "<f2"), ("scales", "u1", (12,)), ("qs", "u1", (128,))])
    blocks = np.frombuffer(raw_bytes, dtype=dt, count=n_blocks)
    d = blocks["d"].astype(np.float32)
    dmin = blocks["dmin"].astype(np.float32)
    sc = blocks["scales"]
    qs = blocks["qs"]
    out = np.empty((n_blocks, 256), dtype=np.float32)
    for is_idx in range(8):
        if is_idx < 4:
            sc_val = (sc[:, is_idx] & 63).astype(np.float32)
            m_val = (sc[:, is_idx + 4] & 63).astype(np.float32)
        else:
            sc_val = ((sc[:, is_idx + 4] & 0x0F) | ((sc[:, is_idx - 4] >> 6) << 4)).astype(np.float32)
            m_val = ((sc[:, is_idx + 4] >> 4) | ((sc[:, is_idx - 0] >> 6) << 4)).astype(np.float32)
        q_chunk = qs[:, (is_idx // 2) * 32 : (is_idx // 2 + 1) * 32]
        if is_idx % 2 == 0:
            q_nib = (q_chunk & 0x0F).astype(np.float32)
        else:
            q_nib = (q_chunk >> 4).astype(np.float32)
        out[:, is_idx * 32 : (is_idx + 1) * 32] = (d * sc_val)[:, None] * q_nib - (dmin * m_val)[:, None]
    return out.reshape(n_rows, H)


def _dequant_q6_k_rows(raw_bytes: bytes, H: int, n_rows: int = 1) -> np.ndarray:
    """Dequantizes `n_rows` contiguous rows of GGML_TYPE_Q6_K (type 14, 210 bytes per 256 elements) -> (n_rows, H)."""
    n_blocks = n_rows * (H // 256)
    dt = np.dtype([("ql", "u1", (128,)), ("qh", "u1", (64,)), ("scales", "i1", (16,)), ("d", "<f2")])
    blocks = np.frombuffer(raw_bytes, dtype=dt, count=n_blocks)
    d = blocks["d"].astype(np.float32)
    ql = blocks["ql"]
    qh = blocks["qh"]
    sc = blocks["scales"].astype(np.float32)
    out = np.empty((n_blocks, 256), dtype=np.float32)
    for half in range(2):
        ql_h = ql[:, half * 64 : (half + 1) * 64]
        qh_h = qh[:, half * 32 : (half + 1) * 32]
        sc_h = sc[:, half * 8 : (half + 1) * 8]
        q1 = ((ql_h[:, 0:32] & 0x0F) | (((qh_h >> 0) & 3) << 4)).astype(np.float32) - 32.0
        q2 = ((ql_h[:, 32:64] & 0x0F) | (((qh_h >> 2) & 3) << 4)).astype(np.float32) - 32.0
        q3 = ((ql_h[:, 0:32] >> 4) | (((qh_h >> 4) & 3) << 4)).astype(np.float32) - 32.0
        q4 = ((ql_h[:, 32:64] >> 4) | (((qh_h >> 6) & 3) << 4)).astype(np.float32) - 32.0
        base = half * 128
        for is_b in range(2):
            sl = slice(is_b * 16, (is_b + 1) * 16)
            out[:, base + 0 + is_b * 16 : base + 16 + is_b * 16] = (d * sc_h[:, is_b + 0])[:, None] * q1[:, sl]
            out[:, base + 32 + is_b * 16 : base + 48 + is_b * 16] = (d * sc_h[:, is_b + 2])[:, None] * q2[:, sl]
            out[:, base + 64 + is_b * 16 : base + 80 + is_b * 16] = (d * sc_h[:, is_b + 4])[:, None] * q3[:, sl]
            out[:, base + 96 + is_b * 16 : base + 112 + is_b * 16] = (d * sc_h[:, is_b + 6])[:, None] * q4[:, sl]
    return out.reshape(n_rows, H)


def _dequant_q8_0_rows(raw_bytes: bytes, H: int, n_rows: int = 1) -> np.ndarray:
    """Dequantizes `n_rows` contiguous rows of GGML_TYPE_Q8_0 (type 8, 34 bytes per 32 elements) -> (n_rows, H)."""
    n_blocks = n_rows * (H // 32)
    dt = np.dtype([("d", "<f2"), ("qs", "i1", (32,))])
    blocks = np.frombuffer(raw_bytes, dtype=dt, count=n_blocks)
    d = blocks["d"].astype(np.float32)[:, None]
    qs = blocks["qs"].astype(np.float32)
    return (d * qs).reshape(n_rows, H)


def _dequant_rows(raw_bytes: bytes, H: int, n_rows: int, ttype: int) -> np.ndarray:
    """Dispatch GGUF tensor type -> (n_rows, H) float32 (0=F32, 1=F16, 8=Q8_0, 12=Q4_K, 14=Q6_K)."""
    if ttype == 12:
        return _dequant_q4_k_rows(raw_bytes, H, n_rows)
    if ttype == 14:
        return _dequant_q6_k_rows(raw_bytes, H, n_rows)
    if ttype == 8:
        return _dequant_q8_0_rows(raw_bytes, H, n_rows)
    if ttype == 1:
        return np.frombuffer(raw_bytes, dtype="<f2", count=n_rows * H).astype(np.float32).reshape(n_rows, H)
    return np.frombuffer(raw_bytes, dtype="<f4", count=n_rows * H).reshape(n_rows, H)


def _dequant_q4_k_row(raw_bytes: bytes, H: int) -> np.ndarray:
    return _dequant_q4_k_rows(raw_bytes, H, 1).reshape(H)


def _dequant_q6_k_row(raw_bytes: bytes, H: int) -> np.ndarray:
    return _dequant_q6_k_rows(raw_bytes, H, 1).reshape(H)


def _dequant_q8_0_row(raw_bytes: bytes, H: int) -> np.ndarray:
    return _dequant_q8_0_rows(raw_bytes, H, 1).reshape(H)




# Cache disque de la table projetée Q = unit(W ⊙ γ) U ∈ R^{V×4} — même format binaire que le serveur Rust
# (`rust_llama_server/src/uspace.rs`, `USP4` v1) : le premier des deux (serveur ou Python) qui charge un GGUF
# construit la table, l'autre la relit (≈ 2 ms pour 4 Mio au lieu de ≈ 2 s de parsing GGUF + dequant + Löwdin).
USP4_MAGIC = b"USP4"
USP4_VERSION = 1


def uspace_cache_path(gguf_path: str) -> Optional[Path]:
    """`<models_dir>/.uspace_cache/<stem>-<size>-<mtime>.usp4` (identique à `uspace::cache_path` côté Rust)."""
    try:
        p = Path(gguf_path).resolve()
        st = p.stat()
    except OSError:
        return None
    env_dir = os.environ.get("LLAMA_USPACE_CACHE_DIR")
    cache_dir = Path(env_dir) if env_dir else Path(gguf_path).resolve().parent / ".uspace_cache"
    if not env_dir:
        # le lien symbolique vit dans models/gguf : le cache du serveur y est aussi
        link_dir = Path(gguf_path).parent / ".uspace_cache"
        if link_dir.exists():
            cache_dir = link_dir
    return cache_dir / f"{p.stem}-{st.st_size}-{int(st.st_mtime)}.usp4"


class GGUFUSpaceBasis:
    """
    Löwdin-orthonormalized U-Space basis U in R^{H x 4} extracted directly from a local GGUF model's
    unembedding and output_norm tensors, materialised as the projected table Q in R^{V x 4} (float32).

    Loading order: shared `.usp4` disk cache (written by this class or by `llama-server-rs`) ->
    full build from the GGUF (vectorised chunked dequantisation) + cache write.
    """

    def __init__(self, gguf_path: str) -> None:
        self.gguf_path = gguf_path
        self.tokens: List[str] = []
        self.tok2id: Dict[str, int] = {}
        self.hidden_dim: int = 0
        self.vocab_size: int = 0
        self._emb_offset: int = 0
        self._emb_type: int = 0
        self._row_bytes: int = 0
        self._gamma: Optional[np.ndarray] = None
        self.U: Optional[np.ndarray] = None
        self.table: Optional[np.ndarray] = None  # (V, 4) float32
        self.z_neutral: np.ndarray = np.zeros(CONE_D, dtype=np.float64)
        self.anchor_pole_stats: Dict[str, Tuple[int, int]] = {}
        self.source: str = ""
        self.from_cache: bool = False
        self.build_ms: float = 0.0
        t0 = time.perf_counter()
        cache = uspace_cache_path(gguf_path)
        if cache is not None and cache.exists() and self._load_usp4(cache):
            self.from_cache = True
        else:
            with open(gguf_path, "rb") as f:
                self._file = f
                self._load_header_and_basis()
                self.table = self._project_all_rows()
            self._file = None
            if cache is not None:
                try:
                    self._write_usp4(cache)
                except OSError:
                    pass
        self.build_ms = (time.perf_counter() - t0) * 1000.0

    # ------------------------------------------------------------------ cache .usp4
    def _load_usp4(self, cache: Path) -> bool:
        try:
            data = cache.read_bytes()
        except OSError:
            return False
        if len(data) < 16 or data[:4] != USP4_MAGIC:
            return False
        version, vocab, hidden = struct.unpack_from("<III", data, 4)
        if version != USP4_VERSION:
            return False
        off = 16
        z = np.frombuffer(data, dtype="<f4", count=CONE_D, offset=off).astype(np.float64)
        off += 4 * CONE_D
        stats = struct.unpack_from("<" + "I" * (2 * CONE_D), data, off)
        off += 4 * 2 * CONE_D
        (slen,) = struct.unpack_from("<I", data, off)
        off += 4
        source = data[off : off + slen].decode("utf-8", errors="replace")
        off += slen
        need = vocab * CONE_D * 4
        if len(data) < off + need:
            return False
        table = np.frombuffer(data, dtype="<f4", count=vocab * CONE_D, offset=off).reshape(vocab, CONE_D)
        self.vocab_size = int(vocab)
        self.hidden_dim = int(hidden)
        self.z_neutral = z
        self.table = np.ascontiguousarray(table)
        self.source = source
        self.anchor_pole_stats = {cat: (int(stats[2 * i]), int(stats[2 * i + 1])) for i, cat in enumerate(USPACE_CATEGORIES)}
        return True

    def _write_usp4(self, cache: Path) -> None:
        if self.table is None:
            return
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_suffix(".usp4.tmp")
        with open(tmp, "wb") as f:
            f.write(USP4_MAGIC)
            f.write(struct.pack("<III", USP4_VERSION, self.vocab_size, self.hidden_dim))
            f.write(np.asarray(self.z_neutral, dtype="<f4").tobytes())
            stats: List[int] = []
            for cat in USPACE_CATEGORIES:
                a, p = self.anchor_pole_stats.get(cat, (0, 0))
                stats.extend([int(a), int(p)])
            f.write(struct.pack("<" + "I" * (2 * CONE_D), *stats))
            src = self.source.encode("utf-8")
            f.write(struct.pack("<I", len(src)))
            f.write(src)
            f.write(np.ascontiguousarray(self.table, dtype="<f4").tobytes())
        os.replace(tmp, cache)

    # ------------------------------------------------------------------ construction depuis le GGUF
    def _load_header_and_basis(self) -> None:
        f = self._file
        f.seek(0)
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Not a valid GGUF file: {self.gguf_path}")
        _version, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        alignment = 32
        for _ in range(n_kv):
            k = _gguf_read_str(f)
            vtype = struct.unpack("<I", f.read(4))[0]
            if k == "tokenizer.ggml.tokens" and vtype == 9:
                _atype, alen = struct.unpack("<IQ", f.read(12))
                self.tokens = [_gguf_read_str(f) for _ in range(alen)]
            elif k == "general.alignment" and vtype == 4:
                alignment = struct.unpack("<I", f.read(4))[0]
            else:
                _gguf_skip_val(f, vtype)

        tensors: Dict[str, Tuple[List[int], int, int]] = {}
        for _ in range(n_tensors):
            tname = _gguf_read_str(f)
            ndims = struct.unpack("<I", f.read(4))[0]
            dims = [struct.unpack("<Q", f.read(8))[0] for _ in range(ndims)]
            ttype, offset = struct.unpack("<IQ", f.read(12))
            tensors[tname] = (dims, ttype, offset)

        data_offset = (f.tell() + alignment - 1) // alignment * alignment
        self.tok2id = {t: i for i, t in enumerate(self.tokens)}

        # Prefer output.weight if present and supported; otherwise tied token_embd.weight
        supported_types = {0, 1, 8, 12, 14}
        if "output.weight" in tensors and tensors["output.weight"][1] in supported_types:
            tensor_name = "output.weight"
        elif "token_embd.weight" in tensors and tensors["token_embd.weight"][1] in supported_types:
            tensor_name = "token_embd.weight"
        else:
            raise ValueError(f"No supported unembedding tensor in {self.gguf_path}")
        dims, ttype, rel_off = tensors[tensor_name]

        self.hidden_dim = int(dims[0])
        self.vocab_size = int(dims[1])
        self._emb_type = int(ttype)
        self._emb_offset = int(data_offset + rel_off)
        self.source = f"{tensor_name}@{Path(self.gguf_path).resolve().name}"

        if ttype == 12:  # Q4_K
            self._row_bytes = (self.hidden_dim // 256) * 144
        elif ttype == 14:  # Q6_K
            self._row_bytes = (self.hidden_dim // 256) * 210
        elif ttype == 8:  # Q8_0
            self._row_bytes = (self.hidden_dim // 32) * 34
        elif ttype == 1:  # F16
            self._row_bytes = self.hidden_dim * 2
        elif ttype == 0:  # F32
            self._row_bytes = self.hidden_dim * 4

        if "output_norm.weight" in tensors and tensors["output_norm.weight"][1] == 0:
            norm_off = data_offset + tensors["output_norm.weight"][2]
            f.seek(norm_off)
            self._gamma = np.frombuffer(f.read(self.hidden_dim * 4), dtype="<f4").astype(np.float64)
        else:
            self._gamma = np.ones(self.hidden_dim, dtype=np.float64)

        cols: List[np.ndarray] = []
        midpoints: List[np.ndarray] = []
        for cat in USPACE_CATEGORIES:
            a_ids = [tid for tid in (self.find_single_token_id(w) for w in USPACE_TERMS[cat]["anchors"]) if tid is not None]
            p_ids = [tid for tid in (self.find_single_token_id(w) for w in USPACE_TERMS[cat]["poles"]) if tid is not None]
            self.anchor_pole_stats[cat] = (len(a_ids), len(p_ids))
            a_vecs = np.stack([self._get_unit_unembedding(i) for i in a_ids], axis=0)
            p_vecs = np.stack([self._get_unit_unembedding(i) for i in p_ids], axis=0)
            a_mean = a_vecs.mean(axis=0)
            p_mean = p_vecs.mean(axis=0)
            midpoints.append(0.5 * (a_mean + p_mean))
            cols.append(unit(a_mean - p_mean))

        M = np.stack(cols, axis=1)  # (H, 4)
        self.U = lowdin(M)  # (H, 4)
        self.z_neutral = np.stack(midpoints, axis=0).mean(axis=0) @ self.U

    def _project_all_rows(self, chunk_rows: int = 2048) -> np.ndarray:
        """Q[v] = unit(w_v ⊙ γ) @ U pour toutes les lignes, par blocs (dequantisation vectorisée)."""
        assert self.U is not None and self._gamma is not None
        f = self._file
        table = np.empty((self.vocab_size, CONE_D), dtype=np.float32)
        gamma = self._gamma.astype(np.float32)
        U32 = self.U.astype(np.float32)
        for start in range(0, self.vocab_size, chunk_rows):
            n = min(chunk_rows, self.vocab_size - start)
            f.seek(self._emb_offset + start * self._row_bytes)
            raw = f.read(n * self._row_bytes)
            rows = _dequant_rows(raw, self.hidden_dim, n, self._emb_type) * gamma[None, :]
            norms = np.linalg.norm(rows, axis=1, keepdims=True) + 1e-9
            table[start : start + n] = (rows / norms) @ U32
        return table

    def find_single_token_id(self, word: str) -> Optional[int]:
        """Resolves a word to its single-token ID across SentencePiece ('▁') and BPE ('Ġ') vocabularies."""
        for pfx in ("\u2581", "\u0120", ""):
            cand = pfx + word
            if cand in self.tok2id:
                return self.tok2id[cand]
        return None

    def _get_unit_unembedding(self, tid: int) -> np.ndarray:
        if tid < 0 or tid >= self.vocab_size:
            return np.zeros(self.hidden_dim, dtype=np.float64)
        self._file.seek(self._emb_offset + tid * self._row_bytes)
        raw = self._file.read(self._row_bytes)
        vec = _dequant_rows(raw, self.hidden_dim, 1, self._emb_type).reshape(self.hidden_dim)
        return unit(vec.astype(np.float64) * self._gamma)

    def project_token_id(self, tid: int) -> np.ndarray:
        """Returns the 4D U-Space coordinate q_v = unit(w_v) @ U for token ID `tid` (table lookup)."""
        if self.table is None or tid < 0 or tid >= self.vocab_size:
            return np.zeros(CONE_D, dtype=np.float64)
        return self.table[tid].astype(np.float64)

    def project_token_ids(self, ids: np.ndarray) -> np.ndarray:
        """Vectorised lookup: ids (…,) int -> (…, 4) float64 ; invalid ids (< 0 or >= V) map to 0."""
        ids = np.asarray(ids)
        if self.table is None:
            return np.zeros(ids.shape + (CONE_D,), dtype=np.float64)
        valid = (ids >= 0) & (ids < self.vocab_size)
        out = self.table[np.where(valid, ids, 0)].astype(np.float64)
        out[~valid] = 0.0
        return out




_BASIS_CACHE: Dict[str, Optional[GGUFUSpaceBasis]] = {}


def _resolve_gguf_path(model: str) -> Optional[str]:
    """Resolves a model tag (e.g. 'gemma3n:e4b') to its local GGUF file path."""
    if not model:
        return None
    norm = model.strip().lower().replace(":", "_").replace("-", "_")
    repo_root = Path(__file__).resolve().parents[2]
    gguf_dir = repo_root / "models" / "gguf"
    if not gguf_dir.exists():
        return None
    direct_map = {
        "gemma3n_e4b": "gemma3n_e4b.gguf",
        "gemma3n_e2b": "gemma3n_e4b.gguf",
        "qwen2.5_7b": "qwen2.5_7b.gguf",
        "qwen2.5_3b": "qwen2.5_3b.gguf",
        "qwen2.5_0.5b": "qwen2.5_0.5b.gguf",
    }
    for key, fname in direct_map.items():
        if key in norm and (gguf_dir / fname).exists():
            return str(gguf_dir / fname)
    for p in gguf_dir.glob("*.gguf"):
        stem_norm = p.stem.lower().replace("-", "_")
        if stem_norm in norm or (len(norm) >= 8 and norm in stem_norm):
            return str(p)
    # The gemma3n basis is only valid for Gemma-family models, which share the same 262 144-token
    # tokenizer (gemma4 token ids map 1:1 onto the gemma3n vocabulary). Projecting the token ids of
    # another family onto it would be meaningless: those models fall back to the lexical U-Space vectors.
    default_p = gguf_dir / "gemma3n_e4b.gguf"
    if "gemma" in norm and default_p.exists():
        return str(default_p)
    return None


def get_uspace_basis(model: str = "gemma3n:e4b") -> Optional[GGUFUSpaceBasis]:
    """Returns the cached GGUFUSpaceBasis for `model`, or None if unavailable."""
    gguf_path = _resolve_gguf_path(model)
    if not gguf_path:
        return None
    if gguf_path not in _BASIS_CACHE:
        try:
            _BASIS_CACHE[gguf_path] = GGUFUSpaceBasis(gguf_path)
        except Exception:
            _BASIS_CACHE[gguf_path] = None
    return _BASIS_CACHE[gguf_path]


# ---------------------------------------------------------------------------
# U-Space Trace Signals Dataclass & Computation
# ---------------------------------------------------------------------------

@dataclass
class USpaceSignals:
    """
    Complete single-pass U-Space & U-Lens uncertainty telemetry for an LLM generation.
    """
    # Core U-Space geometric & hybrid estimators (Braun et al., 2026)
    a_cone: float = 0.0
    ulens: float = 0.0
    ulens_debiased: float = 0.0
    predictive_entropy: float = 0.0
    max_entropy: float = 0.0
    p95_entropy: float = 0.0
    mean_nll: float = 0.0
    deepconf: float = 0.0
    self_certainty: float = 0.0
    msp: float = -1.0

    # 4-Simplex taxonomy distribution
    shares: Dict[str, float] = field(default_factory=dict)
    centered_cone_scores: Dict[str, float] = field(default_factory=dict)
    dominant_category: str = "general_uncertainty"

    # Focal token-level uncertainty & span localization (IMP-06)
    n_tokens: int = 0
    focal_numeric_max_entropy: float = 0.0
    focal_numeric_mean_entropy: float = 0.0
    focal_entity_max_entropy: float = 0.0
    peak_entropy_token_idx: int = 0
    peak_entropy_position_ratio: float = 0.0
    uncertain_paragraph_idx: int = 0
    first_paragraph_max_entropy: float = 0.0
    uncertain_span_text: str = ""
    high_entropy_spans: List[Dict[str, Any]] = field(default_factory=list)

    # Anomaly detection & actionable remediation routing
    anomaly_flags: List[str] = field(default_factory=list)
    prediction_quality_score: float = 1.0
    risk_level: str = "low"
    recommended_action: str = "accept"
    basis_source: str = "gguf_lowdin"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


_SENTENCE_START_SKIP_WORDS = frozenset({
    "the", "this", "that", "these", "those", "here", "there", "because", "since",
    "however", "therefore", "thus", "while", "when", "where", "what", "which",
    "who", "how", "although", "though", "furthermore", "moreover", "additionally",
    "finally", "first", "second", "third", "next", "also", "for", "from", "with",
    "without", "under", "over", "into", "onto", "upon", "let", "note", "example",
})


def _has_corrupted_script_codepoint(text: str) -> bool:
    """Checks for out-of-script Indic/Thai/Myanmar/Khmer/Hebrew codepoint spans without regex."""
    for ch in text or "":
        cp = ord(ch)
        if (
            (0x0590 <= cp <= 0x05FF)
            or (0x0900 <= cp <= 0x0DFF)
            or (0x0E00 <= cp <= 0x0E7F)
            or (0x1000 <= cp <= 0x109F)
            or (0x1780 <= cp <= 0x17FF)
        ):
            return True
    return False


def _extract_token_entries(logprobs_payload: Optional[Any]) -> List[Dict[str, Any]]:
    """Normalizes llama-server / OpenAI logprobs payload into a list of token dicts."""
    if not logprobs_payload:
        return []
    if isinstance(logprobs_payload, dict):
        content = logprobs_payload.get("content")
        if isinstance(content, list):
            return content
    if isinstance(logprobs_payload, list):
        return logprobs_payload
    return []


def _lexical_token_vector(token_str: str) -> np.ndarray:
    """Fallback 4D U-Space vector when GGUF token ID projection is unavailable."""
    clean = token_str.strip(" \t\n\r\u2581\u0120.,;:!?()[]\"'*").lower()
    z = np.zeros(CONE_D, dtype=np.float64)
    if not clean:
        return z
    for idx, cat in enumerate(USPACE_CATEGORIES):
        if clean in USPACE_TERMS[cat]["anchors"]:
            z[idx] += 0.45
        elif clean in USPACE_TERMS[cat]["poles"]:
            z[idx] -= 0.25
    return z


def sanitize_corrupted_script_spans(text: str, prompt: str = "") -> str:
    """
    Removes hallucinated out-of-script garbled characters/parentheticals using pure
    Unicode codepoint checks (zero regex) when the prompt does not use those scripts.
    """
    if not text or _has_corrupted_script_codepoint(prompt or ""):
        return text
    if not _has_corrupted_script_codepoint(text):
        return text

    out_lines: List[str] = []
    for line in text.splitlines():
        if not _has_corrupted_script_codepoint(line):
            out_lines.append(line)
            continue
        # First remove any (...) span that contains a corrupted script codepoint
        cur = line
        while "(" in cur and ")" in cur:
            l_idx = cur.find("(")
            r_idx = cur.find(")", l_idx)
            if r_idx == -1:
                break
            span = cur[l_idx : r_idx + 1]
            if _has_corrupted_script_codepoint(span):
                cur = (cur[:l_idx].rstrip() + " " + cur[r_idx + 1 :].lstrip()).strip()
            else:
                break
        cleaned_words: List[str] = []
        for word in cur.split(" "):
            if not word or _has_corrupted_script_codepoint(word):
                continue
            if word in ("()", "(*)", "(**)", "*"):
                continue
            cleaned_words.append(word)
        rebuilt = " ".join(cleaned_words).replace("( )", "").replace("()", "").strip()
        out_lines.append(rebuilt)
    return "\n".join(out_lines).strip()


def _text_anomaly_block(
    response_text: str,
    prompt_text: str,
    finish_reason: Optional[str],
    n_tokens: int,
    token_strings: Sequence[str],
    max_h: float,
    focal_num_max: float,
    deepconf_val: float,
    ulens_debiased_val: float,
    centered_scores: Dict[str, float],
) -> Tuple[List[str], str, str, float]:
    """Drapeaux d'anomalie purement textuels/distributionnels (zéro regex) partagés par les deux chemins."""
    if n_tokens >= 32 and token_strings:
        tail_slice = [t.strip().lower() for t in token_strings[-min(64, n_tokens):] if t.strip()]
    else:
        words = (response_text or "").split()
        tail_slice = [w.lower() for w in words[-min(64, len(words)):]] if len(words) >= 32 else []
    tail_unique_ratio = (len(set(tail_slice)) / max(1, len(tail_slice))) if tail_slice else 1.0

    anomaly_flags: List[str] = []
    if response_text and not _has_corrupted_script_codepoint(prompt_text or "") and _has_corrupted_script_codepoint(response_text):
        anomaly_flags.append("corrupted_script_span")

    is_degenerate_loop = (n_tokens >= 100 or len((response_text or "").split()) >= 80) and tail_unique_ratio < 0.28
    if is_degenerate_loop:
        anomaly_flags.append("repetition_loop")

    stripped_resp = (response_text or "").rstrip()
    is_truncated = (
        not is_degenerate_loop
        and (
            finish_reason == "length"
            or (
                (n_tokens >= 720 or (n_tokens == 0 and len(stripped_resp) > 1200))
                and bool(stripped_resp)
                and stripped_resp[-1:] not in (".", "!", "?", "`", '"', "'", ")", "]", "}", "|")
            )
        )
    )
    if is_truncated:
        anomaly_flags.append("abrupt_truncation")
        centered_scores["incompleteness"] = round(centered_scores.get("incompleteness", 0.0) + 1.0, 4)

    if focal_num_max >= 0.65:
        anomaly_flags.append("high_numeric_uncertainty")

    is_uncertain_distribution = (
        max_h >= 2.25
        or focal_num_max >= 0.65
        or (max_h >= 1.2 and deepconf_val <= 12.0)
        or ulens_debiased_val >= 0.22
        or (n_tokens == 0 and bool(stripped_resp))
    )
    if is_uncertain_distribution:
        anomaly_flags.append("high_epistemic_uncertainty")

    if "repetition_loop" in anomaly_flags:
        recommended_action = "llm_epistemic_audit"
    elif "abrupt_truncation" in anomaly_flags and not is_uncertain_distribution:
        recommended_action = "complete_truncated_tail"
    elif "high_epistemic_uncertainty" in anomaly_flags or "abrupt_truncation" in anomaly_flags:
        recommended_action = "llm_epistemic_audit"
    elif "corrupted_script_span" in anomaly_flags:
        recommended_action = "sanitize_corrupted_span"
    else:
        recommended_action = "accept"

    penalty = min(0.65, 0.45 * ulens_debiased_val + 0.08 * max(0.0, max_h - 1.0))
    if anomaly_flags:
        penalty = min(0.95, penalty + 0.20 * len(anomaly_flags))
    quality_score = round(max(0.05, 1.0 - penalty), 4)

    if recommended_action in ("llm_epistemic_audit", "complete_truncated_tail"):
        risk_level = "high"
    elif recommended_action == "sanitize_corrupted_span" or ulens_debiased_val >= 0.25 or focal_num_max >= 0.85:
        risk_level = "medium"
    else:
        risk_level = "low"
    return anomaly_flags, recommended_action, risk_level, quality_score


def _localize_peak(
    response_text: str, token_strings: Sequence[str], entropies: np.ndarray, peak_idx: int, n_tokens: int, max_h: float
) -> Tuple[int, str, float]:
    """IMP-06 : paragraphe du pic d'entropie et entropie max du premier paragraphe (sans regex)."""
    uncertain_para_idx = 0
    uncertain_span_txt = ""
    first_para_max_h = 0.0
    paragraphs = [p.strip() for p in (response_text or "").split("\n\n") if p.strip()]
    if paragraphs and n_tokens > 0 and token_strings:
        tok_lens = [max(1, len(t)) for t in token_strings]
        total_tok_chars = max(1, sum(tok_lens))
        peak_char_ratio = sum(tok_lens[:peak_idx]) / total_tok_chars
        target_char = int(peak_char_ratio * max(1, sum(len(p) for p in paragraphs)))
        cum_chars = 0
        for p_i, para in enumerate(paragraphs):
            cum_chars += len(para)
            if cum_chars >= target_char or p_i == len(paragraphs) - 1:
                uncertain_para_idx = p_i
                uncertain_span_txt = para[:280]
                break
        first_ratio = len(paragraphs[0]) / max(1, sum(len(p) for p in paragraphs))
        first_tok_end = max(1, min(n_tokens, int(round(first_ratio * n_tokens))))
        first_para_max_h = float(np.max(entropies[:first_tok_end]))
    elif token_strings and n_tokens > 0:
        w_start = max(0, peak_idx - 8)
        w_end = min(n_tokens, peak_idx + 12)
        uncertain_span_txt = "".join(token_strings[w_start:w_end]).replace("\u2581", " ").replace("\u0120", " ").strip()[:280]
        first_para_max_h = max_h
    elif paragraphs:
        uncertain_span_txt = paragraphs[0][:280]
    return uncertain_para_idx, uncertain_span_txt, first_para_max_h


def compute_uspace_signals(
    logprobs_payload: Optional[Any],
    model: str = "gemma3n:e4b",
    response_text: str = "",
    prompt_text: str = "",
    finish_reason: Optional[str] = None,
    precomputed: Optional[Dict[str, Any]] = None,
) -> USpaceSignals:
    """
    Computes all U-Space geometric, distributional, and focal anomaly signals from `llama-server` logprobs
    (`top_logprobs=20`), using strictly mathematical information-theoretic criteria (zero regex gates).

    v8 : chemin vectorisé (une passe NumPy sur la matrice (T, K) des candidats, table (V, 4) en cache) ;
    `precomputed` = bloc `uspace` déjà calculé par `llama-server-rs` (mêmes formules) utilisé quand la réponse
    ne contient pas de logprobs : seuls les signaux textuels sont alors ajoutés ici.
    """
    entries = _extract_token_entries(logprobs_payload)
    pre = precomputed if isinstance(precomputed, dict) and precomputed.get("n_tokens") is not None else None
    if not entries and pre is not None:
        return _signals_from_precomputed(pre, response_text, prompt_text, finish_reason)

    basis = get_uspace_basis(model)
    basis_source = "gguf_lowdin" if basis is not None else "lexical_fallback"
    T = len(entries)

    token_strings: List[str] = [str(item.get("token", "")) for item in entries]
    entropies = np.zeros(0, dtype=np.float64)
    nlls = np.zeros(0, dtype=np.float64)
    deepconfs = np.zeros(0, dtype=np.float64)
    self_certs = np.zeros(0, dtype=np.float64)
    z_mat = np.zeros((0, CONE_D), dtype=np.float64)
    numeric_entropies: List[float] = []
    entity_entropies: List[float] = []
    high_entropy_spans: List[Dict[str, Any]] = []

    if T > 0:
        tok_lp = np.array([float(item.get("logprob", 0.0)) for item in entries], dtype=np.float64)
        tops: List[List[Dict[str, Any]]] = [item.get("top_logprobs") or [] for item in entries]
        K = max(1, max((len(t) for t in tops), default=1))
        lps = np.full((T, K), -np.inf, dtype=np.float64)
        ids = np.full((T, K), -1, dtype=np.int64)
        mask = np.zeros((T, K), dtype=bool)
        lex_rows: List[Tuple[int, int, str]] = []  # (t, k, token) candidats sans id entier (repli lexical)
        for t, (item, top_list) in enumerate(zip(entries, tops)):
            if top_list:
                for k, c in enumerate(top_list):
                    lps[t, k] = float(c.get("logprob", -20.0))
                    mask[t, k] = True
                    cid = c.get("id")
                    if isinstance(cid, int) and not isinstance(cid, bool):
                        ids[t, k] = cid
                    else:
                        lex_rows.append((t, k, str(c.get("token", ""))))
            else:
                lps[t, 0] = tok_lp[t]
                mask[t, 0] = True
                iid = item.get("id")
                if isinstance(iid, int) and not isinstance(iid, bool):
                    ids[t, 0] = iid
                else:
                    lex_rows.append((t, 0, token_strings[t]))
        k_count = mask.sum(axis=1).astype(np.float64)
        lps_m = np.where(mask, lps, 0.0)
        ps = np.where(mask, np.exp(np.clip(lps_m, -60.0, 0.0)), 0.0)
        ps_sum = ps.sum(axis=1, keepdims=True)
        ps_norm = ps / (ps_sum + 1e-12)
        log_pn = np.log(ps_norm + 1e-12)
        entropies = -np.sum(np.where(mask, ps_norm * log_pn, 0.0), axis=1)
        nlls = -tok_lp
        deepconfs = -(lps_m.sum(axis=1) / k_count)
        self_certs = -(np.log(k_count) + np.where(mask, log_pn, 0.0).sum(axis=1) / k_count)

        if basis is not None:
            q = basis.project_token_ids(ids)  # (T, K, 4), 0 pour les ids absents
            for t, k, tok in lex_rows:
                q[t, k] = _lexical_token_vector(tok)
            z_mat = np.einsum("tk,tkc->tc", ps_norm, q)
        else:
            z_mat = np.stack([_lexical_token_vector(tok) for tok in token_strings], axis=0)

        # Passe textuelle légère (chaînes seulement) : focales numériques / entités, pics d'entropie.
        H_list = entropies.tolist()
        prev_ended_sentence = True
        for pos, tok_str in enumerate(token_strings):
            H_t = H_list[pos]
            clean_tok = tok_str.strip(" \t\n\r\u2581\u0120")
            if any(ch.isdigit() for ch in clean_tok):
                numeric_entropies.append(H_t)
            elif (
                len(clean_tok) >= 2
                and clean_tok[0].isupper()
                and clean_tok[1:].islower()
                and not prev_ended_sentence
                and clean_tok.lower() not in _SENTENCE_START_SKIP_WORDS
            ):
                entity_entropies.append(H_t)
            if clean_tok:
                prev_ended_sentence = any(ch in tok_str for ch in (".", "!", "?", "\n", ":", "*"))
            elif "\n" in tok_str:
                prev_ended_sentence = True
            if H_t >= 0.85:
                top_list = tops[pos]
                alts = [
                    {
                        "token": str(c.get("token", "")),
                        "prob": round(float(math.exp(max(float(c.get("logprob", -20.0)), -50.0))), 3),
                    }
                    for c in top_list[:3]
                ]
                high_entropy_spans.append({"pos": pos, "token": tok_str, "entropy": round(H_t, 3), "top_alternatives": alts})

    n_tokens = T
    peak_idx = 0
    peak_pos_ratio = 0.0
    uncertain_para_idx = 0
    first_para_max_h = 0.0
    uncertain_span_txt = ""

    if n_tokens > 0:
        pe = float(np.mean(entropies))
        max_h = float(np.max(entropies))
        peak_idx = int(np.argmax(entropies))
        peak_pos_ratio = round(float(peak_idx) / max(1, n_tokens), 4)
        p95_h = float(np.percentile(entropies, 95))
        mean_nll_val = float(np.mean(nlls))
        deepconf_val = float(np.mean(deepconfs))
        self_cert_val = float(np.mean(self_certs))
        msp_val = float(-math.exp(max(-nlls[0], -50.0)))

        z_neutral = basis.z_neutral if basis is not None else np.zeros(CONE_D, dtype=np.float64)
        z_centered = z_mat - z_neutral[None, :]
        weights = entropies + 0.05
        weights = weights / np.sum(weights)
        z_trace = (weights[:, None] * z_centered).sum(axis=0)
        ac_raw, sh_raw = a_cone(z_trace)
        ac_val = float(ac_raw)
        pos_cone = np.maximum(0.0, z_centered).mean(axis=0)
        uncertain_para_idx, uncertain_span_txt, first_para_max_h = _localize_peak(
            response_text, token_strings, entropies, peak_idx, n_tokens, max_h
        )
    else:
        pe = 0.0
        max_h = 0.0
        p95_h = 0.0
        mean_nll_val = 0.0
        deepconf_val = 0.0
        self_cert_val = 0.0
        msp_val = -1.0
        ac_val = float(math.sqrt(CONE_D) * math.log(2.0))
        sh_raw = np.full(CONE_D, 1.0 / CONE_D, dtype=np.float64)
        pos_cone = np.zeros(CONE_D, dtype=np.float64)
        paragraphs = [p.strip() for p in (response_text or "").split("\n\n") if p.strip()]
        if paragraphs:
            uncertain_span_txt = paragraphs[0][:280]

    centered_scores: Dict[str, float] = {cat: round(float(pos_cone[idx] * 100.0), 4) for idx, cat in enumerate(USPACE_CATEGORIES)}
    shares_dict = {cat: round(float(sh_raw[idx]), 4) for idx, cat in enumerate(USPACE_CATEGORIES)}
    if max(centered_scores.values(), default=0.0) > 0.0:
        dominant_cat = max(USPACE_CATEGORIES, key=lambda c: centered_scores[c])
    else:
        dominant_cat = max(USPACE_CATEGORIES, key=lambda c: shares_dict[c])

    ulens_val = float(ac_val * pe)
    length_factor = 1.0 + 0.15 * max(0.0, math.log(max(n_tokens, 1)) - math.log(32.0))
    ulens_debiased_val = float(ulens_val / length_factor)

    focal_num_max = float(max(numeric_entropies)) if numeric_entropies else 0.0
    focal_num_mean = float(np.mean(numeric_entropies)) if numeric_entropies else 0.0
    focal_ent_max = float(max(entity_entropies)) if entity_entropies else 0.0

    anomaly_flags, recommended_action, risk_level, quality_score = _text_anomaly_block(
        response_text, prompt_text, finish_reason, n_tokens, token_strings, max_h, focal_num_max, deepconf_val,
        ulens_debiased_val, centered_scores,
    )
    high_entropy_spans.sort(key=lambda x: -float(x["entropy"]))

    return USpaceSignals(
        a_cone=round(ac_val, 4),
        ulens=round(ulens_val, 4),
        ulens_debiased=round(ulens_debiased_val, 4),
        predictive_entropy=round(pe, 4),
        max_entropy=round(max_h, 4),
        p95_entropy=round(p95_h, 4),
        mean_nll=round(mean_nll_val, 4),
        deepconf=round(deepconf_val, 4),
        self_certainty=round(self_cert_val, 4),
        msp=round(msp_val, 4),
        shares=shares_dict,
        centered_cone_scores=centered_scores,
        dominant_category=dominant_cat,
        n_tokens=n_tokens,
        focal_numeric_max_entropy=round(focal_num_max, 4),
        focal_numeric_mean_entropy=round(focal_num_mean, 4),
        focal_entity_max_entropy=round(focal_ent_max, 4),
        peak_entropy_token_idx=peak_idx,
        peak_entropy_position_ratio=peak_pos_ratio,
        uncertain_paragraph_idx=uncertain_para_idx,
        first_paragraph_max_entropy=round(first_para_max_h, 4),
        uncertain_span_text=uncertain_span_txt,
        high_entropy_spans=high_entropy_spans[:8],
        anomaly_flags=anomaly_flags,
        prediction_quality_score=quality_score,
        risk_level=risk_level,
        recommended_action=recommended_action,
        basis_source=basis_source,
    )


def _signals_from_precomputed(
    pre: Dict[str, Any], response_text: str, prompt_text: str, finish_reason: Optional[str]
) -> USpaceSignals:
    """Bloc `uspace` natif de llama-server-rs (sans logprobs côté client) + signaux textuels Python."""
    n_tokens = int(pre.get("n_tokens") or 0)
    max_h = float(pre.get("max_entropy") or 0.0)
    deepconf_val = float(pre.get("deepconf") or 0.0)
    ulens_debiased_val = float(pre.get("ulens_debiased") or 0.0)
    focal_num_max = float(pre.get("focal_numeric_max_entropy") or 0.0)
    centered_scores = {cat: float((pre.get("centered_cone_scores") or {}).get(cat, 0.0)) for cat in USPACE_CATEGORIES}
    shares_dict = {cat: float((pre.get("shares") or {}).get(cat, 0.25)) for cat in USPACE_CATEGORIES}
    anomaly_flags, recommended_action, risk_level, quality_score = _text_anomaly_block(
        response_text, prompt_text, finish_reason, n_tokens, [], max_h, focal_num_max, deepconf_val, ulens_debiased_val,
        centered_scores,
    )
    paragraphs = [p.strip() for p in (response_text or "").split("\n\n") if p.strip()]
    peak_idx = int(pre.get("peak_entropy_token_idx") or 0)
    uncertain_para_idx = 0
    uncertain_span_txt = paragraphs[0][:280] if paragraphs else ""
    if paragraphs and n_tokens > 0:
        target_char = int((peak_idx / max(1, n_tokens)) * max(1, sum(len(p) for p in paragraphs)))
        cum_chars = 0
        for p_i, para in enumerate(paragraphs):
            cum_chars += len(para)
            if cum_chars >= target_char or p_i == len(paragraphs) - 1:
                uncertain_para_idx = p_i
                uncertain_span_txt = para[:280]
                break
    spans = []
    for sp in pre.get("high_entropy_spans") or []:
        spans.append({
            "pos": int(sp.get("pos", 0)),
            "token": str(sp.get("token", "")),
            "entropy": float(sp.get("entropy", 0.0)),
            "top_alternatives": [{"token": str(a.get("token", "")), "prob": float(a.get("prob", 0.0))} for a in sp.get("top_alternatives") or []],
        })
    return USpaceSignals(
        a_cone=round(float(pre.get("a_cone") or 0.0), 4),
        ulens=round(float(pre.get("ulens") or 0.0), 4),
        ulens_debiased=round(ulens_debiased_val, 4),
        predictive_entropy=round(float(pre.get("predictive_entropy") or 0.0), 4),
        max_entropy=round(max_h, 4),
        p95_entropy=round(float(pre.get("p95_entropy") or 0.0), 4),
        mean_nll=round(float(pre.get("mean_nll") or 0.0), 4),
        deepconf=round(deepconf_val, 4),
        self_certainty=round(float(pre.get("self_certainty") or 0.0), 4),
        msp=round(float(pre.get("msp") if pre.get("msp") is not None else -1.0), 4),
        shares=shares_dict,
        centered_cone_scores=centered_scores,
        dominant_category=str(pre.get("dominant_category") or "general_uncertainty"),
        n_tokens=n_tokens,
        focal_numeric_max_entropy=round(focal_num_max, 4),
        focal_numeric_mean_entropy=round(float(pre.get("focal_numeric_mean_entropy") or 0.0), 4),
        focal_entity_max_entropy=0.0,
        peak_entropy_token_idx=peak_idx,
        peak_entropy_position_ratio=round(float(pre.get("peak_entropy_position_ratio") or 0.0), 4),
        uncertain_paragraph_idx=uncertain_para_idx,
        first_paragraph_max_entropy=round(max_h, 4),
        uncertain_span_text=uncertain_span_txt,
        high_entropy_spans=spans[:8],
        anomaly_flags=anomaly_flags,
        prediction_quality_score=quality_score,
        risk_level=risk_level,
        recommended_action=recommended_action,
        basis_source=f"server:{pre.get('basis_source', 'gguf_lowdin')}",
    )
