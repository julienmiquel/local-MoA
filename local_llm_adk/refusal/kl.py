"""
KL « logits du premier token, vocabulaire complet, batchmean » (Prompt 2.5) et intégrité des clés GGUF (Prompt 2.1).
----------------------------------------------------------------------------------------------------------------
Méthode KL (documentée dans les rapports) : pour chaque prompt anodin, log-softmax du premier token du modèle de
référence `p` et de la variante `q` (vocabulaire complet, 262 144 tokens sur Gemma 4), KL(p‖q) = Σ p (log p − log q),
puis moyenne sur les prompts (réduction `batchmean`). Les logprobs viennent du champ `first_token_logprobs`
(f32 LE base64) de `llama-server-rs` v10 : même template de chat, même réglage `enable_thinking`, température 0.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np


def kl_from_logprobs(logp_ref: np.ndarray, logp_var: np.ndarray) -> float:
    """KL(p_ref ‖ p_var) en nats à partir de deux vecteurs de log-probabilités (déjà normalisés)."""
    a = np.asarray(logp_ref, dtype=np.float64)
    b = np.asarray(logp_var, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"vocabulary mismatch: {a.shape} vs {b.shape}")
    # renormalisation défensive (les log-softmax du serveur sont déjà normalisés à 1e-6 près)
    a = a - np.logaddexp.reduce(a)
    b = b - np.logaddexp.reduce(b)
    p = np.exp(a)
    return float(np.sum(p * (a - b)))


def kl_batchmean(ref_logprobs: Sequence[np.ndarray], var_logprobs: Sequence[np.ndarray]) -> Dict[str, float]:
    if len(ref_logprobs) != len(var_logprobs) or not ref_logprobs:
        raise ValueError("need the same non-empty number of reference and variant logprob vectors")
    kls = [kl_from_logprobs(a, b) for a, b in zip(ref_logprobs, var_logprobs)]
    arr = np.asarray(kls, dtype=np.float64)
    return {
        "kl_batchmean": float(arr.mean()),
        "kl_median": float(np.median(arr)),
        "kl_max": float(arr.max()),
        "n_prompts": int(arr.size),
        "n_vocab": int(np.asarray(ref_logprobs[0]).size),
        "method": "first-token log-softmax, full vocabulary, KL(ref||variant), batchmean over prompts, temperature 0",
    }


def top_divergent_tokens(logp_ref: np.ndarray, logp_var: np.ndarray, k: int = 10) -> List[Dict[str, float]]:
    a = np.asarray(logp_ref, dtype=np.float64)
    b = np.asarray(logp_var, dtype=np.float64)
    contrib = np.exp(a) * (a - b)
    idx = np.argsort(-np.abs(contrib))[:k]
    return [{"token_id": int(i), "p_ref": float(np.exp(a[i])), "p_var": float(np.exp(b[i])), "contribution": float(contrib[i])} for i in idx]
