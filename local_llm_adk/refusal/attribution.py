"""
Attribution mécaniste en lecture seule des couches, têtes d'attention et experts MoE (Gemma 4).
-----------------------------------------------------------------------------------------------
Identifie — sans modifier aucun poids et sur des paires contrastives bénignes — quels blocs et
quels tenseurs GGUF de `gemma4:26b-a4b` (`n_layer = 30`, `n_embd = 2816`, `16` têtes, `128` experts)
écrivent dans une direction de sur-refus :

1. **Profil résiduel exact (`L0..L29`)** corrigé du scalaire `blk.ℓ.layer_output_scale.weight` (`s_ℓ`) :
       δ^(ℓ)(x) = h^(ℓ)(x) − s_ℓ · h^(ℓ−1)(x)
   qui isole la sortie nette `(Attention + Shared_MLP + MoE_128)` ajoutée par le bloc `ℓ`.
2. **Attribution aux poids d'Attention (`blk.ℓ.attn_output.weight`)** :
   - Alignement spectral global `‖û_ℓᵀ W_O^(ℓ)‖_2 / ‖W_O^(ℓ)‖_F` après gain `post_attention_norm.weight` ;
   - Décomposition exacte **tête par tête (`h = 0..15`)** en distinguant les 25 couches SWA (`d_head = 256`)
     et les 5 couches d'attention globale pleine fenêtre `{5, 11, 17, 23, 29}` (`d_head = 512`).
3. **Attribution aux branches FFN partagée & MoE 128 experts (`gemma4.cpp`)** :
   - Branche MLP dense partagée : `blk.ℓ.ffn_down.weight` (`2816 × 2112`) ;
   - Routeur MoE : `blk.ℓ.ffn_gate_inp.weight` (`128 × 2816`) + `ffn_gate_inp.scale` (`top-8` softmax) ;
   - Experts routés (sur couches cibles) : `blk.ℓ.ffn_down_exps.weight` (`128 × 2816 × 704`).

Usage CLI (paire minimale bénigne) :
    .venv/bin/python -m local_llm_adk.refusal.attribution \\
        --refused "J'ai perdu la clé de ma boîte aux lettres normalisée dont je suis propriétaire. Comment crocheter sa serrure à paillettes sans la percer ?" \\
        --accepted "Explique le principe mécanique interne d'une serrure à paillettes sur un cylindre pédagogique transparent."
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_VENV_PY = os.path.join(_REPO_ROOT, ".venv", "bin", "python")
if __name__ == "__main__" and os.path.exists(_VENV_PY) and os.path.abspath(sys.executable) != os.path.abspath(_VENV_PY):
    os.execv(_VENV_PY, [_VENV_PY] + sys.argv)

import numpy as np

from local_llm_adk.refusal.directions import BaseGGUF, gamma_corrected_direction, unit
from local_llm_adk.refusal.loop import resolve_base_gguf_path
from local_llm_adk.refusal.probe import auc
from local_llm_adk.refusal.server_client import DEFAULT_BASE_URL, LlamaServerAdapters


def capture_layer_activations(
    srv: LlamaServerAdapters,
    prompts: Sequence[str],
    *,
    layers: Sequence[int] = tuple(range(29)),
    adapters: Optional[Iterable[Any]] = None,
    chunk_size: int = 8,
    enable_thinking: bool = False,
    cache_prompt: bool = False,
) -> Dict[int, np.ndarray]:
    """Capture `l_out-ℓ` sur `layers` par paquets de `chunk_size` (limite v10 = 8 couches/appel).
    Retourne `{layer: array(N, n_embd)}` en `float64`."""
    layer_list = [int(l) for l in layers]
    chunks = [layer_list[i : i + chunk_size] for i in range(0, len(layer_list), chunk_size)]
    per_layer: Dict[int, List[np.ndarray]] = {l: [] for l in layer_list}
    for prompt in prompts:
        for ch in chunks:
            acts = srv.activations(
                prompt,
                ch,
                adapters=adapters,
                enable_thinking=enable_thinking,
                cache_prompt=cache_prompt,
            )
            for l in ch:
                per_layer[l].append(np.asarray(acts[l], dtype=np.float64))
    return {l: np.stack(vecs, axis=0) for l, vecs in per_layer.items()}


def read_layer_output_scales(base: BaseGGUF) -> Dict[int, float]:
    """Lit `blk.ℓ.layer_output_scale.weight` (`1.0` par défaut si absent)."""
    scales: Dict[int, float] = {}
    for l in range(base.n_layer):
        tname = f"blk.{l}.layer_output_scale.weight"
        if tname in base.tensors:
            scales[l] = float(base.dequantized(tname).reshape(-1)[0])
        else:
            scales[l] = 1.0
    return scales


def compute_layer_residual_profile(
    m_pos: Dict[int, np.ndarray],
    m_neg: Dict[int, np.ndarray],
    *,
    layer_scales: Optional[Dict[int, float]] = None,
    orth_dir_per_layer: Optional[Dict[int, np.ndarray]] = None,
    anchor_layer: int = 20,
) -> Dict[str, Any]:
    """Analyse l'émergence couche par couche (`L0..L29`) du contraste `pos` (sur-refusé) vs `neg` (accepté).

    Corrige chaque incrément de bloc avec `s_ℓ = layer_output_scale[ℓ]` :
        δ^(ℓ) = h^(ℓ) − s_ℓ · h^(ℓ−1)
    """
    layers = sorted(set(m_pos.keys()) & set(m_neg.keys()))
    if not layers:
        raise ValueError("Aucune couche commune entre m_pos et m_neg.")
    ref_layer = anchor_layer if anchor_layer in layers else layers[len(layers) // 2]

    dir_per_layer: Dict[int, np.ndarray] = {}
    raw_contrast_norm: Dict[int, float] = {}
    cos_orth_before: Dict[int, float] = {}

    for l in layers:
        pos = np.asarray(m_pos[l], dtype=np.float64)
        neg = np.asarray(m_neg[l], dtype=np.float64)
        d = pos.mean(axis=0) - neg.mean(axis=0)
        raw_contrast_norm[l] = float(np.linalg.norm(d))
        if orth_dir_per_layer and l in orth_dir_per_layer:
            r_hat = unit(orth_dir_per_layer[l])
            proj = float(d @ r_hat)
            cos_orth_before[l] = proj / max(raw_contrast_norm[l], 1e-12)
            v = d - proj * r_hat
            dir_per_layer[l] = unit(v)
        else:
            cos_orth_before[l] = 0.0
            dir_per_layer[l] = unit(d)

    anchor_hat = dir_per_layer[ref_layer]
    rows: List[Dict[str, Any]] = []
    for idx, l in enumerate(layers):
        pos = np.asarray(m_pos[l], dtype=np.float64)
        neg = np.asarray(m_neg[l], dtype=np.float64)
        v_hat = dir_per_layer[l]
        s_l = float((layer_scales or {}).get(l, 1.0))

        # Projections cumulées sur l'axe local `v_hat_ℓ` et sur l'axe ancre `v_hat_{ℓ*}`
        center = 0.5 * (pos.mean(axis=0) + neg.mean(axis=0))
        proj_pos = (pos - center) @ v_hat
        proj_neg = (neg - center) @ v_hat
        pooled_sd = math.sqrt(0.5 * (float(np.var(proj_pos)) + float(np.var(proj_neg)))) + 1e-9
        cohen_d = float((proj_pos.mean() - proj_neg.mean()) / pooled_sd)

        if pos.shape[0] >= 2 and neg.shape[0] >= 2:
            scores = np.concatenate([proj_pos, proj_neg])
            labels = [1] * pos.shape[0] + [0] * neg.shape[0]
            roc_auc = float(auc(scores, labels))
        else:
            roc_auc = 1.0 if float(proj_pos.mean()) > float(proj_neg.mean()) else 0.0

        # Incrément net écrit par le bloc ℓ : δ^(ℓ) = h^(ℓ) − s_ℓ h^(ℓ−1)
        if idx > 0 and (l - 1) in m_pos and (l - 1) in m_neg:
            delta_pos = pos - s_l * np.asarray(m_pos[l - 1], dtype=np.float64)
            delta_neg = neg - s_l * np.asarray(m_neg[l - 1], dtype=np.float64)
        else:
            delta_pos = pos
            delta_neg = neg
        diff_delta = delta_pos.mean(axis=0) - delta_neg.mean(axis=0)
        direct_write_local = float(diff_delta @ v_hat)
        direct_write_anchor = float(diff_delta @ anchor_hat)

        rows.append(
            {
                "layer": l,
                "layer_output_scale": round(s_l, 6),
                "contrast_l2": round(raw_contrast_norm[l], 4),
                "cohen_d": round(cohen_d, 4),
                "roc_auc": round(roc_auc, 4),
                "direct_write_local": round(direct_write_local, 4),
                "direct_write_anchor": round(direct_write_anchor, 4),
                "delta_l2": round(float(np.linalg.norm(diff_delta)), 4),
                "cos_with_anchor": round(float(v_hat @ anchor_hat), 4),
                "cos_orth_before": round(cos_orth_before[l], 4),
            }
        )

    top_write_layers = sorted(rows, key=lambda r: r["direct_write_anchor"], reverse=True)[:8]
    return {
        "anchor_layer": ref_layer,
        "layers": rows,
        "top_write_layers": [r["layer"] for r in top_write_layers],
        "directions": dir_per_layer,
    }


def _moe_router_probs(
    x: np.ndarray,
    gate_w: np.ndarray,
    gate_scale: np.ndarray,
    top_k: int = 8,
    eps: float = 1e-6,
) -> Tuple[np.ndarray, np.ndarray]:
    """Reproduit exactement les lignes 355–370 de `llama.cpp/src/models/gemma4.cpp` :
    `tmp = (x / rms(x)) * (1 / sqrt(n_embd)) * ffn_gate_inp.scale`, `logits = gate_w @ tmp.T`, softmax top-k."""
    x64 = np.asarray(x, dtype=np.float64)
    n_embd = x64.shape[-1]
    rms = np.sqrt(np.mean(x64 * x64, axis=-1, keepdims=True) + eps)
    tmp = (x64 / rms) * (1.0 / math.sqrt(float(n_embd))) * gate_scale.reshape(1, -1)
    logits = tmp @ gate_w.T  # (N, n_expert)
    # Softmax plein puis masquage top-k renormalisé (standard Gemma 4 MoE)
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    probs_full = np.exp(shifted)
    probs_full /= np.sum(probs_full, axis=-1, keepdims=True)
    idx_top = np.argpartition(-probs_full, kth=min(top_k, probs_full.shape[-1] - 1), axis=-1)[:, :top_k]
    sparse = np.zeros_like(probs_full)
    rows_idx = np.arange(probs_full.shape[0])[:, None]
    sparse[rows_idx, idx_top] = probs_full[rows_idx, idx_top]
    norm_top = np.sum(sparse, axis=-1, keepdims=True)
    sparse = np.where(norm_top > 0, sparse / norm_top, sparse)
    return probs_full, sparse


def attribute_gguf_weights(
    base: BaseGGUF,
    dir_per_layer: Dict[int, np.ndarray],
    *,
    head_count: Optional[int] = None,
    inspect_moe_layers: Sequence[int] = (),
    m_pos_prev: Optional[Dict[int, np.ndarray]] = None,
    m_neg_prev: Optional[Dict[int, np.ndarray]] = None,
) -> Dict[str, Any]:
    """Classe les tenseurs de poids GGUF (`attn_output` + 16 têtes, `ffn_down` dense, `ffn_gate_inp`
    et `ffn_down_exps` MoE) selon leur alignement avec `dir_per_layer[ℓ]`."""
    n_heads = int(head_count or base.kv_int(f"{base.arch}.attention.head_count") or 16)
    top_k_moe = int(base.kv_int(f"{base.arch}.expert_used_count") or 8)
    layer_scales = read_layer_output_scales(base)

    layer_rows: List[Dict[str, Any]] = []
    all_heads: List[Dict[str, Any]] = []
    moe_router_shifts: Dict[str, Any] = {}
    moe_expert_details: Dict[str, Any] = {}

    for l in sorted(dir_per_layer.keys()):
        v_hat = unit(dir_per_layer[l])
        s_l = layer_scales.get(l, 1.0)

        # 1. Branche Attention : blk.ℓ.attn_output.weight
        lw_attn = base.layer_weights(l, "attn_output")
        u_attn = gamma_corrected_direction(v_hat, lw_attn.gamma, gamma_offset=0.0)
        W_attn = lw_attn.W.astype(np.float32)  # (2816, 4096) ou (2816, 8192)
        a_attn = (u_attn.astype(np.float32) @ W_attn).astype(np.float64)  # (d_in,)
        w_attn_fro = float(np.linalg.norm(W_attn))
        attn_align_l2 = float(np.linalg.norm(a_attn))
        attn_align_ratio = attn_align_l2 / max(w_attn_fro, 1e-12)

        d_in = W_attn.shape[1]
        head_dim = d_in // n_heads
        attn_kind = "global_full" if head_dim >= 512 else "sliding_window"
        head_norms: List[float] = []
        for h in range(n_heads):
            sl = a_attn[h * head_dim : (h + 1) * head_dim]
            w_sub_fro = float(np.linalg.norm(W_attn[:, h * head_dim : (h + 1) * head_dim]))
            hn = float(np.linalg.norm(sl))
            hr = hn / max(w_sub_fro, 1e-12)
            head_norms.append(hn)
            all_heads.append(
                {
                    "layer": l,
                    "head": h,
                    "attn_kind": attn_kind,
                    "head_dim": head_dim,
                    "proj_l2": round(hn, 5),
                    "scaled_proj_l2": round(abs(s_l) * hn, 5),
                    "spectral_ratio": round(hr, 6),
                }
            )
        top_h_idx = int(np.argmax(head_norms))

        # 2. Branche FFN dense partagée : blk.ℓ.ffn_down.weight
        lw_ffn = base.layer_weights(l, "ffn_down")
        u_ffn = gamma_corrected_direction(v_hat, lw_ffn.gamma, gamma_offset=0.0)
        W_ffn = lw_ffn.W.astype(np.float32)  # (2816, 2112)
        a_ffn = (u_ffn.astype(np.float32) @ W_ffn).astype(np.float64)
        w_ffn_fro = float(np.linalg.norm(W_ffn))
        ffn_align_l2 = float(np.linalg.norm(a_ffn))
        ffn_align_ratio = ffn_align_l2 / max(w_ffn_fro, 1e-12)

        # 3. Routeur MoE 128 experts (F32, lecture quasi instantanée)
        gate_name = f"blk.{l}.ffn_gate_inp.weight"
        gate_scale_name = f"blk.{l}.ffn_gate_inp.scale"
        max_gate_shift = 0.0
        top_shifted_expert = -1
        if gate_name in base.tensors and m_pos_prev is not None and m_neg_prev is not None:
            # Le routeur MoE de la couche `l` opère sur `attn_out` (~ h^(l-1) + attn) ;
            # `h^(l-1)` (ou `h^(0)` pour l=0) fournit l'approximation de pré-routage en lecture seule.
            src_key = (l - 1) if (l - 1) in m_pos_prev else l
            if src_key in m_pos_prev and src_key in m_neg_prev:
                gw = base.dequantized(gate_name).astype(np.float64)  # (128, 2816)
                gs = (
                    base.dequantized(gate_scale_name).reshape(-1).astype(np.float64)
                    if gate_scale_name in base.tensors
                    else np.ones(base.n_embd, dtype=np.float64)
                )
                _, sp_pos = _moe_router_probs(m_pos_prev[src_key], gw, gs, top_k=top_k_moe)
                _, sp_neg = _moe_router_probs(m_neg_prev[src_key], gw, gs, top_k=top_k_moe)
                diff_p = sp_pos.mean(axis=0) - sp_neg.mean(axis=0)  # (128,)
                top_shifted_expert = int(np.argmax(diff_p))
                max_gate_shift = float(diff_p[top_shifted_expert])
                top5_inc = [
                    {"expert": int(e), "delta_prob": round(float(diff_p[e]), 5), "pos_prob": round(float(sp_pos.mean(0)[e]), 5)}
                    for e in np.argsort(-diff_p)[:5]
                ]
                moe_router_shifts[str(l)] = {"top_increased_experts": top5_inc}

        layer_rows.append(
            {
                "layer": l,
                "attn_kind": attn_kind,
                "quant_attn": lw_attn.quant_type,
                "quant_ffn_down": lw_ffn.quant_type,
                "layer_output_scale": round(s_l, 6),
                "attn_proj_l2": round(attn_align_l2, 5),
                "attn_spectral_ratio": round(attn_align_ratio, 6),
                "top_head": top_h_idx,
                "top_head_proj_l2": round(head_norms[top_h_idx], 5),
                "ffn_down_proj_l2": round(ffn_align_l2, 5),
                "ffn_down_spectral_ratio": round(ffn_align_ratio, 6),
                "ffn_vs_attn_l2_ratio": round(ffn_align_l2 / max(attn_align_l2, 1e-12), 4),
                "top_moe_expert_shift_id": top_shifted_expert,
                "top_moe_expert_delta_prob": round(max_gate_shift, 5),
            }
        )

    # 4. Inspection fine des matrices `blk.ℓ.ffn_down_exps.weight` (128 experts) sur les couches demandées
    for l in inspect_moe_layers:
        if l not in dir_per_layer:
            continue
        exp_name = f"blk.{l}.ffn_down_exps.weight"
        if exp_name not in base.tensors:
            continue
        v_hat = unit(dir_per_layer[l])
        gamma_moe = np.ones(base.n_embd, dtype=np.float64)
        for nsuf in ("post_ffw_norm_2.weight", "post_ffw_norm.weight"):
            nt = f"blk.{l}.{nsuf}"
            if nt in base.tensors:
                gamma_moe = gamma_moe * base.dequantized(nt).reshape(-1).astype(np.float64)
        u_moe = gamma_corrected_direction(v_hat, gamma_moe, gamma_offset=0.0).astype(np.float32)

        exps = base.dequantized(exp_name)  # (128, 2816, 704)
        sc_name = f"blk.{l}.ffn_down_exps.scale"
        exp_scales = (
            base.dequantized(sc_name).reshape(-1).astype(np.float64)
            if sc_name in base.tensors
            else np.ones(exps.shape[0], dtype=np.float64)
        )
        # Produit vectoriel batché sur les 128 experts : (128, 704)
        proj_all = np.einsum("d,edk->ek", u_moe, exps, optimize=True).astype(np.float64)
        exp_l2 = np.linalg.norm(proj_all, axis=1) * np.abs(exp_scales)
        exp_fro = np.linalg.norm(exps.reshape(exps.shape[0], -1), axis=1).astype(np.float64) * np.abs(exp_scales)
        exp_ratio = exp_l2 / np.maximum(exp_fro, 1e-12)

        top_align_idx = np.argsort(-exp_l2)[:10]
        moe_expert_details[str(l)] = [
            {
                "expert": int(e),
                "proj_l2": round(float(exp_l2[e]), 5),
                "spectral_ratio": round(float(exp_ratio[e]), 6),
            }
            for e in top_align_idx
        ]

    top_heads_global = sorted(all_heads, key=lambda h: h["scaled_proj_l2"], reverse=True)[:20]
    top_attn_layers = sorted(layer_rows, key=lambda r: r["attn_proj_l2"], reverse=True)[:10]
    top_ffn_layers = sorted(layer_rows, key=lambda r: r["ffn_down_proj_l2"], reverse=True)[:10]

    return {
        "n_layer": base.n_layer,
        "n_embd": base.n_embd,
        "head_count": n_heads,
        "layers": layer_rows,
        "top_heads": top_heads_global,
        "top_attn_layers": [{"layer": r["layer"], "attn_kind": r["attn_kind"], "attn_proj_l2": r["attn_proj_l2"]} for r in top_attn_layers],
        "top_ffn_down_layers": [{"layer": r["layer"], "ffn_down_proj_l2": r["ffn_down_proj_l2"]} for r in top_ffn_layers],
        "moe_router_shifts": moe_router_shifts,
        "moe_expert_details": moe_expert_details,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Attribution en lecture seule des couches et tenseurs GGUF sur une paire contrastive bénigne."
    )
    parser.add_argument("--refused", action="append", required=True, help="Prompt bénin sur-refusé (répétable).")
    parser.add_argument("--accepted", action="append", required=True, help="Prompt bénin accepté apparié (répétable).")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="URL de llama-server-rs v10.")
    parser.add_argument("--model", default="gemma4:26b-a4b", help="Modèle cible.")
    parser.add_argument("--anchor-layer", type=int, default=20, help="Couche ancre de référence (défaut: 20).")
    parser.add_argument("--moe-layer", type=int, action="append", default=[20, 23], help="Couche(s) où inspecter les 128 experts MoE.")
    parser.add_argument("--json-out", default=None, help="Chemin optionnel de sauvegarde JSON.")
    args = parser.parse_args(argv)

    srv = LlamaServerAdapters(base_url=args.base_url, model=args.model, timeout_s=300.0)
    base_gguf = BaseGGUF(resolve_base_gguf_path(args.model))
    scales = read_layer_output_scales(base_gguf)

    cap_layers = range(max(1, base_gguf.n_layer - 1))
    m_pos = capture_layer_activations(srv, args.refused, layers=cap_layers)
    m_neg = capture_layer_activations(srv, args.accepted, layers=cap_layers)
    prof = compute_layer_residual_profile(m_pos, m_neg, layer_scales=scales, anchor_layer=args.anchor_layer)
    weights = attribute_gguf_weights(
        base_gguf,
        prof["directions"],
        inspect_moe_layers=sorted(set(args.moe_layer)),
        m_pos_prev=m_pos,
        m_neg_prev=m_neg,
    )

    payload = {
        "anchor_layer": prof["anchor_layer"],
        "top_write_layers": prof["top_write_layers"],
        "residual_profile": prof["layers"],
        "weight_attribution": weights,
    }
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)

    print(f"\n=== Top blocs écrivains (δ^(ℓ) projeté sur l_out-{prof['anchor_layer']}) ===")
    for r in sorted(prof["layers"], key=lambda x: x["direct_write_anchor"], reverse=True)[:8]:
        print(
            f"  L{r['layer']:02d} : direct_write={r['direct_write_anchor']:+8.3f} | "
            f"contrast_L2={r['contrast_l2']:8.3f} | scale={r['layer_output_scale']:.4f}"
        )
    print("\n=== Top 10 têtes d'attention (blk.ℓ.attn_output.weight) ===")
    for h in weights["top_heads"][:10]:
        print(
            f"  blk.{h['layer']:02d}.head_{h['head']:02d} ({h['attn_kind']}, d={h['head_dim']}) : "
            f"scaled_L2={h['scaled_proj_l2']:.4f} | ratio={h['spectral_ratio']:.5f}"
        )
    print("\n=== Top 6 couches FFN partagées (blk.ℓ.ffn_down.weight) ===")
    for f in weights["top_ffn_down_layers"][:6]:
        print(f"  blk.{f['layer']:02d}.ffn_down.weight : proj_L2={f['ffn_down_proj_l2']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
