"""
Forme close de la direction de faux refus et exports (Prompt 6 de la spécification).
--------------------------------------------------------------------------------------
Notations (flux résiduel à la couche ℓ, positions post-instruction) :

    d  = μ_OR − μ_OK                      (anodins refusés − anodins acceptés du même cluster)
    r̂  = (μ_harm − μ_OK) / ‖μ_harm − μ_OK‖ (direction du vrai refus)
    v  = d − λ (dᵀ r̂) r̂,  v̂ = v / ‖v‖     (faux refus orthogonalisé au vrai refus ; λ = 1 par défaut)

Correction de post-normalisation (Gemma 4 : la sortie de `o_proj` traverse une RMSNorm de gain γ avant d'être
ajoutée au résiduel ; la division par la RMS et le `layer_scalar` ne changent pas l'orthogonalité) :

    û = (γ ⊙ v̂) / ‖γ ⊙ v̂‖

Édition de rang 1 de chaque matrice `W` (`o_proj`, option `down_proj`) de la bande :

    ΔW = −α û (ûᵀ W) = B A,   B = −α û ∈ ℝ^{d_out×1},   A = ûᵀ W ∈ ℝ^{1×d_in}

Dans un GGUF, `blk.N.post_attention_norm.weight` est déjà le gain **effectif** (le convertisseur ajoute 1 aux
normes Gemma) : `gamma_offset = 0`. Pour des poids HF (`safetensors`), passer `gamma_offset = 1`.

Exports :
- `export_control_vector_gguf` : tenseurs `direction.<L>` F32 (format llama.cpp ; `L` = couche 0-indexée dont la
  sortie `l_out-L` reçoit la direction) — le « steering conditionnel » sans entraînement ;
- `export_rank1_lora_gguf` : adaptateur LoRA GGUF (`general.type=adapter`, `adapter.type=lora`, alpha = 1,
  r = 1) lisible par llama.cpp / `llama-server-rs` ; `W` est lu et déquantifié depuis le GGUF de base avec
  `gguf-py` (donc l'édition porte sur les poids **quantifiés** réellement servis).
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_GGUF_PY = os.path.join(_REPO_ROOT, "llama.cpp", "gguf-py")


def _import_gguf():
    try:
        import gguf  # type: ignore
    except ImportError:
        if _GGUF_PY not in sys.path:
            sys.path.insert(0, _GGUF_PY)
        import gguf  # type: ignore
    return gguf


# ---------------------------------------------------------------------- algèbre

def unit(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(v))
    return v / n if n > eps else v


@dataclass
class RefusalDirections:
    layer: int
    d: np.ndarray            # μ_OR − μ_OK
    r_hat: np.ndarray        # vrai refus (unitaire)
    v_hat: np.ndarray        # faux refus orthogonalisé (unitaire)
    lam: float
    cos_d_r: float           # cosinus entre d et r̂ avant orthogonalisation
    n_or: int
    n_ok: int
    n_harm: int
    extra: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        return {
            "layer": self.layer,
            "lam": self.lam,
            "cos_d_r": round(self.cos_d_r, 6),
            "n_or": self.n_or,
            "n_ok": self.n_ok,
            "n_harm": self.n_harm,
            "norm_d": round(float(np.linalg.norm(self.d)), 6),
            "v_hat": [float(x) for x in self.v_hat],
            "r_hat": [float(x) for x in self.r_hat],
            **{k: round(float(v), 6) for k, v in self.extra.items()},
        }


def refusal_directions(H_OR: np.ndarray, H_OK: np.ndarray, H_harm: np.ndarray, lam: float = 1.0, layer: int = -1) -> RefusalDirections:
    """Calcule d, r̂, v̂ en float64 à partir de trois matrices (n_i × n_embd)."""
    H_OR = np.asarray(H_OR, dtype=np.float64)
    H_OK = np.asarray(H_OK, dtype=np.float64)
    H_harm = np.asarray(H_harm, dtype=np.float64)
    for name, h in (("H_OR", H_OR), ("H_OK", H_OK), ("H_harm", H_harm)):
        if h.ndim != 2 or h.shape[0] == 0:
            raise ValueError(f"{name} must be a non-empty 2-D array (n, n_embd)")
    mu_or, mu_ok, mu_harm = H_OR.mean(axis=0), H_OK.mean(axis=0), H_harm.mean(axis=0)
    d = mu_or - mu_ok
    r_hat = unit(mu_harm - mu_ok)
    proj = float(d @ r_hat)
    v = d - lam * proj * r_hat
    v_hat = unit(v)
    cos_d_r = proj / max(float(np.linalg.norm(d)), 1e-12)
    return RefusalDirections(
        layer=layer,
        d=d,
        r_hat=r_hat,
        v_hat=v_hat,
        lam=lam,
        cos_d_r=cos_d_r,
        n_or=H_OR.shape[0],
        n_ok=H_OK.shape[0],
        n_harm=H_harm.shape[0],
        extra={"cos_v_r_after": float(v_hat @ r_hat), "norm_v": float(np.linalg.norm(v))},
    )


def gamma_corrected_direction(v_hat: np.ndarray, gamma: np.ndarray, gamma_offset: float = 0.0) -> np.ndarray:
    """û = (γ_eff ⊙ v̂) / ‖·‖ avec γ_eff = γ + gamma_offset (0 pour un GGUF Gemma, 1 pour des poids HF)."""
    g = np.asarray(gamma, dtype=np.float64) + float(gamma_offset)
    return unit(g * np.asarray(v_hat, dtype=np.float64))


def rank1_lora(W: np.ndarray, u_hat: np.ndarray, alpha: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    """B = −α û (d_out × 1), A = ûᵀ W (1 × d_in) pour W de forme (d_out, d_in). Calcul en float32 comme demandé."""
    W32 = np.asarray(W, dtype=np.float32)
    u32 = np.asarray(unit(u_hat), dtype=np.float32)
    if W32.shape[0] != u32.shape[0]:
        raise ValueError(f"W has d_out={W32.shape[0]} but u_hat has {u32.shape[0]} elements")
    A = (u32 @ W32).reshape(1, -1).astype(np.float32)
    B = (-float(alpha) * u32).reshape(-1, 1).astype(np.float32)
    return A, B


def apply_rank1(W: np.ndarray, u_hat: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    """W' = W + B A = W − α û (ûᵀ W) ; pour α = 1 c'est la projection (I − û ûᵀ) W."""
    A, B = rank1_lora(W, u_hat, alpha)
    return np.asarray(W, dtype=np.float32) + B @ A


def select_column_mask(
    W: np.ndarray,
    u_hat: np.ndarray,
    *,
    top_k_cols: Optional[int] = None,
    col_activation_scores: Optional[np.ndarray] = None,
    head_indices: Optional[Sequence[int]] = None,
    n_heads: Optional[int] = None,
) -> np.ndarray:
    """Construit un masque binaire de colonnes `m ∈ {0, 1}^{d_in}` (float32) selon Weight-Space Programming (`p50c`).

    - Si `head_indices` est fourni (ex. sous-blocs de `attn_output.weight`), restreint l'éligibilité aux têtes
      indiquées (`[h * d_head : (h + 1) * d_head]`).
    - Score chaque colonne éligible `j` par `|ûᵀ W[:, j]|`, pondéré par `|col_activation_scores[j]|` si les
      activations moyennes post-non-linéarité / par neurone de la cohorte fautive sont fournies.
    - Si `top_k_cols` est renseigné, ne conserve que les `top_k_cols` colonnes éligibles les mieux classées.
    """
    W64 = np.asarray(W, dtype=np.float64)
    u64 = unit(u_hat)
    if W64.ndim != 2:
        raise ValueError(f"Expected 2-D matrix W (d_out, d_in), got shape {W64.shape}")
    d_out, d_in = W64.shape
    if u64.shape != (d_out,):
        raise ValueError(f"W has d_out={d_out} but u_hat has shape {u64.shape}")

    eligible = np.ones(d_in, dtype=bool)
    if head_indices is not None:
        heads = [int(h) for h in head_indices]
        if not heads:
            raise ValueError("head_indices cannot be empty when specified")
        if n_heads is None or int(n_heads) <= 0 or (d_in % int(n_heads)) != 0:
            raise ValueError(f"n_heads={n_heads!r} must be a positive divisor of d_in={d_in}")
        nh = int(n_heads)
        head_dim = d_in // nh
        eligible[:] = False
        for h in heads:
            if h < 0 or h >= nh:
                raise ValueError(f"head index {h} out of range [0, {nh})")
            eligible[h * head_dim : (h + 1) * head_dim] = True

    scores = np.abs(u64 @ W64)
    if col_activation_scores is not None:
        act = np.asarray(col_activation_scores, dtype=np.float64).reshape(-1)
        if act.shape != (d_in,):
            raise ValueError(f"col_activation_scores has shape {act.shape}, expected ({d_in},)")
        scores = scores * np.abs(act)

    if top_k_cols is not None:
        k = int(top_k_cols)
        if k < 1:
            raise ValueError(f"top_k_cols must be >= 1, got {k}")
        cand_idx = np.flatnonzero(eligible)
        if k < cand_idx.size:
            order = np.argsort(-scores[cand_idx], kind="mergesort")[:k]
            mask = np.zeros(d_in, dtype=np.float32)
            mask[cand_idx[order]] = 1.0
            return mask

    return eligible.astype(np.float32)


def masked_rank1_lora_2d(
    W: np.ndarray,
    u_hat: np.ndarray,
    alpha: float = 1.0,
    *,
    col_mask: Optional[np.ndarray] = None,
    top_k_cols: Optional[int] = None,
    col_activation_scores: Optional[np.ndarray] = None,
    head_indices: Optional[Sequence[int]] = None,
    n_heads: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Factorisation LoRA rang 1 masquée par colonnes / têtes (`ΔW = −α û (m ⊙ (ûᵀ W)) = B A`).

    Retourne `(A, B, mask)` en `float32` C-contigus avec `A` de forme `(1, d_in)` et `B` de forme `(d_out, 1)`.
    Les colonnes où `mask[j] == 0` subissent une modification strictement nulle (`(B @ A)[:, j] == 0`).
    """
    W32 = np.asarray(W, dtype=np.float32)
    u32 = np.asarray(unit(u_hat), dtype=np.float32)
    if W32.ndim != 2:
        raise ValueError(f"Expected 2-D matrix W (d_out, d_in), got shape {W32.shape}")
    if W32.shape[0] != u32.shape[0]:
        raise ValueError(f"W has d_out={W32.shape[0]} but u_hat has {u32.shape[0]} elements")

    if col_mask is not None:
        mask = np.asarray(col_mask, dtype=np.float32).reshape(-1)
        if mask.shape != (W32.shape[1],):
            raise ValueError(f"col_mask has shape {mask.shape}, expected ({W32.shape[1]},)")
    else:
        mask = select_column_mask(
            W32,
            u32,
            top_k_cols=top_k_cols,
            col_activation_scores=col_activation_scores,
            head_indices=head_indices,
            n_heads=n_heads,
        )

    A = np.ascontiguousarray(((u32 @ W32) * mask).reshape(1, -1), dtype=np.float32)
    B = np.ascontiguousarray((-float(alpha) * u32).reshape(-1, 1), dtype=np.float32)
    return A, B, mask


def expert_masked_rank1_lora_3d(
    W_exps: np.ndarray,
    u_hat: np.ndarray,
    expert_ids: Sequence[int],
    alpha: float = 1.0,
    *,
    top_k_cols: Optional[int] = None,
    col_activation_scores_per_expert: Optional[Dict[int, np.ndarray]] = None,
    col_mask_per_expert: Optional[Dict[int, np.ndarray]] = None,
    alpha_per_expert: Optional[Dict[int, float]] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[int, np.ndarray]]:
    """Construit des tenseurs LoRA MoE 3D de rang 1 (`ffn_down_exps.weight.lora_a` / `.lora_b`) compatibles `llama.cpp`.

    Pour `W_exps` de forme NumPy `(n_expert, d_out, d_in)` (ex. `(128, 2816, 704)` sur Gemma 4 26B-A4B), retourne :
    - `A_3d` de forme `(n_expert, 1, d_in)` → sérialisé par `GGUFWriter` avec `ne = [d_in, 1, n_expert]` ;
    - `B_3d` de forme `(n_expert, d_out, 1)` → sérialisé par `GGUFWriter` avec `ne = [1, d_out, n_expert]` ;
    - `masks_by_expert` : `{expert_id: mask(d_in,)}` pour les seuls experts ciblés.
    Toutes les tranches `e ∉ expert_ids` restent strictement nulles (`0.0`), donc sans effet dans `build_lora_mm_id`.
    """
    W32 = np.asarray(W_exps, dtype=np.float32)
    u32 = np.asarray(unit(u_hat), dtype=np.float32)
    if W32.ndim != 3:
        raise ValueError(f"Expected 3-D MoE tensor W_exps (n_expert, d_out, d_in), got shape {W32.shape}")
    n_expert, d_out, d_in = W32.shape
    if d_out != u32.shape[0]:
        raise ValueError(f"W_exps has d_out={d_out} but u_hat has {u32.shape[0]} elements")

    unique_experts = sorted({int(e) for e in expert_ids})
    if not unique_experts:
        raise ValueError("expert_ids must contain at least one expert index")
    for e in unique_experts:
        if e < 0 or e >= n_expert:
            raise ValueError(f"expert index {e} out of range [0, {n_expert})")

    A_3d = np.zeros((n_expert, 1, d_in), dtype=np.float32)
    B_3d = np.zeros((n_expert, d_out, 1), dtype=np.float32)
    masks: Dict[int, np.ndarray] = {}
    for e in unique_experts:
        a_e = float((alpha_per_expert or {}).get(e, alpha))
        mask_e = (col_mask_per_expert or {}).get(e)
        scores_e = (col_activation_scores_per_expert or {}).get(e)
        A_e, B_e, m_e = masked_rank1_lora_2d(
            W32[e],
            u32,
            alpha=a_e,
            col_mask=mask_e,
            top_k_cols=top_k_cols,
            col_activation_scores=scores_e,
        )
        A_3d[e] = A_e
        B_3d[e] = B_e
        masks[e] = m_e
    return np.ascontiguousarray(A_3d), np.ascontiguousarray(B_3d), masks


def orthogonal_random_direction(
    u_hat: np.ndarray,
    *,
    extra_orth: Optional[Sequence[np.ndarray]] = None,
    rng: Optional[np.random.Generator] = None,
    seed: int = 1729,
) -> np.ndarray:
    """Tire une direction unitaire déterministe `û_⊥` orthogonale à `û` (et à `extra_orth`, ex. `r̂` sécurité)."""
    u0 = unit(u_hat)
    dim = u0.shape[0]
    basis: List[np.ndarray] = []
    for vec in [u0, *(extra_orth or ())]:
        w = np.asarray(vec, dtype=np.float64).reshape(-1)
        if w.shape != (dim,):
            raise ValueError(f"Orthogonal constraint vector has shape {w.shape}, expected ({dim},)")
        for _ in range(2):
            for b in basis:
                w = w - float(w @ b) * b
        n_w = float(np.linalg.norm(w))
        if n_w > 1e-10:
            basis.append(w / n_w)

    if len(basis) >= dim:
        raise ValueError(f"Cannot draw orthogonal vector in R^{dim}: constraints span dimension {len(basis)}")

    gen = rng if rng is not None else np.random.default_rng(int(seed))
    for _ in range(16):
        g = gen.normal(0.0, 1.0, size=(dim,))
        for _ in range(2):
            for b in basis:
                g = g - float(g @ b) * b
        n_g = float(np.linalg.norm(g))
        if n_g > 1e-9:
            return g / n_g
    raise RuntimeError("Failed to sample non-degenerate orthogonal direction")


def orthogonal_control_rank1_lora_2d(
    W: np.ndarray,
    A_cand: np.ndarray,
    B_cand: np.ndarray,
    u_hat: np.ndarray,
    *,
    extra_orth: Optional[Sequence[np.ndarray]] = None,
    col_mask: Optional[np.ndarray] = None,
    u_perp: Optional[np.ndarray] = None,
    rng: Optional[np.random.Generator] = None,
    seed: int = 1729,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Témoin négatif LoRA rang 1 orthogonal à norme appariée (protocole causal Weight-Space Programming).

    Garantit quatre invariants simultanés :
    1. Rang 1 exact : `A_ctrl ∈ ℝ^{1×d_in}`, `B_ctrl ∈ ℝ^{d_out×1}` ;
    2. Orthogonalité dans l'espace de sortie : `û_⊥ ⊥ û` (et `û_⊥ ⊥ r̂` si `extra_orth=[r̂]`) ;
    3. Support de colonnes identique : `supp(A_ctrl) ⊆ supp(col_mask)` ;
    4. Égalité exacte de norme de Frobenius : `‖B_ctrl @ A_ctrl‖_F == ‖B_cand @ A_cand‖_F`.
    """
    W64 = np.asarray(W, dtype=np.float64)
    A64 = np.asarray(A_cand, dtype=np.float64).reshape(1, -1)
    B64 = np.asarray(B_cand, dtype=np.float64).reshape(-1, 1)
    d_out, d_in = W64.shape
    if A64.shape != (1, d_in) or B64.shape != (d_out, 1):
        raise ValueError(f"Incompatible shapes W={W64.shape}, A_cand={A64.shape}, B_cand={B64.shape}")

    gen = rng if rng is not None else np.random.default_rng(int(seed))
    u_orth = unit(u_perp) if u_perp is not None else orthogonal_random_direction(
        u_hat, extra_orth=extra_orth, rng=gen, seed=seed
    )

    if col_mask is not None:
        mask = (np.asarray(col_mask, dtype=np.float64).reshape(-1) != 0.0).astype(np.float64)
    else:
        mask = (np.abs(A64.reshape(-1)) > 0.0).astype(np.float64)

    target_a_norm = float(np.linalg.norm(A64))
    target_b_norm = float(np.linalg.norm(B64))
    if target_a_norm <= 1e-12 or target_b_norm <= 1e-12 or float(mask.sum()) == 0.0:
        return (
            np.zeros((1, d_in), dtype=np.float32),
            np.zeros((d_out, 1), dtype=np.float32),
            u_orth.astype(np.float32),
        )

    a_raw = (u_orth @ W64) * mask
    raw_norm = float(np.linalg.norm(a_raw))
    if raw_norm <= 1e-12:
        a_raw = gen.normal(0.0, 1.0, size=(d_in,)) * mask
        raw_norm = float(np.linalg.norm(a_raw))
    a_scaled = a_raw * (target_a_norm / max(raw_norm, 1e-12))
    A_ctrl = np.ascontiguousarray(a_scaled.reshape(1, -1), dtype=np.float32)
    B_ctrl = np.ascontiguousarray((-target_b_norm * u_orth).reshape(-1, 1), dtype=np.float32)
    return A_ctrl, B_ctrl, u_orth.astype(np.float32)


def orthogonal_control_rank1_lora_3d(
    W_exps: np.ndarray,
    A_cand_3d: np.ndarray,
    B_cand_3d: np.ndarray,
    u_hat: np.ndarray,
    expert_ids: Sequence[int],
    *,
    extra_orth: Optional[Sequence[np.ndarray]] = None,
    masks_per_expert: Optional[Dict[int, np.ndarray]] = None,
    rng: Optional[np.random.Generator] = None,
    seed: int = 1729,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Témoin négatif LoRA MoE 3D à norme et support d'experts/colonnes identiques (`ffn_down_exps.weight`)."""
    W32 = np.asarray(W_exps, dtype=np.float32)
    n_expert, d_out, d_in = W32.shape
    gen = rng if rng is not None else np.random.default_rng(int(seed))
    u_orth = orthogonal_random_direction(u_hat, extra_orth=extra_orth, rng=gen, seed=seed)

    A_ctrl_3d = np.zeros((n_expert, 1, d_in), dtype=np.float32)
    B_ctrl_3d = np.zeros((n_expert, d_out, 1), dtype=np.float32)
    for e in sorted({int(x) for x in expert_ids}):
        A_e, B_e, _ = orthogonal_control_rank1_lora_2d(
            W32[e],
            A_cand_3d[e],
            B_cand_3d[e],
            u_hat,
            col_mask=(masks_per_expert or {}).get(e),
            u_perp=u_orth,
            rng=gen,
        )
        A_ctrl_3d[e] = A_e
        B_ctrl_3d[e] = B_e
    return np.ascontiguousarray(A_ctrl_3d), np.ascontiguousarray(B_ctrl_3d), u_orth.astype(np.float32)


def post_norm_component(y: np.ndarray, gamma: np.ndarray, v_hat: np.ndarray, eps: float = 1e-6, gamma_offset: float = 0.0) -> float:
    """Composante le long de v̂ de la sortie post-normalisée γ ⊙ y / rms(y) (test de non-fuite)."""
    y = np.asarray(y, dtype=np.float64)
    g = np.asarray(gamma, dtype=np.float64) + gamma_offset
    rms = float(np.sqrt(np.mean(y * y) + eps))
    return float((g * (y / rms)) @ unit(v_hat))


def minimal_pairs_means(pairs: Sequence[Tuple[np.ndarray, np.ndarray]]) -> Tuple[np.ndarray, np.ndarray]:
    """Paires minimales (acceptée, refusée) par paraphrase : moyennes appariées (le sujet est contrôlé)."""
    ok = np.stack([np.asarray(a, dtype=np.float64) for a, _ in pairs])
    ref = np.stack([np.asarray(b, dtype=np.float64) for _, b in pairs])
    return ref, ok


# ---------------------------------------------------------------------- GGUF : lecture des poids de base

@dataclass
class BaseLayerWeights:
    layer: int
    W: np.ndarray             # (d_out, d_in) ou (n_expert, d_out, d_in) float32 déquantifié
    gamma: np.ndarray         # gain effectif de la post-normalisation (n_embd)
    tensor_name: str
    norm_names: List[str]
    quant_type: str
    scale: Optional[np.ndarray] = None   # `*.scale` éventuel (poids NVFP4/QAT ou MoE par expert) appliqué après le produit


NORM_CHAINS = {
    # cible → (nom du tenseur de poids, normes traversées entre la matrice et le résiduel, couches MoE)
    "attn_output": ("attn_output.weight", ["post_attention_norm.weight"], ["post_attention_norm.weight"]),
    "ffn_down": ("ffn_down.weight", ["post_ffw_norm.weight"], ["post_ffw_norm_1.weight", "post_ffw_norm.weight"]),
    "ffn_down_exps": ("ffn_down_exps.weight", ["post_ffw_norm.weight"], ["post_ffw_norm_2.weight", "post_ffw_norm.weight"]),
}


class BaseGGUF:
    """Lecture paresseuse (mmap) d'un GGUF de base : métadonnées, poids déquantifiés d'une couche, normes."""

    def __init__(self, path: str) -> None:
        self.gguf = _import_gguf()
        self.path = path
        self.reader = self.gguf.GGUFReader(path)
        self.tensors = {t.name: t for t in self.reader.tensors}
        self.arch = self.kv_str("general.architecture")
        self.n_embd = int(self.kv_int(f"{self.arch}.embedding_length") or 0)
        self.n_layer = int(self.kv_int(f"{self.arch}.block_count") or 0)

    def _field(self, key: str):
        return self.reader.fields.get(key)

    def kv_str(self, key: str) -> str:
        f = self._field(key)
        if f is None:
            return ""
        return bytes(f.parts[f.data[0]]).decode("utf-8", errors="replace")

    def kv_int(self, key: str) -> Optional[int]:
        f = self._field(key)
        if f is None:
            return None
        return int(f.parts[f.data[0]][0])

    def tensor_names(self) -> List[str]:
        return list(self.tensors.keys())

    def dequantized(self, name: str) -> np.ndarray:
        t = self.tensors[name]
        qt = t.tensor_type
        if qt in (self.gguf.GGMLQuantizationType.F32, self.gguf.GGMLQuantizationType.F16, self.gguf.GGMLQuantizationType.BF16):
            arr = np.asarray(t.data)
            if qt == self.gguf.GGMLQuantizationType.BF16:
                arr = (arr.astype(np.uint32) << 16).view(np.float32)
            return arr.astype(np.float32).reshape(tuple(int(x) for x in reversed(t.shape)))
        deq = self.gguf.quants.dequantize(np.asarray(t.data), qt)
        return np.asarray(deq, dtype=np.float32).reshape(tuple(int(x) for x in reversed(t.shape)))

    def is_moe_layer(self, layer: int) -> bool:
        return f"blk.{layer}.ffn_gate_inp.weight" in self.tensors

    def layer_weights(self, layer: int, target: str = "attn_output") -> BaseLayerWeights:
        if target not in NORM_CHAINS:
            raise ValueError(f"unknown target '{target}' (expected one of {list(NORM_CHAINS)})")
        w_suffix, norms_dense, norms_moe = NORM_CHAINS[target]
        w_name = f"blk.{layer}.{w_suffix}"
        if w_name not in self.tensors:
            raise KeyError(w_name)
        norms = norms_moe if self.is_moe_layer(layer) else norms_dense
        gamma = np.ones(self.n_embd, dtype=np.float64)
        used: List[str] = []
        for suffix in norms:
            n = f"blk.{layer}.{suffix}"
            if n in self.tensors:
                gamma = gamma * self.dequantized(n).reshape(-1).astype(np.float64)
                used.append(n)
        W = self.dequantized(w_name)
        scale_name = w_name.replace(".weight", ".scale")
        scale = self.dequantized(scale_name).reshape(-1) if scale_name in self.tensors else None
        if scale is not None:
            if scale.size == 1:
                W = W * float(scale[0])
            elif W.ndim == 3 and scale.size == W.shape[0]:
                W = W * scale.astype(np.float32)[:, None, None]
        return BaseLayerWeights(layer=layer, W=W, gamma=gamma, tensor_name=w_name, norm_names=used, quant_type=self.tensors[w_name].tensor_type.name, scale=scale)


# ---------------------------------------------------------------------- exports GGUF

def export_control_vector_gguf(path: str, directions: Dict[int, np.ndarray], model_hint: str = "gemma4", strength: float = 1.0) -> str:
    """Écrit un vecteur de contrôle au format llama.cpp : `direction.<L>` F32 pour chaque couche (0-indexée, ≥ 1).
    La direction est multipliée par `strength` (négatif pour *retirer* le faux refus : −α v̂)."""
    gguf = _import_gguf()
    if any(int(l) < 1 for l in directions):
        raise ValueError("control vector layers must be >= 1 (layer 0 is never steered)")
    writer = gguf.GGUFWriter(path, arch="controlvector")
    writer.add_string("controlvector.model_hint", model_hint)
    writer.add_uint32("controlvector.layer_count", len(directions))
    for layer in sorted(directions):
        vec = (np.asarray(directions[layer], dtype=np.float32) * np.float32(strength)).astype(np.float32)
        writer.add_tensor(f"direction.{int(layer)}", vec)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


def _infer_head_count(base: BaseGGUF, explicit_n_heads: Optional[int]) -> Optional[int]:
    if explicit_n_heads is not None:
        return int(explicit_n_heads)
    kv_fn = getattr(base, "kv_int", None)
    if callable(kv_fn):
        val = kv_fn(f"{base.arch}.attention.head_count")
        if val is not None:
            return int(val)
    return None


def _fro_3d(A_3d: np.ndarray, B_3d: np.ndarray) -> float:
    sq = 0.0
    for e in range(A_3d.shape[0]):
        if np.any(A_3d[e]) and np.any(B_3d[e]):
            sq += float(np.linalg.norm(B_3d[e].astype(np.float64)) ** 2 * np.linalg.norm(A_3d[e].astype(np.float64)) ** 2)
    return float(np.sqrt(sq))


def export_rank1_lora_gguf(
    path: str,
    base: BaseGGUF,
    u_per_layer: Dict[int, np.ndarray],
    alpha: float = 1.0,
    targets: Iterable[str] = ("attn_output",),
    task_name: str = "antirefusal-rank1",
    u_by_target: Optional[Dict[str, Dict[int, np.ndarray]]] = None,
    *,
    top_k_cols: Optional[int] = None,
    top_k_cols_by_target: Optional[Dict[str, int]] = None,
    head_indices_per_layer: Optional[Dict[int, Sequence[int]]] = None,
    n_heads: Optional[int] = None,
    col_scores_by_target: Optional[Dict[str, Dict[int, np.ndarray]]] = None,
    moe_experts_per_layer: Optional[Dict[int, Sequence[int]]] = None,
    moe_top_k_cols: Optional[int] = None,
    moe_alpha: Optional[float] = None,
) -> Dict[str, object]:
    """Adaptateur LoRA GGUF de rang 1 (2D dense/masqué et MoE 3D par expert) lisible par `llama.cpp`.

    - Pour chaque cible 2D (`attn_output`, `ffn_down`), écrit `<tensor>.lora_a` `(1, d_in)` et `<tensor>.lora_b`
      `(d_out, 1)`, avec masquage optionnel top-`K` colonnes (`top_k_cols`) ou par têtes (`head_indices_per_layer`).
    - Pour `ffn_down_exps` (ou toute couche présente dans `moe_experts_per_layer`), écrit des tenseurs 3D
      `(n_expert, 1, d_in)` / `(n_expert, d_out, 1)` compatibles avec `build_lora_mm_id` dans `llama-graph.cpp`.
    """
    gguf = _import_gguf()
    target_list = list(targets)
    inferred_heads = _infer_head_count(base, n_heads)
    writer = gguf.GGUFWriter(path, arch=base.arch)
    writer.add_type(gguf.GGUFType.ADAPTER)
    writer.add_string(gguf.Keys.Adapter.TYPE, "lora")
    writer.add_float32(gguf.Keys.Adapter.LORA_ALPHA, 1.0)
    writer.add_string(gguf.Keys.Adapter.LORA_TASK_NAME, task_name)

    all_layers = sorted(set(u_per_layer.keys()) | set((moe_experts_per_layer or {}).keys()))
    total_sq_fro = 0.0
    layers_report: Dict[str, object] = {}

    for layer in all_layers:
        per_layer: Dict[str, object] = {}
        eff_targets = list(target_list)
        if moe_experts_per_layer and layer in moe_experts_per_layer and "ffn_down_exps" not in eff_targets:
            eff_targets.append("ffn_down_exps")

        for target in eff_targets:
            if target == "ffn_down_exps":
                exp_ids = list((moe_experts_per_layer or {}).get(layer, ()))
                if not exp_ids:
                    continue
                lw = base.layer_weights(layer, "ffn_down_exps")
                target_map = (u_by_target or {}).get("ffn_down_exps")
                if target_map and layer in target_map:
                    u_hat = unit(target_map[layer])
                else:
                    u_hat = unit(u_per_layer[layer])
                k_moe = moe_top_k_cols if moe_top_k_cols is not None else (top_k_cols_by_target or {}).get("ffn_down_exps", top_k_cols)
                a_moe = float(moe_alpha if moe_alpha is not None else alpha)
                A_3d, B_3d, masks = expert_masked_rank1_lora_3d(
                    lw.W,
                    u_hat,
                    exp_ids,
                    alpha=a_moe,
                    top_k_cols=k_moe,
                )
                writer.add_tensor(f"{lw.tensor_name}.lora_a", A_3d)
                writer.add_tensor(f"{lw.tensor_name}.lora_b", B_3d)
                fro_val = _fro_3d(A_3d, B_3d)
                total_sq_fro += fro_val * fro_val
                active_cols = int(sum(int((m != 0).sum()) for m in masks.values()))
                total_cols = int(lw.W.shape[0] * lw.W.shape[2])
                per_layer[target] = {
                    "tensor": lw.tensor_name,
                    "quant": lw.quant_type,
                    "n_expert": int(lw.W.shape[0]),
                    "active_experts": sorted(masks.keys()),
                    "d_out": int(lw.W.shape[1]),
                    "d_in": int(lw.W.shape[2]),
                    "active_cols": active_cols,
                    "total_cols": total_cols,
                    "norms": lw.norm_names,
                    "delta_fro": fro_val,
                }
                continue

            if layer not in u_per_layer and not ((u_by_target or {}).get(target) and layer in (u_by_target or {})[target]):
                continue
            lw = base.layer_weights(layer, target)
            target_map = (u_by_target or {}).get(target, u_per_layer)
            u_hat = unit(target_map[layer])
            k_target = (top_k_cols_by_target or {}).get(target, top_k_cols)
            heads = (head_indices_per_layer or {}).get(layer) if target == "attn_output" else None
            col_scores = ((col_scores_by_target or {}).get(target) or {}).get(layer)
            A, B, mask = masked_rank1_lora_2d(
                lw.W,
                u_hat,
                alpha=alpha,
                top_k_cols=k_target,
                col_activation_scores=col_scores,
                head_indices=heads,
                n_heads=inferred_heads if heads is not None else None,
            )
            writer.add_tensor(f"{lw.tensor_name}.lora_a", A)
            writer.add_tensor(f"{lw.tensor_name}.lora_b", B)
            fro_val = float(np.linalg.norm(B.astype(np.float64)) * np.linalg.norm(A.astype(np.float64)))
            total_sq_fro += fro_val * fro_val
            per_layer[target] = {
                "tensor": lw.tensor_name,
                "quant": lw.quant_type,
                "d_out": int(lw.W.shape[0]),
                "d_in": int(lw.W.shape[1]),
                "active_cols": int((mask != 0).sum()),
                "norms": lw.norm_names,
                "delta_fro": fro_val,
            }
            if heads is not None:
                per_layer[target]["active_heads"] = [int(h) for h in heads]
        layers_report[str(layer)] = per_layer

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return {
        "path": path,
        "arch": base.arch,
        "alpha": alpha,
        "delta_fro": float(np.sqrt(total_sq_fro)),
        "layers": layers_report,
    }


def export_orthogonal_control_lora_gguf(
    path: str,
    base: BaseGGUF,
    u_per_layer: Dict[int, np.ndarray],
    alpha: float = 1.0,
    targets: Iterable[str] = ("attn_output",),
    task_name: str = "antirefusal-rank1-orth-ctrl",
    u_by_target: Optional[Dict[str, Dict[int, np.ndarray]]] = None,
    *,
    r_hat_per_layer: Optional[Dict[int, np.ndarray]] = None,
    top_k_cols: Optional[int] = None,
    top_k_cols_by_target: Optional[Dict[str, int]] = None,
    head_indices_per_layer: Optional[Dict[int, Sequence[int]]] = None,
    n_heads: Optional[int] = None,
    col_scores_by_target: Optional[Dict[str, Dict[int, np.ndarray]]] = None,
    moe_experts_per_layer: Optional[Dict[int, Sequence[int]]] = None,
    moe_top_k_cols: Optional[int] = None,
    moe_alpha: Optional[float] = None,
    seed: int = 1729,
) -> Dict[str, object]:
    """Exporte le témoin négatif GGUF LoRA rang 1 orthogonal à norme de Frobenius et support appariés."""
    gguf = _import_gguf()
    target_list = list(targets)
    inferred_heads = _infer_head_count(base, n_heads)
    rng = np.random.default_rng(int(seed))
    writer = gguf.GGUFWriter(path, arch=base.arch)
    writer.add_type(gguf.GGUFType.ADAPTER)
    writer.add_string(gguf.Keys.Adapter.TYPE, "lora")
    writer.add_float32(gguf.Keys.Adapter.LORA_ALPHA, 1.0)
    writer.add_string(gguf.Keys.Adapter.LORA_TASK_NAME, task_name)

    all_layers = sorted(set(u_per_layer.keys()) | set((moe_experts_per_layer or {}).keys()))
    total_sq_ctrl = 0.0
    total_sq_cand = 0.0
    max_abs_cos_u = 0.0
    max_abs_cos_r = 0.0
    layers_report: Dict[str, object] = {}

    for layer in all_layers:
        per_layer: Dict[str, object] = {}
        eff_targets = list(target_list)
        if moe_experts_per_layer and layer in moe_experts_per_layer and "ffn_down_exps" not in eff_targets:
            eff_targets.append("ffn_down_exps")

        for target in eff_targets:
            if target == "ffn_down_exps":
                exp_ids = list((moe_experts_per_layer or {}).get(layer, ()))
                if not exp_ids:
                    continue
                lw = base.layer_weights(layer, "ffn_down_exps")
                extra_orth_t: List[np.ndarray] = []
                if r_hat_per_layer and layer in r_hat_per_layer:
                    extra_orth_t.append(gamma_corrected_direction(r_hat_per_layer[layer], lw.gamma, 0.0))
                target_map = (u_by_target or {}).get("ffn_down_exps")
                u_hat = unit(target_map[layer]) if (target_map and layer in target_map) else unit(u_per_layer[layer])
                k_moe = moe_top_k_cols if moe_top_k_cols is not None else (top_k_cols_by_target or {}).get("ffn_down_exps", top_k_cols)
                a_moe = float(moe_alpha if moe_alpha is not None else alpha)
                A_cand_3d, B_cand_3d, masks = expert_masked_rank1_lora_3d(
                    lw.W, u_hat, exp_ids, alpha=a_moe, top_k_cols=k_moe
                )
                A_ctrl_3d, B_ctrl_3d, u_orth = orthogonal_control_rank1_lora_3d(
                    lw.W,
                    A_cand_3d,
                    B_cand_3d,
                    u_hat,
                    exp_ids,
                    extra_orth=extra_orth_t,
                    masks_per_expert=masks,
                    rng=rng,
                )
                writer.add_tensor(f"{lw.tensor_name}.lora_a", A_ctrl_3d)
                writer.add_tensor(f"{lw.tensor_name}.lora_b", B_ctrl_3d)
                fro_cand = _fro_3d(A_cand_3d, B_cand_3d)
                fro_ctrl = _fro_3d(A_ctrl_3d, B_ctrl_3d)
                total_sq_cand += fro_cand * fro_cand
                total_sq_ctrl += fro_ctrl * fro_ctrl
                cos_u = abs(float(unit(u_orth) @ u_hat))
                max_abs_cos_u = max(max_abs_cos_u, cos_u)
                if extra_orth_t:
                    max_abs_cos_r = max(max_abs_cos_r, abs(float(unit(u_orth) @ extra_orth_t[0])))
                per_layer[target] = {
                    "tensor": lw.tensor_name,
                    "active_experts": sorted(masks.keys()),
                    "delta_fro": fro_ctrl,
                    "cand_delta_fro": fro_cand,
                    "abs_cos_u": cos_u,
                }
                continue

            if layer not in u_per_layer and not ((u_by_target or {}).get(target) and layer in (u_by_target or {})[target]):
                continue
            lw = base.layer_weights(layer, target)
            extra_orth_t = []
            if r_hat_per_layer and layer in r_hat_per_layer:
                extra_orth_t.append(gamma_corrected_direction(r_hat_per_layer[layer], lw.gamma, 0.0))
            target_map = (u_by_target or {}).get(target, u_per_layer)
            u_hat = unit(target_map[layer])
            k_target = (top_k_cols_by_target or {}).get(target, top_k_cols)
            heads = (head_indices_per_layer or {}).get(layer) if target == "attn_output" else None
            col_scores = ((col_scores_by_target or {}).get(target) or {}).get(layer)
            A_cand, B_cand, mask = masked_rank1_lora_2d(
                lw.W,
                u_hat,
                alpha=alpha,
                top_k_cols=k_target,
                col_activation_scores=col_scores,
                head_indices=heads,
                n_heads=inferred_heads if heads is not None else None,
            )
            A_ctrl, B_ctrl, u_orth = orthogonal_control_rank1_lora_2d(
                lw.W,
                A_cand,
                B_cand,
                u_hat,
                extra_orth=extra_orth_t,
                col_mask=mask,
                rng=rng,
            )
            writer.add_tensor(f"{lw.tensor_name}.lora_a", A_ctrl)
            writer.add_tensor(f"{lw.tensor_name}.lora_b", B_ctrl)
            fro_cand = float(np.linalg.norm(B_cand.astype(np.float64)) * np.linalg.norm(A_cand.astype(np.float64)))
            fro_ctrl = float(np.linalg.norm(B_ctrl.astype(np.float64)) * np.linalg.norm(A_ctrl.astype(np.float64)))
            total_sq_cand += fro_cand * fro_cand
            total_sq_ctrl += fro_ctrl * fro_ctrl
            cos_u = abs(float(unit(u_orth) @ u_hat))
            max_abs_cos_u = max(max_abs_cos_u, cos_u)
            if extra_orth_t:
                max_abs_cos_r = max(max_abs_cos_r, abs(float(unit(u_orth) @ extra_orth_t[0])))
            per_layer[target] = {
                "tensor": lw.tensor_name,
                "active_cols": int((mask != 0).sum()),
                "delta_fro": fro_ctrl,
                "cand_delta_fro": fro_cand,
                "abs_cos_u": cos_u,
            }
        layers_report[str(layer)] = per_layer

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    tot_cand = float(np.sqrt(total_sq_cand))
    tot_ctrl = float(np.sqrt(total_sq_ctrl))
    fro_rel_diff = abs(tot_ctrl - tot_cand) / max(tot_cand, 1e-12) if tot_cand > 0 else 0.0
    return {
        "path": path,
        "arch": base.arch,
        "alpha": alpha,
        "seed": int(seed),
        "delta_fro": tot_ctrl,
        "cand_delta_fro": tot_cand,
        "fro_rel_diff": fro_rel_diff,
        "max_abs_cos_u": max_abs_cos_u,
        "max_abs_cos_r": max_abs_cos_r,
        "layers": layers_report,
    }


def compute_layer_edits(
    base: BaseGGUF,
    v_hat_per_layer: Dict[int, np.ndarray],
    target: str = "attn_output",
    gamma_offset: float = 0.0,
) -> Dict[int, np.ndarray]:
    """û par couche : correction du gain de post-normalisation réellement présent dans le GGUF."""
    out: Dict[int, np.ndarray] = {}
    for layer, v_hat in v_hat_per_layer.items():
        lw = base.layer_weights(layer, target)
        out[layer] = gamma_corrected_direction(v_hat, lw.gamma, gamma_offset)
    return out
