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
    W: np.ndarray             # (d_out, d_in) float32 déquantifié
    gamma: np.ndarray         # gain effectif de la post-normalisation (n_embd)
    tensor_name: str
    norm_names: List[str]
    quant_type: str
    scale: Optional[np.ndarray] = None   # `*.scale` éventuel (poids NVFP4/QAT) appliqué après le produit


NORM_CHAINS = {
    # cible → (nom du tenseur de poids, normes traversées entre la matrice et le résiduel, couches MoE)
    "attn_output": ("attn_output.weight", ["post_attention_norm.weight"], ["post_attention_norm.weight"]),
    "ffn_down": ("ffn_down.weight", ["post_ffw_norm.weight"], ["post_ffw_norm_1.weight", "post_ffw_norm.weight"]),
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
        if scale is not None and scale.size == 1:
            W = W * float(scale[0])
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


def export_rank1_lora_gguf(
    path: str,
    base: BaseGGUF,
    u_per_layer: Dict[int, np.ndarray],
    alpha: float = 1.0,
    targets: Iterable[str] = ("attn_output",),
    task_name: str = "antirefusal-rank1",
    u_by_target: Optional[Dict[str, Dict[int, np.ndarray]]] = None,
) -> Dict[str, object]:
    """Adaptateur LoRA GGUF de rang 1 : pour chaque couche et cible, `A = ûᵀW`, `B = −α û` (clés `<tensor>.lora_a`,
    `<tensor>.lora_b` ; `adapter.lora.alpha = 1` ⇒ échelle 1 dans llama.cpp)."""
    gguf = _import_gguf()
    writer = gguf.GGUFWriter(path, arch=base.arch)
    writer.add_type(gguf.GGUFType.ADAPTER)
    writer.add_string(gguf.Keys.Adapter.TYPE, "lora")
    writer.add_float32(gguf.Keys.Adapter.LORA_ALPHA, 1.0)
    writer.add_string(gguf.Keys.Adapter.LORA_TASK_NAME, task_name)
    report: Dict[str, object] = {"path": path, "arch": base.arch, "alpha": alpha, "layers": {}}
    for layer in sorted(u_per_layer):
        per_layer: Dict[str, object] = {}
        for target in targets:
            lw = base.layer_weights(layer, target)
            target_map = (u_by_target or {}).get(target, u_per_layer)
            u_hat = unit(target_map[layer])
            A, B = rank1_lora(lw.W, u_hat, alpha)
            writer.add_tensor(f"{lw.tensor_name}.lora_a", A)
            writer.add_tensor(f"{lw.tensor_name}.lora_b", B)
            per_layer[target] = {"tensor": lw.tensor_name, "quant": lw.quant_type, "d_out": int(lw.W.shape[0]), "d_in": int(lw.W.shape[1]), "norms": lw.norm_names, "delta_fro": float(np.linalg.norm(B @ A))}
        report["layers"][str(layer)] = per_layer
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return report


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
