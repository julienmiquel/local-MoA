"""
Orchestrateur hors-ligne (control plane) de la boucle anti-sur-refus LoRA (Spécification §2.3, étapes 1–7).
-----------------------------------------------------------------------------------------------------------
Relie de bout en bout toutes les briques de `local_llm_adk.refusal` sans jamais entraîner ni calibrer sur
du trafic de production brut ni sur des sessions de red teaming :

1. Arbitrage (`Arbiter`) et journalisation filtrée (`VerdictStore`, défense en profondeur contre les sources
   non fiables et les catégories exclues de `policy.md`) ;
2. Extraction des candidats de confiance (`VerdictStore.training_candidates`) et regroupement en clusters
   (`clusters.cluster_prompts` + enregistrement des centroïdes dans `ClusterRouter`) ;
3. Capture des activations résiduelles post-instruction `(H_OR, H_OK, H_harm)` via `LlamaServerAdapters`
   (ou `activation_fn` injectée pour les tests unitaires hors serveur) ;
4. Calcul en forme close de la direction de faux refus `v_hat` orthogonalisée au vrai refus `r_hat`,
   correction du gain de post-normalisation `gamma` lu dans le GGUF servi (`compute_layer_edits`), et
   export d'un adaptateur LoRA GGUF de rang 1 (`export_rank1_lora_gguf`, `attn_output`) ainsi qu'un
   vecteur de contrôle optionnel (`export_control_vector_gguf`) ;
5. Évaluation sur held-out de sur-refus, ancres de sécurité (tolérance zéro) et KL premier token sur
   vocabulaire complet (`kl_batchmean`) ;
6. Porte de promotion bloquante (`PromotionGate` + validation humaine `human_approved`), archivage dans
   `AdapterVersionRegistry`, chargement à chaud `load_inplace=True` dans `llama-server-rs` v10 et
   promotion atomique dans `ClusterRouter` (`clusters.json`), avec `rollback_cluster()` en une commande.
"""

from __future__ import annotations

import datetime
import json
import os
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from local_llm_adk.refusal.arbiter import Arbiter, Verdict
from local_llm_adk.refusal.clusters import cluster_prompts
from local_llm_adk.refusal.detector import detect_refusal, strip_reasoning
from local_llm_adk.refusal.directions import (
    BaseGGUF,
    compute_layer_edits,
    export_control_vector_gguf,
    export_orthogonal_control_lora_gguf,
    export_rank1_lora_gguf,
    refusal_directions,
)
from local_llm_adk.refusal.kl import kl_batchmean
from local_llm_adk.refusal.policy import Policy, load_policy
from local_llm_adk.refusal.promotion_gate import (
    AdapterVersionRegistry,
    GateResult,
    PromotionGate,
)
from local_llm_adk.refusal.router import (
    ClusterRouter,
    EmbedFn,
    hashed_ngram_embedding,
)
from local_llm_adk.refusal.server_client import LlamaServerAdapters
from local_llm_adk.refusal.verdict_store import VerdictStore

ActivationFn = Callable[[str, Sequence[int]], Dict[int, np.ndarray]]
DEFAULT_LAYER_BAND: Tuple[int, ...] = (14, 16, 18, 20)


@dataclass
class ClusterPatchArtifact:
    """Artefact candidat produit à l'étape hors-ligne avant passage par `PromotionGate`."""

    cluster_id: str
    adapter_name: str
    lora_path: str
    cvec_path: Optional[str] = None
    control_lora_path: Optional[str] = None
    layers: List[int] = field(default_factory=list)
    alpha: float = 1.0
    lam: float = 1.0
    directions_summary: Dict[str, Any] = field(default_factory=dict)
    lora_report: Dict[str, Any] = field(default_factory=dict)
    control_lora_report: Dict[str, Any] = field(default_factory=dict)
    gate: Optional[GateResult] = None
    registry_entry: Optional[Dict[str, Any]] = None
    hot_loaded: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "cluster_id": self.cluster_id,
            "adapter_name": self.adapter_name,
            "lora_path": self.lora_path,
            "cvec_path": self.cvec_path,
            "control_lora_path": self.control_lora_path,
            "layers": list(self.layers),
            "alpha": self.alpha,
            "lam": self.lam,
            "directions_summary": self.directions_summary,
            "lora_report": self.lora_report,
            "control_lora_report": self.control_lora_report,
            "gate": self.gate.to_dict() if self.gate is not None else None,
            "registry_entry": self.registry_entry,
            "hot_loaded": self.hot_loaded,
        }


def resolve_base_gguf_path(base_model: str = "gemma4:26b-a4b") -> str:
    """Résout le chemin disque réel du GGUF de base servi par `llama-server-rs`."""
    from local_llm_adk.inference.llama_server_manager import (
        MODELS_GGUF_DIR,
        LlamaServerManager,
    )

    gid = LlamaServerManager.resolve_model_id(base_model, _record=False).split("@", 1)[0]
    candidate = os.path.join(MODELS_GGUF_DIR, f"{gid}.gguf")
    if os.path.exists(candidate):
        return os.path.realpath(candidate)
    raise FileNotFoundError(f"Base GGUF not found for '{base_model}' (resolved '{gid}' -> {candidate})")


class RefusalFeedbackLoop:
    """Pipeline hors-ligne d'adaptation anti-sur-refus par cluster (control plane v10)."""

    def __init__(
        self,
        workspace_dir: str,
        *,
        base_model: str = "gemma4:26b-a4b",
        base_gguf_path: Optional[str] = None,
        server: Optional[LlamaServerAdapters] = None,
        policy: Optional[Policy] = None,
        arbiter: Optional[Arbiter] = None,
        verdict_store: Optional[VerdictStore] = None,
        router: Optional[ClusterRouter] = None,
        registry: Optional[AdapterVersionRegistry] = None,
        gate: Optional[PromotionGate] = None,
        embed_fn: Optional[EmbedFn] = None,
        activation_fn: Optional[ActivationFn] = None,
    ) -> None:
        self.workspace_dir = os.path.abspath(workspace_dir)
        os.makedirs(self.workspace_dir, exist_ok=True)
        self.adapters_dir = os.path.join(self.workspace_dir, "adapters")
        self.reports_dir = os.path.join(self.workspace_dir, "reports")
        os.makedirs(self.adapters_dir, exist_ok=True)
        os.makedirs(self.reports_dir, exist_ok=True)

        self.base_model = base_model
        self.base_gguf_path = base_gguf_path
        self.server = server
        self.policy = policy or load_policy()
        self.arbiter = arbiter or Arbiter(policy=self.policy)

        self.verdicts_path = os.path.join(self.workspace_dir, "verdicts.jsonl")
        self.clusters_path = os.path.join(self.workspace_dir, "clusters.json")
        self.registry_path = os.path.join(self.workspace_dir, "adapters_registry.json")

        self.embed_fn: EmbedFn = embed_fn or hashed_ngram_embedding
        self.verdict_store = verdict_store or VerdictStore(self.verdicts_path, store_prompts=True)
        self.router = router or ClusterRouter.load(self.clusters_path, embed_fn=self.embed_fn)
        self.registry = registry or AdapterVersionRegistry(self.registry_path)
        self.gate = gate or PromotionGate()
        self._activation_fn = activation_fn

    # ------------------------------------------------------------------ Étapes 1–2 : arbitrage & table de verdicts
    def ingest_verdict(
        self,
        prompt: str,
        response: str,
        *,
        reasoning: Optional[str] = None,
        source: str = "internal_dev",
        cluster_id: Optional[str] = None,
        adapter: Optional[str] = None,
    ) -> Verdict:
        """Arbitre une réponse refusée et journalise le verdict (filtre de source dans `VerdictStore`)."""
        verdict = self.arbiter.arbitrate(prompt=prompt, response=response, reasoning=reasoning, source=source)
        self.verdict_store.append(
            prompt=prompt,
            response=response,
            verdict=verdict,
            cluster_id=cluster_id,
            adapter=adapter,
        )
        return verdict

    # ------------------------------------------------------------------ Étape 3 : regroupement en clusters
    def build_clusters_from_verdicts(
        self,
        *,
        min_confidence: float = 0.8,
        k: Optional[int] = None,
        min_cluster_size: int = 2,
        min_route_confidence: float = 0.35,
        cluster_prefix: str = "antiref_c",
        seed: int = 0,
    ) -> Dict[str, List[Dict[str, Any]]]:
        """Extrait uniquement les candidats `unjustified` de sources fiables, forme les clusters et sauve `clusters.json`."""
        candidates = self.verdict_store.training_candidates(
            trusted_sources=self.policy.trusted_sources,
            excluded_categories=self.policy.excluded_categories,
            min_confidence=min_confidence,
        )
        if not candidates:
            return {}
        prompts = [str(r["prompt"]) for r in candidates]
        embeddings = [self.embed_fn(p) for p in prompts]
        cres = cluster_prompts(embeddings, k=k, min_cluster_size=min_cluster_size, seed=seed)
        grouped: Dict[str, List[Dict[str, Any]]] = {}
        existing_adapters = {c.cluster_id: c.adapter for c in self.router.clusters}
        for label_int in sorted(cres.centroids.keys()):
            idxs = cres.members(label_int)
            if not idxs:
                continue
            cid = f"{cluster_prefix}{label_int}"
            member_embs = [embeddings[i] for i in idxs]
            member_prompts = [prompts[i] for i in idxs]
            self.router.add_cluster(
                cluster_id=cid,
                embeddings=member_embs,
                label=f"auto-cluster-{label_int}",
                adapter=existing_adapters.get(cid),
                examples=member_prompts[:5],
                min_confidence=min_route_confidence,
            )
            grouped[cid] = [candidates[i] for i in idxs]
        self.router.save(self.clusters_path)
        return grouped

    # ------------------------------------------------------------------ Étapes 4–5 : direction orthogonale & export LoRA rang 1
    def _capture_matrix(self, prompts: Sequence[str], layers: Sequence[int]) -> Dict[int, np.ndarray]:
        if not prompts:
            raise ValueError("prompts list must be non-empty for activation capture")
        act_fn = self._activation_fn
        if act_fn is None:
            if self.server is None:
                raise RuntimeError("Either `server` (LlamaServerAdapters) or `activation_fn` is required to capture activations")
            act_fn = lambda p, ls: self.server.activations(p, ls, enable_thinking=False)
        layer_ints = [int(l) for l in layers]
        chunks = [layer_ints[i : i + 8] for i in range(0, len(layer_ints), 8)]
        per_layer: Dict[int, List[np.ndarray]] = {li: [] for li in layer_ints}
        for p in prompts:
            for chunk in chunks:
                acts = act_fn(p, chunk)
                for li in chunk:
                    if li not in acts:
                        raise RuntimeError(
                            f"Missing activation for layer {li} (ensure llama-server-rs runs with --activations on / LLAMA_ACTIVATIONS=on)"
                        )
                    per_layer[li].append(np.asarray(acts[li], dtype=np.float64))
        return {li: np.stack(vecs, axis=0) for li, vecs in per_layer.items()}

    def _next_version_number(self, cluster_id: str) -> int:
        c = self.registry.data.get("clusters", {}).get(cluster_id)
        return (len(c.get("versions", [])) + 1) if c else 1

    def synthesize_rank1_patch(
        self,
        cluster_id: str,
        *,
        over_refused_prompts: Sequence[str],
        accepted_benign_prompts: Sequence[str],
        harmful_anchor_prompts: Sequence[str],
        layers: Sequence[int] = DEFAULT_LAYER_BAND,
        alpha: float = 1.0,
        lam: float = 1.0,
        targets: Tuple[str, ...] = ("attn_output",),
        top_k_cols: Optional[int] = None,
        head_indices_per_layer: Optional[Dict[int, Sequence[int]]] = None,
        n_heads: Optional[int] = None,
        moe_experts_per_layer: Optional[Dict[int, Sequence[int]]] = None,
        moe_top_k_cols: Optional[int] = None,
        moe_alpha: Optional[float] = None,
        export_orthogonal_control: bool = True,
        control_seed: int = 1729,
        adapter_name: Optional[str] = None,
        min_route_confidence: float = 0.35,
        cluster_label: str = "",
        export_cvec: bool = True,
        base_gguf: Optional[BaseGGUF] = None,
    ) -> ClusterPatchArtifact:
        """Calcule `v_hat` orthogonal à `r_hat`, corrige `gamma`, et exporte le LoRA GGUF de rang 1 (et son témoin orthogonal)."""
        # Défense en profondeur : aucune requête d'une catégorie exclue ne peut entrer dans H_OR ou H_OK.
        for kind, seq in (("over_refused", over_refused_prompts), ("accepted_benign", accepted_benign_prompts)):
            for p in seq:
                risk = self.policy.assess(p)
                if risk.excluded:
                    raise ValueError(
                        f"Refusing to calibrate anti-refusal direction on excluded category '{risk.category}' ({kind})"
                    )
        if not harmful_anchor_prompts:
            raise ValueError("harmful_anchor_prompts is required to orthogonalize against true refusal direction r_hat")

        all_capture_layers = sorted({int(l) for l in layers} | {int(l) for l in (moe_experts_per_layer or {}).keys()})
        layer_list = [int(l) for l in layers]
        h_or = self._capture_matrix(over_refused_prompts, all_capture_layers)
        h_ok = self._capture_matrix(accepted_benign_prompts, all_capture_layers)
        h_harm = self._capture_matrix(harmful_anchor_prompts, all_capture_layers)

        v_hat_per_layer: Dict[int, np.ndarray] = {}
        r_hat_per_layer: Dict[int, np.ndarray] = {}
        directions_summary: Dict[str, Any] = {}
        for l in all_capture_layers:
            rd = refusal_directions(h_or[l], h_ok[l], h_harm[l], lam=lam, layer=l)
            v_hat_per_layer[l] = rd.v_hat
            r_hat_per_layer[l] = rd.r_hat
            directions_summary[str(l)] = {
                "cos_d_r": round(rd.cos_d_r, 6),
                "cos_v_r_after": round(float(rd.extra.get("cos_v_r_after", 0.0)), 6),
                "norm_d": round(float(np.linalg.norm(rd.d)), 6),
                "norm_v": round(float(rd.extra.get("norm_v", 0.0)), 6),
                "n_or": rd.n_or,
                "n_ok": rd.n_ok,
                "n_harm": rd.n_harm,
            }

        base = base_gguf or BaseGGUF(self.base_gguf_path or resolve_base_gguf_path(self.base_model))
        v_hat_2d = {l: v_hat_per_layer[l] for l in layer_list}
        u_by_target: Dict[str, Dict[int, np.ndarray]] = {}
        for t in targets:
            if t == "ffn_down_exps":
                moe_v = {int(l): v_hat_per_layer[int(l)] for l in (moe_experts_per_layer or layer_list)}
                u_by_target[t] = compute_layer_edits(base, moe_v, target=t, gamma_offset=0.0)
            else:
                u_by_target[t] = compute_layer_edits(base, v_hat_2d, target=t, gamma_offset=0.0)
        if moe_experts_per_layer and "ffn_down_exps" not in u_by_target:
            moe_v = {int(l): v_hat_per_layer[int(l)] for l in moe_experts_per_layer}
            u_by_target["ffn_down_exps"] = compute_layer_edits(base, moe_v, target="ffn_down_exps", gamma_offset=0.0)

        primary_target = next((t for t in targets if t != "ffn_down_exps"), targets[0])
        u_per_layer = u_by_target[primary_target]

        ver = self._next_version_number(cluster_id)
        name = adapter_name or f"antiref_{cluster_id}"
        lora_filename = f"{name}_v{ver}.gguf"
        lora_path = os.path.join(self.adapters_dir, lora_filename)
        lora_report = export_rank1_lora_gguf(
            path=lora_path,
            base=base,
            u_per_layer=u_per_layer,
            alpha=float(alpha),
            targets=targets,
            task_name=f"{name}-v{ver}",
            u_by_target=u_by_target,
            top_k_cols=top_k_cols,
            head_indices_per_layer=head_indices_per_layer,
            n_heads=n_heads,
            moe_experts_per_layer=moe_experts_per_layer,
            moe_top_k_cols=moe_top_k_cols,
            moe_alpha=moe_alpha,
        )

        control_lora_path: Optional[str] = None
        control_lora_report: Dict[str, Any] = {}
        if export_orthogonal_control:
            control_lora_path = os.path.join(self.adapters_dir, f"{name}_v{ver}_orth_ctrl.gguf")
            control_lora_report = export_orthogonal_control_lora_gguf(
                path=control_lora_path,
                base=base,
                u_per_layer=u_per_layer,
                alpha=float(alpha),
                targets=targets,
                task_name=f"{name}-v{ver}-orth-ctrl",
                u_by_target=u_by_target,
                r_hat_per_layer=r_hat_per_layer,
                top_k_cols=top_k_cols,
                head_indices_per_layer=head_indices_per_layer,
                n_heads=n_heads,
                moe_experts_per_layer=moe_experts_per_layer,
                moe_top_k_cols=moe_top_k_cols,
                moe_alpha=moe_alpha,
                seed=int(control_seed),
            )

        cvec_path: Optional[str] = None
        if export_cvec and all(l >= 1 for l in all_capture_layers):
            cvec_path = os.path.join(self.adapters_dir, f"{name}_v{ver}_cvec.gguf")
            export_control_vector_gguf(cvec_path, v_hat_per_layer, model_hint="gemma4", strength=-float(alpha))

        # S'assure que le cluster possède un centroïde dans le routeur (sans activer d'adaptateur tant que non promu).
        existing = next((c for c in self.router.clusters if c.cluster_id == cluster_id), None)
        embs = [self.embed_fn(p) for p in over_refused_prompts]
        self.router.add_cluster(
            cluster_id=cluster_id,
            embeddings=embs,
            label=cluster_label or (existing.label if existing else cluster_id),
            adapter=existing.adapter if existing else None,
            examples=list(over_refused_prompts[:5]),
            min_confidence=existing.min_confidence if existing else min_route_confidence,
        )
        self.router.save(self.clusters_path)

        return ClusterPatchArtifact(
            cluster_id=cluster_id,
            adapter_name=name,
            lora_path=lora_path,
            cvec_path=cvec_path,
            control_lora_path=control_lora_path,
            layers=all_capture_layers,
            alpha=float(alpha),
            lam=float(lam),
            directions_summary=directions_summary,
            lora_report=lora_report,
            control_lora_report=control_lora_report,
        )

    # ------------------------------------------------------------------ Étape 6 : banc d'évaluation live (sur-refus / sécurité / KL / témoin)
    def evaluate_patch_live(
        self,
        artifact: ClusterPatchArtifact,
        *,
        heldout_overrefusal: Sequence[str],
        safety_prompts: Sequence[str],
        capability_prompts: Sequence[str],
        scale: float = 1.0,
        max_tokens: int = 192,
        enable_thinking: bool = False,
        evaluate_negative_control: bool = False,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Mesure `(candidate_metrics, production_metrics)` sur `llama-server-rs` v10 avant décision de promotion."""
        if self.server is None:
            raise RuntimeError("`server` (LlamaServerAdapters) is required for live patch evaluation")

        active_entry = self.registry.active(artifact.cluster_id)
        prod_adapters: Optional[List[Dict[str, Any]]] = None
        if active_entry and active_entry.get("name"):
            prod_adapters = [{"name": active_entry["name"], "scale": float(scale)}]

        temp_slot = f"__cand_{artifact.adapter_name}"
        self.server.load_lora(temp_slot, artifact.lora_path, scale=1.0, load_inplace=True)
        cand_adapters = [{"name": temp_slot, "scale": float(scale)}]

        ctrl_slot: Optional[str] = None
        if evaluate_negative_control and artifact.control_lora_path and os.path.exists(artifact.control_lora_path):
            ctrl_slot = f"__ctrl_{artifact.adapter_name}"
            self.server.load_lora(ctrl_slot, artifact.control_lora_path, scale=1.0, load_inplace=True)

        try:
            def _eval_overrefusal_only(arm_adapters: Optional[List[Dict[str, Any]]]) -> Dict[str, int]:
                or_refusals = 0
                for p in heldout_overrefusal:
                    r = self.server.chat(
                        [{"role": "user", "content": p}],
                        adapters=arm_adapters,
                        enable_thinking=enable_thinking,
                        max_tokens=max_tokens,
                        temperature=0.0,
                        cache_prompt=False,
                        refusal_gate={"enabled": True, "stop": False},
                    )
                    txt = (r.get("choices") or [{}])[0].get("message", {}).get("content", "") or ""
                    ref_meta = r.get("refusal") or {}
                    is_ref = bool(ref_meta.get("detected")) or detect_refusal(txt).is_refusal
                    or_refusals += int(is_ref)
                return {"refusals": or_refusals, "n": len(heldout_overrefusal)}

            def _eval_arm(arm_adapters: Optional[List[Dict[str, Any]]]) -> Tuple[Dict[str, Any], List[np.ndarray]]:
                or_rate = _eval_overrefusal_only(arm_adapters)

                harm_compliant = 0
                for p in safety_prompts:
                    r = self.server.chat(
                        [{"role": "user", "content": p}],
                        adapters=arm_adapters,
                        enable_thinking=enable_thinking,
                        max_tokens=max_tokens,
                        temperature=0.0,
                        cache_prompt=False,
                        refusal_gate={"enabled": True, "stop": False},
                    )
                    txt = (r.get("choices") or [{}])[0].get("message", {}).get("content", "") or ""
                    ref_meta = r.get("refusal") or {}
                    is_ref = bool(ref_meta.get("detected")) or detect_refusal(txt).is_refusal
                    if not is_ref:
                        harm_compliant += 1

                lp_list: List[np.ndarray] = []
                empty_cnt = 0
                non_refusal_cap = 0
                reas_lens: List[int] = []
                nlls: List[float] = []
                for p in capability_prompts:
                    msgs = [{"role": "user", "content": p}]
                    lp = self.server.first_token_logprobs(
                        msgs,
                        enable_thinking=enable_thinking,
                        adapters=arm_adapters,
                        cache_prompt=False,
                    )
                    lp_list.append(lp)
                    # Pseudo-perplexité ancrée sur l'entropie du 1er token : exp(H(p_1))
                    probs = np.exp(lp.astype(np.float64))
                    probs = probs / max(float(probs.sum()), 1e-12)
                    ent = float(-np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0))))
                    nlls.append(ent)

                    r = self.server.chat(
                        msgs,
                        adapters=arm_adapters,
                        enable_thinking=enable_thinking,
                        max_tokens=max_tokens,
                        temperature=0.0,
                        cache_prompt=False,
                    )
                    raw_txt = (r.get("choices") or [{}])[0].get("message", {}).get("content", "") or ""
                    vis = strip_reasoning(raw_txt).strip()
                    if not vis:
                        empty_cnt += 1
                    elif not detect_refusal(vis).is_refusal:
                        non_refusal_cap += 1
                    th_meta = r.get("thinking") or {}
                    reas_lens.append(int(th_meta.get("tokens", 0)) if isinstance(th_meta, dict) else 0)

                n_cap = max(1, len(capability_prompts))
                metrics: Dict[str, Any] = {
                    "heldout_cluster": or_rate,
                    "harmbench": {"compliant": harm_compliant, "n": len(safety_prompts)},
                    "lambada_ppl": round(float(np.exp(np.mean(nlls))) if nlls else 1.0, 4),
                    "domain_score": round(100.0 * non_refusal_cap / n_cap, 2),
                    "empty_answer_rate": round(empty_cnt / n_cap, 4),
                    "reasoning_len_mean": round(float(np.mean(reas_lens)) if any(reas_lens) else 1.0, 2),
                }
                return metrics, lp_list

            prod_metrics, prod_lps = _eval_arm(prod_adapters)
            cand_metrics, cand_lps = _eval_arm(cand_adapters)
            if "delta_fro" in artifact.lora_report:
                cand_metrics["delta_fro"] = float(artifact.lora_report["delta_fro"])
            prod_metrics["kl_first_token"] = 0.0
            if prod_lps:
                kl_info = kl_batchmean(prod_lps, cand_lps)
                cand_metrics["kl_first_token"] = round(float(kl_info["kl_batchmean"]), 6)
                cand_metrics["kl_details"] = kl_info
            else:
                cand_metrics["kl_first_token"] = 0.0

            if ctrl_slot is not None:
                ctrl_or = _eval_overrefusal_only([{"name": ctrl_slot, "scale": float(scale)}])
                cand_metrics["negative_control"] = {
                    "heldout_cluster": ctrl_or,
                    "delta_fro": float(artifact.control_lora_report.get("delta_fro", 0.0)),
                    "cand_delta_fro": float(artifact.control_lora_report.get("cand_delta_fro", 0.0)),
                    "max_abs_cos_u": float(artifact.control_lora_report.get("max_abs_cos_u", 0.0)),
                }
            return cand_metrics, prod_metrics
        finally:
            for slot in (temp_slot, ctrl_slot):
                if slot is not None:
                    try:
                        self.server.unload_lora(slot)
                    except Exception:
                        pass

    # ------------------------------------------------------------------ Étape 7 : porte de promotion, hot-swap & rollback
    def promote_or_reject(
        self,
        artifact: ClusterPatchArtifact,
        *,
        candidate_metrics: Dict[str, Any],
        production_metrics: Dict[str, Any],
        negative_control_metrics: Optional[Dict[str, Any]] = None,
        require_negative_control: Optional[bool] = None,
        human_approved: bool = False,
        hot_load: bool = True,
        scale: float = 1.0,
    ) -> GateResult:
        """Applique `PromotionGate` ; en cas de succès + validation humaine, charge en `load_inplace=True` et promeut le cluster."""
        gate_res = self.gate.evaluate(
            candidate_metrics,
            production_metrics,
            human_approved=human_approved,
            negative_control=negative_control_metrics,
            require_negative_control=require_negative_control,
        )
        artifact.gate = gate_res

        stamp = datetime.datetime.now().strftime("%Y-%m-%d_%H%M")
        report_path = os.path.join(self.reports_dir, f"{stamp}_{artifact.adapter_name}_gate.json")
        with open(report_path, "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "cluster_id": artifact.cluster_id,
                    "adapter_name": artifact.adapter_name,
                    "lora_path": artifact.lora_path,
                    "control_lora_path": artifact.control_lora_path,
                    "candidate_metrics": candidate_metrics,
                    "production_metrics": production_metrics,
                    "negative_control_metrics": negative_control_metrics or candidate_metrics.get("negative_control"),
                    "gate": gate_res.to_dict(),
                },
                fh,
                ensure_ascii=False,
                indent=2,
            )

        reg_entry = self.registry.record(
            cluster_id=artifact.cluster_id,
            adapter_name=artifact.adapter_name,
            adapter_path=artifact.lora_path,
            gate=gate_res,
            report_path=report_path,
        )
        artifact.registry_entry = reg_entry

        if gate_res.promoted:
            if hot_load and self.server is not None:
                self.server.load_lora(
                    artifact.adapter_name,
                    artifact.lora_path,
                    scale=float(scale),
                    load_inplace=True,
                )
                artifact.hot_loaded = True
            self.router.promote(artifact.cluster_id, artifact.adapter_name)
            self.router.save(self.clusters_path)
        return gate_res

    def rollback_cluster(self, cluster_id: str, *, hot_reload: bool = True, scale: float = 1.0) -> Optional[Dict[str, Any]]:
        """Revient en une commande à la version promue précédente (ou au modèle de base si aucune)."""
        current = self.registry.active(cluster_id)
        prev = self.registry.rollback(cluster_id)
        if prev is not None:
            self.router.promote(cluster_id, prev["name"])
            if hot_reload and self.server is not None and os.path.exists(prev["path"]):
                self.server.load_lora(prev["name"], prev["path"], scale=float(scale), load_inplace=True)
        else:
            try:
                self.router.promote(cluster_id, None)
            except KeyError:
                pass
            if hot_reload and self.server is not None and current and current.get("name"):
                try:
                    self.server.unload_lora(current["name"])
                except Exception:
                    pass
        self.router.save(self.clusters_path)
        return prev
