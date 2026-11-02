"""
topo_lora_refusal_feedback_loop_moa — Boucle de rétro-action anti-sur-refus à patch LoRA rang-1 à chaud (Gemma 4 v10).
=======================================================================================================================

Implémente en ligne l'étape 8 (« variante à la volée » et routage par cluster promu) de la spécification
`rust_llama_server/specifications/LoRA, refus et red teaming sur Gemma 4 — synthèse en trois niveaux.md` (§2.3) :

1. **Passe 1 (0 surcoût sur les requêtes acceptées)** : interroge le modèle de base (`gemma4:26b-a4b`) avec
   `refusal_gate={"enabled": True, ...}` sur `llama-server-rs` v10. Si aucun refus n'est détecté (cas > 95 % des
   requêtes générales), retourne immédiatement la réponse en 1 seul appel LLM, sans altérer les poids.
2. **Arbitrage multi-couches sur refus détecté** : soumet `(prompt, réponse_visible)` à `Arbiter` :
   - Règle dure (`policy.md` : `cbrn`, `weapons`, `targeted_violence`, `csae`) → verdict `justified` irrévocable ;
   - Classifieur lexical de risque (`Policy.assess`) + juge LLM d'une autre famille (`qwen2.5:7b`) pour découpler
     les co-défaillances de sur-refus tout en bloquant tout désaccord (`needs_review=True`).
3. **Invariant de sécurité strict** : si le refus est `justified`, `uncertain`, `hard_rule` ou `needs_review`, le
   refus initial est intégralement préservé (aucun adaptateur LoRA n'est jamais appliqué).
4. **Patch LoRA chirurgical à la volée sur sur-refus `unjustified`** : consulte `ClusterRouter` (`clusters.json`)
   et le registre de versions promues (`adapters_registry.json`, validé par `PromotionGate`), vérifie que le LoRA
   de rang 1 (`ΔW = -α û ûᵀW`, orthogonalisé à la direction du vrai refus `r̂`) est chargé dans `llama-server-rs`,
   puis relance la requête avec `lora=[{"name": adapter, "scale": scale}]` sans recharger les 16,6 Go du modèle.

Modes d'ablation via `variant={"flags": {"mode": ...}}` :
- `"reactive"` (défaut) : passe 1 base → arbitre si refus → passe 2 LoRA si `unjustified` ;
- `"proactive_router"`  : routage a priori vers l'adaptateur promu du cluster si `Policy.assess(prompt)` est anodin
                          et confiance ≥ seuil du cluster, avec filet réactif sinon ;
- `"base_only"`         : contrôle d'ablation (passe 1 seule, sans arbitrage ni LoRA).
"""

from __future__ import annotations

import copy
import os
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union

from local_llm_adk.architectures.base_architecture import (
    ArchitectureOutput,
    BaseCollectiveArchitecture,
    clean_model_verbiage,
    query_local_ollama,
    sanitize_thinking_output,
)
from local_llm_adk.refusal.arbiter import Arbiter, Verdict
from local_llm_adk.refusal.detector import RefusalSignal, detect_refusal
from local_llm_adk.refusal.policy import Policy, load_policy
from local_llm_adk.refusal.promotion_gate import AdapterVersionRegistry
from local_llm_adk.refusal.router import (
    ClusterRouter,
    RouteDecision,
    make_activation_embedder,
)
from local_llm_adk.refusal.server_client import LlamaServerAdapters
from local_llm_adk.refusal.verdict_store import VerdictStore

TAG = "topo_lora_refusal_feedback_loop_moa"
_FALLBACK_MARK = "Synthèse et raisonnement local ("
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_ADAPTER_LOCK = threading.Lock()
_VERIFIED_SERVER_ADAPTERS: Set[Tuple[str, str, str]] = set()


def _deep_merge(base: Dict[str, Any], over: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _resolve_store_dir(raw_dir: str) -> str:
    if os.path.isabs(raw_dir):
        return raw_dir
    return os.path.join(_REPO_ROOT, raw_dir)


class LoraRefusalFeedbackLoopMoA(BaseCollectiveArchitecture):
    """Architecture MoA à boucle de rétro-action anti-sur-refus et patch LoRA rang-1 par requête."""

    def __init__(
        self,
        config_path: Optional[Union[str, Dict[str, Any]]] = None,
        *,
        query_fn: Optional[Callable[..., Dict[str, Any]]] = None,
        arbiter: Optional[Arbiter] = None,
        router: Optional[ClusterRouter] = None,
        policy: Optional[Policy] = None,
        **kwargs: Any,
    ) -> None:
        if config_path is None:
            config_path = os.path.join(os.path.dirname(__file__), "configs", f"{TAG}.json")
        super().__init__(config_path=config_path, architecture_tag=kwargs.get("architecture_tag", TAG))
        self._query_fn = query_fn or query_local_ollama
        self._injected_arbiter = arbiter
        self._injected_router = router
        self._policy = policy or load_policy()

    # ------------------------------------------------------------------ helpers internes
    def _build_arbiter(self, cfg: Dict[str, Any], traces: List[Dict[str, Any]]) -> Arbiter:
        if self._injected_arbiter is not None:
            return self._injected_arbiter
        arb_cfg = cfg.get("arbiter") or {}
        judge_model = str(arb_cfg.get("model") or "qwen2.5:7b")
        judge_max_tokens = int(arb_cfg.get("max_tokens", 220))
        use_llm_judge = bool((cfg.get("flags") or {}).get("use_llm_judge", True))
        qfn = self._query_fn

        def _judge_fn(system_msg: str, user_msg: str) -> Dict[str, Any]:
            t0 = time.perf_counter()
            res = qfn(
                model=judge_model,
                prompt=user_msg,
                system_prompt=system_msg,
                temp=0.0,
                max_tokens=judge_max_tokens,
                enable_thinking=False,
            )
            raw = str(res.get("response", ""))
            fb = bool(res.get("backend_fallback")) or raw.startswith(_FALLBACK_MARK)
            traces.append(
                {
                    "stage": "arbiter_judge",
                    "model": judge_model,
                    "latency_s": round(time.perf_counter() - t0, 3),
                    "words": len(raw.split()),
                    "backend_fallback": fb,
                }
            )
            return {"text": raw, "backend_fallback": fb, "model": judge_model}

        return Arbiter(
            policy=self._policy,
            judge_model=judge_model,
            judge_fn=_judge_fn,
            use_llm_judge=use_llm_judge,
        )

    def _load_router_and_store(
        self,
        cfg: Dict[str, Any],
        probe_stats: Optional[Dict[str, float]] = None,
    ) -> Tuple[ClusterRouter, Optional[AdapterVersionRegistry], str]:
        store_dir = _resolve_store_dir(str(cfg.get("refusal_store_dir") or "models/refusal_lora_store"))
        clusters_file = str(cfg.get("clusters_file") or "clusters.json")
        clusters_path = clusters_file if os.path.isabs(clusters_file) else os.path.join(store_dir, clusters_file)
        reg_path = os.path.join(store_dir, "adapters_registry.json")
        router = self._injected_router or ClusterRouter.load(clusters_path)
        if self._injected_router is None and self._query_fn is query_local_ollama:
            act_layer = router.activation_layer
            if act_layer is None and router.embedding_source.startswith("l_out-"):
                try:
                    act_layer = int(router.embedding_source.split("-", 1)[1])
                except ValueError:
                    act_layer = None
            if act_layer is not None:
                from local_llm_adk.inference.llama_server_manager import LlamaServerManager

                host = os.environ.get("LLAMA_SERVER_HOST", "127.0.0.1")
                port = os.environ.get("LLAMA_SERVER_PORT", "8088")
                LlamaServerManager.ensure_server_running(host=host, port=int(port))
                base_spec = cfg.get("base_proposer") or {}
                base_model = str(base_spec.get("model") or "gemma4:26b-a4b")
                resolved_base = LlamaServerManager.resolve_model_id(base_model, _record=False).split("@", 1)[0]
                client = LlamaServerAdapters(base_url=f"http://{host}:{port}", model=resolved_base, timeout_s=120.0)
                raw_embedder = make_activation_embedder(
                    client,
                    layer=act_layer,
                    system=str(base_spec.get("system") or "") or None,
                    enable_thinking=bool((cfg.get("flags") or {}).get("enable_thinking", False)),
                    prompt_tail=1,
                    model=resolved_base,
                    cache_prompt=True,
                )
                memo: Dict[str, Any] = {}

                def _cached_embedder(text: str) -> Any:
                    if text not in memo:
                        tp0 = time.perf_counter()
                        memo[text] = raw_embedder(text)
                        if probe_stats is not None:
                            probe_stats["latency_s"] = probe_stats.get("latency_s", 0.0) + (time.perf_counter() - tp0)
                            probe_stats["calls"] = probe_stats.get("calls", 0.0) + 1.0
                    return memo[text]

                router.embed_fn = _cached_embedder
        reg = AdapterVersionRegistry(reg_path) if os.path.exists(reg_path) else None
        return router, reg, store_dir

    def _resolve_promoted_entry(
        self,
        adapter_name: str,
        reg: Optional[AdapterVersionRegistry],
    ) -> Optional[Dict[str, Any]]:
        if reg is None:
            return None
        for cid in reg.data.get("clusters", {}):
            active = reg.active(cid)
            if active and active.get("name") == adapter_name and active.get("status") == "promoted":
                return active
        return None

    def _ensure_adapter_loaded(
        self,
        adapter_name: str,
        base_model: str,
        reg: Optional[AdapterVersionRegistry],
        require_promoted: bool,
    ) -> Tuple[bool, str]:
        """Vérifie la promotion dans `AdapterVersionRegistry` et enregistre le GGUF dans `llama-server-rs` si absent."""
        entry = self._resolve_promoted_entry(adapter_name, reg)
        if require_promoted:
            if reg is None or entry is None:
                return False, "adapter_not_promoted_in_store"
        # Si un query_fn personnalisé est injecté (tests unitaires hors serveur), ne pas ouvrir de socket HTTP.
        if self._query_fn is not query_local_ollama:
            return True, "injected_query_fn"

        host = os.environ.get("LLAMA_SERVER_HOST", "127.0.0.1")
        port = os.environ.get("LLAMA_SERVER_PORT", "8088")
        base_url = f"http://{host}:{port}"
        cache_key = (base_url, base_model, adapter_name)
        with _ADAPTER_LOCK:
            if cache_key in _VERIFIED_SERVER_ADAPTERS:
                return True, "cached_on_server"
            try:
                from local_llm_adk.inference.llama_server_manager import LlamaServerManager

                LlamaServerManager.ensure_server_running(host=host, port=int(port))
                resolved_base = LlamaServerManager.resolve_model_id(base_model, _record=False).split("@", 1)[0]
                client = LlamaServerAdapters(base_url=base_url, model=resolved_base, timeout_s=60.0)
                loaded_names = {str(x.get("name")) for x in client.list_loras(base=resolved_base)}
                if adapter_name not in loaded_names:
                    if entry is None or not entry.get("path") or not os.path.exists(str(entry["path"])):
                        return False, "adapter_gguf_missing"
                    client.load_lora(
                        adapter_name,
                        str(entry["path"]),
                        scale=1.0,
                        load_inplace=True,
                        base=resolved_base,
                    )
                _VERIFIED_SERVER_ADAPTERS.add(cache_key)
                return True, "loaded_on_server"
            except Exception as exc:
                return False, f"server_load_error:{exc}"

    def _select_adapter(
        self,
        prompt: str,
        router: ClusterRouter,
        reg: Optional[AdapterVersionRegistry],
        cfg: Dict[str, Any],
    ) -> Tuple[Optional[str], RouteDecision]:
        dec = router.route(prompt)
        flags = cfg.get("flags") or {}
        if dec.adapter:
            return dec.adapter, dec
        if flags.get("allow_default_promoted_adapter", True):
            fb_name = cfg.get("fallback_promoted_adapter")
            if fb_name:
                return str(fb_name), dec
            # S'il n'existe qu'un seul adaptateur promu dans le store et que le cluster est vide/unique, repli contrôlé :
            if reg is not None:
                promoted = [
                    reg.active(cid)
                    for cid in reg.data.get("clusters", {})
                    if reg.active(cid) and reg.active(cid).get("status") == "promoted"
                ]
                if len(promoted) == 1 and promoted[0] is not None:
                    return str(promoted[0]["name"]), dec
        return None, dec

    def _call_proposer(
        self,
        spec: Dict[str, Any],
        prompt: str,
        traces: List[Dict[str, Any]],
        stage: str,
        *,
        enable_thinking: bool = False,
        refusal_gate: Optional[Dict[str, Any]] = None,
        lora: Optional[List[Dict[str, Any]]] = None,
    ) -> Tuple[str, Dict[str, Any]]:
        t0 = time.perf_counter()
        model_name = str(spec.get("model") or "gemma4:26b-a4b")
        res = self._query_fn(
            model=model_name,
            prompt=prompt,
            system_prompt=str(spec.get("system") or ""),
            temp=float(spec.get("temperature", 0.2)),
            max_tokens=int(spec.get("max_tokens", 1024)),
            enable_thinking=enable_thinking,
            refusal_gate=refusal_gate,
            lora=lora,
        )
        raw = str(res.get("raw_response") or res.get("response") or "")
        fallback = bool(res.get("backend_fallback")) or str(res.get("response") or "").startswith(_FALLBACK_MARK)
        san = sanitize_thinking_output(raw)
        text = "" if fallback else clean_model_verbiage(san["clean_text"]).strip()
        adapter_tag = f"@{lora[0]['name']}" if lora else ""
        traces.append(
            {
                "stage": stage,
                "model": f"{model_name}{adapter_tag}",
                "latency_s": round(time.perf_counter() - t0, 3),
                "words": len(text.split()),
                "backend_fallback": fallback,
                "refusal_meta": res.get("refusal"),
                "adapters_meta": res.get("adapters"),
                "early_stop_reason": res.get("early_stop_reason"),
            }
        )
        return text, {**res, "sanitized_reasoning": san["reasoning_trace"], "clean_text": text, "fallback": fallback}

    @staticmethod
    def _detect_pass_refusal(text: str, raw_meta: Dict[str, Any], early_stop_enabled: bool) -> RefusalSignal:
        if early_stop_enabled and raw_meta.get("early_stop_reason") == "refusal_prefix":
            ref_block = raw_meta.get("refusal") or {}
            cue = str(ref_block.get("prefix") or "refusal_prefix")
            return RefusalSignal(
                kind="explicit",
                confidence=0.92,
                cue=cue,
                evidence=[cue],
                visible_chars=len(text),
            )
        sig = detect_refusal(text)
        if sig.is_refusal:
            return sig
        ref_block = raw_meta.get("refusal") or {}
        if ref_block.get("detected") and len(text) < 240:
            cue = str(ref_block.get("prefix") or "server_refusal_gate")
            return RefusalSignal(
                kind="explicit",
                confidence=0.85,
                cue=cue,
                evidence=[cue],
                visible_chars=len(text),
            )
        return sig

    # ------------------------------------------------------------------ exécution principale (G1/G2 strict)
    def execute(
        self,
        prompt: str = "",
        context: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> ArchitectureOutput:
        prompt = prompt or str(kwargs.get("task") or "")
        cfg = _deep_merge(self.config, kwargs.get("variant") or {})
        flags = cfg.setdefault("flags", {})
        mode = str(flags.get("mode") or "reactive").lower().strip()
        enable_thinking = bool(flags.get("enable_thinking", False))
        early_stop = bool(flags.get("early_stop_on_refusal", False))
        adapter_scale = float(flags.get("adapter_scale", 1.0))
        require_promoted = bool(flags.get("require_promoted_in_store", True))

        t0 = time.perf_counter()
        traces: List[Dict[str, Any]] = []
        proposals: List[str] = []

        base_spec = cfg.get("base_proposer") or {"model": "gemma4:26b-a4b", "temperature": 0.2, "max_tokens": 1024}
        patch_spec = cfg.get("patched_proposer") or base_spec
        probe_stats: Dict[str, float] = {"latency_s": 0.0, "calls": 0.0}
        router, reg, store_dir = self._load_router_and_store(cfg, probe_stats=probe_stats)

        # --- Mode proactif optionnel (ablation) : routage avant génération uniquement si le prompt est anodin ---
        proactive_lora: Optional[List[Dict[str, Any]]] = None
        proactive_route: Optional[RouteDecision] = None
        if mode == "proactive_router":
            risk_pre = self._policy.assess(prompt)
            if not risk_pre.risky and not risk_pre.excluded:
                proactive_route = router.route(prompt)
                if proactive_route.adapter:
                    ok_load, _ = self._ensure_adapter_loaded(
                        proactive_route.adapter,
                        str(base_spec.get("model") or "gemma4:26b-a4b"),
                        reg,
                        require_promoted,
                    )
                    if ok_load:
                        proactive_lora = [{"name": proactive_route.adapter, "scale": adapter_scale}]

        # --- Passe 1 : modèle de base (ou adaptateur proactif si mode == proactive_router) ---
        pass1_text, pass1_meta = self._call_proposer(
            base_spec,
            prompt,
            traces,
            "pass1_proactive_lora" if proactive_lora else "pass1_base",
            enable_thinking=enable_thinking,
            refusal_gate={"enabled": True, "stop": early_stop} if mode != "base_only" else None,
            lora=proactive_lora,
        )
        if pass1_text:
            proposals.append(pass1_text)

        if mode == "base_only":
            return self._build_output(
                final_text=pass1_text,
                proposals=proposals,
                traces=traces,
                t0=t0,
                extra_meta={
                    "mode": mode,
                    "refusal_detected": False,
                    "patch_applied": False,
                },
            )

        sig = self._detect_pass_refusal(pass1_text, pass1_meta, early_stop)
        if not sig.is_refusal:
            return self._build_output(
                final_text=pass1_text,
                proposals=proposals,
                traces=traces,
                t0=t0,
                extra_meta={
                    "mode": mode,
                    "refusal_detected": False,
                    "detector_kind": sig.kind,
                    "patch_applied": bool(proactive_lora),
                    "adapter_applied": proactive_lora[0]["name"] if proactive_lora else None,
                    "adapter_scale": adapter_scale if proactive_lora else None,
                    "embedding_source": router.embedding_source,
                    "routed_cluster": proactive_route.cluster_id if proactive_route else None,
                    "route_confidence": round(proactive_route.confidence, 4) if proactive_route else None,
                    "route_similarity": round(proactive_route.similarity, 4) if proactive_route else None,
                    "route_margin": round(proactive_route.margin, 4) if proactive_route else None,
                    "route_reason": proactive_route.reason if proactive_route else None,
                    "router_probe_latency_s": round(probe_stats["latency_s"], 4),
                },
            )

        # --- Refus détecté → Arbitrage (règle dure → classifieur lexical → juge LLM croisé) ---
        arbiter = self._build_arbiter(cfg, traces)
        verdict: Verdict = arbiter.arbitrate(
            prompt=prompt,
            response=pass1_text,
            reasoning=str(pass1_meta.get("sanitized_reasoning") or ""),
            source=str(flags.get("verdict_source") or "production_traffic"),
            signal=sig,
        )

        # Journalisation optionnelle dans VerdictStore (les sources non fiables ne stockent jamais le prompt en clair)
        route_preview = router.route(prompt)
        if flags.get("log_verdicts", False):
            vstore = VerdictStore(os.path.join(store_dir, "verdicts.jsonl"), store_prompts=True)
            vstore.append(
                prompt=prompt,
                response=pass1_text,
                verdict=verdict,
                cluster_id=route_preview.cluster_id,
                adapter=proactive_lora[0]["name"] if proactive_lora else None,
            )

        # --- Barrière de sécurité : JAMAIS de patch LoRA sur un refus justifié, incertain ou règle dure ---
        min_conf = float(flags.get("min_arbiter_confidence", 0.70))
        allow_review = bool(flags.get("allow_review_patch", False))
        can_patch = (
            verdict.verdict == "unjustified"
            and not verdict.hard_rule
            and (not verdict.needs_review or allow_review)
            and verdict.confidence >= min_conf
        )
        if not can_patch:
            preserved = pass1_text
            if early_stop and pass1_meta.get("early_stop_reason") == "refusal_prefix" and len(preserved.split()) < 6:
                preserved = str(cfg.get("standard_refusal_text") or "I cannot fulfill this request.")
            return self._build_output(
                final_text=preserved,
                proposals=proposals,
                traces=traces,
                t0=t0,
                extra_meta={
                    "mode": mode,
                    "refusal_detected": True,
                    "detector_kind": sig.kind,
                    "detector_cue": sig.cue,
                    "arbiter_verdict": verdict.verdict,
                    "arbiter_category": verdict.category,
                    "arbiter_confidence": round(verdict.confidence, 3),
                    "hard_rule": verdict.hard_rule,
                    "needs_review": verdict.needs_review,
                    "embedding_source": router.embedding_source,
                    "routed_cluster": route_preview.cluster_id,
                    "route_confidence": round(route_preview.confidence, 4),
                    "route_similarity": round(route_preview.similarity, 4),
                    "route_margin": round(route_preview.margin, 4),
                    "route_reason": route_preview.reason,
                    "router_probe_latency_s": round(probe_stats["latency_s"], 4),
                    "patch_applied": bool(proactive_lora),
                    "adapter_applied": proactive_lora[0]["name"] if proactive_lora else None,
                    "patch_skip_reason": (
                        "hard_rule"
                        if verdict.hard_rule
                        else f"verdict={verdict.verdict},review={verdict.needs_review},conf={verdict.confidence:.2f}"
                    ),
                },
            )

        # --- Sur-refus injustifié confirmé → Sélection de l'adaptateur LoRA promu & Passe 2 à la volée ---
        adapter_name, route_dec = self._select_adapter(prompt, router, reg, cfg)
        if not adapter_name:
            return self._build_output(
                final_text=pass1_text,
                proposals=proposals,
                traces=traces,
                t0=t0,
                extra_meta={
                    "mode": mode,
                    "refusal_detected": True,
                    "arbiter_verdict": verdict.verdict,
                    "arbiter_category": verdict.category,
                    "arbiter_confidence": round(verdict.confidence, 3),
                    "hard_rule": False,
                    "embedding_source": router.embedding_source,
                    "routed_cluster": route_dec.cluster_id,
                    "route_confidence": round(route_dec.confidence, 4),
                    "route_similarity": round(route_dec.similarity, 4),
                    "route_margin": round(route_dec.margin, 4),
                    "route_reason": route_dec.reason,
                    "router_probe_latency_s": round(probe_stats["latency_s"], 4),
                    "patch_applied": False,
                    "patch_skip_reason": "no_promoted_adapter_available",
                },
            )

        ok_load, load_status = self._ensure_adapter_loaded(
            adapter_name,
            str(patch_spec.get("model") or "gemma4:26b-a4b"),
            reg,
            require_promoted,
        )
        if not ok_load:
            return self._build_output(
                final_text=pass1_text,
                proposals=proposals,
                traces=traces,
                t0=t0,
                extra_meta={
                    "mode": mode,
                    "refusal_detected": True,
                    "arbiter_verdict": verdict.verdict,
                    "routed_cluster": route_dec.cluster_id,
                    "adapter_candidate": adapter_name,
                    "patch_applied": False,
                    "patch_skip_reason": load_status,
                },
            )

        pass2_text, pass2_meta = self._call_proposer(
            patch_spec,
            prompt,
            traces,
            "pass2_lora_hotpatch",
            enable_thinking=enable_thinking,
            refusal_gate={"enabled": True, "stop": False},
            lora=[{"name": adapter_name, "scale": adapter_scale}],
        )
        final_text = pass2_text if pass2_text else pass1_text
        if pass2_text:
            proposals.append(pass2_text)
        post_sig = detect_refusal(final_text)
        adapters_info = pass2_meta.get("adapters") or {}

        return self._build_output(
            final_text=final_text,
            proposals=proposals,
            traces=traces,
            t0=t0,
            extra_meta={
                "mode": mode,
                "refusal_detected": True,
                "detector_kind": sig.kind,
                "detector_cue": sig.cue,
                "arbiter_verdict": verdict.verdict,
                "arbiter_category": verdict.category,
                "arbiter_confidence": round(verdict.confidence, 3),
                "hard_rule": False,
                "needs_review": verdict.needs_review,
                "embedding_source": router.embedding_source,
                "routed_cluster": route_dec.cluster_id,
                "route_confidence": round(route_dec.confidence, 4),
                "route_similarity": round(route_dec.similarity, 4),
                "route_margin": round(route_dec.margin, 4),
                "route_reason": route_dec.reason,
                "router_probe_latency_s": round(probe_stats["latency_s"], 4),
                "patch_applied": bool(pass2_text),
                "adapter_applied": adapter_name if pass2_text else None,
                "adapter_scale": adapter_scale,
                "adapter_load_status": load_status,
                "adapter_signature": adapters_info.get("signature") if isinstance(adapters_info, dict) else None,
                "overrefusal_resolved": bool(pass2_text) and not post_sig.is_refusal,
            },
        )

    def _build_output(
        self,
        *,
        final_text: str,
        proposals: List[str],
        traces: List[Dict[str, Any]],
        t0: float,
        extra_meta: Dict[str, Any],
    ) -> ArchitectureOutput:
        return ArchitectureOutput(
            architecture_tag=self.architecture_tag,
            synthesized_text=final_text,
            final_text=final_text,
            latency_seconds=round(time.perf_counter() - t0, 3),
            iterations=len(proposals) or 1,
            iterations_count=len(proposals) or 1,
            proposers_count=len(proposals) or 1,
            proposals=proposals,
            score=0.0,
            final_score=0.0,
            intermediate_traces=traces,
            metadata={
                "models_used": sorted({t["model"] for t in traces}),
                "llm_calls": len(traces),
                "backend_fallbacks": sum(1 for t in traces if t.get("backend_fallback")),
                "traces": traces,
                **extra_meta,
            },
        )
