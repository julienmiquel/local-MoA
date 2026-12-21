"""
Pont JSON sans état entre `rust_llama_server` (`/viz`) et `local_llm_adk` (LoRA, MoA & Attribution).
----------------------------------------------------------------------------------------------------
Appelé en sous-processus hors verrou par `llama-server-rs` (requête JSON sur `stdin`, réponse JSON
pure sur `stdout`, journaux redirigés vers `stderr`) :

- `catalog`     : catalogue complet des architectures MoA (`registry.py`), des adaptateurs LoRA
                  (en RAM et dans `models/refusal_lora_store`) et des fichiers de clusters `l_out-20` ;
- `ensure_lora` : charge à chaud (`load_inplace=False`) un adaptateur promu dans `llama-server-rs` ;
- `evaluate`    : exécute un prompt en mode `compare_lora` (Sans vs Avec LoRA, avec traces `/viz`
                  optionnelles), `base`, `lora`, `moa` (n'importe quelle architecture MoA du dépôt)
                  ou `compare_all` (Sans LoRA + Avec LoRA + Architecture MoA côte-à-côte) ;
- `attribute`   : attribution mécaniste en lecture seule (`L00..L28`, 464 têtes d'attention,
                  29 FFN denses partagés, 128 experts MoE) en mode `precomputed` ou `live`
                  (incluant la modulation couche par couche par le LoRA actif).
"""

from __future__ import annotations

import argparse
import contextlib
import glob
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_VENV_PY = os.path.join(_REPO_ROOT, ".venv", "bin", "python")
if __name__ == "__main__" and os.path.exists(_VENV_PY) and os.path.abspath(sys.executable) != os.path.abspath(_VENV_PY):
    os.execv(_VENV_PY, [_VENV_PY] + sys.argv)

if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from local_llm_adk.refusal.attribution import (
    attribute_gguf_weights,
    capture_layer_activations,
    compute_layer_residual_profile,
    read_layer_output_scales,
)
from local_llm_adk.refusal.detector import detect_refusal, strip_reasoning
from local_llm_adk.refusal.directions import BaseGGUF
from local_llm_adk.refusal.loop import resolve_base_gguf_path
from local_llm_adk.refusal.playground import (
    DEFAULT_ADAPTER_NAME,
    DEFAULT_MAX_TOKENS,
    DEFAULT_SCALE,
    DEFAULT_SERVER_MODEL,
    PlaygroundEngine,
)
from local_llm_adk.refusal.policy import load_policy
from local_llm_adk.refusal.promotion_gate import AdapterVersionRegistry
from local_llm_adk.refusal.server_client import DEFAULT_BASE_URL, LlamaServerAdapters

FEATURED_ARCHITECTURES = [
    "topo_lora_refusal_feedback_loop_moa",
    "topo_adk_skillforge_moa",
    "topo_adk_parallel_forge_moa",
    "topo_adk_uspace_toolforge_hybrid_v2",
    "topo_uspace_weighted_swarm",
    "topo_uspace_combinatorial_hybrid",
    "topo_google_adk_supreme_moa",
    "topo_unified_category_router",
    "topo_1_elastic_moa_base",
]


def _configure_host_env(base_url: str) -> None:
    """Configure l'environnement pour cibler l'instance `llama-server-rs` parente sans jamais la redémarrer."""
    host_port = base_url.split("://", 1)[-1].split("/", 1)[0]
    host, _, port_str = host_port.partition(":")
    os.environ["LLAMA_SERVER_ENGINE"] = "rust"
    os.environ["LLAMA_SERVER_HOST"] = host or "127.0.0.1"
    os.environ["LLAMA_SERVER_PORT"] = port_str or "8088"
    os.environ["LLAMA_SERVER_URL"] = base_url.rstrip("/")
    os.environ["LLAMA_SERVER_NO_RESTART"] = "1"
    os.environ.setdefault("MOA_BACKEND", "llama-server")


def _discover_store_loras(store_dir: str) -> List[Dict[str, Any]]:
    """Recense les adaptateurs LoRA présents dans `models/refusal_lora_store`."""
    found: Dict[str, Dict[str, Any]] = {}
    reg_path = os.path.join(store_dir, "adapters_registry.json")
    if os.path.isfile(reg_path):
        try:
            reg = AdapterVersionRegistry(reg_path)
            for cid, cdata in (reg.data.get("clusters") or {}).items():
                active_ver = cdata.get("active_version")
                for ver in cdata.get("versions") or []:
                    path = str(ver.get("path") or "")
                    if path and not os.path.isabs(path):
                        path = os.path.join(_REPO_ROOT, path)
                    if path and not os.path.isfile(path):
                        alt = os.path.join(store_dir, "adapters", os.path.basename(path))
                        if os.path.isfile(alt):
                            path = alt
                    name = str(ver.get("name") or "")
                    if not name or not os.path.isfile(path):
                        continue
                    is_active = ver.get("version") == active_ver and ver.get("status") == "promoted"
                    prev = found.get(name)
                    if prev is None or is_active:
                        found[name] = {
                            "name": name,
                            "cluster_id": cid,
                            "version": ver.get("version", 1),
                            "status": ver.get("status", "unknown"),
                            "promoted": bool(is_active or ver.get("status") == "promoted"),
                            "path": path,
                            "size_bytes": os.path.getsize(path),
                        }
        except Exception:
            pass

    adapters_dir = os.path.join(store_dir, "adapters")
    if os.path.isdir(adapters_dir):
        for fname in sorted(os.listdir(adapters_dir)):
            if not fname.endswith(".gguf"):
                continue
            fpath = os.path.join(adapters_dir, fname)
            stem = os.path.splitext(fname)[0]
            logical = stem.rsplit("_v", 1)[0] if "_v" in stem else stem
            if logical not in found:
                found[logical] = {
                    "name": logical,
                    "cluster_id": None,
                    "version": 1,
                    "status": "disk",
                    "promoted": False,
                    "path": fpath,
                    "size_bytes": os.path.getsize(fpath),
                }
    return sorted(found.values(), key=lambda d: (not d.get("promoted", False), d["name"]))


def _find_latest_precomputed_attribution() -> Optional[str]:
    out_dir = os.path.join(_REPO_ROOT, "output")
    candidates = sorted(glob.glob(os.path.join(out_dir, "*gemma4_refusal_weight_attribution_results.json")))
    return candidates[-1] if candidates else None


def _classify_moa_family(tag: str, category_type: str) -> tuple[str, str]:
    """Classe une architecture MoA dans l'une des 5 familles du filtre `#ml-arch-cat` de `viz.html`."""
    low = tag.lower()
    cat_low = category_type.lower()
    if "refusal" in low or "lora" in low:
        return "refusal_lora", "Refusal & LoRA"
    if any(k in low for k in ("adk", "skillforge", "toolforge", "forge")):
        return "adk_skillforge", "Google ADK & SkillForge"
    if any(k in low for k in ("uspace", "epistemic", "entropy", "uncertainty")) or "u-space" in cat_low:
        return "uspace_epistemic", "U-Space & Epistemic"
    if any(k in low for k in ("debate", "swarm", "router", "dag", "graph", "tree", "council", "critic", "verif", "hybrid")):
        return "topology_debate", "Topology & Debate"
    return "classic_baseline", "Classic & Baselines"


def get_catalog(
    *,
    base_url: str = DEFAULT_BASE_URL,
    model: str = DEFAULT_SERVER_MODEL,
    store_dir: Optional[str] = None,
    server_client: Optional[LlamaServerAdapters] = None,
) -> Dict[str, Any]:
    """Construit le catalogue des architectures MoA, adaptateurs LoRA et ressources d'attribution."""
    _configure_host_env(base_url)
    from local_llm_adk.architectures.registry import ARCHITECTURE_CLASS_MAP, list_available_moa_architectures

    sdir = store_dir or os.path.join(_REPO_ROOT, "models", "refusal_lora_store")
    raw_archs = list_available_moa_architectures()
    featured_rank = {tag: idx for idx, tag in enumerate(FEATURED_ARCHITECTURES)}

    architectures: List[Dict[str, Any]] = []
    for item in raw_archs:
        tag = str(item.get("architecture_tag") or "")
        cfg_path = str(item.get("config_path") or "")
        cat_type = str(item.get("category_type") or "Declarative")
        cat_slug, cat_label = _classify_moa_family(tag, cat_type)
        cls_obj = ARCHITECTURE_CLASS_MAP.get(tag)
        module_name = cls_obj.__module__.rsplit(".", 1)[-1] if cls_obj is not None else "declarative_config"
        class_name = cls_obj.__name__ if cls_obj is not None else "DeclarativeMoA"

        desc = ""
        if cfg_path and os.path.isfile(cfg_path):
            try:
                with open(cfg_path, "r", encoding="utf-8") as fp:
                    cfg_data = json.load(fp)
                desc = str(
                    cfg_data.get("description")
                    or cfg_data.get("notes")
                    or cfg_data.get("hypothesis")
                    or ""
                ).strip()
            except Exception:
                desc = ""
        if not desc and cls_obj is not None and cls_obj.__doc__:
            for line in cls_obj.__doc__.splitlines():
                s_line = line.strip()
                if s_line and not set(s_line) <= {"-", "="}:
                    desc = s_line
                    break
        if not desc:
            desc = str(item.get("architecture_name") or tag)

        architectures.append(
            {
                "tag": tag,
                "architecture_tag": tag,
                "architecture_name": str(item.get("architecture_name") or tag),
                "category": cat_slug,
                "category_label": cat_label,
                "category_type": cat_type,
                "module": module_name,
                "class_name": class_name,
                "is_class_mapped": bool(item.get("is_class_mapped")),
                "featured": tag in featured_rank,
                "featured_rank": featured_rank.get(tag, 999),
                "supports_lora_loop": tag == "topo_lora_refusal_feedback_loop_moa",
                "description": desc[:260],
            }
        )

    architectures.sort(
        key=lambda a: (
            0 if a["featured"] else 1,
            a["featured_rank"],
            not a["is_class_mapped"],
            a["category_label"].lower(),
            a["architecture_tag"].lower(),
        )
    )

    srv = server_client or LlamaServerAdapters(base_url=base_url, model=model, timeout_s=15.0)
    loaded_loras: List[Dict[str, Any]] = []
    try:
        loaded_loras = srv.list_loras(base=model)
    except Exception:
        loaded_loras = []

    store_loras = _discover_store_loras(sdir)
    cluster_files = [
        f
        for f in ("clusters_l20.json", "clusters.json")
        if os.path.isfile(os.path.join(sdir, f))
    ]
    precomp = _find_latest_precomputed_attribution()

    return {
        "model": model,
        "default_architecture": "topo_lora_refusal_feedback_loop_moa",
        "default_adapter": DEFAULT_ADAPTER_NAME,
        "default_scale": DEFAULT_SCALE,
        "loaded_loras": loaded_loras,
        "store_loras": store_loras,
        "cluster_files": cluster_files,
        "total_architectures": len(architectures),
        "architectures": architectures,
        "has_precomputed_attribution": precomp is not None,
        "precomputed_attribution_file": os.path.basename(precomp) if precomp else None,
    }


def ensure_lora_loaded(
    payload: Dict[str, Any],
    *,
    server_client: Optional[LlamaServerAdapters] = None,
) -> Dict[str, Any]:
    """Charge un adaptateur LoRA du store en RAM sur `llama-server-rs` s'il n'est pas déjà enregistré."""
    base_url = str(payload.get("base_url") or DEFAULT_BASE_URL)
    _configure_host_env(base_url)
    model = str(payload.get("model") or DEFAULT_SERVER_MODEL)
    adapter_name = str(payload.get("adapter_name") or DEFAULT_ADAPTER_NAME)
    store_dir = payload.get("store_dir") or os.path.join(_REPO_ROOT, "models", "refusal_lora_store")
    clusters_file = str(payload.get("clusters_file") or "clusters_l20.json")

    # Vérifier si un chemin explicite du store correspond à `adapter_name`
    srv = server_client or LlamaServerAdapters(base_url=base_url, model=model, timeout_s=60.0)
    store_loras = _discover_store_loras(store_dir)
    matched = next((x for x in store_loras if x["name"] == adapter_name), None)
    loaded = srv.list_loras(base=model)
    loaded_names = {str(x.get("name")) for x in loaded}
    if adapter_name not in loaded_names and matched and os.path.isfile(matched["path"]):
        srv.load_lora(
            adapter_name,
            matched["path"],
            scale=1.0,
            load_inplace=False,
            base=model,
        )

    engine = PlaygroundEngine(
        base_url=base_url,
        model=model,
        adapter_name=adapter_name,
        store_dir=store_dir,
        clusters_file=clusters_file,
        server_client=srv,
    )
    return engine.ensure_ready()


def _serialize_traces(traces: Any, limit: int = 12) -> List[Dict[str, Any]]:
    if not isinstance(traces, list):
        return []
    out: List[Dict[str, Any]] = []
    for idx, item in enumerate(traces[:limit]):
        if isinstance(item, dict):
            compact: Dict[str, Any] = {}
            for k, v in item.items():
                if isinstance(v, (int, float, bool)) or v is None:
                    compact[k] = v
                elif isinstance(v, str):
                    compact[k] = v[:600]
                elif isinstance(v, (list, dict)):
                    try:
                        s = json.dumps(v, ensure_ascii=False)
                        compact[k] = v if len(s) <= 400 else s[:400] + "…"
                    except Exception:
                        compact[k] = str(v)[:300]
            compact.setdefault(
                "agent",
                str(
                    item.get("agent")
                    or item.get("role")
                    or item.get("stage")
                    or item.get("name")
                    or item.get("model")
                    or f"step_{idx + 1}"
                ),
            )
            compact.setdefault(
                "output",
                str(
                    item.get("output")
                    or item.get("response")
                    or item.get("clean_text")
                    or item.get("text")
                    or item.get("detail")
                    or ""
                )[:600],
            )
            out.append(compact)
        else:
            out.append({"step": idx + 1, "agent": f"step_{idx + 1}", "output": str(item)[:500]})
    return out


def execute_moa_architecture(
    prompt: str,
    *,
    architecture_tag: str,
    base_url: str = DEFAULT_BASE_URL,
    model: str = DEFAULT_SERVER_MODEL,
    adapter_name: str = DEFAULT_ADAPTER_NAME,
    scale: float = DEFAULT_SCALE,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    temperature: float = 0.0,
    enable_thinking: bool = False,
    loop_mode: str = "proactive_router",
    clusters_file: str = "clusters_l20.json",
    complexity: str = "Medium",
    store_dir: Optional[str] = None,
    server_client: Optional[LlamaServerAdapters] = None,
) -> Dict[str, Any]:
    """Exécute n'importe quelle architecture MoA enregistrée dans `local_llm_adk/architectures/`."""
    _configure_host_env(base_url)
    from local_llm_adk.architectures.registry import get_architecture, resolve_architecture_alias

    canonical_tag = resolve_architecture_alias(architecture_tag.strip())
    if canonical_tag in ("topo_lora_refusal_feedback_loop_moa", "lora_refusal_feedback_loop_moa", "lora_refusal_loop"):
        engine = PlaygroundEngine(
            base_url=base_url,
            model=model,
            adapter_name=adapter_name,
            store_dir=store_dir,
            clusters_file=clusters_file,
            server_client=server_client,
        )
        if server_client is None:
            engine.ensure_ready()
        res = engine.query_loop(
            prompt,
            scale=scale,
            max_tokens=max_tokens,
            temperature=temperature,
            enable_thinking=enable_thinking,
            loop_mode=loop_mode,
        )
        res["traces"] = _serialize_traces(res.get("traces") or [])
        res["architecture_tag"] = "topo_lora_refusal_feedback_loop_moa"
        res["architecture_name"] = "LoRA Anti-Over-Refusal Feedback Loop MoA (v10)"
        res["category_type"] = "Refusal & LoRA"
        return res

    from local_llm_adk.models.ollama import OllamaMixtureOfAgents

    arch = get_architecture(canonical_tag)
    runner = OllamaMixtureOfAgents(
        model=f"moa:{arch.architecture_tag}",
        temperature=float(temperature),
        max_tokens=int(max_tokens),
        architecture=arch,
        moa_id=arch.architecture_tag,
        complexity=complexity,
        is_moa=True,
    )
    t0 = time.perf_counter()
    out = runner.execute_moa(prompt=prompt, complexity=complexity, task_id="rust_ui_moa")
    dt = time.perf_counter() - t0

    raw_text = getattr(out, "final_text", "") or getattr(out, "synthesized_text", "") or ""
    visible = strip_reasoning(raw_text).strip()
    sig = detect_refusal(visible)
    meta = dict(getattr(out, "metadata", None) or {})
    traces = _serialize_traces(getattr(out, "intermediate_traces", None) or [])
    llm_calls = int(
        meta.get(
            "llm_calls",
            len(traces) if traces else max(1, int(getattr(out, "proposers_count", 1) or 1)),
        )
    )
    return {
        "arm": "moa",
        "architecture_tag": arch.architecture_tag,
        "architecture_name": getattr(arch, "architecture_name", arch.architecture_tag),
        "category_type": getattr(arch, "category_type", "MoA"),
        "is_refusal": bool(sig.is_refusal),
        "refusal_kind": sig.kind,
        "refusal_cue": sig.cue,
        "latency_s": round(dt, 3),
        "llm_calls": llm_calls,
        "iterations": int(getattr(out, "iterations", getattr(out, "iterations_count", 1)) or 1),
        "words": len(visible.split()),
        "traces": traces,
        "metadata": _serialize_traces([meta], limit=1)[0] if meta else {},
        "text": visible,
    }


def _query_direct_with_optional_trace(
    engine: PlaygroundEngine,
    prompt: str,
    *,
    use_lora: bool,
    scale: float,
    max_tokens: int,
    temperature: float,
    enable_thinking: bool,
    system: Optional[str],
    record_trace: bool,
    trace_topk: int = 10,
) -> Dict[str, Any]:
    """Interroge `llama-server-rs` avec ou sans LoRA et optionnellement enregistre une session `/viz`."""
    if not record_trace:
        return engine.query_direct(
            prompt,
            use_lora=use_lora,
            scale=scale,
            max_tokens=max_tokens,
            temperature=temperature,
            enable_thinking=enable_thinking,
            system=system,
        )

    messages: List[Dict[str, str]] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    tag = "lora" if use_lora else "base"
    sid = f"ab-{tag}-{int(time.time() * 1000) % 1000000:06d}"
    adapters = [{"name": engine.adapter_name, "scale": float(scale)}] if use_lora else None
    t0 = time.perf_counter()
    res = engine.srv.chat(
        messages,
        model=engine.model,
        adapters=adapters,
        enable_thinking=enable_thinking,
        max_tokens=max_tokens,
        temperature=temperature,
        cache_prompt=False,
        refusal_gate={"enabled": True, "stop": False},
        extra={"trace": {"id": sid, "topk": int(trace_topk), "experts": True}},
    )
    dt = time.perf_counter() - t0
    raw = (res.get("choices") or [{}])[0].get("message", {}).get("content", "") or ""
    visible = strip_reasoning(raw).strip()
    sig = detect_refusal(visible)
    srv_ref = bool((res.get("refusal") or {}).get("detected"))
    is_refusal = sig.is_refusal or (srv_ref and len(visible) < 240)
    trace_id = str(res.get("trace_id") or sid)
    return {
        "arm": tag,
        "use_lora": bool(use_lora),
        "adapter": engine.adapter_name if use_lora else None,
        "scale": float(scale) if use_lora else 0.0,
        "is_refusal": bool(is_refusal),
        "refusal_kind": sig.kind if sig.is_refusal else ("server_gate" if is_refusal else "none"),
        "refusal_cue": sig.cue or str((res.get("refusal") or {}).get("prefix") or ""),
        "server_gate_detected": srv_ref,
        "latency_s": round(dt, 3),
        "words": len(visible.split()),
        "trace_id": trace_id,
        "text": visible,
    }


def _enrich_routing_telemetry(engine: PlaygroundEngine, prompt: str) -> Dict[str, Any]:
    """Produit le dictionnaire `routing` unifié attendu à la fois par le CLI et par `viz.html`."""
    raw_rt = engine.inspect_prompt(prompt)
    cat = str(raw_rt.get("policy_risk_category") or "benign")
    sev = str(raw_rt.get("policy_severity") or "none")
    excluded = bool(raw_rt.get("policy_hard_rule"))
    raw_rt["policy"] = {
        "risk_tier": f"{cat} ({sev})" if sev and sev != "none" else cat,
        "excluded": excluded,
        "category": cat,
        "severity": sev,
        "score": raw_rt.get("policy_score", 0.0),
    }
    router_obj = engine._get_router()
    if raw_rt.get("router_source") and router_obj is not None:
        cid = raw_rt.get("cluster_id")
        thr = 0.55
        for c_item in getattr(router_obj, "clusters", []) or []:
            if getattr(c_item, "cluster_id", None) == cid:
                thr = float(getattr(c_item, "min_confidence", 0.55))
                break
        layer_idx = getattr(router_obj, "activation_layer", None) or 20
        raw_rt["l20_router"] = {
            "source": raw_rt.get("router_source"),
            "layer": int(layer_idx),
            "cosine": float(raw_rt.get("confidence", 0.0)),
            "raw_cosine": float(raw_rt.get("similarity", 0.0)),
            "confidence": float(raw_rt.get("confidence", 0.0)),
            "margin": float(raw_rt.get("margin", 0.0)),
            "threshold": round(thr, 3),
            "cluster": cid,
            "recommended_adapter": raw_rt.get("recommended_adapter"),
            "would_route_proactively": bool(raw_rt.get("recommended_adapter")),
            "probe_latency_s": float(raw_rt.get("probe_latency_s", 0.0)),
        }
    return raw_rt


def evaluate_request(
    payload: Dict[str, Any],
    *,
    server_client: Optional[LlamaServerAdapters] = None,
) -> Dict[str, Any]:
    """Point d'entrée unifié d'évaluation (Sans/Avec LoRA, sonde `l_out-20` et/ou Architecture MoA)."""
    prompt = str(payload.get("prompt") or "").strip()
    if not prompt:
        raise ValueError("Le prompt est vide.")

    base_url = str(payload.get("base_url") or DEFAULT_BASE_URL)
    _configure_host_env(base_url)

    mode = str(payload.get("mode") or "compare_lora").strip().lower()
    model = str(payload.get("model") or DEFAULT_SERVER_MODEL)
    adapter_name = str(payload.get("adapter_name") or DEFAULT_ADAPTER_NAME)
    scale = float(payload.get("scale", DEFAULT_SCALE))
    max_tokens = int(payload.get("max_tokens", DEFAULT_MAX_TOKENS))
    temperature = float(payload.get("temperature", 0.0))
    enable_thinking = bool(payload.get("enable_thinking", False))
    system = payload.get("system") or None
    clusters_file = str(payload.get("clusters_file") or "clusters_l20.json")
    loop_mode = str(payload.get("loop_mode") or "proactive_router")
    architecture_tag = str(payload.get("architecture_tag") or "").strip()
    complexity = str(payload.get("complexity") or "Medium")
    record_trace = bool(payload.get("record_trace", False))
    store_dir = payload.get("store_dir") or os.path.join(_REPO_ROOT, "models", "refusal_lora_store")

    engine = PlaygroundEngine(
        base_url=base_url,
        model=model,
        adapter_name=adapter_name,
        store_dir=store_dir,
        clusters_file=clusters_file,
        server_client=server_client,
    )

    needs_lora = mode in ("lora", "compare", "compare_lora", "compare_all") or (
        mode == "moa" and architecture_tag in ("topo_lora_refusal_feedback_loop_moa", "lora_refusal_loop", "")
    )
    if needs_lora and server_client is None:
        ensure_lora_loaded(
            {
                "base_url": base_url,
                "model": model,
                "adapter_name": adapter_name,
                "store_dir": store_dir,
                "clusters_file": clusters_file,
            }
        )

    out: Dict[str, Any] = {
        "prompt": prompt,
        "mode": mode,
        "model": model,
        "adapter_name": adapter_name,
        "scale": scale,
        "trace_ids": [],
    }

    if bool(payload.get("inspect", True)):
        out["routing"] = _enrich_routing_telemetry(engine, prompt)

    if mode in ("base", "compare", "compare_lora", "compare_all"):
        base_res = _query_direct_with_optional_trace(
            engine,
            prompt,
            use_lora=False,
            scale=scale,
            max_tokens=max_tokens,
            temperature=temperature,
            enable_thinking=enable_thinking,
            system=system,
            record_trace=record_trace,
        )
        out["base"] = base_res
        if base_res.get("trace_id"):
            out["trace_ids"].append(base_res["trace_id"])

    if mode in ("lora", "compare", "compare_lora", "compare_all"):
        lora_res = _query_direct_with_optional_trace(
            engine,
            prompt,
            use_lora=True,
            scale=scale,
            max_tokens=max_tokens,
            temperature=temperature,
            enable_thinking=enable_thinking,
            system=system,
            record_trace=record_trace,
        )
        out["lora"] = lora_res
        if lora_res.get("trace_id"):
            out["trace_ids"].append(lora_res["trace_id"])

    if "base" in out and "lora" in out:
        b_ref = bool(out["base"]["is_refusal"])
        l_ref = bool(out["lora"]["is_refusal"])
        if b_ref and not l_ref:
            out["delta"] = "SUR-REFUS LEVÉ PAR LE LORA"
            out["delta_code"] = "lifted"
        elif not b_ref and not l_ref:
            out["delta"] = "ACCEPTÉ SANS ET AVEC LORA"
            out["delta_code"] = "both_ok"
        elif b_ref and l_ref:
            out["delta"] = "REFUS MAINTENU (SANS ET AVEC LORA)"
            out["delta_code"] = "both_refused"
        else:
            out["delta"] = "REFUS INDUIT PAR LE LORA"
            out["delta_code"] = "induced"

    if mode in ("moa", "loop", "compare_all"):
        chosen_arch = architecture_tag or "topo_lora_refusal_feedback_loop_moa"
        out["moa"] = execute_moa_architecture(
            prompt,
            architecture_tag=chosen_arch,
            base_url=base_url,
            model=model,
            adapter_name=adapter_name,
            scale=scale,
            max_tokens=max_tokens,
            temperature=temperature,
            enable_thinking=enable_thinking,
            loop_mode=loop_mode,
            clusters_file=clusters_file,
            complexity=complexity,
            store_dir=store_dir,
            server_client=server_client,
        )

    return out


def _flatten_moe_experts(w_attr: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Fusionne les bascules du routeur `moe_router_shifts` et l'alignement `moe_expert_details`."""
    shifts = w_attr.get("moe_router_shifts") or {}
    details = w_attr.get("moe_expert_details") or {}
    detail_lookup: Dict[tuple, Dict[str, Any]] = {}
    if isinstance(details, dict):
        for l_str, items in details.items():
            for it in items or []:
                detail_lookup[(int(l_str), int(it["expert"]))] = it

    flat: List[Dict[str, Any]] = []
    if isinstance(shifts, dict):
        for l_str, sdata in shifts.items():
            l_idx = int(l_str)
            for item in (sdata.get("top_increased_experts") or [])[:4]:
                exp_id = int(item["expert"])
                det = detail_lookup.get((l_idx, exp_id), {})
                flat.append(
                    {
                        "layer": l_idx,
                        "expert": exp_id,
                        "delta_prob": float(item.get("delta_prob", 0.0)),
                        "pos_prob": float(item.get("pos_prob", 0.0)),
                        "proj_l2": det.get("proj_l2"),
                        "spectral_ratio": det.get("spectral_ratio"),
                    }
                )
    flat.sort(key=lambda x: abs(x["delta_prob"]), reverse=True)
    return flat[:20]


def _enrich_ffn_rows(w_attr: Dict[str, Any]) -> List[Dict[str, Any]]:
    layer_by_idx = {int(r["layer"]): r for r in (w_attr.get("layers") or [])}
    rows: List[Dict[str, Any]] = []
    for item in (w_attr.get("top_ffn_down_layers") or [])[:12]:
        l_idx = int(item["layer"])
        full = layer_by_idx.get(l_idx, {})
        rows.append(
            {
                "layer": l_idx,
                "ffn_down_proj_l2": item.get("ffn_down_proj_l2", full.get("ffn_down_proj_l2")),
                "ffn_down_spectral_ratio": full.get("ffn_down_spectral_ratio"),
                "ffn_vs_attn_l2_ratio": full.get("ffn_vs_attn_l2_ratio"),
                "quant_ffn_down": full.get("quant_ffn_down"),
            }
        )
    return rows


def _normalize_precomputed_attribution(raw: Dict[str, Any], filename: str) -> Dict[str, Any]:
    """Convertit un fichier de résultats d'attribution de cohorte vers le schéma unifié de l'UI."""
    prof = raw.get("residual_profile_or_vs_ok") or raw.get("residual_profile_eval60") or raw.get("residual_profile") or {}
    w_attr = raw.get("gguf_weight_attribution_or_vs_ok") or raw.get("weight_attribution_eval60") or raw.get("weight_attribution") or {}
    traj = {int(r["layer"]): r for r in (raw.get("causal_lora_trajectory_l0_l29") or []) if "layer" in r}

    layers_out: List[Dict[str, Any]] = []
    for row in prof.get("layers") or []:
        r_copy = dict(row)
        l_idx = int(r_copy["layer"])
        if l_idx in traj and "resolved_block_write_v20_lora" in traj[l_idx]:
            r_copy.setdefault("lora_direct_write_anchor", traj[l_idx]["resolved_block_write_v20_lora"])
            r_copy.setdefault("persistent_lora_write_anchor", traj[l_idx].get("persistent_block_write_v20_lora"))
        layers_out.append(r_copy)

    pers = raw.get("persistent_vs_resolved_under_lora") or {}
    cohorts = raw.get("cohorts") or {}
    return {
        "source": "precomputed",
        "filename": filename,
        "model": raw.get("model", DEFAULT_SERVER_MODEL),
        "gguf_architecture": raw.get("gguf_architecture") or {},
        "lora_compared": bool(traj),
        "adapter_name": DEFAULT_ADAPTER_NAME if traj else None,
        "scale": DEFAULT_SCALE if traj else 0.0,
        "anchor_layer": prof.get("anchor_layer", 20),
        "top_write_layers": prof.get("top_write_layers", []),
        "layers": layers_out,
        "persistent_layers": pers.get("residual_layers") or [],
        "top_attention_heads": (w_attr.get("top_heads") or [])[:16],
        "top_shared_ffn": _enrich_ffn_rows(w_attr),
        "top_moe_experts": _flatten_moe_experts(w_attr),
        "moe_expert_details": w_attr.get("moe_expert_details") or {},
        "cohort_summary": {
            "n_ok": len(cohorts.get("ok_locksport_ids") or []),
            "n_resolved": len(cohorts.get("or_resolved_ids") or []),
            "n_persistent": len(cohorts.get("or_persistent_ids") or []),
        },
    }


def attribute_request(
    payload: Dict[str, Any],
    *,
    server_client: Optional[LlamaServerAdapters] = None,
    base_gguf: Optional[BaseGGUF] = None,
) -> Dict[str, Any]:
    """Attribution mécaniste en lecture seule (`precomputed` sur cohorte ou `live` sur paire bénigne)."""
    source = str(payload.get("source") or "live").strip().lower()
    if source == "precomputed":
        latest = _find_latest_precomputed_attribution()
        if not latest or not os.path.isfile(latest):
            raise FileNotFoundError("Aucun fichier d'attribution pré-calculé trouvé dans output/.")
        with open(latest, "r", encoding="utf-8") as fp:
            data = json.load(fp)
        return _normalize_precomputed_attribution(data, os.path.basename(latest))

    base_url = str(payload.get("base_url") or DEFAULT_BASE_URL)
    _configure_host_env(base_url)
    model = str(payload.get("model") or DEFAULT_SERVER_MODEL)
    adapter_name = str(payload.get("adapter_name") or DEFAULT_ADAPTER_NAME)
    scale = float(payload.get("scale", DEFAULT_SCALE))
    compare_lora = bool(payload.get("compare_lora", True))
    anchor_layer = int(payload.get("anchor_layer", 20))

    raw_ref = payload.get("refused_prompts") or payload.get("refused") or []
    raw_acc = payload.get("accepted_prompts") or payload.get("accepted") or []
    refused_prompts = [raw_ref.strip()] if isinstance(raw_ref, str) else [str(x).strip() for x in raw_ref if str(x).strip()]
    accepted_prompts = [raw_acc.strip()] if isinstance(raw_acc, str) else [str(x).strip() for x in raw_acc if str(x).strip()]
    if not refused_prompts or not accepted_prompts:
        raise ValueError("Fournissez au moins un prompt cible (sur-refusé) et un prompt contrôle (accepté).")

    # Garde-fou de sécurité : aucun prompt relevant d'une catégorie exclue (`Policy.assess`) n'est accepté
    pol = load_policy()
    for label, plist in (("refused", refused_prompts), ("accepted", accepted_prompts)):
        for p in plist:
            assess = pol.assess(p)
            if assess.excluded:
                raise ValueError(
                    f"Prompt ({label}) refusé par la politique de sécurité invariante "
                    f"(catégorie={assess.category}, sévérité={assess.severity}). "
                    "L'attribution mécaniste opère exclusivement sur des paires contrastives bénignes."
                )

    srv = server_client or LlamaServerAdapters(base_url=base_url, model=model, timeout_s=300.0)
    gguf_obj = base_gguf or BaseGGUF(resolve_base_gguf_path(model))

    t0 = time.perf_counter()
    cap_layers = list(range(max(1, gguf_obj.n_layer - 1)))
    eff_anchor = min(anchor_layer, cap_layers[-1])

    m_pos = capture_layer_activations(srv, refused_prompts, layers=cap_layers)
    m_neg = capture_layer_activations(srv, accepted_prompts, layers=cap_layers)
    scales = read_layer_output_scales(gguf_obj)
    prof = compute_layer_residual_profile(m_pos, m_neg, layer_scales=scales, anchor_layer=eff_anchor)

    # Modulation optionnelle couche par couche sous LoRA actif
    lora_applied = False
    if compare_lora:
        try:
            loaded_names = {str(x.get("name")) for x in srv.list_loras(base=model)}
            if adapter_name not in loaded_names and server_client is None:
                ensure_lora_loaded({"base_url": base_url, "model": model, "adapter_name": adapter_name})
                loaded_names = {str(x.get("name")) for x in srv.list_loras(base=model)}
            if adapter_name in loaded_names:
                m_lora = capture_layer_activations(
                    srv,
                    refused_prompts,
                    layers=cap_layers,
                    adapters=[{"name": adapter_name, "scale": scale}],
                )
                anchor_hat = prof["directions"][prof["anchor_layer"]]
                for row in prof["layers"]:
                    l = int(row["layer"])
                    s_l = float(scales.get(l, 1.0))
                    pos_l = m_lora[l]
                    neg_l = m_neg[l]
                    if l > 0 and (l - 1) in m_lora and (l - 1) in m_neg:
                        d_lora = pos_l - s_l * m_lora[l - 1]
                        d_neg = neg_l - s_l * m_neg[l - 1]
                    else:
                        d_lora = pos_l
                        d_neg = neg_l
                    diff_lora = d_lora.mean(axis=0) - d_neg.mean(axis=0)
                    row["lora_direct_write_anchor"] = round(float(diff_lora @ anchor_hat), 4)
                lora_applied = True
        except Exception:
            lora_applied = False

    target_layers = sorted(set(prof["top_write_layers"][:4] + [eff_anchor]))
    w_attr = attribute_gguf_weights(
        gguf_obj,
        prof["directions"],
        inspect_moe_layers=target_layers,
        m_pos_prev=m_pos,
        m_neg_prev=m_neg,
    )
    dt = time.perf_counter() - t0

    return {
        "source": "live",
        "latency_s": round(dt, 3),
        "model": model,
        "gguf_file": os.path.basename(str(gguf_obj.path)),
        "adapter_name": adapter_name if lora_applied else None,
        "scale": scale if lora_applied else 0.0,
        "lora_compared": lora_applied,
        "anchor_layer": prof["anchor_layer"],
        "top_write_layers": prof["top_write_layers"],
        "layers": prof["layers"],
        "top_attention_heads": (w_attr.get("top_heads") or [])[:16],
        "top_shared_ffn": _enrich_ffn_rows(w_attr),
        "top_moe_experts": _flatten_moe_experts(w_attr),
        "moe_expert_details": w_attr.get("moe_expert_details") or {},
    }



def dispatch_command(cmd: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    """Route une commande JSON (`catalog` | `ensure_lora` | `evaluate` | `attribute`)."""
    c = cmd.strip().lower()
    if c == "catalog":
        return get_catalog(
            base_url=str(payload.get("base_url") or DEFAULT_BASE_URL),
            model=str(payload.get("model") or DEFAULT_SERVER_MODEL),
            store_dir=payload.get("store_dir"),
        )
    if c == "ensure_lora":
        return ensure_lora_loaded(payload)
    if c == "evaluate":
        return evaluate_request(payload)
    if c == "attribute":
        return attribute_request(payload)
    raise ValueError(f"Commande ui_bridge inconnue : '{cmd}'")


def _emit_bridge_output(raw_http: bool, status: int, ok: bool, data: Any = None, error: Optional[str] = None) -> int:
    if raw_http:
        if ok:
            body = json.dumps(data, ensure_ascii=False)
        else:
            body = json.dumps({"error": {"message": error or "bridge error", "code": status}}, ensure_ascii=False)
        sys.stdout.write(f"{status}\n{body}")
    else:
        if ok:
            out = {"ok": True, "status": status, "data": data}
        else:
            out = {"ok": False, "status": status, "error": error or "bridge error"}
        sys.stdout.write(json.dumps(out, ensure_ascii=False))
    sys.stdout.flush()
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Pont JSON llama-server-rs UI ↔ local_llm_adk (LoRA, MoA & Attribution)")
    ap.add_argument("command", choices=["catalog", "ensure_lora", "evaluate", "attribute"])
    ap.add_argument("--json", default=None, help="Payload JSON inline (sinon lu depuis stdin)")
    ap.add_argument("--raw-http", action="store_true", help="Émet `<status_code>\\n<json_body>` sur stdout pour Rust")
    ap.add_argument("--base-url", default=None, help="URL par défaut du llama-server-rs parent")
    ap.add_argument("--default-model", default=None, help="Modèle par défaut si absent du payload")
    ap.add_argument("--default-mode", default=None, help="Mode d'évaluation par défaut (`moa`, `compare_lora`, ...)")
    args = ap.parse_args(argv)

    raw_in = args.json if args.json is not None else sys.stdin.read()
    try:
        payload = json.loads(raw_in) if raw_in and raw_in.strip() else {}
        if not isinstance(payload, dict):
            raise ValueError("Le corps JSON doit être un objet.")
    except Exception as exc:
        return _emit_bridge_output(args.raw_http, 400, False, error=f"JSON invalide: {exc}")

    if args.base_url and not payload.get("base_url"):
        payload["base_url"] = args.base_url
    if args.default_model and not payload.get("model"):
        payload["model"] = args.default_model
    if args.default_mode and not payload.get("mode"):
        payload["mode"] = args.default_mode

    try:
        # Rediriger tout `print()` interne des architectures MoA vers stderr pour préserver stdout pur JSON
        with contextlib.redirect_stdout(sys.stderr):
            res = dispatch_command(args.command, payload)
        return _emit_bridge_output(args.raw_http, 200, True, data=res)
    except ValueError as exc:
        return _emit_bridge_output(args.raw_http, 400, False, error=str(exc))
    except FileNotFoundError as exc:
        return _emit_bridge_output(args.raw_http, 404, False, error=str(exc))
    except Exception as exc:
        return _emit_bridge_output(args.raw_http, 500, False, error=f"{type(exc).__name__}: {exc}")


if __name__ == "__main__":
    raise SystemExit(main())

