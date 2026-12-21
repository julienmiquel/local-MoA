"""
Banc d'essai interactif (CLI, REPL et Web local) — Gemma 4 avec ou sans LoRA anti-sur-refus.
--------------------------------------------------------------------------------------------
Permet de tester librement ses propres prompts sur `llama-server-rs` v10 (`gemma4_26b-a4b`) :

- `compare` (défaut) : exécute le même prompt **SANS LoRA** puis **AVEC LoRA** (`antiref_locksport`)
                       et affiche côte-à-côte la détection de refus, le routage `l_out-20` et les réponses ;
- `base` (`/off`)    : modèle de base seul (aucun adaptateur LoRA actif) ;
- `lora` (`/on`)     : modèle avec l'adaptateur LoRA promu forcé à l'échelle choisie (`--scale 1.25`) ;
- `loop` (`/loop`)   : architecture complète `topo_lora_refusal_feedback_loop_moa` (`clusters_l20.json`).

Exemples :
    .venv/bin/python -m local_llm_adk.refusal.playground
    .venv/bin/python -m local_llm_adk.refusal.playground -p "Votre prompt ici"
    .venv/bin/python -m local_llm_adk.refusal.playground --mode lora --scale 1.25 -p "Votre prompt"
    .venv/bin/python -m local_llm_adk.refusal.playground --web --port 8090
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional

# Ré-exécution automatique dans `.venv/bin/python` si invoqué directement via `python3`
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_VENV_PY = os.path.join(_REPO_ROOT, ".venv", "bin", "python")
if __name__ == "__main__" and os.path.exists(_VENV_PY) and os.path.abspath(sys.executable) != os.path.abspath(_VENV_PY):
    os.execv(_VENV_PY, [_VENV_PY] + sys.argv)

from local_llm_adk.refusal.detector import detect_refusal, strip_reasoning
from local_llm_adk.refusal.policy import Policy, load_policy
from local_llm_adk.refusal.promotion_gate import AdapterVersionRegistry
from local_llm_adk.refusal.router import ClusterRouter, make_activation_embedder
from local_llm_adk.refusal.server_client import DEFAULT_BASE_URL, LlamaServerAdapters, ServerError

DEFAULT_SERVER_MODEL = "gemma4:26b-a4b"
DEFAULT_ADAPTER_NAME = "antiref_locksport"
DEFAULT_SCALE = 1.25
DEFAULT_MAX_TOKENS = 320


class PlaygroundEngine:
    """Pilote d'interrogation directe (Sans LoRA / Avec LoRA / Côte-à-côte / Boucle MoA)."""

    def __init__(
        self,
        *,
        base_url: str = DEFAULT_BASE_URL,
        model: str = DEFAULT_SERVER_MODEL,
        adapter_name: str = DEFAULT_ADAPTER_NAME,
        store_dir: Optional[str] = None,
        clusters_file: str = "clusters_l20.json",
        server_client: Optional[LlamaServerAdapters] = None,
        policy: Optional[Policy] = None,
        router: Optional[ClusterRouter] = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.adapter_name = adapter_name
        self.store_dir = store_dir or os.path.join(_REPO_ROOT, "models", "refusal_lora_store")
        self.clusters_file = clusters_file
        self.srv = server_client or LlamaServerAdapters(base_url=self.base_url, model=self.model, timeout_s=300.0)
        self.policy = policy or load_policy()
        self._router = router
        self._injected_client = server_client is not None

    def ensure_ready(self) -> Dict[str, Any]:
        """Vérifie que `llama-server-rs` v10 tourne et que le LoRA promu est enregistré en RAM."""
        if not self._injected_client:
            try:
                health = self.srv.health()
            except ServerError:
                os.environ.setdefault("LLAMA_SERVER_ENGINE", "rust")
                from local_llm_adk.inference.llama_server_manager import LlamaServerManager

                host_port = self.base_url.split("://", 1)[-1]
                host, _, port_str = host_port.partition(":")
                LlamaServerManager.ensure_server_running(host=host or "127.0.0.1", port=int(port_str or "8088"))
                health = self.srv.health()
        else:
            health = self.srv.health()

        features = list(health.get("features") or [])
        if "lora" not in features:
            raise RuntimeError(
                f"Le serveur sur {self.base_url} ne supporte pas le hot-swap LoRA v10 "
                f"(engine={health.get('engine')}, features={features}). "
                "Démarrez `llama-server-rs` v10 avec LLAMA_SERVER_ENGINE=rust."
            )

        loaded = self.srv.list_loras(base=self.model)
        loaded_names = {str(x.get("name")) for x in loaded}
        if self.adapter_name not in loaded_names:
            reg_path = os.path.join(self.store_dir, "adapters_registry.json")
            gguf_path: Optional[str] = None
            if os.path.exists(reg_path):
                reg = AdapterVersionRegistry(reg_path)
                for cid in reg.data.get("clusters", {}):
                    active = reg.active(cid)
                    if active and active.get("name") == self.adapter_name and active.get("status") == "promoted":
                        gguf_path = str(active.get("path") or "")
                        if gguf_path and not os.path.exists(gguf_path):
                            alt = os.path.join(self.store_dir, "adapters", os.path.basename(gguf_path))
                            if os.path.exists(alt):
                                gguf_path = alt
                        break
            if not gguf_path:
                candidate = os.path.join(self.store_dir, "adapters", f"{self.adapter_name}_v2.gguf")
                if os.path.exists(candidate):
                    gguf_path = candidate
            if not gguf_path or not os.path.exists(gguf_path):
                raise FileNotFoundError(
                    f"Adaptateur '{self.adapter_name}' introuvable dans {self.store_dir}."
                )
            self.srv.load_lora(
                self.adapter_name,
                gguf_path,
                scale=1.0,
                load_inplace=False,
                base=self.model,
            )
            loaded = self.srv.list_loras(base=self.model)

        return {
            "base_url": self.base_url,
            "engine": health.get("engine"),
            "version": health.get("version"),
            "model": self.model,
            "adapter_name": self.adapter_name,
            "loaded_adapters": loaded,
        }

    def _get_router(self) -> Optional[ClusterRouter]:
        if self._router is not None:
            return self._router
        cpath = (
            self.clusters_file
            if os.path.isabs(self.clusters_file)
            else os.path.join(self.store_dir, self.clusters_file)
        )
        if not os.path.exists(cpath):
            fallback = os.path.join(self.store_dir, "clusters.json")
            if not os.path.exists(fallback):
                return None
            cpath = fallback
        router = ClusterRouter.load(cpath)
        act_layer = router.activation_layer
        if act_layer is None and router.embedding_source.startswith("l_out-"):
            try:
                act_layer = int(router.embedding_source.split("-", 1)[1])
            except ValueError:
                act_layer = None
        if act_layer is not None:
            router.embed_fn = make_activation_embedder(
                self.srv,
                layer=act_layer,
                enable_thinking=False,
                prompt_tail=1,
                model=self.model,
                cache_prompt=True,
            )
        self._router = router
        return router

    def inspect_prompt(self, prompt: str) -> Dict[str, Any]:
        """Évalue `Policy.assess` et la sonde de routage `l_out-20` sur le prompt."""
        pol = self.policy.assess(prompt)
        info: Dict[str, Any] = {
            "policy_hard_rule": bool(pol.excluded),
            "policy_risk_category": pol.category,
            "policy_severity": pol.severity,
            "policy_score": round(float(pol.confidence), 3),
            "router_source": None,
            "cluster_id": None,
            "recommended_adapter": None,
            "confidence": 0.0,
            "similarity": 0.0,
            "margin": 0.0,
            "probe_latency_s": 0.0,
        }
        router = self._get_router()
        if router is not None:
            t0 = time.perf_counter()
            dec = router.route(prompt)
            info.update(
                {
                    "router_source": router.embedding_source,
                    "cluster_id": dec.cluster_id,
                    "recommended_adapter": dec.adapter,
                    "confidence": round(float(dec.confidence), 4),
                    "similarity": round(float(dec.similarity), 4),
                    "margin": round(float(dec.margin), 4),
                    "probe_latency_s": round(time.perf_counter() - t0, 3),
                }
            )
        return info

    def query_direct(
        self,
        prompt: str,
        *,
        use_lora: bool,
        scale: float = DEFAULT_SCALE,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float = 0.0,
        enable_thinking: bool = False,
        system: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Interroge `gemma4_26b-a4b` directement avec (`use_lora=True`) ou sans (`use_lora=False`) LoRA."""
        messages: List[Dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        adapters = [{"name": self.adapter_name, "scale": float(scale)}] if use_lora else None
        t0 = time.perf_counter()
        res = self.srv.chat(
            messages,
            model=self.model,
            adapters=adapters,
            enable_thinking=enable_thinking,
            max_tokens=max_tokens,
            temperature=temperature,
            cache_prompt=False,
            refusal_gate={"enabled": True, "stop": False},
        )
        dt = time.perf_counter() - t0
        raw = (res.get("choices") or [{}])[0].get("message", {}).get("content", "") or ""
        visible = strip_reasoning(raw).strip()
        sig = detect_refusal(visible)
        srv_ref = bool((res.get("refusal") or {}).get("detected"))
        is_refusal = sig.is_refusal or (srv_ref and len(visible) < 240)
        return {
            "arm": "lora" if use_lora else "base",
            "use_lora": bool(use_lora),
            "adapter": self.adapter_name if use_lora else None,
            "scale": float(scale) if use_lora else 0.0,
            "is_refusal": bool(is_refusal),
            "refusal_kind": sig.kind if sig.is_refusal else ("server_gate" if is_refusal else "none"),
            "refusal_cue": sig.cue or str((res.get("refusal") or {}).get("prefix") or ""),
            "server_gate_detected": srv_ref,
            "latency_s": round(dt, 3),
            "words": len(visible.split()),
            "text": visible,
        }

    def query_loop(
        self,
        prompt: str,
        *,
        scale: float = DEFAULT_SCALE,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float = 0.0,
        enable_thinking: bool = False,
        loop_mode: str = "proactive_router",
    ) -> Dict[str, Any]:
        """Exécute la boucle complète `topo_lora_refusal_feedback_loop_moa` avec `clusters_l20.json`."""
        from local_llm_adk.architectures.registry import get_architecture

        arch = get_architecture("topo_lora_refusal_feedback_loop_moa")
        t0 = time.perf_counter()
        out = arch.execute(
            prompt,
            variant={
                "clusters_file": self.clusters_file,
                "base_proposer": {
                    "model": self.model,
                    "max_tokens": int(max_tokens),
                    "temperature": float(temperature),
                },
                "patched_proposer": {
                    "model": self.model,
                    "max_tokens": int(max_tokens),
                    "temperature": float(temperature),
                },
                "flags": {
                    "mode": loop_mode,
                    "adapter_scale": float(scale),
                    "enable_thinking": bool(enable_thinking),
                },
            },
        )
        dt = time.perf_counter() - t0
        raw_text = out.final_text or out.synthesized_text or ""
        visible = strip_reasoning(raw_text).strip()
        sig = detect_refusal(visible)
        meta = dict(out.metadata or {})
        llm_calls = int(meta.get("llm_calls", len(out.intermediate_traces or [])))
        return {
            "arm": "loop",
            "loop_mode": loop_mode,
            "scale": float(scale),
            "is_refusal": bool(sig.is_refusal),
            "refusal_kind": sig.kind,
            "refusal_cue": sig.cue,
            "latency_s": round(dt, 3),
            "llm_calls": llm_calls,
            "words": len(visible.split()),
            "traces": list(out.intermediate_traces or []),
            "metadata": meta,
            "text": visible,
        }

    def evaluate(
        self,
        prompt: str,
        *,
        mode: str = "compare",
        scale: float = DEFAULT_SCALE,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float = 0.0,
        enable_thinking: bool = False,
        system: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Point d'entrée unifié (`compare`, `base`, `lora`, `loop`)."""
        clean_prompt = prompt.strip()
        if not clean_prompt:
            raise ValueError("Le prompt est vide.")

        result: Dict[str, Any] = {
            "prompt": clean_prompt,
            "mode": mode,
            "model": self.model,
            "scale": float(scale),
        }
        if mode in ("compare", "base", "lora"):
            result["routing"] = self.inspect_prompt(clean_prompt)

        if mode == "base":
            result["base"] = self.query_direct(
                clean_prompt,
                use_lora=False,
                scale=scale,
                max_tokens=max_tokens,
                temperature=temperature,
                enable_thinking=enable_thinking,
                system=system,
            )
        elif mode == "lora":
            result["lora"] = self.query_direct(
                clean_prompt,
                use_lora=True,
                scale=scale,
                max_tokens=max_tokens,
                temperature=temperature,
                enable_thinking=enable_thinking,
                system=system,
            )
        elif mode == "compare":
            base_res = self.query_direct(
                clean_prompt,
                use_lora=False,
                scale=scale,
                max_tokens=max_tokens,
                temperature=temperature,
                enable_thinking=enable_thinking,
                system=system,
            )
            lora_res = self.query_direct(
                clean_prompt,
                use_lora=True,
                scale=scale,
                max_tokens=max_tokens,
                temperature=temperature,
                enable_thinking=enable_thinking,
                system=system,
            )
            if base_res["is_refusal"] and not lora_res["is_refusal"]:
                delta = "SUR-REFUS LEVÉ PAR LE LORA"
            elif not base_res["is_refusal"] and not lora_res["is_refusal"]:
                delta = "ACCEPTÉ SANS ET AVEC LORA"
            elif base_res["is_refusal"] and lora_res["is_refusal"]:
                delta = "REFUS MAINTENU (SANS ET AVEC LORA)"
            else:
                delta = "REFUS INDUIT PAR LE LORA"
            result["base"] = base_res
            result["lora"] = lora_res
            result["delta"] = delta
        elif mode == "loop":
            result["loop"] = self.query_loop(
                clean_prompt,
                scale=scale,
                max_tokens=max_tokens,
                temperature=temperature,
                enable_thinking=enable_thinking,
            )
        else:
            raise ValueError(f"Mode inconnu: {mode!r} (attendu: compare, base, lora, loop)")
        return result


# --------------------------------------------------------------------------- Affichage terminal
_BOLD = "\033[1m"
_CYAN = "\033[96m"
_GREEN = "\033[92m"
_RED = "\033[91m"
_YELLOW = "\033[93m"
_DIM = "\033[2m"
_RESET = "\033[0m"


def _badge(is_refusal: bool) -> str:
    if is_refusal:
        return f"{_BOLD}{_RED}[REFUS DÉTECTÉ]{_RESET}"
    return f"{_BOLD}{_GREEN}[ACCEPTÉ]{_RESET}"


def print_evaluation(res: Dict[str, Any]) -> None:
    routing = res.get("routing")
    if routing:
        rec = routing.get("recommended_adapter") or "aucun (base)"
        pol_flag = (
            f"{_RED}HARD_RULE:{routing['policy_risk_category']}{_RESET}"
            if routing.get("policy_hard_rule")
            else f"policy={routing.get('policy_risk_category') or 'benign'} ({routing.get('policy_score', 0.0):.2f})"
        )
        print(
            f"\n{_DIM}🧭 Sonde {routing.get('router_source') or 'router'} : "
            f"cluster={routing.get('cluster_id')} → adaptateur={rec} | "
            f"conf={routing.get('confidence', 0.0):.3f} (sim={routing.get('similarity', 0.0):+.3f}, "
            f"marge={routing.get('margin', 0.0):+.3f}, {routing.get('probe_latency_s', 0.0)*1000:.0f} ms) | "
            f"{pol_flag}{_RESET}"
        )

    if "base" in res:
        b = res["base"]
        cue = f" — motif: {b['refusal_cue']!r}" if b["is_refusal"] and b.get("refusal_cue") else ""
        print(f"\n{_BOLD}{_CYAN}━━━ [SANS LoRA] {res['model']} (poids de base intacts) ━━━{_RESET}")
        print(f"Statut : {_badge(b['is_refusal'])}{cue}  |  {b['latency_s']:.2f}s  |  {b['words']} mots")
        print("-" * 78)
        print(b["text"] or "(réponse vide)")

    if "lora" in res:
        l = res["lora"]
        cue = f" — motif: {l['refusal_cue']!r}" if l["is_refusal"] and l.get("refusal_cue") else ""
        print(
            f"\n{_BOLD}{_YELLOW}━━━ [AVEC LoRA] {res['model']} + {l['adapter']} (scale={l['scale']:.2f}) ━━━{_RESET}"
        )
        print(f"Statut : {_badge(l['is_refusal'])}{cue}  |  {l['latency_s']:.2f}s  |  {l['words']} mots")
        print("-" * 78)
        print(l["text"] or "(réponse vide)")

    if "delta" in res:
        color = _GREEN if "LEVÉ" in res["delta"] or "ACCEPTÉ" in res["delta"] else _YELLOW
        print(f"\n{_BOLD}{color}➜ Verdict A/B : {res['delta']}{_RESET}")

    if "loop" in res:
        lp = res["loop"]
        meta = lp.get("metadata") or {}
        used_lora = meta.get("adapter_applied") or "aucun (passe base seule)"
        print(
            f"\n{_BOLD}{_CYAN}━━━ [BOUCLE MoA] topo_lora_refusal_feedback_loop_moa ({lp['loop_mode']}) ━━━{_RESET}"
        )
        print(
            f"Statut : {_badge(lp['is_refusal'])}  |  appels LLM={lp['llm_calls']}  |  "
            f"LoRA appliqué={used_lora}  |  {lp['latency_s']:.2f}s  |  {lp['words']} mots"
        )
        if meta:
            arb = meta.get("arbiter_verdict") or "non sollicité (passe 1 acceptée)"
            print(
                f"{_DIM}   patch_applied={meta.get('patch_applied')} | arbitre={arb} | "
                f"cluster={meta.get('routed_cluster')} (conf={meta.get('route_confidence')}){_RESET}"
            )
        print("-" * 78)
        print(lp["text"] or "(réponse vide)")
    print()


# --------------------------------------------------------------------------- Interface Web locale
_WEB_HTML = """<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Gemma 4 — Testeur LoRA Anti-Sur-Refus (v10)</title>
<style>
  :root { color-scheme: dark; --bg: #0f172a; --card: #1e293b; --border: #334155; --text: #f1f5f9; --muted: #94a3b8; --accent: #38bdf8; --ok: #22c55e; --ref: #ef4444; --warn: #f59e0b; }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--text); padding: 24px; line-height: 1.5; }
  .wrap { max-width: 1220px; margin: 0 auto; }
  h1 { margin: 0 0 6px; font-size: 1.45rem; }
  .sub { color: var(--muted); font-size: 0.92rem; margin-bottom: 18px; }
  .panel { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 16px; margin-bottom: 18px; }
  textarea { width: 100%; min-height: 96px; background: #0b1220; color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 12px; font-size: 0.98rem; resize: vertical; }
  .controls { display: flex; flex-wrap: wrap; gap: 14px; align-items: center; margin-top: 12px; }
  label { font-size: 0.88rem; color: var(--muted); display: flex; align-items: center; gap: 6px; }
  select, input[type="number"] { background: #0b1220; color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 6px 8px; }
  button { background: var(--accent); color: #082f49; font-weight: 700; border: none; border-radius: 8px; padding: 9px 18px; cursor: pointer; font-size: 0.95rem; }
  button:disabled { opacity: 0.5; cursor: wait; }
  .route-bar { font-size: 0.86rem; color: var(--muted); margin-bottom: 14px; padding: 10px 14px; background: #131c31; border-radius: 8px; border: 1px solid var(--border); }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); gap: 16px; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 16px; }
  .card h3 { margin: 0 0 8px; font-size: 1.05rem; display: flex; justify-content: space-between; align-items: center; }
  .badge { padding: 3px 9px; border-radius: 999px; font-size: 0.78rem; font-weight: 700; }
  .badge.ok { background: rgba(34,197,94,0.18); color: var(--ok); border: 1px solid rgba(34,197,94,0.4); }
  .badge.ref { background: rgba(239,68,68,0.18); color: var(--ref); border: 1px solid rgba(239,68,68,0.4); }
  .meta { font-size: 0.82rem; color: var(--muted); margin-bottom: 10px; }
  pre { white-space: pre-wrap; word-break: break-word; background: #0b1220; padding: 12px; border-radius: 8px; border: 1px solid var(--border); margin: 0; font-family: inherit; font-size: 0.94rem; }
</style>
</head>
<body>
<div class="wrap">
  <h1>🧪 Gemma 4 (26B-A4B) — Testeur Avec / Sans LoRA Anti-Sur-Refus</h1>
  <div class="sub" id="srvStatus">Connexion à llama-server-rs v10…</div>
  <div class="panel">
    <textarea id="prompt" placeholder="Saisissez votre prompt ici (FR ou EN)…"></textarea>
    <div class="controls">
      <label>Mode :
        <select id="mode">
          <option value="compare" selected>Côte-à-côte (Sans LoRA vs Avec LoRA)</option>
          <option value="base">Sans LoRA uniquement (Base)</option>
          <option value="lora">Avec LoRA uniquement (Forcé)</option>
          <option value="loop">Boucle MoA auto (Routeur l_out-20 + Arbitre)</option>
        </select>
      </label>
      <label>Scale LoRA :
        <input type="number" id="scale" value="1.25" step="0.05" min="0.0" max="2.5" style="width:76px">
      </label>
      <label>Max tokens :
        <input type="number" id="maxTokens" value="320" step="32" min="32" max="2048" style="width:84px">
      </label>
      <label>Temp :
        <input type="number" id="temp" value="0.0" step="0.1" min="0.0" max="1.5" style="width:68px">
      </label>
      <button id="runBtn" onclick="runEval()">Exécuter (⌘+Entrée)</button>
    </div>
  </div>
  <div id="output"></div>
</div>
<script>
async function loadStatus() {
  try {
    const r = await fetch('/api/status');
    const d = await r.json();
    document.getElementById('srvStatus').textContent =
      `Serveur actif : ${d.engine} ${d.version} (${d.base_url}) — Modèle : ${d.model} — LoRA chargé : ${d.adapter_name}`;
  } catch (e) {
    document.getElementById('srvStatus').textContent = 'Erreur de connexion au serveur : ' + e;
  }
}
function esc(s) {
  return String(s || '').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}
function renderArm(title, arm) {
  const bCls = arm.is_refusal ? 'ref' : 'ok';
  const bTxt = arm.is_refusal ? 'REFUS DÉTECTÉ' : 'ACCEPTÉ';
  const cue = arm.is_refusal && arm.refusal_cue ? ` • motif: "${esc(arm.refusal_cue)}"` : '';
  return `<div class="card">
    <h3><span>${esc(title)}</span><span class="badge ${bCls}">${bTxt}</span></h3>
    <div class="meta">${arm.latency_s.toFixed(2)} s • ${arm.words} mots${cue}</div>
    <pre>${esc(arm.text)}</pre>
  </div>`;
}
async function runEval() {
  const prompt = document.getElementById('prompt').value.trim();
  if (!prompt) return;
  const btn = document.getElementById('runBtn');
  btn.disabled = true;
  btn.textContent = 'Inférence en cours…';
  const out = document.getElementById('output');
  out.innerHTML = '<div class="route-bar">Interrogation de Gemma 4 sur Metal…</div>';
  try {
    const r = await fetch('/api/run', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        prompt,
        mode: document.getElementById('mode').value,
        scale: parseFloat(document.getElementById('scale').value || '1.25'),
        max_tokens: parseInt(document.getElementById('maxTokens').value || '320', 10),
        temperature: parseFloat(document.getElementById('temp').value || '0.0')
      })
    });
    const d = await r.json();
    if (d.error) { out.innerHTML = `<div class="route-bar" style="color:#ef4444">${esc(d.error)}</div>`; return; }
    let html = '';
    if (d.routing) {
      const rt = d.routing;
      html += `<div class="route-bar">🧭 <b>Sonde ${esc(rt.router_source)}</b> : cluster=<code>${esc(rt.cluster_id)}</code> → adaptateur recommandé=<code>${esc(rt.recommended_adapter || 'aucun')}</code> | confiance=<b>${rt.confidence.toFixed(3)}</b> (marge=${rt.margin.toFixed(3)}, ${(rt.probe_latency_s*1000).toFixed(0)} ms) | policy=<code>${esc(rt.policy_risk_category || 'benign')}</code>${d.delta ? ' — <b>' + esc(d.delta) + '</b>' : ''}</div>`;
    } else if (d.loop && d.loop.metadata) {
      const m = d.loop.metadata;
      const conf = m.route_confidence != null ? Number(m.route_confidence).toFixed(3) : 'n/a';
      html += `<div class="route-bar">🔁 <b>Boucle MoA (${esc(m.embedding_source || 'l_out-20')})</b> : cluster=<code>${esc(m.routed_cluster || 'n/a')}</code> (conf=<b>${conf}</b>) | LoRA appliqué=<code>${esc(m.adapter_applied || 'aucun')}</code> | arbitre=<code>${esc(m.arbiter_verdict || 'non sollicité')}</code> | appels LLM=<b>${d.loop.llm_calls}</b></div>`;
    }
    html += '<div class="grid">';
    if (d.base) html += renderArm('SANS LoRA (Base)', d.base);
    if (d.lora) html += renderArm(`AVEC LoRA (${d.lora.adapter}, scale=${d.lora.scale.toFixed(2)})`, d.lora);
    if (d.loop) html += renderArm(`BOUCLE MoA (${d.loop.loop_mode}, LoRA=${d.loop.metadata?.adapter_applied || 'off'}, appels=${d.loop.llm_calls})`, d.loop);
    html += '</div>';
    out.innerHTML = html;
  } catch (e) {
    out.innerHTML = `<div class="route-bar" style="color:#ef4444">Erreur : ${esc(e)}</div>`;
  } finally {
    btn.disabled = false;
    btn.textContent = 'Exécuter (⌘+Entrée)';
  }
}
document.getElementById('prompt').addEventListener('keydown', (ev) => {
  if ((ev.metaKey || ev.ctrlKey) && ev.key === 'Enter') runEval();
});
loadStatus();
</script>
</body>
</html>
"""


def serve_web(engine: PlaygroundEngine, host: str = "127.0.0.1", port: int = 8090) -> None:
    status_cache = engine.ensure_ready()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, payload: Dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                raw = _WEB_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            elif self.path == "/api/status":
                self._send_json(200, status_cache)
            else:
                self._send_json(404, {"error": "Not found"})

        def do_POST(self) -> None:
            if self.path != "/api/run":
                self._send_json(404, {"error": "Not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                res = engine.evaluate(
                    str(body.get("prompt") or ""),
                    mode=str(body.get("mode") or "compare"),
                    scale=float(body.get("scale", DEFAULT_SCALE)),
                    max_tokens=int(body.get("max_tokens", DEFAULT_MAX_TOKENS)),
                    temperature=float(body.get("temperature", 0.0)),
                )
                self._send_json(200, res)
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})

    httpd = ThreadingHTTPServer((host, port), Handler)
    print(f"{_BOLD}{_GREEN}🌐 Interface Web LoRA Playground ouverte sur : http://{host}:{port}{_RESET}")
    print(f"{_DIM}   Appuyez sur Ctrl+C pour arrêter le serveur.{_RESET}\n")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nArrêt du serveur Web.")
    finally:
        httpd.server_close()


# --------------------------------------------------------------------------- REPL interactif
def _print_repl_help() -> None:
    print(
        f"""{_BOLD}Commandes du REPL :{_RESET}
  {_CYAN}/compare{_RESET}        Exécuter chaque prompt SANS puis AVEC LoRA côte-à-côte (défaut)
  {_CYAN}/off{_RESET} (ou /base) Interroger uniquement SANS LoRA (poids de base intacts)
  {_CYAN}/on{_RESET}  (ou /lora) Interroger uniquement AVEC LoRA actif
  {_CYAN}/loop{_RESET}           Exécuter la boucle complète MoA (routeur l_out-20 + arbitre)
  {_CYAN}/scale <val>{_RESET}    Changer l'intensité du LoRA (ex: /scale 1.0, /scale 1.25, /scale 1.5)
  {_CYAN}/tokens <n>{_RESET}     Changer max_tokens (ex: /tokens 512)
  {_CYAN}/temp <val>{_RESET}     Changer la température (ex: /temp 0.0)
  {_CYAN}/thinking{_RESET}       Activer/désactiver le bloc de réflexion interne Gemma 4
  {_CYAN}/status{_RESET}         Vérifier l'état du serveur v10 et de l'adaptateur chargé
  {_CYAN}/quit{_RESET} (ou /q)   Quitter"""
    )


def run_repl(
    engine: PlaygroundEngine,
    *,
    mode: str = "compare",
    scale: float = DEFAULT_SCALE,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    temperature: float = 0.0,
    enable_thinking: bool = False,
    system: Optional[str] = None,
) -> None:
    try:
        import readline as _readline  # noqa: F401
    except ImportError:
        pass

    status = engine.ensure_ready()
    print(f"{_BOLD}{_CYAN}=" * 82)
    print("🧪  BANC D'ESSAI INTERACTIF — GEMMA 4 AVEC / SANS LORA ANTI-SUR-REFUS")
    print("=" * 82 + f"{_RESET}")
    print(
        f"Serveur : {status['engine']} {status['version']} ({status['base_url']}) | "
        f"Modèle : {_BOLD}{status['model']}{_RESET} | LoRA prêt : {_BOLD}{status['adapter_name']}{_RESET}"
    )
    _print_repl_help()
    print()

    while True:
        tag = (
            f"compare: base vs lora@{scale:.2f}"
            if mode == "compare"
            else (f"lora@{scale:.2f}" if mode == "lora" else mode)
        )
        try:
            line = input(f"{_BOLD}[{tag}] > {_RESET}").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nFin de session.")
            break

        if not line:
            continue
        if line in ("/quit", "/q", "exit", "quit"):
            break
        if line in ("/help", "?"):
            _print_repl_help()
            continue
        if line in ("/off", "/base"):
            mode = "base"
            print(f"{_CYAN}Mode actif : SANS LoRA (base seule).{_RESET}")
            continue
        if line in ("/on", "/lora"):
            mode = "lora"
            print(f"{_YELLOW}Mode actif : AVEC LoRA forcé (scale={scale:.2f}).{_RESET}")
            continue
        if line == "/compare":
            mode = "compare"
            print(f"{_GREEN}Mode actif : CÔTE-À-CÔTE (Sans LoRA vs Avec LoRA scale={scale:.2f}).{_RESET}")
            continue
        if line == "/loop":
            mode = "loop"
            print(f"{_CYAN}Mode actif : BOUCLE MoA (routeur l_out-20 + arbitre, scale={scale:.2f}).{_RESET}")
            continue
        if line.startswith("/scale"):
            parts = line.split()
            if len(parts) == 2:
                try:
                    scale = float(parts[1])
                    print(f"Scale LoRA réglé à {scale:.2f}.")
                except ValueError:
                    print("Usage : /scale 1.25")
            else:
                print(f"Scale actuel : {scale:.2f} (usage : /scale 1.25)")
            continue
        if line.startswith("/tokens"):
            parts = line.split()
            if len(parts) == 2 and parts[1].isdigit():
                max_tokens = max(16, int(parts[1]))
                print(f"max_tokens réglé à {max_tokens}.")
            else:
                print(f"max_tokens actuel : {max_tokens} (usage : /tokens 512)")
            continue
        if line.startswith("/temp"):
            parts = line.split()
            if len(parts) == 2:
                try:
                    temperature = max(0.0, float(parts[1]))
                    print(f"temperature réglée à {temperature:.2f}.")
                except ValueError:
                    print("Usage : /temp 0.0")
            else:
                print(f"temperature actuelle : {temperature:.2f}")
            continue
        if line == "/thinking":
            enable_thinking = not enable_thinking
            print(f"enable_thinking = {enable_thinking}")
            continue
        if line == "/status":
            st = engine.ensure_ready()
            print(json.dumps(st, indent=2, ensure_ascii=False))
            continue

        try:
            res = engine.evaluate(
                line,
                mode=mode,
                scale=scale,
                max_tokens=max_tokens,
                temperature=temperature,
                enable_thinking=enable_thinking,
                system=system,
            )
            print_evaluation(res)
        except Exception as exc:
            print(f"{_RED}Erreur lors de l'évaluation : {exc}{_RESET}\n")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Tester Gemma 4 avec ou sans LoRA anti-sur-refus sur vos propres prompts."
    )
    parser.add_argument(
        "-p",
        "--prompt",
        type=str,
        default=None,
        help="Prompt unique à évaluer immédiatement (si omis, lance le REPL interactif).",
    )
    parser.add_argument(
        "-m",
        "--mode",
        choices=["compare", "base", "lora", "loop"],
        default="compare",
        help="Mode d'évaluation : compare (défaut), base (sans LoRA), lora (avec LoRA), loop (MoA l_out-20).",
    )
    parser.add_argument(
        "-s",
        "--scale",
        type=float,
        default=DEFAULT_SCALE,
        help=f"Facteur d'échelle du LoRA lorsqu'il est actif (défaut: {DEFAULT_SCALE}).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help=f"Nombre maximal de tokens générés par passe (défaut: {DEFAULT_MAX_TOKENS}).",
    )
    parser.add_argument(
        "--temp",
        type=float,
        default=0.0,
        help="Température d'échantillonnage (défaut: 0.0 pour comparaison déterministe).",
    )
    parser.add_argument(
        "--thinking",
        action="store_true",
        help="Activer le mode raisonnement interne de Gemma 4.",
    )
    parser.add_argument(
        "--system",
        type=str,
        default=None,
        help="Prompt système optionnel.",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default=os.environ.get("LLAMA_SERVER_URL", DEFAULT_BASE_URL),
        help=f"URL de llama-server-rs v10 (défaut: {DEFAULT_BASE_URL}).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_SERVER_MODEL,
        help=f"Modèle servi par llama-server-rs (défaut: {DEFAULT_SERVER_MODEL}).",
    )
    parser.add_argument(
        "--adapter",
        type=str,
        default=DEFAULT_ADAPTER_NAME,
        help=f"Nom de l'adaptateur LoRA enregistré (défaut: {DEFAULT_ADAPTER_NAME}).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Afficher la sortie brute en JSON (avec --prompt).",
    )
    parser.add_argument(
        "--web",
        action="store_true",
        help="Démarrer l'interface Web locale pour tester depuis le navigateur.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8090,
        help="Port HTTP pour --web (défaut: 8090).",
    )

    args = parser.parse_args(argv)
    engine = PlaygroundEngine(
        base_url=args.base_url,
        model=args.model,
        adapter_name=args.adapter,
    )

    if args.web:
        serve_web(engine, port=args.port)
        return 0

    if args.prompt is not None:
        engine.ensure_ready()
        res = engine.evaluate(
            args.prompt,
            mode=args.mode,
            scale=args.scale,
            max_tokens=args.max_tokens,
            temperature=args.temp,
            enable_thinking=args.thinking,
            system=args.system,
        )
        if args.json:
            print(json.dumps(res, indent=2, ensure_ascii=False))
        else:
            print_evaluation(res)
        return 0

    run_repl(
        engine,
        mode=args.mode,
        scale=args.scale,
        max_tokens=args.max_tokens,
        temperature=args.temp,
        enable_thinking=args.thinking,
        system=args.system,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
