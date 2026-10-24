#!/usr/bin/env python3
"""
preflight.py — Vérifications AVANT toute expérience MoA locale (lecture seule, < 3 s).

  * llama-server (8088 / $LLAMA_SERVER_PORT / 18088) et Ollama (11434) : santé.
  * Modèles : quels noms résolvent vers un vrai GGUF, lesquels sont servis par Ollama seulement (ex. gemma3n),
    lesquels sont SUBSTITUÉS (ex. phi4:14b → qwen2.5_3b, qwen2.5-coder:7b → qwen2.5_0.5b) — bloquant.
  * --arch sur une config déclarative : couches réellement exécutées / ignorées (config dégénérée → bloquant).
  * Contention : benchmarks / llama-server déjà actifs (fausse les latences et TPS).
  * Mémoire unifiée libre (memory_pressure) et ADC gcloud (juge Gemini).
  * --arch TAG : liste les modèles déclarés dans la config de l'architecture et leur résolution réelle.
  * --ping MODEL : 1 génération de 8 tokens pour prouver que la chaîne répond vraiment.
  * Provenance (provenance.py) : sha git, arbre sale (avertissement : `moa_bench.py run` le refusera sans --allow-dirty),
    moteur LLAMA_SERVER_ENGINE, binaire + sha256 + version, env LLAMA_*/MOA_*, lignes de commande des llama-server actifs.

Code retour 0 = OK, 1 = avertissements bloquants (serveur absent, substitution de modèle dans --arch).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any, List, Set

sys.path.insert(0, str(Path(__file__).resolve().parent))
import moa_lab as L  # noqa: E402

OK, WARN, BAD = "✅", "⚠️ ", "❌"


def http_ok(url: str, timeout: float = 1.5) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


def is_native(name: str, gguf_id: str) -> bool:
    """True si le GGUF servi est bien la famille demandée (qwen2.5:3b → qwen2.5_3b), False si substitution."""
    return gguf_id.split("_")[0] == name.split(":")[0]


def collect_model_names(obj: Any, acc: Set[str]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, str) and (k in ("model", "router", "aggregator", "synthesizer") or k.endswith("_model") or ":" in v):
                if ":" in v and " " not in v and len(v) < 60:
                    acc.add(v)
            collect_model_names(v, acc)
    elif isinstance(obj, list):
        for v in obj:
            collect_model_names(v, acc)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arch", default=None)
    ap.add_argument("--ping", default=None, help="Nom de modèle à tester (génération de 8 tokens)")
    a = ap.parse_args()
    blocking = False

    print("── Serveurs d'inférence")
    ports = sorted({8088, int(os.environ.get("LLAMA_SERVER_PORT", "8088")), 18088})
    any_llama = False
    for port in ports:
        up = http_ok(f"http://127.0.0.1:{port}/health")
        any_llama |= up and port == int(os.environ.get("LLAMA_SERVER_PORT", "8088"))
        print(f"  {OK if up else WARN} llama-server :{port} {'UP' if up else 'down'}")
    if not any_llama:
        print(f"  {WARN} Le port par défaut des architectures ({os.environ.get('LLAMA_SERVER_PORT', '8088')}) est down : "
              "LlamaServerManager.ensure_server_running() le démarrera (-np 1, router --models-dir models/gguf) au 1er appel.")
    ollama = http_ok("http://127.0.0.1:11434/api/tags")
    if ollama:
        print(f"  {WARN} Ollama :11434 UP — Ollama ne sert qu'à TÉLÉCHARGER des modèles, jamais à les exécuter "
              "(règle 2026-09-28). L'arrêter après usage : `brew services stop ollama`.")
    else:
        print(f"  {OK} Ollama :11434 arrêté (exécution par llama-server uniquement)")

    print("── Modèles (résolution réelle via MODEL_ID_MAP → models/gguf)")
    try:
        from local_llm_adk.inference.llama_server_manager import MODEL_ID_MAP, MODELS_GGUF_DIR
    except Exception as e:
        print(f"  {BAD} import llama_server_manager impossible : {e}")
        return 1
    ggufs = {p.stem for p in Path(MODELS_GGUF_DIR).glob("*.gguf") if p.exists()}
    print(f"  GGUF présents : {', '.join(sorted(ggufs))}")
    for name, gid in sorted(MODEL_ID_MAP.items()):
        native = is_native(name, gid)
        tag = OK if native and gid in ggufs else (WARN + "SUBSTITUÉ →" if gid in ggufs else BAD + "GGUF manquant →")
        print(f"  {tag} {name:<26} {gid}")
    print(f"  {WARN} Tout nom absent de la table est servi par llama-server après résolution heuristique "
          "(qwen2.5_3b par défaut, parfois 0.5b / r1-1.5b / llama3.2-1b / gemma3n_e4b). Le harnais refuse ces "
          "substitutions par défaut (MOA_STRICT_MODELS=1 ; --allow-substitution pour tolérer).")
    broken = sorted(p.name for p in Path(MODELS_GGUF_DIR).glob("*.gguf") if not p.exists())
    if broken:
        print(f"  {WARN} Liens GGUF cassés (blob supprimé) : {', '.join(broken)}")

    if a.arch:
        print(f"── Architecture {a.arch}")
        try:
            from local_llm_adk.architectures.registry import get_architecture
            arch = get_architecture(a.arch)
            cfg = getattr(arch, "config", {}) or {}
            names: Set[str] = set()
            collect_model_names(cfg, names)
            for attr in dir(arch):
                if attr.endswith("_model") and isinstance(getattr(arch, attr, None), str):
                    names.add(getattr(arch, attr))
            print(f"  {OK} classe {type(arch).__module__}.{type(arch).__name__}")
            from local_llm_adk.inference.llama_server_manager import check_model_available
            for n in sorted(names):
                r = check_model_available(n, record=False)
                ls = f"llama-server {r['status']} → {r['gguf_id']}"
                if r["llama_server_native"]:
                    print(f"  {OK} {n:<26} → {r['gguf_id']} (llama-server)")
                elif r["ollama_native"]:   # seulement en MOA_BACKEND=auto (reproduction historique)
                    print(f"  {WARN} {n:<26} servi par Ollama seulement (MOA_BACKEND=auto ; {ls} sinon)")
                else:
                    print(f"  {BAD} {n:<26} INDISPONIBLE sur llama-server ({ls}) → le harnais lèvera "
                          "ModelUnavailableError (télécharger le GGUF : ollama pull + lien models/gguf + MODEL_ID_MAP)")
                    blocking = True
            has_heavy = any("27b" in n.lower() or "35b" in n.lower() for n in names)
            m_max = int(os.environ.get("LLAMA_MODELS_MAX", "8"))
            import shutil as _shutil
            free_disk = _shutil.disk_usage("/").free / (1024**3)
            if has_heavy and len(names) > 1 and m_max >= 4 and free_disk < 40.0:
                print(f"  {WARN} Modèle dense lourd (27B+) combiné à {len(names)} modèles avec LLAMA_MODELS_MAX={m_max} "
                      f"et disque libre={free_disk:.1f} Go (< 40 Go) : risque de swap thrashing / kernel panic watchdog. "
                      "Recommandation : libérer ≥ 40-50 Go de disque ou expliciter LLAMA_MODELS_MAX=2/3.")
            audit_fn = getattr(arch, "layer_audit", None)
            if callable(audit_fn):
                import os as _os
                prev = _os.environ.get("MOA_STRICT_LAYERS")
                _os.environ["MOA_STRICT_LAYERS"] = "0"
                try:
                    au = audit_fn()
                finally:
                    if prev is None:
                        _os.environ.pop("MOA_STRICT_LAYERS", None)
                    else:
                        _os.environ["MOA_STRICT_LAYERS"] = prev
                bad = au["unrecognized_layers"] or au["degenerate"]
                print(f"  {BAD if bad else OK} couches exécutées : {au['effective_stages'] or ['synthèse par défaut seule']}"
                      + (f" ; IGNORÉES : {au['unrecognized_layers']}" if au["unrecognized_layers"] else "")
                      + (" ; DÉGÉNÉRÉE" if au["degenerate"] else ""))
                blocking |= bool(bad)
        except Exception as e:
            print(f"  {BAD} instanciation impossible : {type(e).__name__}: {e}")
            blocking = True
        # Intégrité scientifique (skill moa-scientific-rigor) : scan statique anti-fuite du module
        try:
            sys.path.insert(0, str(L.REPO_ROOT / ".agents/skills/moa-scientific-rigor/scripts"))
            import leak_scan  # type: ignore
            mod = leak_scan.arch_module_file(a.arch)
            cfg_file = leak_scan.arch_config_file(a.arch)
            if mod:
                scan_paths = [str(mod)] + ([str(cfg_file)] if cfg_file else [])
                fs = [x for x in leak_scan.run_scan(scan_paths) if not x.suppressed]
                crit = [x for x in fs if x.severity == "CRITICAL"]
                high = [x for x in fs if x.severity == "HIGH"]
                tag = BAD if crit else (WARN if high else OK)
                label = mod.name + (f" + {cfg_file.name}" if cfg_file else "")
                print(f"  {tag} leak_scan {label} : CRITICAL={len(crit)} HIGH={len(high)}"
                      + (" → fuite de réponse : mesure NON PROBANTE (bloquant)" if crit else ""))
                for x in (crit + high)[:5]:
                    print(f"      {x.severity} {x.rule} L{x.line} {x.message[:100]}")
                blocking |= bool(crit)
        except Exception as e:
            print(f"  {WARN} leak_scan indisponible : {e}")

    print("── Provenance (code, moteur, environnement — provenance.py)")
    try:
        import provenance as P  # même dossier que ce script
        prov = P.collect_provenance()
        for line in P.summary_lines(prov, max_files=15):
            print(f"  {line}")
        if prov.get("git_dirty"):
            print(f"  {WARN} Arbre de travail SALE : `moa_bench.py run` refusera de tourner sans --allow-dirty "
                  "(diff sauvegardé dans le run) ; les holdouts scellés (pholdout_v4_*) exigent un arbre propre. "
                  "Faire commiter le code avant les runs de référence.")
        elif prov.get("git_dirty") is None:
            print(f"  {WARN} État git inconnu ({prov.get('git_error')}) : provenance non vérifiable")
        else:
            print(f"  {OK} Arbre propre (hors chemins neutres : rapports, journaux du harnais, cache du juge)")
    except Exception as e:  # la provenance ne bloque jamais preflight
        print(f"  {WARN} provenance indisponible : {type(e).__name__}: {e}")

    print("── Contention (processus actifs)")
    try:
        ps = subprocess.run(["pgrep", "-fl", r"run_.*\.py|benchmark.*\.py|moa_bench\.py|llama-server|ollama runner"],
                            capture_output=True, text=True).stdout.strip().splitlines()
        ps = [l for l in ps if "pgrep" not in l and "preflight" not in l]
        if ps:
            for l in ps:
                print(f"  {WARN} {l[:150]}")
            print(f"  {WARN} Des processus lourds tournent : latences/TPS non comparables, risque de swap. "
                  "Ne pas lancer d'expérience concurrente sur le même GPU sans l'assumer.")
        else:
            print(f"  {OK} aucun benchmark / serveur concurrent")
    except Exception:
        pass

    print("── Mémoire, swap & disque")
    total_ram = 0.0
    try:
        mp = subprocess.run(["memory_pressure", "-Q"], capture_output=True, text=True).stdout
        line = next((l for l in mp.splitlines() if "free percentage" in l), "").strip()
        total_ram = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout) / 2**30
        print(f"  RAM unifiée {total_ram:.0f} Go — {line or 'memory_pressure indisponible'}")
    except Exception:
        pass

    try:
        sw = subprocess.run(["sysctl", "vm.swapusage"], capture_output=True, text=True).stdout.strip()
        print(f"  {OK} {sw if sw else 'Swap non mesuré'}")
    except Exception:
        pass

    models_max = int(os.environ.get("LLAMA_MODELS_MAX", "8"))
    import shutil
    try:
        du = shutil.disk_usage("/")
        free_gb = du.free / (1024**3)
        total_gb = du.total / (1024**3)
        crit_gb = 10.0 if models_max <= 3 else 15.0
        if free_gb < crit_gb:
            print(f"  {BAD} Espace disque CRITIQUE : {free_gb:.1f} Go libres sur {total_gb:.0f} Go (< {crit_gb:.0f} Go avec LLAMA_MODELS_MAX={models_max}) — "
                  "risque majeur de saturation swap macOS (LOW swap space) et watchdog reset lors d'allocations multi-modèles !")
            blocking = True
        elif free_gb < 15.0:
            print(f"  {WARN} Espace disque SERRÉ : {free_gb:.1f} Go libres sur {total_gb:.0f} Go (< 15 Go), "
                  f"mais LLAMA_MODELS_MAX={models_max} (≤ 3) limite strictement les modèles en RAM unifiée pour éviter le swap.")
        elif free_gb < 40.0:
            print(f"  {WARN} Espace disque BAS : {free_gb:.1f} Go libres sur {total_gb:.0f} Go (< 40 Go) — "
                  "attention au swap dynamique macOS lors de runs multi-modèles lourds (recommandé: ≥ 40-50 Go libres ou LLAMA_MODELS_MAX=2/3).")
        else:
            print(f"  {OK} Espace disque : {free_gb:.1f} Go libres sur {total_gb:.0f} Go")
    except Exception as e:
        print(f"  {WARN} Vérification disque impossible : {e}")

    print(f"  {OK} LLAMA_MODELS_MAX = {models_max} (valeur réelle d'exécution tracée)")
    print(f"    ℹ️  LLAMA_MODELS_MAX à 8 est possible si le système le permet (RAM/VRAM unifiée suffisante).")
    print(f"       Règle d'intégrité : la valeur réelle testée doit TOUJOURS être explicite et vérifiée — aucun fallback invisible.")

    adc = Path.home() / ".config" / "gcloud" / "application_default_credentials.json"
    print(f"  {OK if adc.exists() else WARN} ADC gcloud {'présent' if adc.exists() else 'absent → gcloud auth application-default login (sinon utiliser --judge keywords)'}")

    if a.ping:
        print(f"── Ping {a.ping}")
        from local_llm_adk.inference.llama_server_manager import query_llama_server
        r = query_llama_server(model=a.ping, prompt="Reply with the single word: OK", max_tokens=8, temp=0.0)
        fb = r.get("backend_fallback") or str(r.get("response", "")).startswith(L.FALLBACK_MARK)
        print(f"  {BAD if fb else OK} modèle servi={r.get('model')} réponse={str(r.get('response'))[:60]!r} "
              f"{r.get('wall_time_s', 0):.2f}s tps={r.get('tps')}")
        blocking |= bool(fb)

    print(f"\n{'❌ Avertissements bloquants' if blocking else '✅ Prêt'}")
    return 1 if blocking else 0


if __name__ == "__main__":
    sys.exit(main())
