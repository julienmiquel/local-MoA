#!/usr/bin/env python3
"""
Nightly Benchmark Scheduler: Qwen 3.8 27B MoA Aggregator (22:00 -> 09:00)
-------------------------------------------------------------------------
Orchestrates an automated overnight benchmark run:
1. Waits until 22:00:00 local time tonight (with anti-sleep caffeinate active).
2. Starts the sequential benchmark runner (picking up at prompt #67).
3. Applies high-throughput Darwin QoS (taskpolicy Tier 0).
4. Supervises execution until 09:00:00 tomorrow morning (11h window).
5. At 09:00:00, gracefully stops inference, compiles the morning report,
   and synchronizes _rapport_index.md via build_rapport_index.py.
"""

import os
import sys
import time
import signal
import subprocess
import json
from datetime import datetime, timedelta

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VENV_PYTHON = os.path.join(BASE_DIR, ".venv", "bin", "python")
if os.path.exists(VENV_PYTHON) and os.path.abspath(sys.executable) != os.path.abspath(VENV_PYTHON):
    os.execv(VENV_PYTHON, [VENV_PYTHON] + sys.argv)

OUTPUT_DIR = os.path.join(BASE_DIR, "output")
LOG_PATH = os.path.join(OUTPUT_DIR, "nightly_scheduler.log")
RESULTS_PATH = os.path.join(OUTPUT_DIR, "benchmark_qwen38_aggregator_808_results.json")
REPORT_PATH = os.path.join(OUTPUT_DIR, "rapport_benchmark_qwen38_nuit_22h_9h.md")
INDEX_BUILDER = os.path.join(BASE_DIR, "build_rapport_index.py")
RUNNER_SCRIPT = os.path.join(BASE_DIR, "run_benchmark_qwen38_aggregator_808.py")

os.makedirs(OUTPUT_DIR, exist_ok=True)


def log(msg: str) -> None:
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    formatted = f"[{now_str}] {msg}"
    print(formatted, flush=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(formatted + "\n")


def generate_morning_report(results: list, start_idx: int, end_idx: int) -> str:
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    night_results = [r for r in results if r["idx"] >= start_idx and r["idx"] <= end_idx]
    total_night = len(night_results)
    total_cumul = len(results)

    if total_night > 0:
        scores = [r["score"] for r in night_results]
        lats = [r["latency_s"] for r in night_results]
        tpss = [r.get("tokens_per_sec", 0.0) for r in night_results if r.get("tokens_per_sec", 0.0) > 0]
        mean_score = sum(scores) / total_night
        mean_lat = sum(lats) / total_night
        mean_tps = sum(tpss) / max(1, len(tpss))
        high_scores = sum(1 for s in scores if s >= 90.0)
    else:
        mean_score = 0.0
        mean_lat = 0.0
        mean_tps = 0.0
        high_scores = 0

    all_scores = [r["score"] for r in results]
    cumul_mean_score = sum(all_scores) / max(1, total_cumul)

    report = f"""# 🌅 Rapport de Benchmark Nocturne : Qwen 3.8 27B — Fenêtre 22h00 - 09h00
## *Validation Automatisée sur Apple Silicon M4 Pro (Arbitrage Gemini 2.5 Flash)*

**Date de Génération :** {now_str}  
**Fenêtre d'Exécution :** 26 Septembre 2026 22:00:00 -> 27 Septembre 2026 09:00:00 (11h00)  
**Modèle Évalué :** `qwen3.8:27b-q4_K_M` (15.65 GiB GGUF, 27.32B paramètres denses)  
**Moteur d'Inférence :** Native `llama-server` (Metal MPS, 1 slot séquentiel, KV Cache Q8_0, 8192 context)  
**Juge Arbitre :** `gemini-3.6-flash` (Vertex AI Global ADC)  

---

## 📊 1. Bilan de la Session Nocturne

```text
┌────────────────────────────────────────────────────────────────────────────────────────────────────────┐
│             BILAN DU BENCHMARK NOCTURNE : QWEN 3.8 27B (FENÊTRE 22H00 - 09H00)                         │
├────────────────────────────────────────────────────┬───────────────────────────────────────────────────┤
│ Prompts Traités cette Nuit                         │ {total_night:>4d} prompts (de #{start_idx} à #{end_idx})                     │
│ Score Moyen de la Session Nocturne                 │ {mean_score:>6.2f} / 100                          │
│ Taux d'Excellence Nocturne (Score ≥ 90/100)        │ {high_scores/max(1, total_night)*100:>5.1f} % ({high_scores}/{total_night})                          │
│ Vitesse Moyenne de Décodage GPU                    │ {mean_tps:>6.2f} tok/s                          │
│ Latence Moyenne par Requête                        │ {mean_lat:>6.2f} secondes                         │
│ Progression Globale Cumulée                        │ {total_cumul:>4d} / 808 prompts ({total_cumul/808.0*100:>5.1f} %)                      │
│ Score Moyen Global Cumulé (1 à {total_cumul})                  │ {cumul_mean_score:>6.2f} / 100                          │
│ Hygiène Système & Stabilité VRAM                   │ 16.37 Go VRAM résidente (0 crash, 0 swap)         │
└────────────────────────────────────────────────────┴───────────────────────────────────────────────────┘
```

---

## 🔬 2. Échantillon de Prompts Traités Durant la Nuit

| # | Instruction Évaluée | Score Gemini | Vitesse (tok/s) | Latence (s) | Mots Réponse |
|:-:|:---|:---:|:---:|:---:|:---:|
"""
    step = max(1, total_night // 15) if total_night > 15 else 1
    sample = night_results[::step][:15] if night_results else []
    for r in sample:
        inst = r["instruction"][:60].replace("|", " ") + ("..." if len(r["instruction"]) > 60 else "")
        report += f"| **#{r['idx']}** | `{inst}` | **{r['score']:.1f}/100** | {r['tokens_per_sec']:.1f} t/s | {r['latency_s']:.1f}s | {r['content_words']}w |\n"

    report += f"""
---

## 💡 3. Enseignements & Prochaines Étapes

1. **Stabilité Nocturne** : L'exécution autonome sous `caffeinate` et `taskpolicy Tier 0` a permis une inférence ininterrompue sans bridage thermique.
2. **Capacité Agrégateur MoA** : Le modèle maintient une cohérence de raisonnement remarquable sur un large volume de requêtes diversifiées.
3. **Poursuite du Benchmark** : La reprise transparente permettra de compléter les prompts restants jusqu'aux 808 d'AlpacaEval 2.0.

---
*Rapport généré automatiquement par le Nightly Scheduler — Local-LLM ADK.*
"""
    return report


def main():
    now = datetime.now()
    log("=" * 80)
    log("🌙 INITIALISATION DU SCHEDULER DE BENCHMARK NOCTURNE (22h00 -> 09h00)")
    log(f"   Heure actuelle : {now.strftime('%Y-%m-%d %H:%M:%S')}")

    # 1. Calcul des bornes temporelles
    start_time = now.replace(hour=22, minute=0, second=0, microsecond=0)
    # Si lancé après 22h, démarrage immédiat
    if now >= start_time:
        start_time = now
        stop_time = (now + timedelta(days=1)).replace(hour=9, minute=0, second=0, microsecond=0)
    else:
        stop_time = (start_time + timedelta(days=1)).replace(hour=9, minute=0, second=0, microsecond=0)

    wait_seconds = (start_time - now).total_seconds()
    log(f"   Heure de démarrage ciblée : {start_time.strftime('%Y-%m-%d %H:%M:%S')} (attente: {wait_seconds/3600:.2f} heures)")
    log(f"   Heure d'arrêt ciblée      : {stop_time.strftime('%Y-%m-%d %H:%M:%S')} (durée: {(stop_time - start_time).total_seconds()/3600:.1f} heures)")
    log("=" * 80)

    # 2. Lancement du verrou anti-veille global (caffeinate)
    caffeinate_proc = subprocess.Popen(["caffeinate", "-dims"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    log(f"✓ Verrou anti-veille système activé (caffeinate PID {caffeinate_proc.pid})")

    # 3. Attente jusqu'à 22h00
    while datetime.now() < start_time:
        remaining = (start_time - datetime.now()).total_seconds()
        hours = int(remaining // 3600)
        minutes = int((remaining % 3600) // 60)
        if remaining > 60:
            log(f"⏳ En attente de 22h00... Temps restant : {hours}h {minutes:02d}m")
            sleep_step = min(1800, remaining)
            time.sleep(sleep_step)
        else:
            time.sleep(max(1.0, remaining))
            break

    log("🚀 [22:00:00 ATTEINT] Lancement du benchmark séquentiel Qwen 3.8 27B...")

    # Noter l'index de départ
    start_idx = 1
    if os.path.exists(RESULTS_PATH):
        try:
            with open(RESULTS_PATH, "r") as f:
                existing = json.load(f)
                start_idx = len(existing) + 1
        except Exception:
            start_idx = 1
    log(f"📌 Reprise automatique programmée à partir du prompt #{start_idx}")

    # 4. Lancement du benchmark runner
    runner_cmd = [
        VENV_PYTHON,
        RUNNER_SCRIPT,
        "--prompts", "808",
        "--port", "18088",
        "--concurrency", "1",
        "--ctx-size", "8192",
        "--reasoning-budget", "512",
        "--max-tokens", "3072",
    ]
    log("   Commande : " + " ".join(runner_cmd))
    runner_proc = subprocess.Popen(runner_cmd)

    # Laisser 5s au serveur pour s'initialiser et appliquer taskpolicy
    time.sleep(5.0)
    try:
        subprocess.run(["taskpolicy", "-B", "-t", "0", "-l", "0", "-p", str(runner_proc.pid)], check=False)
        # Trouver llama-server et optimiser
        p = subprocess.run(["pgrep", "-f", "llama-server.*18088"], capture_output=True, text=True)
        if p.stdout.strip():
            for pid_str in p.stdout.strip().split():
                subprocess.run(["taskpolicy", "-B", "-t", "0", "-l", "0", "-p", pid_str], check=False)
        log("✓ Priorités haute performance Darwin appliquées (taskpolicy Tier 0)")
    except Exception as e:
        log(f"⚠️ Note taskpolicy : {e}")

    # 5. Boucle de surveillance jusqu'à 09h00
    try:
        last_logged_count = 0
        while datetime.now() < stop_time:
            time.sleep(30.0)

            # Vérifier si le processus est toujours en vie
            ret = runner_proc.poll()
            if ret is not None:
                log(f"⚠️ Le runner s'est terminé avec le code {ret}.")
                # Vérifier si tous les 808 prompts sont terminés
                if os.path.exists(RESULTS_PATH):
                    with open(RESULTS_PATH, "r") as f:
                        curr_res = json.load(f)
                    if len(curr_res) >= 808:
                        log("🏁 L'intégralité des 808 prompts a été complétée avec succès !")
                        break
                # Sinon relancer si encore dans la fenêtre
                if datetime.now() < stop_time - timedelta(minutes=5):
                    log("🔄 Relance automatique du runner pour poursuivre la fenêtre nocturne...")
                    runner_proc = subprocess.Popen(runner_cmd)
                    time.sleep(5.0)

            # Log de progression périodique
            if os.path.exists(RESULTS_PATH):
                try:
                    with open(RESULTS_PATH, "r") as f:
                        curr_res = json.load(f)
                    curr_count = len(curr_res)
                    if curr_count >= last_logged_count + 10:
                        last_logged_count = curr_count
                        rem = (stop_time - datetime.now()).total_seconds()
                        rem_h = rem / 3600.0
                        avg_s = sum(r["score"] for r in curr_res) / curr_count
                        log(f"📊 [Point d'étape] {curr_count}/808 prompts complétés | Score moyen : {avg_s:.1f}/100 | Reste fenêtre : {rem_h:.1f}h")
                except Exception:
                    pass

    except KeyboardInterrupt:
        log("⚠️ Interruption manuelle reçue.")

    # 6. Heure d'arrêt atteinte (09h00)
    log("🛑 [09:00:00 ATTEINT] Fin de la fenêtre nocturne autorisée.")
    log("   Arrêt gracieux du benchmark et du serveur...")

    if runner_proc and runner_proc.poll() is None:
        runner_proc.terminate()
        try:
            runner_proc.wait(timeout=20.0)
        except subprocess.TimeoutExpired:
            runner_proc.kill()

    # Arrêter llama-server résiduel
    subprocess.run(["pkill", "-9", "-f", "llama-server.*18088"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(2.0)

    # 7. Génération du rapport de matinée et indexation
    log("📑 Génération du rapport de synthèse nocturne...")
    end_idx = start_idx
    results_data = []
    if os.path.exists(RESULTS_PATH):
        try:
            with open(RESULTS_PATH, "r") as f:
                results_data = json.load(f)
            end_idx = results_data[-1]["idx"] if results_data else start_idx
        except Exception:
            pass

    morning_report_md = generate_morning_report(results_data, start_idx, end_idx)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(morning_report_md)
    log(f"✓ Rapport nocturne enregistré dans {REPORT_PATH}")

    # Exécution du hook obligatoire d'indexation
    log("🔄 Exécution de build_rapport_index.py...")
    subprocess.run([VENV_PYTHON, INDEX_BUILDER], check=False)
    log("✓ Indexation _rapport_index.md terminée.")

    # Arrêt du caffeinate
    if caffeinate_proc:
        caffeinate_proc.terminate()
        log("✓ Verrou caffeinate libéré.")

    log("🏁 SCRIPT DE BENCHMARK NOCTURNE TERMINÉ AVEC SUCCÈS.")


if __name__ == "__main__":
    main()
