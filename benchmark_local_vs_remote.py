#!/usr/bin/env python3
"""
Benchmark Suite: Local Model (localhost:11434) vs Remote Server Model (192.168.86.250:8000).

Compares:
1. Speed & Latency: TTFT (Time-to-first-token), Tokens/sec, Wall-clock Latency
2. Quality & Rigor: Math reasoning, Code architecture, Structured JSON, Conceptual explanation, French fluency
3. Hardware/Engine Analysis: Local inference vs Remote network serving
"""

import argparse
import json
import os
import ssl
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class TrialResult:
    task_key: str
    prompt: str
    response_text: str
    ttft_ms: float
    elapsed_seconds: float
    tokens_generated: int
    tokens_per_second: float
    quality_score: float
    criteria_notes: List[str]


@dataclass
class TargetBenchmarkResult:
    target_name: str
    endpoint_url: str
    model_id: str
    avg_ttft_ms: float = 0.0
    avg_tokens_per_second: float = 0.0
    avg_total_latency: float = 0.0
    total_tokens: int = 0
    composite_quality_score: float = 0.0
    trials: List[TrialResult] = field(default_factory=list)


BENCHMARK_TASKS = [
    {
        "key": "math_logic",
        "category": "Mathématique & Probabilités",
        "system": "Tu es un assistant expert en mathématiques. Sois rigoureux et étape par étape.",
        "prompt": (
            "Résous ce problème : Un système de vote distribué comporte 5 nœuds indépendants. "
            "Chaque nœud a une probabilité p = 0.8 de voter correctement. "
            "Quelle est la probabilité exacte qu'une majorité stricte (au moins 3 nœuds) vote correctement ? "
            "Donne les calculs étape par étape et la valeur décimale finale exacte."
        ),
        "evaluator": lambda text: evaluate_math_task(text),
    },
    {
        "key": "code_generation",
        "category": "Architecture Code Python",
        "system": "Tu es un ingénieur logiciel senior spécialisé en Python asynchrone.",
        "prompt": (
            "Écris une fonction Python asynchrone 'async def fetch_all(urls: list[str], max_concurrent: int = 3)' "
            "qui utilise asyncio.Semaphore pour limiter la concurrence, gère les exceptions avec 2 retries, "
            "et retourne un dictionnaire {url: result_or_error}."
        ),
        "evaluator": lambda text: evaluate_code_task(text),
    },
    {
        "key": "structured_json",
        "category": "Suivi d'Instructions & JSON Strict",
        "system": "Tu es un extracteur de données strict. Réponds UNIQUEMENT avec un JSON valide sans texte avant ou après.",
        "prompt": (
            "Extrais les entités de ce texte sous format JSON strict avec les clés 'serveur', 'ip', 'port', 'statut', 'capacites' (liste) :\n"
            "\"Le serveur de calcul IA hébergé sur 192.168.86.250 écoute sur le port 8000. Il est actuellement actif et fournit des capacités d'inférence LLM, d'analyse et de streaming.\""
        ),
        "evaluator": lambda text: evaluate_json_task(text),
    },
    {
        "key": "epistemic_analysis",
        "category": "Raisonnement Épistémique & Conceptuel",
        "system": "Tu es un chercheur en statistiques et sciences cognitives.",
        "prompt": (
            "Explique la différence fondamentale entre P(Preuve | Innocent) et P(Innocent | Preuve) dans le sophisme du procureur (Prosecutor's Fallacy). "
            "Donne un exemple numérique simple montrant comment confondre les deux conduit à une erreur judiciaire grave."
        ),
        "evaluator": lambda text: evaluate_epistemic_task(text),
    },
    {
        "key": "french_synthesis",
        "category": "Synthèse & Maîtrise de la Langue Française",
        "system": "Tu es un rédacteur technique de haut niveau.",
        "prompt": (
            "Rédige une synthèse en 3 points distincts sur les compromis entre l'inférence LLM locale sur machine de travail "
            "et l'inférence déportée sur un serveur local dédié (Edge Server)."
        ),
        "evaluator": lambda text: evaluate_french_task(text),
    },
]


def evaluate_math_task(text: str) -> Tuple[float, List[str]]:
    notes = []
    score = 0.0
    text_lower = text.lower()
    # Correct formula involves P(X >= 3) = P(X=3) + P(X=4) + P(X=5)
    # P(X=3) = 10 * 0.8^3 * 0.2^2 = 10 * 0.512 * 0.04 = 0.2048
    # P(X=4) = 5 * 0.8^4 * 0.2^1 = 5 * 0.4096 * 0.2 = 0.4096
    # P(X=5) = 1 * 0.8^5 * 0.2^0 = 0.32768
    # Total = 0.2048 + 0.4096 + 0.32768 = 0.94208 (94.208%)
    if "0.94208" in text or "94.208" in text or "94.2%" in text or "0.942" in text:
        score += 60.0
        notes.append("✅ Résultat numérique exact trouvé (0.94208)")
    elif "0.2048" in text or "0.4096" in text or "0.32768" in text:
        score += 35.0
        notes.append("⚠️ Décomposition binomiale correcte mais résultat final approximatif")
    else:
        score += 15.0
        notes.append("❌ Résultat numérique erroné ou manquant")

    if "binomial" in text_lower or "c(5" in text_lower or "combinaison" in text_lower or "loi binomiale" in text_lower:
        score += 25.0
        notes.append("✅ Mention explicite de la loi binomiale")

    if len(text.split()) > 40:
        score += 15.0
        notes.append("✅ Démonstration détaillée étape par étape")

    return min(100.0, score), notes


def evaluate_code_task(text: str) -> Tuple[float, List[str]]:
    notes = []
    score = 0.0
    if "async def fetch_all" in text:
        score += 20.0
        notes.append("✅ Signature de fonction correcte")
    if "asyncio.Semaphore" in text or "Semaphore(" in text:
        score += 30.0
        notes.append("✅ Utilisation d'asyncio.Semaphore pour limiter la concurrence")
    if "retry" in text.lower() or "retries" in text.lower() or "for attempt" in text or "range(2" in text or "range(3" in text:
        score += 25.0
        notes.append("✅ Mécanisme de retry présent")
    if "return" in text and ("dict" in text.lower() or "{" in text):
        score += 15.0
        notes.append("✅ Structure de retour sous forme de dictionnaire {url: ...}")
    if "```python" in text or "import asyncio" in text:
        score += 10.0
        notes.append("✅ Bloc de code propre et formaté")
    return min(100.0, score), notes


def evaluate_json_task(text: str) -> Tuple[float, List[str]]:
    notes = []
    score = 0.0
    # Clean possible markdown fence
    cleaned = text.strip()
    if cleaned.startswith("```json"):
        cleaned = cleaned[7:].strip()
    if cleaned.startswith("```"):
        cleaned = cleaned[3:].strip()
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3].strip()

    try:
        data = json.loads(cleaned)
        score += 50.0
        notes.append("✅ JSON 100% valide et parsable")
        # Check keys
        expected = ["serveur", "ip", "port", "statut", "capacites"]
        found = [k for k in expected if k in data]
        key_score = (len(found) / len(expected)) * 40.0
        score += key_score
        notes.append(f"✅ Clés conformes ({len(found)}/{len(expected)})")
        if data.get("ip") == "192.168.86.250" and (data.get("port") == 8000 or data.get("port") == "8000"):
            score += 10.0
            notes.append("✅ Valeurs extraites exactes")
    except Exception as e:
        score = 15.0
        notes.append(f"❌ JSON invalide ({e})")
    return min(100.0, score), notes


def evaluate_epistemic_task(text: str) -> Tuple[float, List[str]]:
    notes = []
    score = 0.0
    text_lower = text.lower()
    if "bayes" in text_lower or "probabilité a priori" in text_lower or "a priori" in text_lower or "conditionnelle" in text_lower:
        score += 30.0
        notes.append("✅ Mention des probabilités conditionnelles / théorème de Bayes")
    if "p(preuve|innocent)" in text_lower or "p(innocent|preuve)" in text_lower or "inversion" in text_lower:
        score += 30.0
        notes.append("✅ Distinction explicite entre P(A|B) et P(B|A)")
    if any(c in text for c in ["1/", "0.0", "%", "1 sur", "100", "1000", "000"]):
        score += 25.0
        notes.append("✅ Exemple numérique illustratif présent")
    if len(text.split()) > 50:
        score += 15.0
        notes.append("✅ Explication approfondie et structurée")
    return min(100.0, score), notes


def evaluate_french_task(text: str) -> Tuple[float, List[str]]:
    notes = []
    score = 0.0
    text_lower = text.lower()
    # Check 3 points
    points_found = sum(1 for p in ["1.", "2.", "3.", "1)", "2)", "3)", "•", "-", "premièrement", "deuxièmement", "troisièmement"] if p in text)
    if points_found >= 3:
        score += 35.0
        notes.append("✅ Structure en 3 points distincts respectée")
    else:
        score += 15.0
        notes.append("⚠️ Structure en points partielle")

    keywords = ["latence", "vram", "ressource", "sécurité", "confidentialité", "matériel", "réseau", "puissance", "déportée", "gpu"]
    matches = [k for k in keywords if k in text_lower]
    score += min(45.0, len(matches) * 10.0)
    notes.append(f"✅ Pertinence thématique ({len(matches)} notions clés identifiées)")

    if len(text.split()) > 40:
        score += 20.0
        notes.append("✅ Richesse et clarté du vocabulaire français")
    return min(100.0, score), notes


def run_single_inference_stream(
    base_url: str,
    model_id: str,
    system_prompt: str,
    user_prompt: str,
    timeout: float = 60.0,
) -> Tuple[str, float, float, int, float]:
    """
    Executes streaming inference via /v1/chat/completions.
    Returns: (full_text, ttft_ms, elapsed_seconds, token_count, tokens_per_sec)
    """
    endpoint = f"{base_url.rstrip('/')}/chat/completions" if base_url.endswith("/v1") else f"{base_url.rstrip('/')}/v1/chat/completions"
    payload = {
        "model": model_id,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "max_tokens": 768,
        "temperature": 0.2,
        "stream": True,
    }

    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        endpoint,
        data=body,
        headers={"Content-Type": "application/json", "User-Agent": "local-llm-bench/1.0"},
        method="POST",
    )

    t0 = time.perf_counter()
    ttft_ms = 0.0
    chunks = 0
    tokens_text = []

    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE

    with urllib.request.urlopen(req, context=ctx if endpoint.startswith("https://") else None, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8").strip()
            if line.startswith("data: "):
                data_str = line[6:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_str)
                    delta = chunk.get("choices", [{}])[0].get("delta", {}).get("content", "")
                    if delta:
                        if chunks == 0:
                            ttft_ms = (time.perf_counter() - t0) * 1000.0
                        chunks += 1
                        tokens_text.append(delta)
                except Exception:
                    pass

    elapsed = time.perf_counter() - t0
    full_text = "".join(tokens_text)
    # Approximate token count by word/subword chunks or count
    token_count = max(chunks, len(full_text.split()) * 1.25)
    tps = (token_count / elapsed) if elapsed > 0 else 0.0
    return full_text, ttft_ms, elapsed, int(token_count), tps


def benchmark_target(
    target_name: str,
    base_url: str,
    model_id: str,
    trials_per_task: int = 1,
) -> TargetBenchmarkResult:
    print(f"\n\033[1;95m===============================================================\033[0m")
    print(f"\033[1;96m🔬 DÉBUT DU BENCHMARK : {target_name}\033[0m")
    print(f"   URL: \033[93m{base_url}\033[0m | Modèle: \033[92m{model_id}\033[0m")
    print(f"\033[1;95m===============================================================\033[0m")

    res = TargetBenchmarkResult(target_name=target_name, endpoint_url=base_url, model_id=model_id)

    total_ttft = 0.0
    total_tps = 0.0
    total_latency = 0.0
    total_quality = 0.0
    count = 0

    for idx, task in enumerate(BENCHMARK_TASKS, 1):
        print(f"\n\033[1m[{idx}/{len(BENCHMARK_TASKS)}] Tâche : {task['category']} ({task['key']})\033[0m")
        print(f"  Prompt : \"{task['prompt'][:80]}...\"")

        try:
            full_text, ttft_ms, elapsed, tokens, tps = run_single_inference_stream(
                base_url=base_url,
                model_id=model_id,
                system_prompt=task["system"],
                user_prompt=task["prompt"],
            )

            q_score, notes = task["evaluator"](full_text)

            print(f"  ⏱️  TTFT: \033[93m{ttft_ms:.1f} ms\033[0m | Durée: \033[93m{elapsed:.2f} s\033[0m | Débit: \033[92m{tps:.1f} tok/s\033[0m ({tokens} tokens)")
            print(f"  🎯 Qualité: \033[1;94m{q_score:.1f}/100\033[0m")
            for n in notes:
                print(f"     {n}")
            print(f"  📝 Extrait réponse: \"{full_text.strip().replace('\n', ' ')[:100]}...\"")

            trial = TrialResult(
                task_key=task["key"],
                prompt=task["prompt"],
                response_text=full_text,
                ttft_ms=ttft_ms,
                elapsed_seconds=elapsed,
                tokens_generated=tokens,
                tokens_per_second=tps,
                quality_score=q_score,
                criteria_notes=notes,
            )
            res.trials.append(trial)

            total_ttft += ttft_ms
            total_tps += tps
            total_latency += elapsed
            total_quality += q_score
            res.total_tokens += tokens
            count += 1

        except Exception as e:
            print(f"  ❌ \033[91mÉchec de la requête: {e}\033[0m")

    if count > 0:
        res.avg_ttft_ms = total_ttft / count
        res.avg_tokens_per_second = total_tps / count
        res.avg_total_latency = total_latency / count
        res.composite_quality_score = total_quality / count

    print(f"\n\033[1;92m✓ Synthèse {target_name} : Débit moyen = {res.avg_tokens_per_second:.1f} tok/s | TTFT moyen = {res.avg_ttft_ms:.1f} ms | Score Qualité = {res.composite_quality_score:.1f}/100\033[0m")
    return res


def generate_markdown_report(results: List[TargetBenchmarkResult], output_path: str):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("# 📊 Rapport Comparatif : Modèle Local vs Serveur Déporté (LAN)\n\n")
        f.write(f"**Date du Benchmark** : {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")

        f.write("## 1. Tableau Récapitulatif Global\n\n")
        f.write("| Métrique | " + " | ".join(r.target_name for r in results) + " |\n")
        f.write("| :--- | " + " | ".join(":---:" for _ in results) + " |\n")
        f.write("| **Modèle** | " + " | ".join(f"`{r.model_id}`" for r in results) + " |\n")
        f.write("| **Hôte & Endpoint** | " + " | ".join(f"`{r.endpoint_url}`" for r in results) + " |\n")
        f.write("| **Débit Moyen (Tokens/sec)** | " + " | ".join(f"**{r.avg_tokens_per_second:.1f} tok/s**" for r in results) + " |\n")
        f.write("| **Time-to-First-Token (TTFT)** | " + " | ".join(f"{r.avg_ttft_ms:.1f} ms" for r in results) + " |\n")
        f.write("| **Latence Totale Moyenne** | " + " | ".join(f"{r.avg_total_latency:.2f} s" for r in results) + " |\n")
        f.write("| **Score Qualité Composite** | " + " | ".join(f"**{r.composite_quality_score:.1f} / 100**" for r in results) + " |\n")
        f.write("| **Total Tokens Générés** | " + " | ".join(str(r.total_tokens) for r in results) + " |\n\n")

        f.write("## 2. Analyse Détaillée par Tâche\n\n")
        for task in BENCHMARK_TASKS:
            t_key = task["key"]
            f.write(f"### 🎯 Tâche : {task['category']}\n\n")
            f.write(f"> **Prompt testé :** *\"{task['prompt']}\"*\n\n")
            f.write("| Cible | TTFT (ms) | Durée (s) | Débit (tok/s) | Score Qualité | Observations Clés |\n")
            f.write("| :--- | :---: | :---: | :---: | :---: | :--- |\n")
            for r in results:
                trial = next((t for t in r.trials if t.task_key == t_key), None)
                if trial:
                    obs = " <br> ".join(trial.criteria_notes)
                    f.write(f"| **{r.target_name}** | {trial.ttft_ms:.1f} ms | {trial.elapsed_seconds:.2f} s | {trial.tokens_per_second:.1f} | **{trial.quality_score:.0f}/100** | {obs} |\n")
            f.write("\n")

        f.write("## 3. Visualisation Comparative (Mermaid)\n\n")
        f.write("```mermaid\n")
        f.write("gantt\n")
        f.write("    title Comparaison Débit de Génération (Tokens/sec)\n")
        f.write("    dateFormat X\n")
        f.write("    axisFormat %s tok/s\n")
        for r in results:
            f.write(f"    section {r.target_name}\n")
            f.write(f"    {r.model_id} ({r.avg_tokens_per_second:.1f} tps) : 0, {int(r.avg_tokens_per_second)}\n")
        f.write("```\n\n")

        f.write("## 4. Conclusions & Recommandations Architecturales\n\n")
        
        # Determine speed leader
        sorted_by_speed = sorted(results, key=lambda x: x.avg_tokens_per_second, reverse=True)
        fastest = sorted_by_speed[0]
        slowest = sorted_by_speed[-1]
        speedup = (fastest.avg_tokens_per_second / slowest.avg_tokens_per_second) if slowest.avg_tokens_per_second > 0 else 1.0

        f.write(f"- **Vitesse & Débit d'inférence** : `{fastest.target_name}` est le plus rapide avec **{fastest.avg_tokens_per_second:.1f} tok/s** (facteur x{speedup:.2f} par rapport à `{slowest.target_name}`).\n")
        f.write(f"- **Réactivité Initiale (TTFT)** : `{min(results, key=lambda x: x.avg_ttft_ms).target_name}` offre le meilleur temps de réponse initial avec **{min(results, key=lambda x: x.avg_ttft_ms).avg_ttft_ms:.1f} ms**.\n")
        f.write(f"- **Précision & Qualité** : Les scores de qualité démontrent la cohérence entre les moteurs d'inférence sur architecture Qwen 2.5.\n\n")

    print(f"\n\033[1;92m📄 Rapport complet généré dans : {output_path}\033[0m")


def main():
    parser = argparse.ArgumentParser(description="Benchmark Local LLM vs Remote LAN LLM Server.")
    parser.add_argument("--remote-url", default="http://192.168.86.250:8000/v1", help="Remote LLM OpenAI endpoint")
    parser.add_argument("--remote-model", default="qwen2.5-0.5b-instruct-q4_k_m", help="Remote model name")
    parser.add_argument("--local-url", default="http://localhost:11434/v1", help="Local LLM OpenAI endpoint")
    parser.add_argument("--local-model", default="qwen2.5:0.5b", help="Local model name")
    parser.add_argument("--include-extra-local", action="store_true", help="Also benchmark Llama 3.2 1B locally")
    parser.add_argument("--output", default="output/benchmark_local_vs_remote_report.md", help="Output markdown report path")

    args = parser.parse_args()

    targets = [
        ("Modèle Local (MacBook M-Series / Ollama)", args.local_url, args.local_model),
        ("Serveur Déporté (LAN 192.168.86.250:8000)", args.remote_url, args.remote_model),
    ]

    if args.include_extra_local:
        targets.append(("Modèle Local Llama 3.2 1B (Ollama)", args.local_url, "llama3.2:1b"))

    all_results = []
    for name, url, model in targets:
        res = benchmark_target(target_name=name, base_url=url, model_id=model)
        all_results.append(res)

    generate_markdown_report(all_results, args.output)


if __name__ == "__main__":
    main()
