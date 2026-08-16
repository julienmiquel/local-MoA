"""
High-Fidelity Emulated Local LLM for Google ADK Testing & Multi-Node Benchmarking.
----------------------------------------------------------------------------------
Simulates diverse local LLM architectures (MoE 26B, Fast Mobile Nano, Dense 2B,
Formal Reasoner, etc.) with realistic latency profiles, token metrics, and persona responses.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any, Dict

from local_llm_adk.models.base import BaseLocalLlm


class EmulatedLocalLlm(BaseLocalLlm):
    """
    Emulated local LLM backend capable of producing structured domain-specific
    analyses based on node roles, personas, and pipeline phases.
    """

    backend_name: str = "emulated_local"
    simulated_delay_s: float = 0.05

    async def _execute_inference(
        self, prompt: str, max_tokens: int, temperature: float
    ) -> Dict[str, Any]:
        if self.simulated_delay_s > 0:
            await asyncio.sleep(self.simulated_delay_s)

        t0 = time.perf_counter()
        
        # Detect phase with reverse priority (Phase 4 -> Phase 3 -> Phase 2 -> Phase 1)
        lower_prompt = prompt.lower()
        
        if "phase 4" in lower_prompt or "agrégation finale & présentation" in lower_prompt or "nœud d'agrégation finale" in lower_prompt:
            phase_type = "phase4"
        elif "phase 3" in lower_prompt or "analyse de pertinence & propositions d'amélioration" in lower_prompt or "propositions d'amélioration" in lower_prompt:
            phase_type = "phase3"
        elif "phase 2" in lower_prompt or "synthèse & résumé des points de vue" in lower_prompt or "perspective synthesizer" in lower_prompt:
            phase_type = "phase2"
        elif "phase 1" in lower_prompt or "génération initiale en parallèle" in lower_prompt:
            phase_type = "phase1"
        else:
            phase_type = "general"

        response = self._generate_persona_response(prompt, phase_type)
        
        gen_time = time.perf_counter() - t0 + self.simulated_delay_s
        prompt_tokens = max(1, len(prompt.split()))
        completion_tokens = max(1, len(response.split()))
        tps = completion_tokens / gen_time if gen_time > 0 else 50.0

        return {
            "response": response,
            "load_time_s": 0.01,
            "gen_time_s": gen_time,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "tps": tps,
        }

    def _generate_persona_response(self, prompt: str, phase_type: str) -> str:
        # Extract main query topic
        query_topic = "la problématique posée"
        for line in prompt.splitlines():
            line_str = line.strip()
            if line_str.startswith("User:") or line_str.startswith("Requête:") or line_str.startswith("Query:"):
                cand = line_str.split(":", 1)[1].strip()
                if cand and not cand.startswith("["):
                    query_topic = cand
                    break

        model_lower = self.model.lower()
        role_label = "Expert Local"
        if "architect" in model_lower or "gemma4" in model_lower or "node_1" in model_lower:
            role_label = "Architecte Système & Scalabilité"
        elif "theorist" in model_lower or "gemma3n" in model_lower or "node_2" in model_lower:
            role_label = "Théoricien & Modélisation Formelle"
        elif "engineer" in model_lower or "gemma-2" in model_lower or "node_3" in model_lower:
            role_label = "Praticien & Performance Métier"
        elif "critic" in model_lower or "diffusion" in model_lower or "node_4" in model_lower:
            role_label = "Auditeur Qualité & Robustesse"
        elif "ux" in model_lower or "node_5" in model_lower:
            role_label = "Spécialiste Ergonomie & Adoption"

        if phase_type == "phase1":
            if "Architecte" in role_label:
                return (
                    f"### 🏗️ Analyse Architecturale ({self.model})\n"
                    f"**Sujet :** « {query_topic} »\n\n"
                    f"1. **Découplage modulaire & Boundaries** : Structurer l'ensemble en services indépendants isolés par des contrats d'interface stricts.\n"
                    f"2. **Concurrence & Asynchronisme** : Traitement par files de messages asynchrones et pool de workers pour éviter tout blocage d'I/O.\n"
                    f"3. **Haute Disponibilité & Résilience** : Mise en œuvre de réplication active-passive avec basculement automatique et circuit breakers."
                )
            elif "Théoricien" in role_label:
                return (
                    f"### 📐 Analyse Théorique & Algorithmique ({self.model})\n"
                    f"**Sujet :** « {query_topic} »\n\n"
                    f"1. **Invariants & Cohérence de Données** : Application du théorème CAP avec garantie de cohérence séquentielle ou éventuelle selon les sous-domaines.\n"
                    f"2. **Complexité & Convergence** : Réduction de la complexité spatio-temporelle à O(log N) via indexation et partitionnement par hachage consistant.\n"
                    f"3. **Formalisation des Consensus** : Algorithmes d'élection de leader de type Raft/Paxos pour synchroniser l'état critique."
                )
            elif "Praticien" in role_label:
                return (
                    f"### ⚡ Analyse Terrain & Optimisation ({self.model})\n"
                    f"**Sujet :** « {query_topic} »\n\n"
                    f"1. **Exploitation Matérielle & Metal MPS** : Allocation mémoire unifiée optimisée sans copie inutile et vectorisation des traitements.\n"
                    f"2. **Observabilité OpenTelemetry Intégrale** : Instrumentation par spans contextuelles, export OTLP et suivi continu du débit (Tokens/sec).\n"
                    f"3. **Déploiement Simplifié & CI/CD** : Configuration déclarative, conteneurisation légère et tests automatisés de bout en bout."
                )
            elif "Auditeur" in role_label:
                return (
                    f"### 🛡️ Analyse Sécurité & Cas Limites ({self.model})\n"
                    f"**Sujet :** « {query_topic} »\n\n"
                    f"1. **Analyse des Risques & Single Points of Failure (SPOF)** : Audit des dépendances critiques et des goulots d'étranglement réseau.\n"
                    f"2. **Protection & Chiffrement** : Sécurisation de tous les flux en transit (TLS 1.3) et au repos avec rotation des clés.\n"
                    f"3. **Gestion des Défaillances Partielles** : Stratégies de retry avec backoff exponentiel et dégradation gracieuse."
                )
            else:
                return (
                    f"### 🎯 Analyse Spécialisée ({self.model})\n"
                    f"**Sujet :** « {query_topic} »\n\n"
                    f"1. **Clarté du Domaine** : Délimitation précise des exigences fonctionnelles et non fonctionnelles.\n"
                    f"2. **Impact Utilisateur** : Fluidité du parcours, réduction des temps de réponse perçus et clarté des messages d'erreur.\n"
                    f"3. **Évolutivité** : Conception orientée vers l'extension future sans refonte majeure."
                )

        elif phase_type == "phase2":
            return (
                f"### 📝 Synthèse Globale des Perspectives (Phase 2)\n\n"
                f"L'analyse croisée des contributions sur « **{query_topic}** » met en lumière les points clés suivants :\n\n"
                f"#### 1. Points de Convergence Majeurs\n"
                f"- **Modularité et Découplage** : Tous les nœuds s'accordent sur la nécessité d'une architecture découpée en briques autonomes et asynchrones.\n"
                f"- **Observabilité et Résilience** : L'intégration d'OpenTelemetry dès la conception est vue comme indispensable pour surveiller les défaillances et la latence.\n\n"
                f"#### 2. Complémentarités & Tensions Techniques\n"
                f"- **Théorie vs Pratique** : L'exigence de garanties formelles de consensus (Raft) doit être équilibrée avec l'efficacité matérielle (MPS/Mémoire unifiée) pour ne pas pénaliser le débit.\n"
                f"- **Sécurité vs Agilité** : Les politiques de confinement et de chiffrement doivent être transparentes pour préserver la simplicité opérationnelle.\n\n"
                f"#### 3. Base pour la Revue Critique (Phase 3)\n"
                f"Les nœuds pairs sont invités à challenger ces arbitrages, détecter les angles morts et formaliser des propositions d'amélioration concrètes."
            )

        elif phase_type == "phase3":
            return (
                f"### 🔍 Revue Critique & Propositions d'Amélioration ({role_label} - {self.model})\n\n"
                f"Examen de la synthèse Phase 2 et des contributions des pairs sur « {query_topic} » :\n\n"
                f"1. **Pertinence des Points Examinés** :\n"
                f"   - Les propositions des nœuds pairs apportent une vision équilibrée entre solidité architecturale et pragmatisme.\n"
                f"   - La décomposition en étapes est cohérente et répond bien aux exigences fondamentales.\n\n"
                f"2. **Points Faibles & Angles Morts Identifiés** :\n"
                f"   - Manque d'explicitation sur la politique de gestion des conflits en cas de partitionnement réseau (Split-Brain).\n"
                f"   - Sous-estimation potentielle de l'impact de la surcharge de tracing OpenTelemetry à très haut débit.\n\n"
                f"3. **Propositions d'Amélioration Concrètes ({role_label})** :\n"
                f"   - **Amélioration 1** : Mettre en place un échantillonnage intelligent des traces OTel (Adaptive Sampling) pour concilier visibilité totale et zéro overhead.\n"
                f"   - **Amélioration 2** : Ajouter un mécanisme de quorum strict avec réplication asynchrone sécurisée pour neutraliser tout risque de split-brain.\n"
                f"   - **Amélioration 3** : Encapsuler les transferts inter-nœuds dans des canaux isolés avec compression en mémoire."
            )

        elif phase_type == "phase4":
            return (
                f"# 🌟 SYNTHÈSE D'EXCELLENCE & DÉCISION FINALE AGRÉGÉE\n\n"
                f"**Question traitée :** « {query_topic} »\n\n"
                f"---\n\n"
                f"## 1. Synthèse Exécutive du Consensus Multi-Modèles\n"
                f"Grâce au processus de délibération collective en 4 phases sur **Google ADK** (Génération Parallèle ➜ Synthèse ➜ Revue Critique Croisée ➜ Agrégation), "
                f"le système a fusionné les meilleures contributions des différents modèles locaux pour formuler une solution complète, éprouvée et sans angle mort.\n\n"
                f"## 2. Piliers Fondamentaux de la Solution Validée\n\n"
                f"### A. Architecture & Concurrence Asynchrone\n"
                f"- **Découplage événementiel** : Modularisation des composants via des interfaces typées et des communications non-bloquantes.\n"
                f"- **Résilience distribuée** : Quorum dynamique, circuit breakers, isolation des pannes et auto-guérison sans arrêt de service.\n\n"
                f"### B. Rigueur Théorique & Algorithmique\n"
                f"- **Garanties de cohérence** : Cohérence séquentielle pour les écritures critiques et cohérence à terme pour les lectures scalables.\n"
                f"- **Optimisation de la complexité** : Algorithmes en O(log N) et partitionnement consistant pour une montée en charge linéaire.\n\n"
                f"### C. Observabilité OpenTelemetry Intégrée\n"
                f"- **Traçage distribué de bout en bout** : Propagation du contexte via des Trace IDs uniques, instrumentation granulaire de chaque phase et sous-nœud.\n"
                f"- **Métriques temps réel** : Suivi fin de la latence, du débit (Tokens/seconde) et du taux d'erreurs avec échantillonnage adaptatif.\n\n"
                f"### D. Sécurité & Robustesse Opérationnelle\n"
                f"- **Sécurité 'Zero-Trust'** : Chiffrement systématique des canaux et validation stricte des schémas d'entrée/sortie.\n"
                f"- **Optimisation matérielle** : Exploitation directe des accélérateurs locaux (Apple Metal MPS / Mémoire unifiée).\n\n"
                f"---\n\n"
                f"## 3. Plan d'Action & Recommandations de Déploiement\n"
                f"1. **Étape 1** : Initialiser l'infrastructure avec les schémas typés et la configuration OpenTelemetry.\n"
                f"2. **Étape 2** : Déployer les workers asynchrones avec les politiques de retry et de fallback.\n"
                f"3. **Étape 3** : Valider la résilience par des tests de chaos automatisés et surveiller les métriques OTel."
            )

        return f"Réponse générée par {self.model} pour: {prompt[:80]}..."
