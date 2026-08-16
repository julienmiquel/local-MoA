"""
Combinatorial Configuration Generator for Multi-Model Multi-Agent Topologies.
-------------------------------------------------------------------------------
Defines 30 distinct combinations varying:
  1. Model allocations and heterogeneity (Homogeneous, Heterogeneous, Tiered, MoE)
  2. Node positioning across phases (Synthesizer index, Aggregator index, Sentinel)
  3. Prompting paradigms (Standard, Socratic, Adversarial, Formal Proof, Frugal, Minority Sentinel)
  4. Consensus and aggregation strategies (Majority, Nitzan-Paroush, MoA Blender, Borda)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from local_llm_adk.nodes.node_config import NodeConfig, check_ollama_alive, get_installed_ollama_models


@dataclass
class CombinatorialConfig:
    """Represents a unique topology combination to be benchmarked."""

    combo_id: int
    name: str
    category: str
    description: str
    model_family_type: str  # 'homogeneous', 'cross_family', 'tiered_asymmetric', 'specialized_moe', 'diffusion_hybrid'
    nodes: List[NodeConfig]
    synthesizer_index: int = 0
    aggregator_index: int = 0
    prompt_paradigm: str = "standard"  # 'standard', 'socratic', 'adversarial', 'formal_proof', 'frugal', 'minority_sentinel'
    aggregation_strategy: str = "moa_blender"  # 'simple_majority', 'nitzan_paroush', 'moa_blender', 'minority_sentinel'
    expected_strengths: List[str] = field(default_factory=list)


def build_30_combinatorial_configs(backend_preference: str = "hybrid") -> List[CombinatorialConfig]:
    """
    Constructs the 30 distinct testable combinations of models, node positions, prompts, and aggregation rules.
    """
    ollama_ok = check_ollama_alive()
    installed = get_installed_ollama_models() if ollama_ok else []
    default_ollama = installed[0] if installed else "gemma3n:latest"

    # Base model URIs
    m_ollama_gemma = f"local:ollama/{default_ollama}" if ollama_ok else "local:emulated/gemma3n-theorist"
    m_gguf_moe = "local:emulated/gemma4-moe-architect"
    m_nano_fast = "local:emulated/gemma2-engineer"
    m_critic_sentinel = "local:emulated/diffusion-critic"
    m_ux_synthesizer = "local:emulated/gemma-ux-strategist"

    # Heterogeneous cross-family models (emulated high-fidelity or real)
    m_llama = "local:emulated/llama3-formal-reasoner"
    m_mistral = "local:emulated/mistral-system-architect"
    m_qwen = "local:emulated/qwen-code-optimizer"
    m_deepseek = "local:emulated/deepseek-math-sentinel"
    m_gemma = m_ollama_gemma

    # Prompt Paradigm Templates
    PROMPTS = {
        "standard": {
            "p1": "Tu es un expert {role}. Analyse la requête utilisateur de manière structurée et dense en 3 points clés.",
            "p2": "Tu es le Nœud de Synthèse. Résume les convergences et divergences des analyses initiales.",
            "p3": "Tu es l'Évaluateur Critique. Évalue la pertinence de la synthèse et propose 2 améliorations concrètes.",
            "p4": "Tu es l'Agrégateur Final. Rédige la solution complète consolidée sous format Markdown structuré.",
        },
        "socratic": {
            "p1": "Tu es un penseur socratique ({role}). Décompose la problématique en identifiant les prémisses sous-jacentes et les axiomes cachés.",
            "p2": "Tu es le Médiateur Socratique. Examine les contradictions apparentes entre les propositions de tes pairs.",
            "p3": "Tu es le Questionneur Critique. Formule des contre-questions ciblées et teste la robustesse de chaque hypothèse.",
            "p4": "Tu es le Synthétiseur Maïeutique. Fais émerger la vérité dialectique stabilisée en résolvant les tensions identifiées.",
        },
        "adversarial": {
            "p1": "Tu es l'Avocat du Diable ({role}). Recherche activement les failles, cas limites, risques de régression et hypothèses fragiles.",
            "p2": "Tu es l'Arbitre Contradictoire. Cartographie les points de rupture et les assertions non démontrées.",
            "p3": "Tu es l'Auditeur de Sécurité. Réfute impitoyablement les consensus de complaisance ou affirmations superficielles.",
            "p4": "Tu es l'Agrégateur Résilient. Bâtis une solution robuste ayant survécu à toutes les attaques contradictoires.",
        },
        "formal_proof": {
            "p1": "Tu es un Mathématicien et Théoricien ({role}). Exprime ton analyse sous forme de lemmes, théorèmes, bornes de complexité O(n) et preuves formelles.",
            "p2": "Tu es le Vérificateur de Preuves. Vérifie l'enchaînement déductif et la validité formelle des assertions.",
            "p3": "Tu es l'Auditeur Mathématique. Cherche des contre-exemples formels capables d'invalider les propositions.",
            "p4": "Tu es l'Agrégateur Formel. Rédige un traité rigoureux avec équations LaTeX et démonstrations asymptotiques.",
        },
        "frugal": {
            "p1": "Tu es un Ingénieur Frugal ({role}). Maximise l'efficience : concision extrême, zéro verbiage, focus immédiat sur l'impact opérationnel.",
            "p2": "Tu es le Compresseur Sémantique. Élimine 100% des redondances et extrait l'essence minimale viable.",
            "p3": "Tu es l'Optimiseur de Coût. Identifie les composants superflus et propose des simplifications radicales.",
            "p4": "Tu es l'Agrégateur Frugal. Présente le plan d'action optimal avec ratio utilité/compute maximal.",
        },
        "minority_sentinel": {
            "p1": "Tu es un Nœud Indépendant ({role}). Émets ton jugement sans chercher à te conformer à l'opinion dominante.",
            "p2": "Tu es le Détecteur de Biais. Repère les pièges de conformisme (Popularity Trap) et les opinions mimétiques.",
            "p3": "Tu es la Sentinelle Minoritaire. Protège et valorise les idées dissidentes à haute densité de preuve et contre-exemples.",
            "p4": "Tu es le Juge Garanti sans Biais. Synthétise en accordant un poids déterminant aux preuves formelles sur le nombre de voix.",
        },
    }

    def make_nodes(models: List[str], paradigm: str = "standard") -> List[NodeConfig]:
        p_set = PROMPTS.get(paradigm, PROMPTS["standard"])
        roles = [
            ("Architecte Système & Scalabilité", p_set["p1"].format(role="Architecte Système")),
            ("Théoricien & Modélisation Formelle", p_set["p1"].format(role="Théoricien Formel")),
            ("Praticien & Performance Métier", p_set["p1"].format(role="Praticien Opérationnel")),
            ("Auditeur Critique & Sécurité", p_set["p3"]),
            ("Spécialiste Synthèse & Ergonomie", p_set["p4"]),
        ]
        res: List[NodeConfig] = []
        for idx, m in enumerate(models):
            role_name, persona = roles[idx % len(roles)]
            node_id = f"node_{idx+1}"
            res.append(
                NodeConfig(
                    node_id=node_id,
                    name=f"Nœud {idx+1} ({role_name.split('&')[0].strip()})",
                    model_spec=m,
                    role=role_name,
                    persona_prompt=persona,
                    temperature=0.2 + (0.05 * (idx % 3)),
                    max_tokens=1024,
                )
            )
        return res

    combos: List[CombinatorialConfig] = []

    # =========================================================================
    # GROUPE A : Modèles Homogènes vs Rôles & Prompts (Combos 1 à 6)
    # =========================================================================
    combos.append(
        CombinatorialConfig(
            combo_id=1,
            name="Homogène Gemma-3 | Prompt Standard | Synthétiseur N1 | Agrégateur N1",
            category="Homogène Baseline",
            description="Configuration de référence homogène avec tous les nœuds exécutant Gemma 3 et prompts standards.",
            model_family_type="homogeneous",
            nodes=make_nodes([m_gemma, m_gemma, m_gemma, m_gemma, m_gemma], "standard"),
            synthesizer_index=0,
            aggregator_index=0,
            prompt_paradigm="standard",
            aggregation_strategy="simple_majority",
            expected_strengths=["Simplicité", "Faible variance", "Baseline de comparaison"],
        )
    )
    combos.append(
        CombinatorialConfig(
            combo_id=2,
            name="Homogène Gemma-3 | Prompt Socratique | Synthétiseur N2 (Théoricien) | Agrégateur N2",
            category="Homogène Dialectique",
            description="Modèles identiques mais régis par un protocole de maïeutique socratique centré sur le Théoricien.",
            model_family_type="homogeneous",
            nodes=make_nodes([m_gemma, m_gemma, m_gemma, m_gemma, m_gemma], "socratic"),
            synthesizer_index=1,
            aggregator_index=1,
            prompt_paradigm="socratic",
            aggregation_strategy="moa_blender",
            expected_strengths=["Décomposition logique", "Réduction des biais d'ancrage"],
        )
    )
    combos.append(
        CombinatorialConfig(
            combo_id=3,
            name="Homogène Gemma-3 | Prompt Adversarial | Synthétiseur N4 (Critique) | Agrégateur N4",
            category="Homogène Adversarial",
            description="Nœuds Gemma 3 sous posture de test de robustesse impitoyable piloté par l'auditeur critique.",
            model_family_type="homogeneous",
            nodes=make_nodes([m_gemma, m_gemma, m_gemma, m_gemma, m_gemma], "adversarial"),
            synthesizer_index=3,
            aggregator_index=3,
            prompt_paradigm="adversarial",
            aggregation_strategy="minority_sentinel",
            expected_strengths=["Détection des cas limites", "Falsification des fausses évidences"],
        )
    )
    combos.append(
        CombinatorialConfig(
            combo_id=4,
            name="Homogène Gemma-3 | Prompt Preuve Formelle | Synthétiseur N2 | Agrégateur N2",
            category="Homogène Formel",
            description="Orientation rigoureuse axée sur la modélisation mathématique et les théorèmes formels.",
            model_family_type="homogeneous",
            nodes=make_nodes([m_gemma, m_gemma, m_gemma, m_gemma, m_gemma], "formal_proof"),
            synthesizer_index=1,
            aggregator_index=1,
            prompt_paradigm="formal_proof",
            aggregation_strategy="nitzan_paroush",
            expected_strengths=["Rigueur mathématique", "Densité d'équations LaTeX"],
        )
    )
    combos.append(
        CombinatorialConfig(
            combo_id=5,
            name="Homogène Gemma-3 | Prompt Frugal | Synthétiseur N3 (Praticien) | Agrégateur N3",
            category="Homogène Frugal",
            description="Concision maximale orientée opérationnel et minimisation des tokens consommés.",
            model_family_type="homogeneous",
            nodes=make_nodes([m_gemma, m_gemma, m_gemma, m_gemma, m_gemma], "frugal"),
            synthesizer_index=2,
            aggregator_index=2,
            prompt_paradigm="frugal",
            aggregation_strategy="moa_blender",
            expected_strengths=["Vitesse d'exécution", "Faible consommation de tokens", "Pragmatisme"],
        )
    )
    combos.append(
        CombinatorialConfig(
            combo_id=6,
            name="Homogène Gemma-3 | Prompt Minority Sentinel | Synthétiseur N4 | Agrégateur N5 (UX)",
            category="Homogène Sentinelle",
            description="Protection algorithmique des opinions minoritaires au sein d'un essaim homogène.",
            model_family_type="homogeneous",
            nodes=make_nodes([m_gemma, m_gemma, m_gemma, m_gemma, m_gemma], "minority_sentinel"),
            synthesizer_index=3,
            aggregator_index=4,
            prompt_paradigm="minority_sentinel",
            aggregation_strategy="minority_sentinel",
            expected_strengths=["Détection du Popularity Trap", "Préservation de la nuance"],
        )
    )

    # =========================================================================
    # GROUPE B : Hétérogénéité Totale Cross-Family (Gemma, LLaMA, Mistral, Qwen, DeepSeek) (Combos 7 à 14)
    # =========================================================================
    hetero_models_std = [m_gemma, m_llama, m_mistral, m_qwen, m_deepseek]
    
    combos.append(
        CombinatorialConfig(
            combo_id=7,
            name="Cross-Family Hétérogène | Prompt Standard | Synthétiseur N1 (Gemma) | Agrégateur N1",
            category="Hétérogène Généraliste",
            description="5 familles de modèles distinctes sous prompt standard pour décorréler les erreurs de pré-entraînement.",
            model_family_type="cross_family",
            nodes=make_nodes(hetero_models_std, "standard"),
            synthesizer_index=0,
            aggregator_index=0,
            prompt_paradigm="standard",
            aggregation_strategy="moa_blender",
            expected_strengths=["Diversité de représentations", "Décorrélation des erreurs stochastiques"],
        )
    )
    combos.append(
        CombinatorialConfig(
            combo_id=8,
            name="Cross-Family Hétérogène | Prompt Socratique | Synthétiseur N2 (LLaMA) | Agrégateur N2",
            category="Hétérogène Dialectique",
            description="Modèles hétérogènes confrontés par méthode socratique sous l'arbitrage du formaliste LLaMA.",
            model_family_type="cross_family",
            nodes=make_nodes(hetero_models_std, "socratic"),
            synthesizer_index=1,
            aggregator_index=1,
            prompt_paradigm="socratic",
            aggregation_strategy="moa_blender",
            expected_strengths=["Complémentarité conceptuelle", "Résolution des paradoxes sémantiques"],
        )
    )
    combos.append(
        CombinatorialConfig(
            combo_id=9,
            name="Cross-Family Hétérogène | Prompt Adversarial | Synthétiseur N4 (Qwen) | Agrégateur N5 (DeepSeek)",
            category="Hétérogène Adversarial & Math",
            description="Mise à l'épreuve par Qwen et DeepSeek en position d'arbitres de sécurité et de rigueur.",
            model_family_type="cross_family",
            nodes=make_nodes(hetero_models_std, "adversarial"),
            synthesizer_index=3,
            aggregator_index=4,
            prompt_paradigm="adversarial",
            aggregation_strategy="minority_sentinel",
            expected_strengths=["Auto-correction émergente maximale", "Filtrage total des hallucinations"],
        )
    )
    combos.append(
        CombinatorialConfig(
            combo_id=10,
            name="Cross-Family Hétérogène | Prompt Preuve Formelle | Synthétiseur N5 (DeepSeek) | Agrégateur N2 (LLaMA)",
            category="Hétérogène Preuve Formelle",
            description="DeepSeek Math et LLaMA en charge de la synthèse formelle et de l'agrégation finale.",
            model_family_type="cross_family",
            nodes=make_nodes(hetero_models_std, "formal_proof"),
            synthesizer_index=4,
            aggregator_index=1,
            prompt_paradigm="formal_proof",
            aggregation_strategy="nitzan_paroush",
            expected_strengths=["Preuves mathématiques irréfutables", "Théorème de Condorcet optimisé"],
        )
    )
    combos.append(
        CombinatorialConfig(
            combo_id=11,
            name="Cross-Family Hétérogène | Prompt Frugal | Synthétiseur N3 (Mistral) | Agrégateur N3",
            category="Hétérogène Frugal",
            description="Mistral 7B en chef d'orchestre pour une synthèse concise et opérationnelle de l'essaim.",
            model_family_type="cross_family",
            nodes=make_nodes(hetero_models_std, "frugal"),
            synthesizer_index=2,
            aggregator_index=2,
            prompt_paradigm="frugal",
            aggregation_strategy="moa_blender",
            expected_strengths=["Ratio utilité/tokens optimal", "Clarté architecturale immédiate"],
        )
    )
    combos.append(
        CombinatorialConfig(
            combo_id=12,
            name="Cross-Family Hétérogène | Prompt Minority Sentinel | Synthétiseur N5 (DeepSeek) | Agrégateur N4 (Qwen)",
            category="Hétérogène Sentinelle Avancée",
            description="Architecture de pointe pour la protection des perspectives dissidentes à forte densité de preuve.",
            model_family_type="cross_family",
            nodes=make_nodes(hetero_models_std, "minority_sentinel"),
            synthesizer_index=4,
            aggregator_index=3,
            prompt_paradigm="minority_sentinel",
            aggregation_strategy="minority_sentinel",
            expected_strengths=["Résistance absolue au Popularity Trap", "Gouvernance épistémique irréprochable"],
        )
    )
    combos.append(
        CombinatorialConfig(
            combo_id=13,
            name="Cross-Family Inversée (DeepSeek N1 -> Gemma N5) | Prompt Socratique | Synthétiseur N1 | Agrégateur N1",
            category="Hétérogène Inversé",
            description="Inversion du positionnement des modèles : DeepSeek ouvre le bal et Gemma assure la synthèse UX.",
            model_family_type="cross_family",
            nodes=make_nodes([m_deepseek, m_qwen, m_mistral, m_llama, m_gemma], "socratic"),
            synthesizer_index=0,
            aggregator_index=4,
            prompt_paradigm="socratic",
            aggregation_strategy="moa_blender",
            expected_strengths=["Amorçage théorique fort", "Restitution utilisateur élégante"],
        )
    )
    combos.append(
        CombinatorialConfig(
            combo_id=14,
            name="Cross-Family Spécialisée Systèmes (Mistral N1 -> Qwen N5) | Prompt Formel | Synthétiseur N3 | Agrégateur N1",
            category="Hétérogène Systèmes",
            description="Centré sur le génie logiciel et la performance d'infrastructure distribuée.",
            model_family_type="cross_family",
            nodes=make_nodes([m_mistral, m_llama, m_gemma, m_deepseek, m_qwen], "formal_proof"),
            synthesizer_index=2,
            aggregator_index=0,
            prompt_paradigm="formal_proof",
            aggregation_strategy="nitzan_paroush",
            expected_strengths=["Scalabilité système", "Formalisme des protocoles de consensus"],
        )
    )

    # =========================================================================
    # GROUPE C : Architectures en Cascade Asymétrique & Tiered FrugalGPT (Combos 15 à 22)
    # =========================================================================
    # Nano models in Phase 1 (fast parallel proposers) -> MoE/Dense in Phase 2 & 4
    combos.append(
        CombinatorialConfig(
            combo_id=15,
            name="Cascade Frugale Tiered (Fast Nano 2B -> Expert MoE 26B) | Prompt Frugal | Synthétiseur MoE | Agrégateur MoE",
            category="Cascade FrugalGPT",
            description="Fast Path Nano en Phase 1 (faible latence) avec escalade vers MoE 26B pour la synthèse et l'agrégation.",
            model_family_type="tiered_asymmetric",
            nodes=make_nodes([m_nano_fast, m_nano_fast, m_nano_fast, m_critic_sentinel, m_gguf_moe], "frugal"),
            synthesizer_index=4,
            aggregator_index=4,
            prompt_paradigm="frugal",
            aggregation_strategy="moa_blender",
            expected_strengths=["Latence Phase 1 ultra-rapide", "Économie de 85% de VRAM", "Synthèse experte 26B"],
        )
    )
    combos.append(
        CombinatorialConfig(
            combo_id=16,
            name="Cascade Frugale Tiered | Prompt Socratique | Synthétiseur MoE | Agrégateur MoE",
            category="Cascade Socratique",
            description="Nano 2B proposers sous prompt socratique, arbitrés par MoE 26B.",
            model_family_type="tiered_asymmetric",
            nodes=make_nodes([m_nano_fast, m_nano_fast, m_nano_fast, m_critic_sentinel, m_gguf_moe], "socratic"),
            synthesizer_index=4,
            aggregator_index=4,
            prompt_paradigm="socratic",
            aggregation_strategy="moa_blender",
            expected_strengths=["Parallélisme rapide", "Pensée divergente maïeutique", "Haute densité de synthèse"],
        )
    )
    combos.append(
        CombinatorialConfig(
            combo_id=17,
            name="Cascade Tiered Mixte (2x Nano + 2x Gemma 3 + 1x MoE) | Prompt Standard | Synthétiseur Gemma 3 | Agrégateur MoE",
            category="Cascade Équilibrée",
            description="Gradation progressive de la puissance de calcul au fil des phases du pipeline.",
            model_family_type="tiered_asymmetric",
            nodes=make_nodes([m_nano_fast, m_nano_fast, m_gemma, m_gemma, m_gguf_moe], "standard"),
            synthesizer_index=2,
            aggregator_index=4,
            prompt_paradigm="standard",
            aggregation_strategy="moa_blender",
            expected_strengths=["Équilibre coût/performance", "Progression continue du raffinement"],
        )
    )
    combos.append(
        CombinatorialConfig(
            combo_id=18,
            name="Cascade Tiered Mixte | Prompt Preuve Formelle | Synthétiseur MoE | Agrégateur MoE",
            category="Cascade Formelle",
            description="Exploration initiale rapide suivie d'une formalisation mathématique rigoureuse par MoE 26B.",
            model_family_type="tiered_asymmetric",
            nodes=make_nodes([m_nano_fast, m_nano_fast, m_gemma, m_gemma, m_gguf_moe], "formal_proof"),
            synthesizer_index=4,
            aggregator_index=4,
            prompt_paradigm="formal_proof",
            aggregation_strategy="nitzan_paroush",
            expected_strengths=["Formalisme mathématique de pointe", "Temps total d'inférence modéré"],
        )
    )
    combos.append(
        CombinatorialConfig(
            combo_id=19,
            name="Cascade Inversée (MoE Proposers -> Nano Synthesizer) | Prompt Standard | Synthétiseur Nano | Agrégateur Nano",
            category="Cascade Inversée (Stress Test)",
            description="Test d'inversion pour valider l'impact du goulot d'étranglement de l'arbitre (Judge Bottleneck).",
            model_family_type="tiered_asymmetric",
            nodes=make_nodes([m_gguf_moe, m_gguf_moe, m_gemma, m_nano_fast, m_nano_fast], "standard"),
            synthesizer_index=3,
            aggregator_index=3,
            prompt_paradigm="standard",
            aggregation_strategy="simple_majority",
            expected_strengths=["Mise en évidence du Judge Bottleneck quand l'arbitre est moins capable"],
        )
    )
    combos.append(
        CombinatorialConfig(
            combo_id=20,
            name="Cascade Tiered avec Sentinelle Dédiée | Prompt Minority Sentinel | Synthétiseur Critic | Agrégateur MoE",
            category="Cascade Sentinelle",
            description="Diffusion-Critic dédié à la détection de biais et MoE 26B dédié à l'intégration finale.",
            model_family_type="tiered_asymmetric",
            nodes=make_nodes([m_nano_fast, m_gemma, m_gemma, m_critic_sentinel, m_gguf_moe], "minority_sentinel"),
            synthesizer_index=3,
            aggregator_index=4,
            prompt_paradigm="minority_sentinel",
            aggregation_strategy="minority_sentinel",
            expected_strengths=["Filtrage d'erreurs d'ordre supérieur", "Validation de contre-exemples"],
        )
    )
    combos.append(
        CombinatorialConfig(
            combo_id=21,
            name="Cascade Ultra-Rapide (3x Nano 2B + 2x Gemma 3) | Prompt Frugal | Synthétiseur Gemma 3 | Agrégateur Gemma 3",
            category="Cascade Edge / Mobile",
            description="Configuration ultra-légère pour machines à ressources contraintes (8GB RAM / Mobile MPS).",
            model_family_type="tiered_asymmetric",
            nodes=make_nodes([m_nano_fast, m_nano_fast, m_nano_fast, m_gemma, m_gemma], "frugal"),
            synthesizer_index=3,
            aggregator_index=4,
            prompt_paradigm="frugal",
            aggregation_strategy="moa_blender",
            expected_strengths=["Latence minimale (< 2s)", "Débit tokens/sec maximal (> 120 TPS)"],
        )
    )
    combos.append(
        CombinatorialConfig(
            combo_id=22,
            name="Cascade Deep Reasoning (2x LLaMA + 2x DeepSeek + 1x MoE) | Prompt Preuve Formelle | Synthétiseur DeepSeek | Agrégateur MoE",
            category="Cascade Haute Rigueur",
            description="Concentration maximale de puissance de raisonnement formel pour théorèmes complexes.",
            model_family_type="tiered_asymmetric",
            nodes=make_nodes([m_llama, m_llama, m_deepseek, m_deepseek, m_gguf_moe], "formal_proof"),
            synthesizer_index=2,
            aggregator_index=4,
            prompt_paradigm="formal_proof",
            aggregation_strategy="nitzan_paroush",
            expected_strengths=["Précision analytique extrême", "Convergence de Condorcet maximale (> 99%)"],
        )
    )

    # =========================================================================
    # GROUPE D : Hybrides Spécialisés, Diffusion & MoE All-Stars (Combos 23 à 30)
    # =========================================================================
    m_diff = "local:diffusion/diffusion_gemma"

    combos.append(
        CombinatorialConfig(
            combo_id=23,
            name="Diffusion-Gemma Hybride | Prompt Socratique | Synthétiseur Diffusion | Agrégateur MoE",
            category="Hybride Diffusion / Autoregressif",
            description="Couplage d'un modèle de diffusion discrète textuelle (non-autorégressif) avec des décodeurs autorégressifs.",
            model_family_type="diffusion_hybrid",
            nodes=make_nodes([m_diff, m_gemma, m_llama, m_diff, m_gguf_moe], "socratic"),
            synthesizer_index=3,
            aggregator_index=4,
            prompt_paradigm="socratic",
            aggregation_strategy="moa_blender",
            expected_strengths=["Rupture totale avec l'alignement autorégressif", "Entropie d'échantillonnage élevée"],
        )
    )
    combos.append(
        CombinatorialConfig(
            combo_id=24,
            name="Diffusion-Gemma Hybride | Prompt Adversarial | Synthétiseur Diffusion | Agrégateur DeepSeek",
            category="Hybride Diffusion / Adversarial",
            description="La diffusion génère des perspectives non conventionnelles soumises à la critique de DeepSeek.",
            model_family_type="diffusion_hybrid",
            nodes=make_nodes([m_diff, m_gemma, m_mistral, m_deepseek, m_gguf_moe], "adversarial"),
            synthesizer_index=0,
            aggregator_index=3,
            prompt_paradigm="adversarial",
            aggregation_strategy="minority_sentinel",
            expected_strengths=["Sortie des ornières conceptuelles", "Filtrage strict des anomalies de diffusion"],
        )
    )
    combos.append(
        CombinatorialConfig(
            combo_id=25,
            name="All-Star MoE & Dense 26B (Full MoE Roster) | Prompt Preuve Formelle | Synthétiseur MoE | Agrégateur MoE",
            category="All-Star MoE Lourd",
            description="Tous les nœuds instancient le modèle expert MoE 26B sous prompt formel.",
            model_family_type="specialized_moe",
            nodes=make_nodes([m_gguf_moe, m_gguf_moe, m_gguf_moe, m_gguf_moe, m_gguf_moe], "formal_proof"),
            synthesizer_index=0,
            aggregator_index=0,
            prompt_paradigm="formal_proof",
            aggregation_strategy="nitzan_paroush",
            expected_strengths=["Qualité brute par agent maximale", "Grande richesse argumentative"],
        )
    )
    combos.append(
        CombinatorialConfig(
            combo_id=26,
            name="All-Star MoE & Dense 26B | Prompt Minority Sentinel | Synthétiseur MoE | Agrégateur MoE",
            category="All-Star MoE Sentinelle",
            description="MoE 26B allié au protocole Minority Sentinel pour maximiser la sécurité et la nuance.",
            model_family_type="specialized_moe",
            nodes=make_nodes([m_gguf_moe, m_gguf_moe, m_gguf_moe, m_gguf_moe, m_gguf_moe], "minority_sentinel"),
            synthesizer_index=3,
            aggregator_index=4,
            prompt_paradigm="minority_sentinel",
            aggregation_strategy="minority_sentinel",
            expected_strengths=["Protection maximale contre l'alignement uniforme"],
        )
    )
    combos.append(
        CombinatorialConfig(
            combo_id=27,
            name="Pentagone des Rôles Orthogonaux | Prompt Spécialisé par Rôle | Synthétiseur N2 (Théoricien) | Agrégateur N4 (Sentinelle)",
            category="Pentagone Orthogonal",
            description="Chaque nœud possède un rôle strictly orthogonal (Architecte, Théoricien, Praticien, Sentinelle, UX) avec modèles croisés.",
            model_family_type="cross_family",
            nodes=make_nodes([m_mistral, m_deepseek, m_nano_fast, m_llama, m_ux_synthesizer], "socratic"),
            synthesizer_index=1,
            aggregator_index=3,
            prompt_paradigm="socratic",
            aggregation_strategy="moa_blender",
            expected_strengths=["Couverture 360° du domaine", "Complémentarité parfaite des responsabilités"],
        )
    )
    combos.append(
        CombinatorialConfig(
            combo_id=28,
            name="Pentagone Orthogonal avec Vote Nitzan-Paroush Pondéré | Prompt Formel | Synthétiseur N1 | Agrégateur N2",
            category="Pentagone Nitzan-Paroush",
            description="Application stricte de la règle optimale de Nitzan-Paroush pour pondérer les 5 rôles orthogonaux.",
            model_family_type="cross_family",
            nodes=make_nodes([m_mistral, m_deepseek, m_gemma, m_llama, m_gguf_moe], "formal_proof"),
            synthesizer_index=0,
            aggregator_index=1,
            prompt_paradigm="formal_proof",
            aggregation_strategy="nitzan_paroush",
            expected_strengths=["Optimalité statistique de la décision collective"],
        )
    )
    combos.append(
        CombinatorialConfig(
            combo_id=29,
            name="Architecture Championne Candidate A : Tiered Hetero-Socratic MoA (Nano+Mistral+LLaMA -> DeepSeek -> MoE 26B)",
            category="Championne Candidate A",
            description="Phase 1 rapide et diversifiée (Nano, Mistral, LLaMA), Phase 2 synthèse formelle (DeepSeek), Phase 4 agrégation d'excellence (MoE 26B).",
            model_family_type="tiered_asymmetric",
            nodes=make_nodes([m_nano_fast, m_mistral, m_llama, m_deepseek, m_gguf_moe], "socratic"),
            synthesizer_index=3,  # DeepSeek
            aggregator_index=4,   # MoE 26B
            prompt_paradigm="socratic",
            aggregation_strategy="moa_blender",
            expected_strengths=["Front de Pareto idéal : Latence maîtrisée, diversité maximale, arbitrage de génie"],
        )
    )
    combos.append(
        CombinatorialConfig(
            combo_id=30,
            name="Architecture Championne Candidate B : Full-Spectrum Epistemic Fortress (Hetero + Minority Sentinel + Nitzan-Paroush + MoE)",
            category="Championne Candidate B",
            description="Le summum de l'ingénierie collective : 5 familles hétérogènes, dialectique socratique, protection Sentinelle et agrégation MoE 26B.",
            model_family_type="cross_family",
            nodes=make_nodes([m_mistral, m_deepseek, m_llama, m_qwen, m_gguf_moe], "minority_sentinel"),
            synthesizer_index=1,  # DeepSeek Math
            aggregator_index=4,   # MoE 26B
            prompt_paradigm="minority_sentinel",
            aggregation_strategy="minority_sentinel",
            expected_strengths=["Score de qualité maximal théorique et empirique", "Zéro hallucination", "Résilience absolue"],
        )
    )

    return combos
