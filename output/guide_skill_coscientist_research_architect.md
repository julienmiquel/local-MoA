# 🧭 Guide & Spécifications du Skill : `coscientist-research-architect`
## *Conception Formelle de Recherches IA & Configuration de Tournois IdeaForge à Haute Nouveauté (Elo > 2000)*

> **Date de Publication** : 2026-09-26  
> **Auteur** : Antigravity Local LLM Research  
> **Catégorie** : 🚀 Co-Scientist & Systèmes Hybrides  
> **Emplacement du Skill** : [`skills/coscientist-research-architect/`](file:///Users/julienmiquel/PRIVATE/local-llm/skills/coscientist-research-architect/)  
> **Sources & Connaissances Archivées** : [`local_llm_adk/research-docs/`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/research-docs) (Sessions `8668682542785660925`, `6503394751058187982`, `349502077686038259`)

---

## 🎯 1. Mission & Justification du Skill

L'agent **Co-Scientist** (moteur *IdeaForge* de Google Research) orchestre des tournois génétiques et dialectiques explorant plus de 1 000 idées par session, arbitrées par des jurys d'agents LLM selon un classement Elo.

L'analyse des archives du projet démontre qu'une question formulée de manière conventionnelle (*« quels sont les meilleurs modèles ? »*) échoue systématiquement à dépasser 1 400 Elo et produit des architectures incrémentales. Pour débloquer des scores Elo de classe mondiale (**> 2 000**) et faire émerger des topologies de rupture (comme `DGEI` à **2 055.2 Elo** ou `ALBS` à **2 044.8 Elo**), la recherche doit être codée sous forme d'un **trilemme dialectique irréconciliable sans saut de paradigme**.

Ce skill fournit au dépôt l'infrastructure complète pour auditer, concevoir et exporter des configurations de recherche irréprochables pour Co-Scientist.

---

## 🏗️ 2. Structure et Composants du Skill

```text
skills/coscientist-research-architect/
├── SKILL.md                                  # Guide de référence méthodologique complet
├── scripts/
│   └── validate_and_format_query.py          # Script d'audit pre-flight (Score / 100)
├── templates/
│   └── tournament_config_template.json       # Gabarit officiel JSON pour IdeaForge
└── examples/
    └── slm_swarm_tournament_config.json      # Exemple validé à 100/100 (Orchestration SLMs)
```

---

## 💎 3. Les 8 Règles d'Or Validées par le Validateur Automatique

Le script d'audit [`validate_and_format_query.py`](file:///Users/julienmiquel/PRIVATE/local-llm/skills/coscientist-research-architect/scripts/validate_and_format_query.py) évalue chaque proposition selon la grille suivante :

1. **Titre Perforant & Explicite (10 pts)** : Structure `[Adjectif de Rupture] [Domaine] : [Propriété Émergente] via [Pattern 1] and [Pattern 2]`.
2. **Décomposition en Trilemme Dialectique (20 pts)** : Énonciation explicite de 3 tensions contradictoires numérotées (1, 2, 3).
3. **Clause d'Anti-Nouveauté Formelle (15 pts)** : Énumération stricte des contre-exemples rejetés (`Examples of not truly novel ideas`).
4. **Attributs Multi-Paradigmes (15 pts)** : Extraction obligatoire de `Pattern 1`, `Pattern 2` et d'un score de `Synergy` (1 à 5).
5. **Ancrage Matériel Frugal (15 pts)** : Contraintes d'exécution réelles (Apple Silicon Metal MPS, RAM unifiée, débit TPS).
6. **Maintien de Vérité & Révision Non-Monotone (10 pts)** : Invalidation de prémisses sans crash ni régénération totale (troncature $O(1)$).
7. **Formalisme Algorithmique (10 pts)** : Automate à états finis, cycle de vie et complexité asymptotique.
8. **Nom & Acronyme Imposés (5 pts)** : Consigne exigeant un nom distinctif pour l'architecture.

---

## ⚡ 4. Exemple d'Exécution du Validateur Pre-Flight

```bash
.venv/bin/python skills/coscientist-research-architect/scripts/validate_and_format_query.py \
  --file skills/coscientist-research-architect/examples/slm_swarm_tournament_config.json
```

**Résultat obtenu :**
```text
================================================================================
🔬 AUDIT PRE-FLIGHT DE CONFIGURATION CO-SCIENTIST (IDEAFORGE)
   Fichier Source : skills/coscientist-research-architect/examples/slm_swarm_tournament_config.json
   Titre Proposé  : Synergistic Micro-Model Orchestration: Provable Super-Additive In...
================================================================================
✅ PASS [10/10 pts] 1. Titre Perforant & Explicite
✅ PASS [20/20 pts] 2. Décomposition en Trilemme Dialectique
✅ PASS [15/15 pts] 3. Clause d'Anti-Nouveauté Formelle
✅ PASS [15/15 pts] 4. Attributs Multi-Paradigmes (Pattern 1, Pattern 2, Synergy)
✅ PASS [15/15 pts] 5. Ancrage Matériel Frugal (Edge / Local Silicon)
✅ PASS [10/10 pts] 6. Maintien de Vérité & Révision Non-Monotone
✅ PASS [10/10 pts] 7. Formalisme Algorithmique & Garanties Asymptotiques
✅ PASS [ 5/ 5 pts] 8. Consigne d'Attribution de Nom & Acronyme
--------------------------------------------------------------------------------
🎯 SCORE DE CONFORMITÉ CO-SCIENTIST : 100 / 100
🏆 EXCELLENT : La configuration est prête pour soumission avec fort potentiel Elo (> 2 000).
================================================================================
```

---

## 🚀 5. Bénéfices Immédiats pour le Dépôt

1. **Industrialisation de la R&D** : Permet à n'importe quel agent ou chercheur du projet de formuler des tournois de recherche respectant la charte scientifique de Google Co-Scientist.
2. **Gain de Temps & Réduction des Échecs** : Élimine les sessions de recherche stériles dues à des prompts imprécis ou pénalisés par les jurys LLM.
3. **Pont avec les Développements Locaux** : Assure que chaque architecture conçue par Co-Scientist soit directement compatible avec les contraintes d'inférence locale sous Google ADK et Apple Silicon Metal MPS.
