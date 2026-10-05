# Baseline d'architecture MoA fondée uniquement sur les tests propres (sans injection de réponses)

**Date**: 2026-09-27

> **Objet** : recenser les mesures obtenues **sans fuite de réponse** et avec une méthodologie acceptable, puis en déduire une **architecture de référence** sur laquelle bâtir les prochaines itérations MoA.
> **Sources** : runs du harnais `output/moa_runs/ref1…ref4`, audit [rapport_audit_fuites_reponses_2026-09-26.md](rapport_audit_fuites_reponses_2026-09-26.md), audit de 35 rapports historiques (2 auditeurs indépendants, lecture seule), [2026-09-27_comparatif_etape1_ref3_vs_etape2_ref4_808.md](2026-09-27_comparatif_etape1_ref3_vs_etape2_ref4_808.md), [2026-09-27_analyse_exhaustive_techniques_moa_rapide_apple_silicon.md](2026-09-27_analyse_exhaustive_techniques_moa_rapide_apple_silicon.md).
> **Chiffres ref1** : run en cours (310/808 items jugés au 2026-09-27 16:45, sous-ensembles `helpful_base` + `koala` d'abord) → toute comparaison avec ref1 est **appariée sur les items communs** et devra être mise à jour à la fin du run.

---

## 0. Résumé exécutif

1. **Aucun des 35 rapports historiques audités n'est « PROPRE »** pour une comparaison de qualité MoA vs mono-modèle. Les seules mesures de qualité exploitables sont les **4 runs de référence du harnais** (juge `gemini-3.8-flash` t=0 rubrique ref2, ITT, seul l'énoncé atteint le système testé).
2. Sur s808, **aucune architecture MoA ne bat le mono qwen2.5:3b sur le composite** (ref3 −18,4 ; ref4 −20,1 → REJECT). ref3 gagne en qualité (+7,7 [5,6 ; 9,8]), mais ce gain est **gonflé par l'exposition** : +5,8 [2,9 ; 8,8] seulement sur les items jamais vus pendant la mise au point.
3. **ref3 est dominé par le mono 27B en qualité** (−14,6 [−17,8 ; −11,5] sur 310 items communs) : le routage vers des personas spécialisées **détruit** de la qualité (−19 à −30 points sur les routes SYSTEM_ARCHITECTURE, POLICY, FAST_FACTUAL).
4. **Découverte clé** : la route générique de ref3 (Qwen3.8-27B + consigne « 250 à 400 mots ») **conserve la qualité du 27B mono** (ΔQ −1,0 [−4,3 ; 2,1], n=135) **en réduisant la latence de 42 %** (76 s → 44 s) et le volume de 40 %.
5. **Baseline recommandée** :
   - **contrôles mono obligatoires** : B0 = qwen2.5:3b (composite à battre), B1 = Qwen3.8-27B (plafond de qualité) ;
   - **référence MoA mesurée** : ref3, à battre et non à étendre ;
   - **architecture de départ « v0 »** : *27B générique concis* (la route générique de ref3 appliquée à tous les items, sans routeur, sans persona, sans fast-path, sans grounding web).
6. v0 ne bat pas encore B0 sur le composite : il faut **×1,6 d'accélération** en moyenne (de ×1,2 sur `helpful_base`/`koala` à ×2,2 sur la 2ᵉ moitié d'Alpaca). Les leviers à tester dans l'ordre : décodage spéculatif, étage fort plus rapide (35B-A3B MoE), puis cascade 3B → v0 et Self-MoA, **chacun comparé à v0**.

---

## 1. Périmètre et définition de « propre »

Une mesure est dite **PROPRE** si elle remplit **toutes** les conditions :

| # | Critère | Pourquoi |
|---|---|---|
| P1 | Le système testé ne reçoit **que l'énoncé** (ni `required_facts`, ni `expected_*`, ni référence Alpaca, ni gold DeepSWE) | F2/F3 de l'audit |
| P2 | Le code de l'architecture au moment du run ne contient **aucune réponse codée en dur** ni branche calée sur un prompt de benchmark (`leak_scan` 0 CRITICAL) | F1/F4/F5 |
| P3 | Juge LLM unique, **replis exclus** (pas de score constant 80/90/95), ITT pour les échecs du candidat | F8/F9 |
| P4 | **Baseline mono-modèle** mesurée sur les mêmes items avec le même juge | sinon aucun gain n'est attribuable au MoA |
| P5 | Items majoritairement AlpacaEval (pas seulement les 8 canoniques, n=1, sur lesquels le routage a été calé) | surapprentissage |

Les runs du harnais **ref2, ref3 et ref4** satisfont P1–P5 :
- ref3 a démarré le 2026-09-26 à 18:24:31, **après** la dernière modification de `google_adk_supreme_moa.py` (18:22:17).
- ref4 a démarré le 2026-09-27 à 03:14:54, après la dernière modification de son module (18:22:57).
- `leak_scan` actuel :
  - `topo_supreme_omega_m100_system3_v5` : 0 constat ;
  - `google_adk_supreme` : 0 CRITICAL/HIGH ; deux MEDIUM résiduels (mot-clé « dispensation » dans le routeur, auto-scores codés en dur 95/94,17/92,17), sans effet sur le score du harnais.
- ref1 (mono 27B) satisfait P1–P5 ; il est seulement incomplet.

> [!WARNING]
> **Réserve de traçabilité.** Le commit HEAD `621ee07` contient encore les réponses ISS/géostationnaire. ref3 et ref4 ont tourné sur l'arbre de travail remédié, non commité. Tant que la remédiation n'est pas commitée, la reproductibilité de ces runs repose sur l'état local du dépôt.

> [!NOTE]
> Les runs `google_adk_supreme` antérieurs à la modification de 18:22 (`moa_qwen38_supreme_200_acc`, `…_808prompts`, smoke tests) sont **diagnostiques uniquement**.

---

## 2. Inventaire des mesures propres (harnais, juge gemini-3.8-flash t0 ref2)

### 2.1 Résultats globaux s808

| Run | Système | n | Qualité ITT | Latence moy. | Composite | ΔQ vs B0 [IC95] | Décision (composite) |
|---|---|---|---|---|---|---|---|
| [ref2](moa_runs/ref2_mono_qwen25_3b_808/) | **B0** mono qwen2.5:3b | 807 | 65,35 | 6,9 s | **54,08** | — | — |
| [ref3](moa_runs/ref3_topo_google_adk_supreme_qwen38_moa_808/) | routeur 3B + agents 27B + fast-path 3B | 808 | 73,05 | 39,4 s | 35,64 | +7,71 [5,60 ; 9,84] | −18,41 → **REJECT** |
| [ref4](moa_runs/ref4_topo_supreme_omega_m100_system3_v5_808/) | System-3 M100 v5 | 808 | 55,27 | 22,5 s | 33,99 | −10,07 [−12,19 ; −7,96] | **REJECT** |
| [ref1](moa_runs/ref1_mono_qwen38_27b_808/) | **B1** mono Qwen3.8-27B (en cours) | 310 | voir §2.2 | ≈ 72 s | ≈ 15 | — | — |

Composite = Q − 0,02·mots − 0,80·latence(s) (`moa_lab.composite`).

### 2.2 Comparaison appariée sur les 310 items communs aux 4 runs

| Système | Q | Composite | Latence | Mots |
|---|---|---|---|---|
| B1 mono 27B | **82,9** | 14,7 | 71,6 s | 548 |
| B0 mono 3B | 58,1 | **46,1** | 7,2 s | 314 |
| ref3 | 68,4 | 30,5 | 39,6 s | 311 |
| ref4 | 49,4 | 26,8 | 23,8 s | 180 |

- ΔQ B1 − B0 = **+24,8** [22,2 ; 27,5].
- ΔQ B1 − ref3 = **+14,6** [11,5 ; 17,8].
- ΔQ B1 − ref4 = +33,5 [31,0 ; 36,0].

> [!IMPORTANT]
> ref3 est **strictement dominé** : moins bon que B1 en qualité, moins bon que B0 en composite. Le MoA « routeur + spécialistes » détruit de la qualité par rapport à son propre modèle fort.

### 2.3 Contrôle de contamination par exposition (ref3 et ref4 vs B0, s808)

s408 (= alpaca[:400] + canoniques) a servi pendant des semaines à la mise au point. Les items « frais » sont alpaca 400–799, hors strat50/strat100 (n=330).

| Sous-ensemble | ΔQ ref3 vs B0 [IC95] | ΔQ ref4 vs B0 |
|---|---|---|
| Items vus (s408) | +8,9 [5,9 ; 12,1] | ≈ −10 |
| **Items frais** (n=330) | **+5,8 [2,9 ; 8,8]** | ≈ −11,7 |
| dev (partition scellée) | +8,6 | ≈ −10 |
| holdout | +5,3 [1,3 ; 9,5] | ≈ −11 |
| frais ∩ holdout (n=107) | +6,2 [1,1 ; 11,4] | — |
| Canoniques (n=8) | +14,8 (IC traverse 0) | — |

**Lecture.** Le gain de ref3 est environ 1,5 fois plus grand sur les items vus pendant la mise au point. Le gain réel est de l'ordre de **+5 à +6 points de qualité**, pour 5,7 fois plus de latence. Le mono 3B obtient d'ailleurs 72,2 sur les items frais contre 60,7 sur les items vus : la 2ᵉ moitié d'Alpaca est plus facile pour lui.

---

## 3. Rapports historiques : ce qui est utilisable

Deux audits indépendants ont couvert 35 rapports non bannis. **Verdict : aucun n'est PROPRE pour « MoA vs mono » en qualité.**

| Famille de rapports | Problème principal | Verdict | Utilisable pour |
|---|---|---|---|
| 100 / 104 / 108 architectures, comparatifs fusionnés | runners fusionnés passant `required_facts` | CONTAMINÉ | rien |
| Rapports « 808 » (supreme, top3, cosci_11/12, cosci2, v1 niveaux de réflexion) | qualité mesurée sur 6 canoniques seulement (n=1, routage F4/F5, références écrites à la main, juge t=1,0 avec repli 80) ; les 800 items Alpaca ne mesurent que la latence | SANS INJECTION MAIS BIAISÉ | latence seulement |
| cosci_11 « 95,50 », Omni01 « 79,13 », supreme « 67,5 », encadrés proposers / vrais_benchmarks / code_anti_refus / rapide_top5 | chiffres absents des JSON ou codés en dur | FABRIQUÉ | **ne jamais citer** |
| 30 combinatoires, rag_moa, dashboard | résultats simulés | SIMULÉ | **ne jamais citer** |
| top3_200 | CoT2 noté 76,6 sur des réponses vides | CONTAMINÉ (juge) | rien |
| Juge local double | DeepSeek en repli sur 100 % des items ; gemma3n s'auto-juge sur 350 caractères | BIAISÉ | rien |
| Nombre optimal de proposers, homogène vs hétérogène | qualité non valide | BIAISÉ | latence : **+3 à +4,5 s par proposer nano séquentiel** |

**Éléments historiques réellement exploitables (avec réserves) :**
- **Débits `llama-bench` (M4 Pro)** : 0,5B ≈ 290 t/s, 1B ≈ 166, 1,7B ≈ 117, 3B ≈ 99, **27B ≈ 12 t/s**, **35B-A3B (MoE) ≈ 41,5 t/s**. Ollama est 3–25 % plus lent et consomme 21–49 % de RAM en plus.
- **Recalcul apparié récupéré** (juge gemma, 45 items Alpaca), MoA hybrides vs Gemma3n seul :
  - Hyb01 +0,3 (erreur-type 3,4), Hyb04 −1,7, Hyb09 −1,2, CoT2 −4,7 ;
  - → **aucun gain d'un MoA sur son propre agrégateur**. Réserve : biais d'auto-préférence du juge.
- **Supreme vs qwen3.8 seul** (même juge 3.6, 4 items) : 74,25 vs 95,75. C'est un indice, cohérent avec §2.2, que le MoA est en dessous de son agrégateur.
- **Mono Qwen3.8-27B** : 91,74 sur 50 items et 94,53 sur 66 (juge gemini-3.6-flash t=1 avec référence) ; **Qwen3.6-35B-A3B** : 68,62 (74,6 hors 4 timeouts). **Juge différent : non comparable aux scores du harnais.**
- **Corpus de réponses réutilisables**, à re-juger avec le juge du harnais pour ajouter des points de comparaison à coût nul en GPU : Gemini 3.1 Pro / 3.7 Flash (808 réponses chacun, `benchmark_mono_gemini_*_808_results.json`), sorties standalone-200 des petits modèles, Adv28/29.

---

## 4. Analyse par route de ref3 : d'où vient (et où se perd) la qualité

Le routeur de ref3 (qwen2.5:3b, ≈ 0,2 s) envoie chaque item vers un seul agent :
- en pratique **1 proposer, réflexion NONE** ;
- le JTMS et le blackboard sont décoratifs ;
- 348 appels sur 356 font un seul appel LLM sur la route générique.

Répartition sur s808 :

| Route | Items |
|---|---|
| DEEP_COMPLEX_SYNTHESIS | 356 |
| SYSTEM_ARCHITECTURE | 210 |
| POLICY_RECONCILIATION | 84 |
| FAST_FACTUAL | 76 |
| CODE_AST_INVARIANT | 60 |
| NON_MONOTONIC_LOGIC | 22 |

### 4.1 Items communs avec ref1 (n=310)

| Route (modèle) | n | Q B1 27B | Q ref3 | Q B0 3B | ΔQ ref3 − B1 [IC95] | Latence B1 → ref3 | Composite B0 / ref3 |
|---|---|---|---|---|---|---|---|
| **Générique (27B, 250–400 mots)** | 135 | 83,3 | **82,2** | 57,8 | **−1,0 [−4,3 ; 2,1]** | 76,3 s → **44,2 s** | 44,7 / 39,6 |
| SYSTEM_ARCHITECTURE (27B persona) | 84 | 86,1 | 62,4 | 59,8 | −23,7 [−29,2 ; −18,6] | 77,9 → 58,2 s | 46,4 / 7,8 |
| POLICY (27B persona) | 32 | 81,3 | 51,0 | 60,7 | −30,3 [−42,3 ; −18,8] | 74,1 → 28,1 s | 49,3 / 24,1 |
| FAST_FACTUAL (3B, 350 tokens max) | 47 | 78,1 | 58,9 | 53,2 | −19,3 [−27,9 ; −10,9] | 49,6 → 1,6 s | 45,8 / **56,2** |
| NON_MONOTONIC (27B persona) | 6 | 93,7 | 39,5 | 81,7 | −54,2 | — | — |
| CODE_AST (27B persona) | 6 | 66,3 | 36,3 | 44,7 | −30,0 | — | — |

### 4.2 Enseignements

1. **Les personas spécialisées détruisent la qualité.** Les prompts métier (architecture système, réconciliation de politiques, logique non monotone) déforment la réponse à des questions générales d'Alpaca qui ont été mal routées. Le routeur par catégorie est **net négatif**.
2. **La consigne de longueur est gratuite en qualité.** Sur la route générique, le 27B guidé (« Be thorough yet concise. Aim for 250 to 400 words », `max_tokens` 600, pénalités presence/frequency 0,3, t=0) produit 366 mots au lieu de 603, pour une **latence −42 %** et une qualité statistiquement identique au 27B mono (`max_tokens` 1500, t=0,2, sans consigne).
   - Code : `PROMPTS["DEEP_COMPLEX_SYNTHESIS"]` et `MAX_TOKENS_MAP` dans [google_adk_supreme_moa.py](../local_llm_adk/architectures/google_adk_supreme_moa.py) (lignes ≈ 790–808) ; options Ollama lignes ≈ 451–456.
3. **La concision profite aussi au 3B.** Sur FAST_FACTUAL, le 3B limité à 350 tokens (73 mots) obtient un composite de 56,2, contre 45,8 pour le 3B mono verbeux (314 mots). Q est même légèrement supérieur (58,9 vs 53,2 ; n=47, non testé statistiquement). **La baseline B0 elle-même est donc probablement améliorable par une simple consigne de concision.** Il faut en tenir compte avant de conclure qu'un MoA « bat » B0.
4. **Le grounding web n'explique pas le résultat.** La route générique appelle Wikipedia/DuckDuckGo sur 11,5 % des items, ce qui n'est pas « zéro cloud ». Mais la qualité est identique sans grounding : ΔQ vs B1 −1,1 [−4,6 ; 2,2] sur les 121 items non ancrés, et Q = 84,3 sur les 311 items non ancrés des 808. v0 le supprime pour rester 100 % local et éviter tout risque de récupérer en ligne une réponse de référence.
5. **Sélection par le routeur.** Les items envoyés sur la route générique ne sont pas tirés au hasard. Ils ne sont cependant pas plus faciles pour le 3B : Q B0 = 57,8 sur la route contre 58,1 sur l'ensemble. Le biais de sélection semble faible, mais seul un run v0 sur tous les items le confirmera.

### 4.3 Route générique sur les 808 items (n=356) et accélération nécessaire

| Sous-ensemble | n | Q B0 | Composite B0 | Q v0 (≈ ref3 générique) | Composite v0 | Latence v0 | **Accélération requise pour égaler B0** |
|---|---|---|---|---|---|---|---|
| Route générique, tout s808 | 356 | 67,0 | 54,7 | 83,7 | 41,7 | 43,7 s | **×1,6** |
| sans grounding | 311 | 67,1 | 54,7 | 84,3 | 44,3 | 41,2 s | ×1,5 |
| alpaca < 400 (items vus) | 178 | 60,7 | 47,6 | 82,9 | 39,9 | 44,6 s | ×1,3 |
| alpaca ≥ 400 (items plus frais) | 176 | 73,5 | 62,2 | 84,4 | 43,9 | 42,1 s | **×2,2** |
| items communs ref1 (helpful_base + koala) | 135 | 57,8 | 44,7 | 82,2 | 39,6 | 44,2 s | ×1,2 |

Accélération requise : C(s) = Q − 0,02·mots − 0,8·L/s ≥ C(B0), en supposant que la qualité est inchangée.

**Lecture.** Le calcul fait dans la session précédente (« ×1,2 suffit ») ne valait que pour les 135 premiers items. Sur l'ensemble de la route, il faut environ **×1,6**, et jusqu'à ×2,2 sur les items où le 3B est bon. Le décodage spéculatif seul (typiquement ×1,3–×2 sur Apple Silicon, **non mesuré ici**) est donc **nécessaire mais probablement pas suffisant**. Il faut le combiner avec un étage fort plus rapide ou une cascade.

---

## 5. Baseline recommandée

### 5.1 Contrôles mono (à inclure dans toute comparaison)

| Id | Système | Rôle | Statut |
|---|---|---|---|
| **B0** | qwen2.5:3b mono (`--model qwen2.5:3b`, `max_tokens` 1500) | composite à battre (54,08 sur s808) | mesuré (ref2) |
| **B0c** | qwen2.5:3b mono + consigne de concision | contrôle anti-illusion : un MoA doit battre B0c, pas seulement B0 | **à mesurer** |
| **B1** | Qwen3.8-27B mono | plafond de qualité (≈ 83) | en cours (ref1) |

### 5.2 Référence MoA mesurée

**ref3** (`topo_google_adk_supreme_qwen38_moa`). C'est la seule architecture MoA mesurée proprement avec un gain de qualité (+5,8 sur les items frais). Elle est dominée sur les deux axes : c'est **une référence à battre**, pas une base à étendre.

### 5.3 Architecture de départ « v0 » : *27B générique concis*

| Paramètre | Valeur (reprise à l'identique de la route générique de ref3) |
|---|---|
| Modèle | `qwen3.8:27b-q4_K_M` (llama-server Metal, port 8088) |
| Routeur | **aucun** |
| Personas / fast-path | **aucun** |
| Prompt système | « expert communicator… Be thorough yet concise. Aim for 250 to 400 words… conclude cleanly » |
| `max_tokens` | 600 |
| Échantillonnage | t=0, repeat 1,1, presence 0,3, frequency 0,3 |
| Grounding web / outils | **désactivés** (100 % local) |
| Mesure attendue (extrapolée de la route générique) | Q ≈ 83–84, latence ≈ 42–44 s, composite ≈ 42–44 |

Deux points de vigilance :
- La 3ᵉ consigne du prompt générique (« lister les constantes physiques, formule, étapes numériques ») a été inspirée des canoniques ISS. Elle reste générique (le `leak_scan` passe), mais une variante **v0-neutre**, sans cette consigne, est à tester comme ablation.
- v0 n'est pas un MoA : c'est **l'étage fort** sur lequel les incréments MoA devront prouver leur valeur ajoutée. C'est cohérent avec le seul résultat historique récupéré : aucun MoA ne bat son agrégateur.

### 5.4 Incréments à évaluer contre v0 (par ordre d'impact attendu)

| # | Hypothèse | Cible | Statut |
|---|---|---|---|
| H1 | **v0 + décodage spéculatif** (brouillon Qwen de petite taille, même tokenizer, `llama-server --model-draft`) | ≥ ×1,6 à qualité égale | à démontrer ; compatibilité du tokenizer du brouillon à vérifier |
| H2 | **Étage fort plus rapide** : Qwen3.6-35B-A3B MoE (≈ 41,5 t/s, soit ×3,5 le 27B) ou un modèle 7–8B avec la même consigne concise | composite > B0c si Q ≥ ≈ 75 | à démontrer ; seuls les scores historiques 35B (juge différent) existent |
| H3 | **Cascade 3B concis → v0** avec un signal de confiance (auto-évaluation, entropie, désaccord entre 2 échantillons) | capter l'oracle (composite 49–57 selon l'accélération) | à démontrer ; un vrai routeur capte bien moins que l'oracle |
| H4 | **Self-MoA** (N échantillons de l'étage fort en parallèle `-np`, puis synthèse) | ΔQ > σ à latence ≤ +30 % | à démontrer ; coûteux avec un 27B à 12 t/s |
| H5 | Concision plus agressive (150–250 mots) | −25 % de latence à Q égal | à démontrer ; risque d'être pénalisé sur les tâches longues |
| H6 | **Personas dynamiques des proposeurs** (`H-20260927-01`, `topo_dynamic_persona_moa`) : 3B génère 2 experts adaptés à l'énoncé + 1 neutre → agrégateur 3B ; contrôles à calcul égal : 3 neutres (Self-MoA), personas statiques, mono 3B concis (B0c) | ΔQ > σ vs 3 neutres sur dev92 | en file (`work/persona_h20260927_queue.py`, après la file A/A) |

---

## 6. Plan expérimental (ordre d'exécution, conforme aux gates G1–G4)

1. **σ_noise** : file A/A déjà planifiée (`work/aa_sigma_noise_queue.py`, 3 runs `aa_mono3b_dev92_*`, démarrage prévu le 2026-09-28 vers 09:30, quand le GPU sera libre).
2. **Implémenter v0** comme une architecture pilotée par config (skill `moa-architecture-builder`), `variant` = `v0` / `v0_neutral`. Puis `preflight.py --arch` (inclut `leak_scan` : 0 CRITICAL exigé). Alternative : ajouter une option `--system-prompt` au mode `--model` de `moa_bench.py`, qui ne supporte aujourd'hui que `--max-tokens` et `--temperature`.
3. **Criblage dev92** : v0, v0-neutre et B0c (3 runs, ≈ 1 h 15 pour v0 au rythme de 44 s/item). Comparer via `compare_runs.py --noise …`.
4. **H1** (spéculatif) puis **H2** (35B-A3B concis) sur dev92, avec v0 comme baseline.
5. Pour le meilleur candidat : `perturbation_probe.py --arch <tag> --with-originals` (G4), puis **une seule** confirmation holdout (`--hypothesis H-… --confirm-holdout`, G3).
6. Mettre à jour ce rapport quand ref1 sera terminé (B1 sur les items frais) et quand la file A/A aura produit σ_noise.

---

## 7. Réserves

- **ref1 partiel** : 310/808 items, uniquement `helpful_base` et `koala`. La 2ᵉ moitié d'Alpaca est plus favorable au 3B (§4.3) et pourrait réduire l'avantage de qualité du 27B.
- **v0 n'a pas encore été mesuré en tant que tel** : ses chiffres sont extrapolés de la route générique de ref3 (items sélectionnés par le routeur, grounding actif sur 11,5 %).
- **Effet plafond du juge** : avec Q ≈ 83, le juge gemini-3.8-flash discrimine peu au sommet ; des gains de qualité au-delà de v0 seront difficiles à détecter.
- **Pondération du composite** : 0,8 point par seconde de latence favorise structurellement les petits modèles. Une conclusion « MoA > mono » dépend de ce choix de pondération, qu'il faut rappeler dans chaque rapport.
- **Deux backends dans les références** (constaté le 2026-09-28) : B0 (ref2), ref4 et le fast-path 3B de ref3 ont été servis par le démon **Ollama**, alors que B1 (ref1) et les appels 27B de ref3 sont passés par **llama-server**. Ce sont les mêmes poids GGUF et le même juge, donc les écarts de qualité restent valides. Les latences, et donc les composites, comparent en revanche deux piles d'inférence différentes. Désormais, chaque réponse du harnais trace `backend` / `model_resolution`, et `--backend llama-server` permet d'imposer une pile unique. Détail : erratum de [2026-09-27_analyse_architectures_moa_configs.md](2026-09-27_analyse_architectures_moa_configs.md).
- **σ_noise pas encore mesuré** : les décisions ci-dessus s'appuient sur les IC95 bootstrap appariés et sur σ = max(1, …) par défaut.
- Ne jamais citer les scores listés « non probant » dans l'audit du 2026-09-26, ni les chiffres fabriqués ou simulés du §3.
