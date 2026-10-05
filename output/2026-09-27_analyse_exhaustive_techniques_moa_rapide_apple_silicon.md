# 🧭 Analyse exhaustive des techniques pour construire un MoA rapide de petits modèles sur Apple Silicon qui surpasse un mono-modèle

**Date**: 2026-09-27

> **Périmètre** : toutes les techniques connues (dépôt `local-llm` + littérature 2017-2025) pour qu'un système *Mixture-of-Agents* (MoA) composé de **petits modèles locaux** (0,5 B – 3 B, éventuellement un modèle moyen) soit **plus rapide** et **meilleur** qu'un mono-modèle, sur **Apple M4 Pro, 48 Go de mémoire unifiée**.
> **Sources** : 12 runs du harnais `moa-bench-harness` (`output/moa_runs/`, dont `ref1` en cours), rapports du dépôt postérieurs à l'audit anti-fuite, code de `local_llm_adk/`, et une bibliographie dont chaque identifiant arXiv / DOI a été vérifié (API arXiv / Crossref) le 2026-09-27.
> **Règle de rigueur** : aucun score listé « non probant » dans le [rapport d'audit](rapport_audit_fuites_reponses_2026-09-26.md) n'est utilisé comme preuve. Les chiffres « harnais » sont ceux du juge `gemini-3.8-flash`, T=0, signature `…__ref2`, en intention de traiter (échec = 0).

> [!IMPORTANT]
> **Mise à jour du 2026-09-27, 14 h 45** — intégration des dernières données du harnais :
> 1. **`ref2` mono qwen2.5:3b est terminé** (808/808) : Q **65,35**, latence **6,90 s**, composite **54,08**. Tous les écarts contre le mono 3B ont été recalculés sur 807 paires.
> 2. **`ref1` mono Qwen3.8-27B est en cours** (204/808, fin estimée vers 3 h le 28/09). Sur ses 204 premiers items : Q **82,8**, latence **73,0 s**, composite **13,2**. Premier résultat décisif : **`ref3` fait −12,8 points de moins que le 27B seul** sur les mêmes items (§3.1).
> 3. **Nouvelle analyse oracle** (§3.2) : avec le composite à 0,8 pt/s, **même une cascade 3B → 27B parfaite ne bat pas le mono 3B**. Un routeur parfait ne gagnerait que +5 points. Cela modifie le classement (§6) : l'étage d'escalade doit être **plus rapide** que le 27B (MoE 35B-A3B, modèle de 7–8 B ou 27B avec décodage spéculatif).

---

## 0. Comment lire ce rapport

Chaque technique porte **deux statuts** :

| Statut **dépôt** | Signification |
|---|---|
| ✅ **VALIDÉ** | Mesure valide du harnais montrant un bénéfice (IC95 % au-dessus de 0). |
| ❌ **NÉGATIF / RÉFUTÉ** | Mesure valide montrant l'absence de bénéfice ou une dégradation. |
| ⚠️ **NON PROBANT** | Seules des mesures contaminées existent (fuite de réponse, score heuristique, mode WARM, substitution silencieuse de modèle). |
| 🔬 **À DÉMONTRER** | Implémenté ou proposé, mais jamais mesuré proprement. |
| — | Non implémenté dans le dépôt. |

| Statut **littérature** | Signification |
|---|---|
| 📗 **Démontré** | Résultat publié et reproduit dans le cadre du papier (attention : souvent sur GPU, avec des modèles 7 B – 70 B, sur d'autres benchmarks). |
| 📙 **Mitigé** | Résultats contradictoires ou dépendants des conditions. |
| 📕 **Contredit** | La littérature récente montre que la technique n'aide pas ou nuit. |
| 📓 **Théorique** | Idée sans validation empirique sur LLM. |

Démontré dans la littérature ne veut **pas** dire transférable : les petits modèles ont des erreurs très corrélées, et la contrainte de latence d'un Mac change complètement l'arbitrage coût/qualité.

---

## 1. Résumé exécutif

1. **Aucune preuve valide n'existe aujourd'hui, dans ce dépôt, qu'un MoA de petits modèles bat un mono-modèle.** Quatre runs du harnais sont de grande taille, et aucun n'est un vrai MoA multi-proposeurs :

   | Cible (s808, juge ref2) | n | Qualité | Latence moy. | Composite (mots) | ΔQ vs mono 3B apparié [IC95] |
   |---|:---:|:---:|:---:|:---:|:---:|
   | `ref2` mono **qwen2.5:3b** | 807/808 | **65,4** | **6,9 s** | **54,1** | — |
   | `ref1` mono **Qwen3.8-27B** (en cours) | 204/808 | 82,8 | 73,0 s | 13,2 | **+25,1 [+21,9 ; +28,5]** (204 paires) |
   | `ref3` routeur + **Qwen3.8-27B** (90,6 % des prompts) + fast-path 3B | 808/808 | 73,1 | 39,4 s | 35,6 | **+7,7 [+5,6 ; +9,8]** ; holdout **+5,3 [+1,2 ; +9,4]** |
   | `ref4` RSI System-3 (qwen2.5:3b, 300 tokens + élagage) | 808/808 | 55,3 | 22,5 s | 34,0 | **−10,1 [−12,2 ; −8,0]** |

   Le seul résultat positif valide est donc « **un 27B est meilleur qu'un 3B** » : +25 points pour une latence 10,6 fois plus élevée. Le harnais rejette `ref3` (**REJECT**, ΔComposite −18,4 [−20,8 ; −16,0]). Surtout, **`ref3` fait moins bien que le 27B seul** : −12,8 points [−16,6 ; −9,2] sur les 204 items communs. Son orchestration (routeur, personas, fast-path) **détruit** une partie de la valeur du grand modèle au lieu d'en ajouter.
2. **Résultats négatifs valides** (utiles, car ils ferment des pistes) :
   - le **fast-path lexical vers le 3B** ne fait que reproduire le mono 3B : 58,0 contre 58,2 (76 items). Sur ces mêmes items, le 27B obtient 80,6 ;
   - les **personas spécialisées** (« architecte système », « analyste de politique ») font perdre au 27B **20 à 25 points** par rapport au 27B seul sur les mêmes items, et provoquent des refus (35/808 contre 0 pour le 27B seul) ;
   - la **troncature agressive** (ref4) coûte −10,1 points.
3. **Nouveau — la borne oracle ferme la piste « cascade vers le 27B »** (§3.2). Le 27B apporte +25 points pour +66 s, soit **0,38 point par seconde**. Or le composite facture **0,8 point par seconde**. Même une cascade 3B → 27B qui saurait **parfaitement** quand escalader reste sous le mono 3B en composite (42,4 au mieux, contre 46,0 sur les mêmes items). Un routeur a priori **parfait** ne gagnerait que **+5,0 points** (50,9 contre 46,0). Tout étage d'escalade doit donc offrir un **rendement supérieur à 0,8 pt/s**. Il faut pour cela un modèle **plus rapide** (MoE 35B-A3B, 7–8 B) ou un 27B **accéléré au moins 2,3 fois** (décodage spéculatif, réponses plus courtes).
4. **Ce que dit la littérature** (quatre enseignements structurants) :
   - **la qualité prime sur la diversité** : répéter le meilleur modèle (*Self-MoA*) bat le mélange de modèles plus faibles ;
   - **le gain « petit modèle + calcul » exige un vérificateur externe fiable** (tests, exécution, modèle de récompense) ; l'autocritique sans signal externe ne corrige pas ;
   - **le nombre d'appels a un effet non monotone** : il aide les questions faciles et nuit aux difficiles ;
   - **un seul proposeur faible ou trompeur peut annuler le gain d'un MoA.**
5. **La physique d'Apple Silicon change la donne.** Le décodage est limité par la **bande passante mémoire** (≈ 210 Go/s effectifs) : débit ≈ bande passante ÷ taille des poids. Décoder **plusieurs séquences en parallèle** coûte donc presque le même temps qu'une seule, puisque les poids sont lus une fois par pas. C'est **le** levier qui peut rendre un MoA de petits modèles aussi rapide qu'un mono-modèle. Il est **inexploité** : `llama-server` tourne en `-np 1`.
6. **Les cinq leviers au plus fort impact attendu** (détail au §6, classement révisé par l'analyse oracle) :
   - ① décodage parallèle (`-np N`) + cache de préfixe partagé ;
   - ② **choix du meilleur membre** : mesurer les 4–8 B et le MoE 35B-A3B, qui sont les seuls candidats à un rendement supérieur à 0,8 pt/s ;
   - ③ *Self-MoA / best-of-N* du meilleur membre avec **sélection par vérificateur** et arrêt anticipé ;
   - ④ **décodage spéculatif** et **contrôle de longueur** du grand modèle (condition pour qu'il redevienne rentable) ;
   - ⑤ **cascade à escalade sur confiance vers un étage rapide** (3B → 7–8 B ou 35B-A3B), et non vers le 27B brut.

   Aucun n'est validé dans le dépôt. Ce sont les hypothèses à tester en priorité. **Gain gratuit** à appliquer d'abord : prompt générique sans persona.

---

## 2. Concepts fondamentaux

### 2.1 Pourquoi un ensemble peut battre son meilleur membre

- **Réduction de variance et décorrélation des erreurs.** Un ensemble gagne lorsque ses membres se trompent **sur des items différents**. Si le taux d'erreur moyen est `ε` et la corrélation moyenne des erreurs `ρ`, le nombre de votants effectivement indépendants vaut `N_eff = N / (1 + (N−1)·ρ)`. Avec ρ = 0,5, dix agents ne valent que 1,8 agent indépendant.
- **Théorème du jury de Condorcet** (1785) : si les votants sont indépendants et chacun juste avec une probabilité p > 0,5, la probabilité que la majorité ait raison tend vers 1 quand N augmente. Les deux hypothèses sont **violées par les petits LLM** : leurs erreurs sont corrélées (même famille, mêmes données), et p < 0,5 sur les questions difficiles. La majorité amplifie alors l'erreur.
- **Vote pondéré optimal (Nitzan & Paroush, 1982).** Pour des votants indépendants de précisions `p_i` connues, la règle optimale est une majorité pondérée par `w_i = log(p_i / (1 − p_i))`. Un agent à 90 % pèse 2,2, un agent à 60 % pèse 0,4. Il faut des `p_i` **calibrées par type de tâche** ; un a priori codé en dur ne suffit pas.
- **La diversité ne suffit pas (Kuncheva & Whitaker, 2003)** : les mesures de diversité (Q-statistique, désaccord) ne prédisent que faiblement le gain de l'ensemble. Il faut mesurer directement la **co-défaillance** sur un jeu de développement.

### 2.2 Asymétrie génération / vérification

Beaucoup de problèmes sont **plus faciles à vérifier qu'à résoudre** : exécuter un test est plus simple qu'écrire le code, et contrôler un calcul plus simple que le trouver. C'est l'intuition « P ≠ NP » utilisée par les tournois Co-Scientist du dépôt. Elle fonde le schéma **générer N candidats puis sélectionner par un vérificateur**. On distingue deux quantités :
- la **couverture** (au moins un des N candidats est juste), qui croît de façon log-linéaire avec N (*Large Language Monkeys* : SWE-bench Lite de 15,9 % à 56 % avec 250 échantillons) ;
- la **précision de sélection** (le vérificateur choisit le bon candidat).

Sans vérificateur fiable, l'écart entre les deux reste perdu. Sur des tâches ouvertes de type AlpacaEval, il n'existe pas de vérificateur exact : il faut un **juge / classeur** appris ou un agrégateur, ce qui réintroduit l'erreur.

### 2.3 Mise à l'échelle du calcul au moment de l'inférence

- **Snell et al. (2024)** : une allocation optimale du calcul d'inférence est plus de 4 fois plus efficace que le best-of-N naïf. À FLOPs égaux, un petit modèle bat un modèle 14 fois plus grand **si son taux de succès de base n'est pas trivial**.
- **Liu et al. (2025)** : avec un modèle de récompense de processus (PRM), un 1 B bat un 405 B sur MATH-500. Cela ne vaut **que** pour les mathématiques, avec un PRM.
- **Wu et al. (2024)** : à budget fixe, un modèle plus petit avec une inférence avancée est souvent optimal.
- **Conséquence** : la supériorité d'un essaim de petits modèles est démontrée **sur des tâches vérifiables** (maths, code avec tests). Elle **ne l'est pas** sur l'instruction générale (AlpacaEval), où la qualité intrinsèque du générateur domine.

### 2.4 Qualité contre diversité : le goulot de l'agrégateur

- **MoA (Wang et al., 2024)** : des couches de proposeurs, puis un agrégateur qui fusionne. Avec uniquement des modèles ouverts de 70 B et plus, le système atteint 65,1 % sur AlpacaEval 2.0 (contrôlé en longueur), contre 57,5 % pour GPT-4o. L'agrégateur doit être **au moins aussi bon** que les proposeurs, sinon il dilue.
- **Self-MoA (Li et al., 2025)** : échantillonner N fois **le meilleur** modèle bat le mélange de modèles différents (+6,6 % sur AlpacaEval 2.0). Mélanger des modèles plus faibles fait baisser la qualité moyenne de l'entrée de l'agrégateur.
- **Tromperie (Wolf et al., 2025)** : un seul agent trompeur parmi six fait chuter le taux de victoire de 49,2 % à 37,9 %. L'agrégateur n'est pas robuste aux mauvais proposeurs, et un petit modèle qui hallucine joue exactement ce rôle.
- **Nombre d'appels non monotone (Chen et al., 2024)** : plus d'appels aident les requêtes faciles et nuisent aux difficiles. Il faut **dimensionner N par requête**.

### 2.5 Physique de l'inférence sur Apple Silicon (M4 Pro, 48 Go)

| Phase | Facteur limitant | Ordre de grandeur |
|---|---|---|
| **Préremplissage** (lecture du prompt) | Calcul GPU (20 cœurs) | 24–122 tok/s pour le 27B ; beaucoup plus pour les petits modèles |
| **Décodage** (génération) | **Bande passante mémoire** : chaque token relit tous les poids | `tok/s ≈ BW_eff / taille des poids` |

Vérification avec les débits mesurés dans le dépôt :

| Modèle (GGUF) | Poids | Plafond théorique (210 Go/s) | Mesuré |
|---|:---:|:---:|:---:|
| qwen2.5 0,5 B | ≈ 0,4 Go | ≈ 500 tok/s | 283–291 tok/s (llama.cpp) |
| llama3.2 1 B | ≈ 0,8 Go | ≈ 260 tok/s | 157–166 tok/s |
| smollm2 1,7 B | ≈ 1,1 Go | ≈ 190 tok/s | 107–117 tok/s |
| qwen2.5 3 B Q4_K_M | ≈ 1,9 Go | ≈ 110 tok/s | 96–99 tok/s au banc ; **57 tok/s en run réel** (ref2, via Ollama) |
| qwen3.6 35B-A3B (MoE, ≈ 3 B actifs) | ≈ 20 Go stockés | limité par les experts actifs | 41,5 tok/s |
| Qwen3.8 27B dense Q4_K_M | 15,65 Gio | ≈ 13 tok/s | 11,7–12,25 tok/s |
| Diffusion Gemma 26B-A4B | — | — | 5 tok/s en autorégressif, 16,5 tok/s en diffusion par blocs |

**Conséquences pour un MoA :**
1. **Le décodage en lot est presque gratuit** sur les petits modèles : à `batch = 4`, les poids sont lus une fois par pas pour quatre séquences. Le débit agrégé devrait monter nettement (ordre de grandeur attendu : ×2 à ×3,5 pour un 3B, **à mesurer**) pour une latence par séquence à peine plus élevée. Un MoA de N proposeurs parallèles coûterait alors ≈ `max(proposeurs) + agrégateur` au lieu de `somme(proposeurs) + agrégateur`. Aujourd'hui, `-np 1` (`llama_server_manager.py`) sérialise tout.
2. **Plusieurs modèles tiennent simultanément en mémoire** (48 Go) : 27B + 3B + 0,5B ≈ 19,6 Go mesurés. En revanche, **deux modèles qui décodent en même temps se partagent la bande passante** : les débits s'additionnent au mieux, ils ne se multiplient pas, et les latences mesurées pendant une contention sont invalides.
3. **La latence est dominée par le nombre de tokens générés** et par le modèle le plus lent du chemin critique. Réduire les tokens (budget, *Chain of Draft*) et raccourcir le chemin critique (cascade, parallélisme) sont les deux leviers physiques.

### 2.6 Ce que « surpasser un mono-modèle » veut dire ici

Le composite du harnais est `Q − 0,02·mots − 0,8·latence_s`. **Chaque seconde ajoutée coûte 0,8 point** : un MoA qui ajoute 30 s doit gagner plus de 24 points de qualité. Trois critères, du plus faible au plus fort :
1. **Qualité à latence égale** (ou inférieure) face au **meilleur membre seul** (typiquement qwen2.5:3b : 65,4 à 6,9 s sur s808).
2. **Composite supérieur** au meilleur membre seul (sanction de la latence incluse).
3. **Frontière de Pareto** : battre un modèle **plus grand** (Qwen3.8-27B seul : 82,8 à 73 s, mesure partielle) en qualité pour une latence nettement plus faible.

Aucun des trois n'est atteint à ce jour.

**Seuil de rentabilité (conséquence directe du composite).** Tout ajout de calcul, qu'il s'agisse d'un étage, d'un échantillon ou d'un modèle plus grand, doit rapporter **plus de 0,8 point de qualité par seconde de latence ajoutée**, plus 0,02 point par mot supplémentaire. Mesuré sur 204 paires, le 27B brut rapporte **0,38 pt/s** (+25,1 points pour +66 s) : il est **structurellement non rentable**, quelle que soit l'orchestration. Il ne l'est qu'une fois accéléré d'environ ×2,3 (§3.2).

---

## 3. État des preuves dans le dépôt (mis à jour le 2026-09-29)

### 3.1 Runs valides disponibles (38 runs harnais, 6 références complètes sur `s808`, 6/6 hypothèses tranchées)

Le journal de recherche ([`output/research/journal.jsonl`](research/journal.jsonl)) compte désormais **6 hypothèses formellement tranchées** (**4 ADOPT, 2 REJECT**), et le bruit A/A ($\sigma_{\text{noise}}$) est **mesuré empiriquement** sur `llama-server` (`aa_mono3b_dev92_a/b/c`, $s_{AA}=16,61$ sans biais entre runs `llama-server` soit $\sigma(92)=2,40$, et $s_{AA}=17,48$ avec `ref2` soit $\sigma(808)=2,12$ ; paire A/A directe sur `holdout60` `base_3b_ho60 ↔ postfuite_mono3b_holdout60` donnant $\sigma(60)=2,08$).

#### Tableau maître des 6 références complètes sur `s808` (808 prompts) et sous-ensemble `holdout_all` scellé ($n=236$)

| Référence (`s808`, 808 items) | Cible | Qualité `s808` ($\Delta Q$ vs `ref2`) | Composite `s808` ($\Delta C$) | Lat. moy. (`s808`) | Qualité `holdout_all` ($n=236$) | Composite `holdout_all` ($n=236$) | Verdict vs `ref2` ($\sigma=2,12$) |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **`ref5_topo_fast_3b_cascade_808`** (`H-20260928-04`) | `arch:topo_fast_3b_cascade` (3B E2 + escalade 7B + sonde AST) | **70,16** (**+4,86** `[+3,42 ; +6,37]`) | **65,15** (**+11,11** `[+9,62 ; +12,71]`) | **3,12 s** ($\div 2,2$) | **71,81** (**+4,86** `[+1,79 ; +7,90]`) | **67,05** (**+10,98**) | ✅ **ADOPT (#1 Composite)** |
| **`ref6_mono_3b_concise_e2_808`** (`H-20260928-03`) | `arch:topo_fast_3b_cascade` (E2 3B concis seul, 500 tok) | **68,12** (**+2,75** `[+1,29 ; +4,14]`) | **64,73** (**+10,61** `[+9,09 ; +12,10]`) | **1,64 s** ($\div 4,2$) | **71,40** (**+4,43** `[+1,60 ; +7,15]`) | **68,25** (**+12,16**) | ✅ **ADOPT (#1 Vitesse)** |
| **`ref2_mono_qwen25_3b_808`** (Baseline B0) | `model:qwen2.5:3b` | 65,35 (réf.) | 54,08 (réf.) | 6,90 s | 67,11 (réf.) | 56,22 (réf.) | Baseline |
| **`ref3_topo_google_adk_supreme_qwen38_moa_808`** | `arch:topo_google_adk_supreme_qwen38_moa` | 73,05 (+7,71 `[+5,60 ; +9,84]`) | 35,64 (−18,41) | 39,38 s | 72,39 (+5,30) | 34,84 (−21,26) | ❌ **REJECT** (latence + personas) |
| **`ref4_topo_supreme_omega_m100_system3_v5_808`** | `arch:topo_supreme_omega_m100_system3_v5` | 55,27 (−10,07) | 33,99 (−20,08) | 22,47 s | 56,56 (−10,54) | 35,14 (−21,07) | ❌ **REJECT ⚠ régression** |
| **`ref1_mono_qwen38_27b_808`** (Plafond dense) | `model:qwen3.8:27b-q4_K_M` | **85,69** (**+20,33** `[+18,81 ; +21,90]`) | 24,63 (−29,45) | 64,44 s | **86,57** (**+19,43**) | 26,60 (−29,61) | ❌ **REJECT** (composite/latence) |

Rapports détaillés : [validation complète `s808`](2026-09-28_validation_s808_fast_3b_cascade_vs_refs.md) · [confirmation `holdout60` avec A/A mesuré](2026-09-29_confirmation_holdout60_bruit_aa_mesure.md) · [comparatif homogène `llama-server` sur `dev92`](2026-09-29_comparatif_dev92_llama_server_pur_b0.md) · [bruit A/A $\sigma_{\text{noise}}$](2026-09-28_sigma_noise_mono3b_dev92.md) · [attribution `J-a` des régressions de `ref3`](2026-09-28_attribution_regressions_ref3_vs_ref1_ja_s808.md) · [certificat de complémentarité `C7`](2026-09-28_certificat_complementarite_c7_s808.md) · [personas dynamiques `H-20260927-01`](2026-09-28_personas_dynamiques_effet_dev92.md) · [re-mesure post-fuites `H-20260926-01`](2026-09-28_remesure_post_fuites_holdout60.md) · [speculative decoding `ngram-mod`](2026-09-29_comparatif_speculative_ngram_qwen38_27b_strat50.md).

- **Attribution par étage `J-a` (`H-20260928-02`, `s808` complet, 808/808)** : `ref3` perd **−12,64 pts** de qualité face à `ref1` (`73,05` vs `85,69`). Sur les 50 pires régressions re-jugées en double aveugle (`AB` et `BA`), **50/50 (100 %)** persistent hors bruit de juge, et **`STAGE_2_ADK_WRAPPING_27B`** explique **37/50 (74,0 %, IC95 Clopper-Pearson `[59,7 % ; 85,4 %]`)** des pires régressions et **82,4 %** ($-10,42 / -12,64$ pts) de la perte totale sur `s808`.
- Détail par route de `ref3` (808 items), comparé au mono 3B (`ref2`) et au **27B seul (`ref1`) sur les 808 items complets** :

  | Route ref3 | Modèle | n | ref3 | mono 3B (`ref2`) | 27B seul (`ref1`, 808 items) | ΔQ (`ref3 − ref1`) |
  |---|---|:---:|:---:|:---:|:---:|:---:|
  | synthèse générique | 27B | 356 | **83,68** | 67,0 | **85,39** | −1,71 |
  | architecture système (persona) | 27B | 210 | 70,40 | 65,0 | **87,89** | **−17,49** |
  | politique (persona) | 27B | 84 | 62,60 | 66,3 | **84,96** | **−22,36** |
  | fast-path factuel | 3B | 76 | 58,00 | 58,2 | **86,58** | **−28,58** |
  | code / AST (persona) | 27B | 60 | 62,50 | 62,5 | **81,62** | **−19,12** |
  | logique non monotone (persona) | 27B | 22 | 47,50 | 67,1 | **87,95** | **−40,45** |

  **Lecture** : sur la route générique (356 items), `ref3` approche le 27B seul (`83,68` contre `85,39`, soit `-1,71` pt). Toute la dégradation de `ref3` provient des **personas spécialisées** (`-17,5` à `-40,5` points) et du **fast-path lexical 3B** (`-28,6` points).

### 3.2 Nouveau — bornes oracle : ce qu'un routeur ou une cascade *parfaits* pourraient gagner

> [!IMPORTANT]
> **Nuance (2026-09-27, 16:50)** : ces bornes utilisent le 27B **verbeux** (mono, `max_tokens` 1500, ≈ 600 mots). Le **27B concis** de la route générique de ref3 (« 250–400 mots », `max_tokens` 600) garde la même qualité (ΔQ −1,0 [−4,3 ; 2,1], n=135) avec **42 % de latence en moins**. Avec cet étage concis, une cascade oracle 3B → 27B battrait le mono 3B dès ×1,0 sur les items de ref1, mais il faut ≈ ×1,6 d'accélération pour qu'un 27B concis **seul** égale le mono 3B sur toute la route générique. Détail : [2026-09-27_baseline_architecture_moa_tests_propres.md](2026-09-27_baseline_architecture_moa_tests_propres.md) §4.

Calcul *a posteriori* sur les 204 items où le 3B (`ref2`) et le 27B (`ref1`) ont tous deux été jugés. « Oracle » signifie que la décision utilise le **score du juge**, donc de l'information indisponible à l'exécution : ce sont des **plafonds**, pas des résultats atteignables.

| Stratégie (204 items) | Part escaladée vers le 27B | Qualité | Latence moy. | Composite (mots) |
|---|:---:|:---:|:---:|:---:|
| Mono 3B | 0 % | 57,7 | 7,0 s | **46,0** |
| Mono 27B | 100 % | 82,8 | 73,0 s | 13,2 |
| Oracle qualité max(3B, 27B) | — | **83,7** | — | — |
| **Cascade oracle** 3B → 27B si score 3B < 30 (meilleur seuil) | 19 % | 65,7 | 20,2 s | 42,4 |
| Cascade oracle, seuil < 50 | 43 % | 75,6 | 38,7 s | 36,4 |
| Cascade oracle, seuil < 70 | 59 % | 80,1 | 51,9 s | 29,4 |
| **Routeur oracle** (choix a priori du meilleur composite, sans coût du 3B) | 17 % | — | — | **50,9** |

Conclusions :
1. **L'oracle qualité plafonne à 83,7**, soit à peine +0,9 au-dessus du 27B seul. Le 3B ne bat le 27B de plus de 2 points que sur 14 items sur 204 (7 %). **La complémentarité 3B/27B est quasi nulle** : il n'y a rien à « mélanger ». C'est la confirmation empirique locale de Self-MoA : le meilleur modèle domine.
2. **Aucune cascade séquentielle 3B → 27B ne bat le mono 3B en composite**, même parfaitement calibrée. Chaque escalade paie la latence du 3B **plus** 66 s de 27B pour un gain moyen inférieur à 0,8 pt/s.
3. **Un routeur a priori parfait** gagnerait au mieux **+5,0 points de composite** (+11 %). Un routeur réel (précision de 70 à 80 %) en capterait une fraction : **gain plausible de 0 à 3 points**, dans le bruit tant que σ_noise n'est pas mesuré.
4. **Pour que le 27B seul égale le mono 3B en composite** sur ces items, il faudrait abaisser sa latence moyenne à ≈ 32 s, soit **×2,3**. Leviers : décodage spéculatif (F6, ×1,5–2,5 attendu) combiné à un contrôle de longueur (E2/E3), puisque le 27B génère 871 tokens et que chaque centaine de mots coûte aussi 2 points.
5. Corollaire pour la conception : l'étage « fort » d'une cascade doit avoir un **rendement supérieur à 0,8 pt/s**. Les candidats à mesurer sont un 7–8 B (≈ 40 tok/s estimés), le MoE 35B-A3B (41,5 tok/s) et un 27B spéculatif et concis.

### 3.3 Modes d'échec observés (à intégrer à toute conception)

1. **Refus induits par les personas** et biais lexical du routeur : « system », « install », « equipment » sont envoyés à la route architecture, d'où des scores de 0 à 15. Refus détectés par le juge : **35 dans ref3**, 13 pour le mono 3B, **0 pour le 27B seul** (204 items).
2. **Hallucinations du 3B** (fast-path comme mono) : recettes fausses, règles inventées. Le mono 3B obtient ≤ 25 sur **12,9 %** des items (808), ref3 sur 10,3 %, le 27B seul sur 3,4 %.
3. **Sorties d'outils brutes dans la réponse** : `alpaca:410` et `alpaca:313` affichent des appels d'outils non exécutés et obtiennent 0.
4. **Troncature** (ref4, 165 mots en moyenne ; vicuna −30 points) ou, à l'inverse, **boucles** de 1 800 à 3 100 tokens sans pénalités.
5. **Budget de pensée** qui consomme toute la réponse (qwen3.x, r1) ; plus de 600 mots de pensée sont corrélés à l'échec.
6. **Réponse dans la mauvaise langue** : français sur des consignes en anglais (8 cas dans ref3, 2 pour le mono 3B, 0 pour le 27B seul).
7. **Substitutions silencieuses de modèles** : gemma3n et qwen2.5-coder sont exécutés en qwen2.5_3b. **Faux textes de repli** backend.
8. **Contention** : deux runs simultanés rendent les latences non comparables. Le plateau à 25 s de ref4 est suspect.
9. **Compteur de tokens aveugle** sur le chemin Ollama : composite en mots, pas en tokens.
10. **Nouveau — hallucination de tâche induite par la route** : `alpaca:579` (cursus pour devenir expert en design graphique) est routé en « logique non monotone ». Le 27B, sous cette persona, invente un problème de logique formelle (95 → 10). Le gabarit de route réécrit la tâche au lieu de la transmettre.
11. **Nouveau — étiquette d'affichage trompeuse** : le script séquentiel affiche « ⚡ SLM-3B » pour le run 27B (`work/sequential_references_808_runner.log`). La cible réelle (`meta.json` : `model:qwen3.8:27b-q4_K_M`) fait foi ; effet purement cosmétique.


---

## 4. Catalogue détaillé des techniques

Chaque fiche suit le même gabarit : **Principe** · **Concepts et papiers** · **Dans le dépôt** · **Statut** · **Coût sur Apple Silicon** · **Risques** · **Prochaine expérience**.

### Famille A — Topologies d'agrégation

#### A1. MoA en couches (proposeurs → agrégateur)
- **Principe** : N proposeurs répondent indépendamment ; un agrégateur lit toutes les réponses et en synthétise une meilleure. Le schéma peut être répété sur plusieurs couches.
- **Concepts et papiers** : *collaborativeness* : un modèle produit une meilleure réponse lorsqu'on lui montre celles des autres, même plus faibles [MoA, arXiv:2406.04692]. Précurseur : LLM-Blender [arXiv:2306.02561].
- **Dans le dépôt** : [`declarative_moa_engine.py`](../local_llm_adk/architectures/engines/declarative_moa_engine.py), [`super_moa_engine.py`](../local_llm_adk/collective_agents/super_moa_engine.py) et environ 90 modules d'architecture. **Aucun run valide d'un vrai MoA multi-proposeurs** : ref3 fonctionne avec `proposers_count=1` sur les 808 items. Le résultat historique « N = 3 optimal, +18,4 pts » ([rapport](rapport_analyse_nombre_optimal_proposers.md)) provient d'un score heuristique ([aveu](rapport_audit_transparence_reel_vs_simulation.md)).
- **Statut** : dépôt ⚠️ NON PROBANT / 🔬 À DÉMONTRER · littérature 📗 démontré avec des modèles de 70 B et plus ; 📙 mitigé avec des proposeurs faibles (voir A2, A3).
- **Coût** : avec `-np 1`, latence ≈ Σ proposeurs + agrégateur, soit 3 à 4 fois le mono. Avec `-np N` : max(proposeurs) + agrégateur (voir F4). L'agrégateur doit relire N réponses : un préremplissage de 1 000 à 3 000 tokens, compté en secondes pour un 3B et en dizaines de secondes pour le 27B.
- **Risques** : dilution par un agrégateur plus faible que le meilleur proposeur ; réponses plus longues (biais de longueur du juge) ; contamination par un proposeur halluciné.
- **Prochaine expérience** : 3 × qwen2.5:3b (température 0,7) → agrégateur qwen2.5:3b, contre le mono 3B, sur `dev42` ×2 puis `holdout60`, avec `-np 3`.

#### A2. Self-MoA (le même meilleur modèle échantillonné N fois)
- **Principe** : remplacer la diversité *inter*-modèles par la diversité *intra*-modèle (échantillonnage à température > 0), puis agréger.
- **Concepts et papiers** : [Self-MoA, arXiv:2502.00674] : +6,6 % sur AlpacaEval 2.0 face au MoA mixte ; la qualité moyenne des entrées prime sur leur diversité. Variante séquentielle (Self-MoA-Seq) pour les contextes limités.
- **Dans le dépôt** : [`self_moa_deepseek_r1.py`](../local_llm_adk/architectures/self_moa_deepseek_r1.py), `self_moa_gemma_base.py`. Jamais mesuré avec le harnais.
- **Statut** : dépôt 🔬 À DÉMONTRER · littérature 📗 démontré.
- **Coût** : idéal pour le décodage en lot : même modèle, même préfixe, et le cache de prompt est partageable. C'est **la topologie la plus compatible avec la physique d'Apple Silicon** (voir F4, F5).
- **Risques** : les échantillons d'un même petit modèle ont des erreurs très corrélées (ρ élevé) ; le gain dépend de la qualité de l'agrégateur ou du sélecteur.
- **Prochaine expérience** : Self-MoA 3B (N = 3 ou 5, température 0,7, `-np N`) avec agrégateur 3B, puis avec agrégateur 27B.

#### A3. Essaim hétérogène de petits modèles (0,5 B – 3 B, familles différentes)
- **Principe** : combiner des modèles de familles différentes (qwen2.5, llama3.2, smollm2, deepseek-r1) pour décorréler les erreurs.
- **Concepts et papiers** : décorrélation et `N_eff` (§2.1). Contre-indication : Self-MoA et la vulnérabilité à la tromperie [arXiv:2503.05856]. Les modèles de 0,5 à 1,7 B sont **beaucoup plus faibles** que le 3B, donc la qualité moyenne baisse.
- **Dans le dépôt** : [`topo_slm_nano_swarm_tri_tier_moa.py`](../local_llm_adk/architectures/topo_slm_nano_swarm_tri_tier_moa.py), [`google_adk_slm_nano_swarm_moa.py`](../local_llm_adk/architectures/google_adk_slm_nano_swarm_moa.py). Les anciens essaims étaient souvent **homogènes à leur insu** (gemma3n et qwen2.5-coder remplacés par qwen2.5_3b), et la branche REASONING plantait jusqu'au 26/09. Le preflight bloque encore faute de modèles mappés.
- **Statut** : dépôt ⚠️ NON PROBANT · littérature 📕 plutôt contredit pour des membres faibles.
- **Coût** : chaque modèle distinct occupe sa propre mémoire et sa propre bande passante. Pas de cache partagé entre familles.
- **Risques** : un maillon faible pollue l'agrégateur ; il faut maintenir plusieurs gabarits de chat et tokenizers.
- **Prochaine expérience** : seulement après A2, et en ne gardant que les membres dont la co-défaillance avec le 3B est faible sur dev (mesurée, pas supposée).

#### A4. MoA clairsemé / sélection plutôt que fusion
- **Principe** : ne transmettre à l'agrégateur que les k meilleures réponses (filtre juge / classeur), ou choisir une réponse sans réécrire.
- **Concepts et papiers** : [SMoA, arXiv:2411.03284] (sélection clairsemée, arrêt anticipé, rôles) ; *PairRanker* de [LLM-Blender] ; [Universal Self-Consistency, arXiv:2311.17311].
- **Dans le dépôt** : filtres « DPP / élagage » dans ref4 (post-traitement textuel, pas de sélection de candidats) ; pas de sélection jugée.
- **Statut** : dépôt 🔬 À DÉMONTRER · littérature 📗 démontré (réduction de coût à qualité comparable).
- **Coût** : la sélection (une courte question « quelle réponse est la meilleure ? ») est bien moins chère qu'une réécriture de 300 mots : le préremplissage domine et le décodage se limite à quelques tokens.
- **Risques** : le sélecteur 3B a les mêmes biais (longueur, position) qu'un juge ; mélanger l'ordre des candidats.
- **Prochaine expérience** : best-of-3 3B avec sélection USC par le 3B, contre le mono 3B.

#### A5. Classement + fusion générative (LLM-Blender)
- **Principe** : un classeur par paires ordonne les candidats, puis un fusionneur génératif combine les k premiers.
- **Papiers** : [LLM-Blender, arXiv:2306.02561].
- **Dans le dépôt** : — (non implémenté).
- **Statut** : dépôt — · littérature 📗 (modèles 7–13 B).
- **Coût** : le classeur peut être un petit modèle entraîné (≈ 0,4 B) ; entraînement nécessaire.
- **Prochaine expérience** : faible priorité (nécessite des données de préférence hors jeu de test).

#### A6. Débat multi-agents
- **Principe** : plusieurs agents argumentent sur plusieurs tours et convergent.
- **Papiers** : [Du et al., arXiv:2305.14325] (factualité et raisonnement) ; [Liang et al., arXiv:2305.19118] (pensée divergente).
- **Dans le dépôt** : `topo_new_11_adversarial_skeptic_falsification_moa`, variantes « adversarial » ; jamais mesuré proprement.
- **Statut** : dépôt 🔬 · littérature 📙 mitigé (gains surtout en raisonnement, coût multiplié par le nombre de tours).
- **Coût** : T tours × N agents, **séquentiel par construction** (chaque tour dépend du précédent). Très défavorable à la latence.
- **Risques** : conformisme (les agents s'alignent sur le plus assertif) ; aucun gain sans signal externe [Huang 2023].
- **Prochaine expérience** : non prioritaire.

#### A7. MoA asymétrique : grand agrégateur, petits proposeurs (ou l'inverse)
- **Principe** : de petits modèles rapides produisent brouillons et faits ; un modèle plus grand (27B) synthétise. Variante inverse : le grand rédige, les petits vérifient.
- **Concepts et papiers** : agrégateur plus fort que les proposeurs [MoA] ; *weak-to-strong* [arXiv:2312.09390] pour l'intuition inverse.
- **Dans le dépôt** : ref3 n'est **pas** ce schéma : c'est un routeur, et le 27B répond seul sur 90,6 % des items. Le run `qwen38_aggregator_808` (3B → 27B) n'a jamais été jugé. Rapports : [comparatif ref3/ref4](2026-09-27_comparatif_etape1_ref3_vs_etape2_ref4_808.md), [optimisation de vitesse](rapport_optimisation_vitesse_moa_asymetrique_2026-09-26.md).
- **Statut** : dépôt 🔬 À DÉMONTRER · littérature 📗 (MoA avec agrégateur fort).
- **Coût** : le 27B décode à ≈ 12 tok/s (11,9 mesurés dans `ref1`), soit 25 à 40 s pour 300 à 500 tokens. Le préremplissage des brouillons ajoute 10 à 40 s (24–122 tok/s). **Latence minimale ≈ 40–60 s** : impossible à rentabiliser en composite face au mono 3B (7 s). Le 27B seul ne rapporte que 0,38 pt/s (§3.2), et un agrégateur ajoute du préremplissage alors que la complémentarité 3B/27B mesurée est faible (l'oracle de *sélection* ne plafonne qu'à 83,7 ; une *fusion* pourrait en théorie faire mieux, mais sans aucun indice dans ce sens).
- **Risques** : l'agrégateur recopie les erreurs des brouillons ; le préremplissage coûteux annule l'intérêt des petits proposeurs.
- **Prochaine expérience** : la baseline `ref1` (27B seul) est **en cours** : 82,8 sur 204 items. Le schéma n'a d'intérêt que s'il bat ce score **à latence égale ou inférieure**. L'analyse oracle (§3.2 : complémentarité 3B/27B quasi nulle) rend cette issue **improbable** : A7 est rétrogradé au niveau 4.

#### A8. Squelette de pensée (*Skeleton-of-Thought*) : génération parallèle
- **Principe** : un premier appel produit un plan en points ; chaque point est développé **en parallèle** ; on concatène.
- **Papiers** : [SoT, arXiv:2307.15337] : accélérations allant jusqu'à ≈ 2,39× sur 12 LLM, avec une qualité parfois meilleure sur les réponses listables.
- **Dans le dépôt** : — (`TreatiseOutlineDAG` dans [`extreme_context_engine.py`](../local_llm_adk/context/extreme_context_engine.py) vise les sorties très longues, jamais mesuré).
- **Statut** : dépôt — · littérature 📗 pour la vitesse ; 📙 pour la qualité (mauvais sur les tâches séquentielles : maths, code).
- **Coût** : n'a de sens qu'avec `-np ≥ 4`. C'est une manière d'utiliser le **décodage en lot** sur un seul modèle.
- **Prochaine expérience** : SoT 3B avec `-np 4` sur les items « liste / explication » de dev, en mesurant la latence et la cohérence.

### Famille B — Routage et cascades

#### B1. Routeur catégoriel lexical ou par petit classifieur
- **Principe** : classer la requête (factuel, code, synthèse…) puis l'envoyer vers un pipeline dédié.
- **Concepts** : spécialisation, mais le routeur ne peut pas être meilleur que la qualité de ses étiquettes.
- **Dans le dépôt** : `FAST_PREFIXES` et classifieur qwen2.5:3b dans [`google_adk_supreme_moa.py`](../local_llm_adk/architectures/google_adk_supreme_moa.py) ; [`cosci_11`](../local_llm_adk/architectures/cosci_11_adaptive_category_hybrid_moa.py) et [`cosci_12`](../local_llm_adk/architectures/cosci_12_supreme_category_hybrid_moa.py). Mots-clés rendus génériques le 26/09 (auparavant calés sur les prompts canoniques). **La précision du routage n'a jamais été mesurée** contre des étiquettes manuelles. Biais lexical documenté ([causes racines](rapport_analyse_causes_racines_scores_faibles_moa_2026-09-26.md)).
- **Statut** : dépôt ❌ NÉGATIF en l'état (routes à persona sous le mono ; voir B6) · littérature 📙.
- **Coût** : correspondance lexicale ≈ 0,05 ms ; classifieur 3B ≈ 0,15 s via Ollama (3–4 s si le 27B classe).
- **Risques** : erreurs de routage invisibles dans la moyenne ; **les mauvaises routes coûtent plus qu'elles ne rapportent**.
- **Prochaine expérience** : mesurer la précision du routeur sur 100 items dev étiquetés à la main ; ablation « routeur → pipeline unique générique ».

#### B2. Routeur appris (fort/faible) sur données de préférence
- **Principe** : prédire, pour chaque requête, si le petit modèle suffira ; sinon envoyer au grand.
- **Papiers** : [RouteLLM, arXiv:2406.18665] (coût divisé par plus de 2 sans perte) ; [Hybrid LLM, arXiv:2404.14618] (40 % d'appels au grand modèle en moins, schéma petit local / grand distant) ; [RouterBench, arXiv:2403.12031] ; [GraphRouter, arXiv:2410.03834] ; [Router-R1, arXiv:2506.09033].
- **Dans le dépôt** : — (seulement des routeurs lexicaux ou à prompt).
- **Statut** : dépôt — · littérature 📗.
- **Coût** : un classifieur léger (embedding + régression logistique) coûte quelques ms ; l'entraîner demande des paires (petit, grand) jugées **hors du jeu d'évaluation** (G3).
- **Prochaine expérience** : entraîner sur les partitions dev de ref2/ref1 (étiquette : le 27B gagne-t-il plus de 0,8 pt par seconde ajoutée ?) et tester sur holdout. Aucune fuite, puisque seuls les énoncés sont utilisés. **Borne oracle** (§3.2) : +5,0 points de composite au mieux entre 3B et 27B bruts (le 27B serait choisi sur 17 % des items). Gain réel plausible de 0 à 3 points : à ne tenter que si l'étage fort devient plus rapide.

#### B3. Cascade à escalade sur confiance (petit d'abord)
- **Principe** : le petit modèle répond ; un **signal de confiance** décide d'accepter ou d'escalader vers un modèle plus grand. La latence moyenne se rapproche de celle du petit, la qualité de celle du grand.
- **Papiers** : [FrugalGPT, arXiv:2305.05176] (qualité de GPT-4 pour jusqu'à 98 % de coût en moins) ; [AutoMix, arXiv:2310.12963] (auto-vérification du petit modèle, méta-vérificateur POMDP) ; [cascades spéculatives, arXiv:2405.19261].
- **Dans le dépôt** : **aucune escalade sur confiance** ; seulement un fast-path lexical sans retour arrière (voir B5). [`frontier_specrouter_moa.py`](../local_llm_adk/architectures/frontier_specrouter_moa.py) et [`dual_tier_entropy_speculative_router_moa.py`](../local_llm_adk/architectures/dual_tier_entropy_speculative_router_moa.py) portent le nom mais ne sont pas mesurés.
- **Statut** : dépôt 🔬 À DÉMONTRER · **❌ vers le 27B brut par borne oracle** (§3.2) · littérature 📗 (mais avec un coût monétaire, pas une pénalité de latence).
- **Coût** : latence ≈ t(3B) + P(escalade) × t(fort). **Mesuré en oracle vers le 27B** (t = 73 s) : au meilleur seuil (19 % d'escalade), Q 65,7 pour 20,2 s, soit un composite de 42,4 contre 46,0 pour le mono 3B. **Même parfaite, la cascade perd.** L'hypothèse initiale (« 40 s de 27B, 30 % d'escalade, ≈ 19 s ») sous-estimait la latence réelle du 27B d'un facteur ≈ 1,8, car il génère 871 tokens.
- **Condition de viabilité** : un étage fort dont le rendement dépasse 0,8 pt/s. Exemple : un modèle de ≈ 20 s qui apporte au moins +15 points sur les items escaladés (7–8 B, MoE 35B-A3B, ou 27B spéculatif plafonné à ≈ 300 tokens).
- **Risques** : le signal de confiance d'un 3B est mal calibré (sur-confiance) ; il faut le calibrer sur dev.
- **Prochaine expérience** : d'abord mesurer les candidats d'étage fort (G1, F9, F6). Puis cascade 3B → meilleur candidat, avec escalade si l'accord entre 3 échantillons du 3B est faible (voir B4). Balayer le seuil sur dev pour tracer la courbe qualité/latence, puis confirmer un seul point sur holdout.

#### B4. Signaux de confiance : entropie sémantique, logprobs, accord inter-échantillons, auto-vérification
- **Principe** : estimer l'incertitude pour décider d'escalader, de revoter ou de s'abstenir.
- **Papiers** : [entropie sémantique, arXiv:2302.09664] ; [détection d'hallucinations, Nature 630, DOI:10.1038/s41586-024-07421-0] ; [AutoMix] (auto-vérification).
- **Dans le dépôt** : routeurs « entropy » nommés, non mesurés ; `llama-server` expose les logprobs (`n_probs`).
- **Statut** : dépôt 🔬 · littérature 📗 (détection d'erreurs factuelles).
- **Coût** : l'entropie sémantique demande k échantillons, donc elle se marie avec A2 et F4 (échantillons en lot). La moyenne des logprobs est gratuite.
- **Prochaine expérience** : mesurer l'AUROC de chaque signal pour prédire « score ≤ 50 » à partir des sorties du mono 3B sur dev (cible : 43 % des items ≤ 50 sur le sous-ensemble `ref1`).

#### B5. Fast-path (court-circuit vers le petit modèle)
- **Principe** : envoyer directement les requêtes jugées simples au petit modèle, sans vérification.
- **Dans le dépôt** : `query_local_fast_ollama`, `FAST_PREFIXES`. Harnais, 808 items : route factuelle de ref3 **58,0 contre 58,2 pour le mono 3B** (76 items) ; **80,6 pour le 27B seul** sur 42 de ces items. Mesures antérieures (runs `moa_qwen38_supreme_*`) : 56,3 contre 56,0, et 70,4 pour le 27B. Latence ≈ 2 s.
- **Statut** : dépôt ❌ NÉGATIF en qualité (reproduit le mono 3B ; −20 points face au 27B) ; ✅ gain de latence réel · littérature : c'est une cascade sans signal de confiance, donc sans garantie.
- **Leçon** : le routeur lexical ne sait pas reconnaître les items « faciles » : le 27B y gagne encore 20 points. Ne garder le fast-path que **couplé à un contrôle** (B3/B4) ou pour des classes où le 3B est prouvé suffisant sur dev.

#### B6. Personas spécialisées par catégorie
- **Principe** : un prompt système « expert X » par route.
- **Dans le dépôt** : comparaison directe avec le **27B seul sur les mêmes items** (§3.1) : architecture système 57,5 contre 83,0 (46 items), politique 65,7 contre 86,0 (17), logique non monotone 28,8 contre 93,0 (4). Sur la route **générique**, ref3 égale le 27B seul (82,4 contre 82,8). Refus du type « As a Principal Distributed Systems Architect, I refuse… » (35 refus contre 0 pour le 27B seul). Tâche réécrite (`alpaca:579`).
- **Statut** : dépôt ❌ **NÉGATIF, confirmé** (a posteriori, mais −20 à −25 points face au même modèle sans persona, cohérent sur toutes les routes) · littérature 📙 (les personas ont des effets faibles et instables).
- **Leçon** : **prompt système générique, sans persona** ; ne spécialiser que le *format* de sortie, jamais le rôle. C'est le gain « gratuit » le plus sûr du dépôt : il supprimerait l'essentiel de l'écart de −12,8 entre ref3 et le 27B seul.

### Famille C — Vote, sélection et vérificateurs appris

#### C1. Auto-cohérence (vote majoritaire)
- **Principe** : N raisonnements échantillonnés, puis la réponse finale la plus fréquente.
- **Papiers** : [Self-Consistency, arXiv:2203.11171] ; [More Agents, arXiv:2402.05120] (un ensemble de Llama2-13B égale ≈ Llama2-70B).
- **Dans le dépôt** : [`condorcet.py`](../local_llm_adk/collective_agents/condorcet.py) ; non mesuré.
- **Statut** : dépôt 🔬 · littérature 📗 **pour les réponses à forme exacte** (nombre, choix, code testable) ; inapplicable tel quel au texte libre.
- **Coût** : N échantillons en lot (F4), extraction de réponse triviale.
- **Prochaine expérience** : sur un sous-ensemble dev à réponse exacte (calculs, QCM). Comparer N = 1, 3, 5 en qualité et en latence.

#### C2. Auto-cohérence universelle (USC)
- **Principe** : le modèle choisit lui-même la réponse **la plus cohérente** parmi N réponses libres.
- **Papiers** : [USC, arXiv:2311.17311].
- **Dans le dépôt** : —.
- **Statut** : dépôt — · littérature 📗 (résumé, questions ouvertes).
- **Coût** : un appel de sélection (préremplissage de N réponses, décodage de quelques tokens).
- **Prochaine expérience** : couplée à A4.

#### C3. Arrêt anticipé et auto-cohérence adaptative
- **Principe** : échantillonner progressivement et s'arrêter dès que le vote est stable.
- **Papiers** : [Adaptive-Consistency, arXiv:2305.11860] (jusqu'à 7,9× moins d'échantillons, perte inférieure à 0,1 %) ; [ESC, arXiv:2401.10480] (−80,1 % d'échantillons sur GSM8K).
- **Dans le dépôt** : —.
- **Statut** : dépôt — · littérature 📗.
- **Coût** : **réduit directement la latence moyenne** des schémas C1/A2 : les questions faciles s'arrêtent à 2 échantillons concordants.
- **Prochaine expérience** : ajouter une règle d'arrêt (2 réponses concordantes → stop) à C1.

#### C4. Vote pondéré optimal (Nitzan-Paroush, log-odds)
- **Principe** : pondérer chaque agent par `log(p_i/(1−p_i))`, `p_i` étant sa précision par type de tâche.
- **Papiers** : [Nitzan & Paroush 1982, DOI:10.2307/2526438] ; [Condorcet 1785].
- **Dans le dépôt** : [`dag_voting_nitzan_paroush_gating.py`](../local_llm_adk/architectures/dag_voting_nitzan_paroush_gating.py) et une vingtaine de fichiers. Les `p_i` sont des **a priori codés en dur** (`accuracy_prior: 0.92`), et la famille réinjectait la clé de réponse (fuite F2) jusqu'au 26/09.
- **Statut** : dépôt ⚠️ NON PROBANT · littérature 📓 optimalité théorique **sous indépendance**, rarement satisfaite par les LLM.
- **Prochaine expérience** : seulement avec des `p_i` estimées sur dev par catégorie et des agents dont la co-défaillance est mesurée.

#### C5. Best-of-N avec vérificateur appris (ORM, PRM, vérificateur génératif)
- **Principe** : générer N réponses et choisir celle que préfère un **modèle de récompense**.
- **Papiers** : [Let's Verify Step by Step, arXiv:2305.20050] ; [GenRM, arXiv:2408.15240] (best-of-N GSM8K de 73 % à 93,4 %) ; [Snell, arXiv:2408.03314] ; [1B > 405B, arXiv:2502.06703].
- **Dans le dépôt** : —.
- **Statut** : dépôt — · littérature 📗 en maths et code ; 📙 en instruction générale (modèles de récompense ouverts de 1 à 8 B existants).
- **Coût** : un modèle de récompense de 1 à 2 B évalue N réponses (surtout du préremplissage), soit quelques secondes.
- **Risques** : *reward hacking* (le vérificateur favorise la longueur ou le style) ; même famille que le juge (biais d'auto-préférence).
- **Prochaine expérience** : best-of-4 3B avec un modèle de récompense ouvert quantifié en GGUF, contre le mono 3B, sur dev.

#### C6. Mesure de co-défaillance et sélection des membres
- **Principe** : avant d'assembler, mesurer sur dev la corrélation des erreurs entre membres candidats et ne garder que les paires décorrélées.
- **Papiers** : [Kuncheva & Whitaker 2003, DOI:10.1023/A:1022859003006].
- **Dans le dépôt** : `compute_co_failure_rate` existe dans `base_architecture.py`. Les valeurs historiques (ρ = 0,342…) sont NON PROBANTES (heuristique).
- **Statut** : dépôt 🔬 · littérature 📗 (méthodologie).
- **Prochaine expérience** : prérequis de A3 et C4. Faire tourner les petits modèles seuls sur `dev42` et calculer la matrice des co-échecs (score ≤ 50).

### Famille D — Vérification, outils et ancrage

#### D1. Programme exécuté (PAL / PoT) et bac à sable
- **Principe** : le modèle écrit du code, un interpréteur calcule. On élimine les erreurs arithmétiques des petits modèles.
- **Papiers** : [PAL, arXiv:2211.10435] ; [PoT, arXiv:2211.12588] ; [Toolformer, arXiv:2302.04761] ; [petits modèles faibles en outils : planificateur / appelant / résumeur, arXiv:2401.07324].
- **Dans le dépôt** : [`safe_probe_harness.py`](../local_llm_adk/grounding/safe_probe_harness.py) et les outils `adk_sandbox_code_calculator` de supreme. Dans ref3, le calculateur ne s'est déclenché que sur 9/808 items, sans ablation. Les réponses ISS et géostationnaire pré-résolues ont été **retirées** le 26/09 : tous les anciens scores canoniques sont gonflés.
- **Statut** : dépôt ⚠️ NON PROBANT (historique) / 🔬 (effet propre) · littérature 📗 en maths et calcul.
- **Coût** : l'exécution Python prend quelques ms ; le coût est celui du code généré (≈ 100–200 tokens).
- **Risques** : sortie d'outil brute dans la réponse (`alpaca:410`, `alpaca:313` : 0/100) ; il faut **toujours** reformuler en langage naturel après exécution.
- **Prochaine expérience** : ablation outil activé / désactivé sur les items dev à calcul, avec le filtre anti-sortie brute.

#### D2. Tests unitaires et contrôle AST (code)
- **Principe** : valider la syntaxe (AST) et exécuter des tests avant de retenir un candidat de code. C'est l'oracle de vérification le plus fiable.
- **Papiers** : [Monkeys, arXiv:2407.21787] (couverture et sélection par tests).
- **Dans le dépôt** : `safe_probe_harness_ast` (16/808 déclenchements dans ref3). DeepSWE : le résultat « +18,7 de composite » utilisait le gold patch dans le prompt (F3, corrigé le 26/09) → NON PROBANT.
- **Statut** : dépôt ⚠️ NON PROBANT · littérature 📗.
- **Prochaine expérience** : DeepSWE purgé, best-of-N 3B + tests contre mono 3B, avec exécution réelle des tests (runner à réécrire).

#### D3. Chaîne de vérification (CoVe)
- **Principe** : rédiger, planifier des questions de vérification, y répondre **indépendamment** du brouillon, puis réviser.
- **Papiers** : [CoVe, arXiv:2309.11495].
- **Dans le dépôt** : `topo_new_18_chain_of_verification_cove_moa` ; non mesuré.
- **Statut** : dépôt 🔬 · littérature 📗 (réduction des hallucinations de listes et de faits).
- **Coût** : quatre étapes séquentielles, mais les questions de vérification sont indépendantes et **parallélisables** (F4).
- **Prochaine expérience** : sur les items « liste / factuel » où le mono 3B hallucine (12,9 % ≤ 25 sur s808).

#### D4. Auto-raffinement et réflexion sans signal externe
- **Principe** : le modèle critique puis réécrit sa propre réponse, sur plusieurs passes.
- **Papiers** : [Self-Refine, arXiv:2303.17651] ; [Reflexion, arXiv:2303.11366] ; mais [**LLMs Cannot Self-Correct Reasoning Yet**, arXiv:2310.01798] : sans retour externe, la correction échoue et dégrade parfois.
- **Dans le dépôt** : `reflection_level` (LOW à HIGH) dans [`top3_architectures.py`](../local_llm_adk/architectures/top3_architectures.py) et supreme. Chaque niveau ajoute 7 à 28 s, pour un gain jamais démontré. ref3 tournait en `NONE`.
- **Statut** : dépôt ⚠️ / 🔬 · littérature 📕 pour le raisonnement sans oracle ; 📙 pour le style.
- **Leçon** : ne réfléchir **que** sur la base d'un signal externe (test échoué, calcul divergent, désaccord entre échantillons).

#### D5. Sentinelle de complétude / liste de contrôle
- **Principe** : vérifier que la réponse couvre les points demandés et compléter sinon.
- **Dans le dépôt** : [`completeness_sentinel.py`](../local_llm_adk/collective_agents/completeness_sentinel.py). **Historiquement alimentée par `required_facts`, donc par la réponse attendue (fuite F2)** : retiré de 77 fichiers le 26/09. Remplacée par [`prompt_checklist.py`](../local_llm_adk/architectures/prompt_checklist.py), qui extrait les points **de l'énoncé seul**, désactivée par défaut (`MOA_PROMPT_CHECKLIST=1`).
- **Statut** : dépôt ⚠️ NON PROBANT (historique) / 🔬 (version propre) · littérature — (proche de CoVe).
- **Prochaine expérience** : ablation `MOA_PROMPT_CHECKLIST=1` sur dev, avec contrôle de la longueur (risque de bourrage de mots-clés).

#### D6. Ancrage par recherche (RAG, HyDE)
- **Principe** : récupérer des passages pertinents et les injecter dans le contexte.
- **Papiers** : HyDE et reranking (non détaillés ici) ; sans objet sur AlpacaEval, qui n'a pas de corpus de référence.
- **Dans le dépôt** : [`extreme_context_engine.py`](../local_llm_adk/context/extreme_context_engine.py), Titan, et l'ancrage de supreme (`grounding_applied` sur 111/808 items, non contrôlé). **Effets de bord observés** : réponses en français, texte « sandbox python ADK » dans la sortie.
- **Statut** : dépôt ⚠️ NON PROBANT / 🔬 · littérature 📗 pour le QA à base de connaissances ; hors sujet pour l'instruction générale.
- **Leçon** : désactiver par défaut sur l'instruction générale ; ne l'activer que pour des tâches documentaires avec un corpus réel.

---

### Famille E — Raisonnement et contrôle de la longueur (le levier « tokens »)

#### E1. Modèles « pensants » et budget de pensée
- **Principe** : laisser le modèle raisonner (`<think>`) avant de répondre, en bornant le raisonnement.
- **Papiers** : [DeepSeek-R1, arXiv:2501.12948 ; Nature 645, DOI:10.1038/s41586-025-09422-z] (distillation du raisonnement vers des modèles de 1,5 à 70 B) ; [Qwen3, arXiv:2505.09388] (modes pensée / non-pensée).
- **Dans le dépôt** : `--reasoning off` pour tous les modèles sauf deepseek/r1 (`--reasoning-budget 512`, [`llama_server_manager.py`](../local_llm_adk/inference/llama_server_manager.py)) ; `sanitize_thinking_output`. Historique : la pensée consommait `max_tokens=1500` (scores de 5 à 35) ; plus de 600 mots de pensée sont corrélés à l'échec ; le budget de 512 coûtait 35 à 45 s par prompt.
- **Statut** : dépôt ⚠️ (historique hors harnais) ; pensée activée ou non jamais comparée dans le harnais · littérature 📗 en maths et code ; 📙 en instruction générale.
- **Coût** : à 12 tok/s (27B), 512 tokens de pensée valent 43 s, soit **−34 points de composite**. Sur un 3B (57–99 tok/s), 5 à 9 s.
- **Leçon** : pensée **uniquement** sur les routes vérifiables, avec un budget court (100–250 mots, là où se situaient les meilleurs scores historiques).

#### E2. Chaîne de brouillon et budgets de tokens par problème
- **Principe** : raisonner en notes très courtes (*Chain of Draft*) ou fixer un budget de tokens adapté à la difficulté.
- **Papiers** : [Chain of Draft, arXiv:2502.18600] (précision égale ou supérieure à la CoT avec 7,6 % des tokens) ; [TALE, arXiv:2412.18547].
- **Dans le dépôt** : —.
- **Statut** : dépôt — · littérature 📗 (tâches de raisonnement).
- **Coût** : **gain de latence direct**, proportionnel aux tokens économisés, puisque le décodage est limité par la bande passante.
- **Prochaine expérience** : consigne CoD sur la route raisonnement, en comparant tokens et qualité.

#### E3. Plafonds `max_tokens` par catégorie et pénalités anti-boucle
- **Principe** : borner la sortie par type de tâche ; `presence_penalty` / `frequency_penalty` contre les listes infinies.
- **Dans le dépôt** : `MAX_TOKENS_MAP` (350 tokens pour le factuel, 2 048 pour la synthèse) et pénalités de 0,3 (26/09). Avant : plancher de 1 024 tokens sans pénalité, d'où des boucles de 1 800 à 3 100 tokens et 200 à 300 s perdues. Effet isolé jamais mesuré.
- **Statut** : dépôt 🔬 (effet de latence évident, effet qualité inconnu) · littérature —.
- **Risques** : un plafond trop bas tronque la réponse (voir E4).

#### E4. Troncature et élagage agressifs de la sortie
- **Principe** : couper et élaguer le texte pour réduire latence et tokens.
- **Dans le dépôt** : ref4 (300 tokens, température 0,1, découpe DOM, déduplication DPP) : **−10,1 points [−12,2 ; −8,0]** face au mono 3B sur 807 paires (165 mots contre 288 ; vicuna −30,1). Le juge sanctionne le manque de profondeur.
- **Statut** : dépôt ❌ **RÉFUTÉ**.
- **Leçon** : réduire les tokens **de raisonnement et de remplissage**, jamais le contenu utile de la réponse.

### Famille F — Accélération de l'inférence sur Apple Silicon

#### F1. Moteur d'inférence : llama.cpp (Metal) / Ollama / MLX / vLLM
- **Principe** : choisir le moteur qui atteint le mieux le plafond de bande passante et offre lots, cache et décodage spéculatif.
- **Références** : [llama.cpp / GGUF, github.com/ggml-org/llama.cpp] ; [MLX, github.com/ml-explore/mlx] ; [vLLM / PagedAttention, arXiv:2309.06180] (CUDA d'abord) ; [SGLang, arXiv:2312.07104].
- **Dans le dépôt** : llama-server (port 8088) et Ollama (11434). llama.cpp décode 7 à 25 % plus vite sur les petits modèles et Ollama consomme 1,8 Go de plus (mmproj) ([rapport](rapport_benchmark_llama_cpp_vs_ollama.md)). vLLM et MLX : analyses théoriques seulement ([rapport](rapport_analyse_vllm_diffusion_mamba_architectures.md), client [`vllm_server.py`](../local_llm_adk/models/vllm_server.py) avec repli).
- **Statut** : dépôt ✅ llama.cpp préféré (vitesse et mémoire, micro-banc) ; 🔬 MLX (mlx-lm propose quantification 4 bits, LoRA et décodage spéculatif) · littérature —.
- **Prochaine expérience** : micro-banc mlx-lm contre llama.cpp sur qwen2.5 3B (tok/s, lots) avant toute migration.

#### F2. Quantification des poids et du cache KV
- **Principe** : réduire les octets lus par token (poids) et la mémoire du contexte (KV).
- **Papiers** : [GPTQ, arXiv:2210.17323] ; [AWQ, arXiv:2306.00978] ; [SmoothQuant, arXiv:2211.10438] ; [QuIP#, arXiv:2402.04396] ; k-quants de llama.cpp (PR #1684) ; [KIVI (KV 2 bits), arXiv:2402.02750].
- **Dans le dépôt** : Q4_K_M pour le 27B et le 35B ; KV `-ctk q8_0 -ctv q8_0`. Le dense 27B bat le MoE 35B-A3B (91,74 contre 68,62, 50 prompts, ancien juge : **indicatif**).
- **Statut** : dépôt ✅ (réglage mémoire) ; comparaisons de niveaux de quantification 🔬 · littérature 📗.
- **Compromis** : les petits modèles souffrent plus de la quantification. Un 3B en Q8_0 (≈ 3,3 Go) décode ≈ 1,7 fois moins vite qu'en Q4_K_M mais peut gagner en qualité : **à mesurer**, car cela peut changer le meilleur membre (A2).

#### F3. FlashAttention
- **Principe** : attention exacte, économe en mémoire, qui accélère le préremplissage des longs contextes (important pour l'agrégateur).
- **Papiers** : [FlashAttention, arXiv:2205.14135] ; [FlashAttention-2, arXiv:2307.08691].
- **Dans le dépôt** : `-fa on`.
- **Statut** : dépôt ✅ activé (non mesuré isolément) · littérature 📗.

#### F4. Décodage parallèle : slots (`-np`), traitement par lots continu, requêtes n-uplées
- **Principe** : décoder plusieurs séquences **dans le même pas**. Les poids sont lus une fois, d'où un débit agrégé multiplié et une latence par séquence presque inchangée tant que le calcul n'est pas saturé.
- **Papiers** : [Orca, OSDI 2022] (lots continus au niveau de l'itération) ; [vLLM, arXiv:2309.06180].
- **Dans le dépôt** : **`-np 1` codé en dur** (`llama_server_manager.py`), et le harnais force `--workers 1`. Paralléliser côté client ne fait donc que mettre en file. Ollama dispose de `OLLAMA_NUM_PARALLEL`.
- **Statut** : dépôt 🔬 **À DÉMONTRER, levier n° 1** · littérature 📗 (serveurs GPU) ; sur Metal, gain attendu par la physique (§2.5), **non mesuré**.
- **Coût** : le contexte est partagé entre les slots (`-c 8192` avec `-np 4` donne 2 048 par slot) : augmenter `-c` en conséquence (KV en q8_0).
- **Risques** : sur le 27B, le calcul peut saturer plus vite ; ne pas mélanger avec un autre run (contention).
- **Prochaine expérience** : micro-banc `-np 1/2/4/8` × {0,5B ; 3B ; 27B}, mesurant le débit agrégé et la latence par requête pour 300 tokens. Puis un Self-MoA N = 4 en parallèle, contre le mono.

#### F5. Cache de préfixe et réutilisation du KV entre agents
- **Principe** : les proposeurs partagent le même énoncé. Si le préfixe commun est placé **en tête** (avant le rôle spécifique), son KV est calculé une fois.
- **Papiers** : [SGLang / RadixAttention, arXiv:2312.07104] ; [PagedAttention].
- **Dans le dépôt** : `cache_prompt` côté llama-server ; TTFT à chaud de 5,7 à 13,4 ms contre 0,3 à 0,8 s à froid (micro-banc du 12/09) ; [`prefix_cached_speculative_omni_moa.py`](../local_llm_adk/architectures/prefix_cached_speculative_omni_moa.py) mesuré seulement avec des juges locaux.
- **Statut** : dépôt ✅ gain de TTFT (micro-banc) ; 🔬 effet de bout en bout · littérature 📗.
- **Leçon de conception** : ordonner les prompts selon « contexte commun → énoncé → consigne propre à l'agent ». Avec `-np`, vérifier si la version de llama.cpp partage le KV entre slots (option de KV unifié : **à vérifier selon la version**).

#### F6. Décodage spéculatif (modèle brouillon, têtes Medusa / EAGLE, lookahead, recherche dans le prompt)
- **Principe** : un modèle bon marché propose γ tokens et le modèle cible les vérifie **en un seul passage** (limité par la bande passante, donc presque au prix d'un token). La distribution est **exactement** celle de la cible : c'est sans perte. Gain attendu : `(1 − α^(γ+1)) / ((1 − α)(γ·c + 1))`, avec α le taux d'acceptation et c le coût relatif du brouillon.
- **Papiers** : [Leviathan et al., arXiv:2211.17192] ; [Chen et al., arXiv:2302.01318] ; [Medusa, arXiv:2401.10774] (2,2 à 3,6×) ; [EAGLE, arXiv:2401.15077], [EAGLE-2, arXiv:2406.16858], [EAGLE-3, arXiv:2503.01840] (jusqu'à 6,5×) ; [Lookahead, arXiv:2402.02057] (sans brouillon, jusqu'à 1,8×) ; [Prompt Lookup Decoding, github.com/apoorvumang/prompt-lookup-decoding].
- **Dans le dépôt** : **non implémenté** (aucun `--model-draft`). Les noms « arbitrage spéculatif » et « speculative router » désignent des cascades, pas du décodage spéculatif.
- **Statut** : dépôt — · littérature 📗.
- **Application au MoA** :
  - **agrégateur 27B + brouillon qwen2.5 0,5B ou 3B** : c ≈ 0,03 à 0,12 ; gain potentiel de 1,5 à 2,5× sur le goulot du système. **La compatibilité du vocabulaire Qwen3.8 / Qwen2.5 est à vérifier.**
  - **3B + brouillon 0,5B** (même tokenizer Qwen2.5) : c ≈ 0,2, gain plus modeste.
  - **Recherche dans le prompt pour l'agrégateur** : il recopie largement les réponses des proposeurs, donc les n-grammes du prompt sont d'excellents brouillons (gratuits).
- **Importance réévaluée (§3.2)** : le 27B seul obtient 82,8 mais ne rapporte que 0,38 pt/s. Il lui faut une accélération de **×2,3** pour égaler le mono 3B en composite. Le décodage spéculatif est le seul levier **sans perte de qualité** qui puisse fournir une grande part de ce facteur ; le reste doit venir d'un contrôle de longueur (871 tokens générés en moyenne aujourd'hui).
- **Prochaine expérience** : `llama-server -m 27B -md qwen2.5-0.5b --draft-max 8` (en mode `--models-dir`, compatibilité à vérifier) : mesurer tok/s et α sur 20 prompts dev. La qualité est inchangée par construction. **À lancer dès la fin de `ref1`** (GPU occupé jusque-là).

#### F7. Cascades spéculatives
- **Principe** : fusionner cascade et décodage spéculatif. Le petit modèle écrit ; le grand vérifie par blocs et ne reprend la main que là où il diverge.
- **Papiers** : [Faster Cascades via Speculative Decoding, arXiv:2405.19261].
- **Dans le dépôt** : —.
- **Statut** : dépôt — · littérature 📗 (TPU / GPU).
- **Intérêt** : qualité proche du grand modèle, avec une latence proche du petit sur les segments faciles. Implémentation non triviale dans llama.cpp : priorité moyenne.

#### F8. Résidence multi-modèles en mémoire unifiée et gestion de la contention
- **Principe** : garder tous les membres chargés pour éviter les rechargements, en sachant que deux modèles qui décodent simultanément se partagent la bande passante.
- **Papiers** : [LLM in a flash, arXiv:2312.11514] (utile seulement quand le modèle dépasse la RAM : inutile à 48 Go pour ces tailles).
- **Dans le dépôt** : `--models-max 4` (mode routeur `--models-dir`) ; 27B + 3B ≈ 19,6 Go ; règle du skill : **un seul run lourd à la fois**.
- **Statut** : dépôt ✅ (règle opérationnelle validée par les incidents) · littérature —.
- **Leçon** : dans un MoA, faire tourner les proposeurs **sur le même modèle en lot** (F4) plutôt que plusieurs modèles simultanés qui se disputent la bande passante.

#### F9. Mélange d'experts interne (MoE) comme alternative au MoA
- **Principe** : un modèle MoE n'active que k experts par token (≈ 3 B actifs sur 35 B), donc il décode vite pour une capacité totale élevée. C'est un « MoA appris dans les poids ».
- **Papiers** : [Shazeer et al., arXiv:1701.06538] ; [Mixtral, arXiv:2401.04088].
- **Dans le dépôt** : Qwen3.6-35B-A3B à 41,5 tok/s ; qualité 68,62 contre 91,74 pour le 27B dense (50 prompts, juge 3.6, T=1 : **non comparable au harnais**) ([rapport](rapport_benchmark_qwen3_6_35b.md)).
- **Statut** : dépôt 🔬 (à re-mesurer au harnais contre le mono 3B) · littérature 📗.
- **Intérêt** : **candidat naturel pour l'étage fort d'une cascade** (3B → 35B-A3B), ou comme mono concurrent à battre. Il décode ≈ 3,5 fois plus vite que le 27B : s'il conserve ne serait-ce que +15 points face au 3B pour ≈ 20 s, son rendement (≈ 0,8–1 pt/s) atteindrait le seuil de rentabilité que le 27B manque (§3.2). **Priorité relevée** par l'analyse oracle.

#### F10. Modèles de langage à diffusion discrète
- **Principe** : générer par débruitage parallèle de blocs de tokens plutôt que token par token.
- **Papiers** : [MDLM, arXiv:2406.07524] ; [SEDD, arXiv:2310.16834] ; [Block Diffusion, arXiv:2503.09573] ; [LLaDA, arXiv:2502.09992] ; [Mercury, arXiv:2506.17298] (1 109 tok/s sur H100) ; [Dream 7B, arXiv:2508.15487].
- **Dans le dépôt** : Diffusion Gemma 26B-A4B ([`diffusion_gemma.py`](../local_llm_adk/models/diffusion_gemma.py), [expériences](../DIFFUSION_GEMMA_EXPERIMENTS.md)) : 16,5 tok/s en diffusion par blocs contre 5 tok/s en autorégressif. Modes d'échec : effondrement « the the the », dépassement mémoire Metal. Jamais utilisé comme agent.
- **Statut** : dépôt 🔬 · littérature 📗 pour la vitesse (GPU) ; 📙 pour la qualité.
- **Intérêt** : proposeur ou brouillon rapide à terme ; immature sur Metal aujourd'hui.

#### F11. Compression du prompt de l'agrégateur
- **Principe** : compresser les réponses des proposeurs avant l'agrégation pour réduire le préremplissage (critique sur le 27B à 24–122 tok/s).
- **Papiers** : [LLMLingua, arXiv:2310.05736] ; [LongLLMLingua, arXiv:2310.06839] ; [LLMLingua-2, arXiv:2403.12968].
- **Dans le dépôt** : —.
- **Statut** : dépôt — · littérature 📗.
- **Prochaine expérience** : seulement si A7 devient pertinent.

#### F12. Sortie anticipée par token (CALM)
- **Principe** : arrêter le calcul à une couche intermédiaire quand le token est « facile ».
- **Papiers** : [CALM, arXiv:2207.07061].
- **Dans le dépôt / faisabilité** : non disponible dans llama.cpp ni avec les modèles standard (nécessite un entraînement spécifique). **Hors de portée.**

### Famille G — Optimisation des modèles eux-mêmes

#### G1. Choisir le meilleur petit modèle (et combler le trou 7–8 B)
- **Principe** : le Self-MoA et les cascades valent ce que vaut leur meilleur membre. La **qualité du membre est le premier facteur**.
- **Papiers** : [Qwen2.5, arXiv:2412.15115] ; [Qwen3, arXiv:2505.09388] ; [Llama 3, arXiv:2407.21783] ; [SmolLM2, arXiv:2502.02737] ; [Phi-3, arXiv:2404.14219] ; [Phi-4, arXiv:2412.08905] ; [Gemma 3, arXiv:2503.19786] ; revues [arXiv:2409.15790], [arXiv:2411.03350], [arXiv:2410.20011].
- **Dans le dépôt** : qwen2.5 0,5b/3b, llama3.2 1b, smollm2 1,7b, deepseek-r1 1,5b, qwen3.6 35B-A3B, qwen3.8 27B. **Aucun modèle de 4 à 8 B** : un 7–8 B en Q4 (≈ 4,5 Go, ≈ 40 tok/s estimés) est probablement le **mono concurrent le plus redoutable** pour un MoA de 3B, et le meilleur membre possible.
- **Statut** : dépôt 🔬 · littérature 📗.
- **Nouveau (27B partiel)** : la frontière mono comporte désormais deux points mesurés, 3B (65,4 à 6,9 s) et 27B (82,8 à 73 s, 204 items). Le trou entre les deux est exactement la zone où se joue le composite. Pour battre le mono 3B (composite 54,1 sur s808) avec ≈ 350 mots, un modèle doit atteindre Q ≥ 69 à 10 s, Q ≥ 73 à 15 s, Q ≥ 77 à 20 s. Un 7–8 B à ≈ 40 tok/s estimés (≈ 10–15 s par réponse) est le candidat le plus plausible pour **dominer les deux** points mesurés.
- **Prochaine expérience** : mesurer au harnais Qwen3-4B/8B (mode non-pensée), Qwen2.5-7B, Gemma-3-4B, Phi-4-mini et le MoE 35B-A3B sur `dev42` (qualité, latence) pour fixer la frontière de Pareto mono **avant** de concevoir un MoA.

#### G2. Distillation et affinage LoRA du petit modèle (sur rôle d'agrégateur ou de réponse)
- **Principe** : entraîner le 3B à imiter les sorties du 27B ou de l'agrégateur (distillation de séquences). Le système se réduit à un seul appel rapide.
- **Papiers** : [Hinton et al., arXiv:1503.02531] ; [Distilling Step-by-Step, arXiv:2305.02301] ; [DeepSeek-R1 distill, arXiv:2501.12948].
- **Dans le dépôt** : — (mlx-lm permet la LoRA locale sur M4 Pro).
- **Statut** : dépôt — · littérature 📗.
- **Contrainte de rigueur** : données d'entraînement **disjointes** des suites dev/holdout (G3), sinon c'est une fuite.
- **Intérêt** : fort à moyen terme (latence du mono, qualité tirée vers le haut) ; coût d'ingénierie élevé.

#### G3. Fusion de modèles (TIES, DARE, soupes) : un « ensemble » à latence nulle
- **Principe** : moyenner ou fusionner les poids de plusieurs affinages d'un même modèle de base. On obtient un seul modèle, donc un seul passage.
- **Papiers** : [Task Arithmetic, arXiv:2212.04089] ; [TIES-Merging, arXiv:2306.01708] ; [DARE, arXiv:2311.03099] ; [Model Soups, arXiv:2203.05482].
- **Dans le dépôt** : —.
- **Statut** : dépôt — · littérature 📗 (même architecture de base requise, par exemple Qwen2.5-3B instruct / coder / math).
- **Prochaine expérience** : fusion TIES de Qwen2.5-3B-Instruct et Qwen2.5-Coder-3B (outil mergekit) contre l'Instruct seul, sur dev. Latence identique au mono.

### Famille H — Mémoire, représentation des connaissances, auto-amélioration

#### H1. JTMS / ATMS / révision AGM / tableau noir
- **Principe** : maintenir un graphe de justifications (quelles croyances dépendent de quelles prémisses), réviser proprement en cas de contradiction (postulats AGM), et coordonner les agents par un tableau noir partagé.
- **Papiers** : [Doyle 1979, JTMS, DOI:10.1016/0004-3702(79)90008-0] ; [de Kleer 1986, ATMS, DOI:10.1016/0004-3702(86)90080-9] ; [AGM 1985, DOI:10.2307/2274239] ; [Hearsay-II, DOI:10.1145/356810.356816] ; Nii 1986 (*AI Magazine*, non vérifié).
- **Dans le dépôt** : [`jtms.py`](../local_llm_adk/epistemic/jtms.py), [`blackboard.py`](../local_llm_adk/epistemic/blackboard.py). Dans ref3 : **décoratif** (`jtms_verified_nodes=2` sur tous les items), sans ablation.
- **Statut** : dépôt 🔬 · littérature 📓 pas de preuve empirique de gain sur les benchmarks LLM.
- **Intérêt** : pertinent pour des dialogues multi-tours avec révision de croyances (triplets AGM) ; pas pour l'instruction générale en un tour.

#### H2. Mémoires persistantes Cold/Warm (shards)
- **Principe** : mémoriser les réponses passées et les réutiliser.
- **Dans le dépôt** : [`tri_tier_epistemic_shard.py`](../tri_tier_epistemic_shard.py). En WARM, le système **mémorise les prompts de test** (0,0004 s, composite 98,8) ; les clés sont encore calquées sur des items de benchmark (remédiation F4 non faite).
- **Statut** : dépôt ❌ **INVALIDE** (mémorisation ; aucun score WARM n'est une preuve) · littérature — (légitime seulement pour un cache de requêtes réelles répétées, jamais pour l'évaluation).

#### H3. Auto-amélioration récursive, hill climbing, recherche d'architecture
- **Principe** : faire varier automatiquement la topologie ou les prompts et garder ce qui améliore le score.
- **Papiers** : [Archon, arXiv:2409.15254] (+15,1 % en moyenne par recherche d'architecture d'inférence) ; DSPy (arXiv:2310.03714) et TextGrad (arXiv:2406.07496), non vérifiés ici ; [AI co-scientist, arXiv:2502.18864].
- **Dans le dépôt** : ref4 (System-3 M100) en départ à froid : **−10,1 points** contre le mono 3B (holdout −10,5). Ce n'est qu'un qwen2.5:3b bridé et élagué, et il contient encore des branches canoniques codées en dur dans [`run_autonomous_10_loops_rsi_agent.py`](../run_autonomous_10_loops_rsi_agent.py). Les scores historiques de 96 à 99 sont NON PROBANTS (référence injectée, shard WARM).
- **Statut** : dépôt ❌ RÉFUTÉ pour System-3 ; méthodologie de recherche 🔬 · littérature 📗 (Archon), à condition d'avoir un **holdout** et une **pénalité de latence**.
- **Leçon** : une recherche automatique sur un jeu contaminé ou sans holdout **surapprend le benchmark** (malédiction du gagnant). Toujours `dev*` pour chercher, `holdout*` une seule fois pour confirmer.

### Famille I — Idées issues des tournois Co-Scientist (à démontrer)

| Idée (code / rapport) | Concept sous-jacent | Papiers liés | Statut |
|---|---|---|---|
| Asymétrie « P ≠ NP » générer / vérifier | Best-of-N + oracle (§2.2) | [Monkeys], [GenRM], [PRM] | Littérature 📗 (tâches vérifiables) ; dépôt ⚠️ (DeepSWE contaminé) |
| Consensus par laplacien de faisceau (TDSA, `cosci2_05`) | Faisceaux cellulaires : cohérence locale / globale des affirmations entre agents | [Hansen & Ghrist, arXiv:1808.01513] ; [Neural Sheaf Diffusion, arXiv:2202.04579] | 📓 théorique ; 🔬 ([`cosci2_top10_architectures.py`](../local_llm_adk/architectures/cosci2_top10_architectures.py)) |
| Treillis de sagas (`cosci2_04`) | Transactions longues avec compensation (retour arrière d'étapes de raisonnement) | [Sagas, DOI:10.1145/38713.38742] | 📓 ; 🔬 |
| Diffusion discrète + remplissage (`cosci2_01`) | Réécriture parallèle de segments | [MDLM], [Block Diffusion] | 📓 ; 🔬 |
| GDKRE (réseaux de réactions chimiques cinétiques) | Dynamique de populations de réponses | — | 📓 ; aucun code ([rapport](2026-09-27_analyse_tournoi_coscientist_slm_super_additif_gdkre.md)) |

Ces idées ont obtenu des Elo élevés (≈ 2 000) en tournoi, **ce qui mesure l'originalité perçue, pas l'efficacité**. Aucune n'a été mesurée. Leur coût d'implémentation est élevé et leur rapport gain/latence inconnu.

### Famille J — Méthodologie d'évaluation (prérequis de toute conclusion)

| Élément | Concept / papier | Dans le dépôt | Statut |
|---|---|---|---|
| Juge externe hors famille testée | Biais d'auto-préférence [arXiv:2404.13076] ; biais de juge [arXiv:2306.05685], [arXiv:2305.17926], [arXiv:2410.02736] | Gemini 3.8 Flash, T=0, notation absolue avec référence (sans biais de position) ; replis exclus | ✅ méthode |
| Contrôle de longueur | [LC-AlpacaEval, arXiv:2404.04475] (Spearman avec Arena : 0,94 → 0,98) | Corrélation mots/score faible (−0,13 mono 3B ; +0,07 ref3 ; −0,15 27B) ; écart de longueur 27B/3B non corrélé à l'écart de score (−0,09) ; pas de taux de victoire contrôlé en longueur | ✅ indice / 🔬 LC à ajouter |
| Bruit A/A σ_noise | Statistique appariée, bootstrap, Holm ; σ(n) = max(1, s_AA·√(2/π)/√n + biais) | Jamais mesuré. Outil prêt le 27/09 (`compare_runs.py` : `--noise` répétable, extrapolation en 1/√n, `--sigma`). File [`aa_sigma_noise_queue.py`](../work/aa_sigma_noise_queue.py) : 3 runs A/A du mono 3B sur `dev92` dès la fin de `ref1` (hors fenêtre nocturne) | 🔬 **bloquant** (mesure planifiée) |
| Séparation dev / holdout | Surapprentissage de benchmark [GSM1k, arXiv:2405.00332] | Partition scellée (sha256) ; holdout jamais consommé formellement | ✅ outil, 🔬 usage |
| Sonde contrefactuelle | [GSM-Symbolic, arXiv:2410.05229] | [`perturbation_probe.py`](../.agents/skills/moa-scientific-rigor/scripts/perturbation_probe.py) | ✅ outil, pas encore exécuté sur les champions |
| Contamination et fuites | [arXiv:2310.18018], [arXiv:2310.17623], [arXiv:2406.04244] | `leak_scan` : 0 CRITICAL / 0 HIGH dans `local_llm_adk` ; restes dans les scripts RSI racine | ✅ partiellement |
| Baselines mono complètes | — | mono 3B ✅ (808/808) ; 27B `ref1` en cours (204/808, fin ≈ 28/09 3 h) ; 7–8 B et MoE 35B-A3B absents du harnais | 🔬 **bloquant** (en partie levé) |

---

## 5. Tableau récapitulatif des statuts

| # | Technique | Dépôt | Littérature | Effet principal visé |
|---|---|:---:|:---:|---|
| A1 | MoA en couches | ⚠️ / 🔬 | 📗 (≥ 70 B) / 📙 (faibles) | Qualité |
| A2 | Self-MoA (meilleur modèle × N) | 🔬 | 📗 | Qualité |
| A3 | Essaim hétérogène de petits modèles | ⚠️ | 📕 | Qualité (diversité) |
| A4 | MoA clairsemé / sélection | 🔬 | 📗 | Coût, qualité |
| A5 | LLM-Blender (classement + fusion) | — | 📗 | Qualité |
| A6 | Débat multi-agents | 🔬 | 📙 | Raisonnement |
| A7 | Grand agrégateur + petits proposeurs | 🔬 (improbable, §3.2) | 📗 | Qualité |
| A8 | Squelette de pensée parallèle | — | 📗 vitesse / 📙 qualité | Latence |
| B1 | Routeur lexical / classifieur | ❌ (en l'état) | 📙 | Latence |
| B2 | Routeur appris | — | 📗 | Coût / latence |
| B3 | Cascade à escalade sur confiance | 🔬 (❌ vers le 27B brut, borne oracle) | 📗 | Pareto qualité/latence |
| B4 | Signaux de confiance (entropie sémantique…) | 🔬 | 📗 | Décision d'escalade |
| B5 | Fast-path sans contrôle | ❌ qualité (−20 vs 27B) / ✅ latence | — | Latence |
| B6 | Personas spécialisées | ❌ confirmé (−20 à −25 vs 27B seul) | 📙 | — |
| C1 | Auto-cohérence (vote) | 🔬 | 📗 (réponses exactes) | Qualité |
| C2 | USC | — | 📗 | Qualité (texte libre) |
| C3 | Arrêt anticipé (ESC / adaptatif) | — | 📗 | Latence |
| C4 | Vote pondéré Nitzan-Paroush | ⚠️ | 📓 | Qualité |
| C5 | Best-of-N + vérificateur appris | — | 📗 maths/code / 📙 général | Qualité |
| C6 | Mesure de co-défaillance | 🔬 | 📗 | Sélection des membres |
| D1 | PAL / bac à sable | ⚠️ / 🔬 | 📗 | Exactitude numérique |
| D2 | Tests / AST (code) | ⚠️ | 📗 | Exactitude code |
| D3 | CoVe | 🔬 | 📗 | Hallucinations |
| D4 | Réflexion sans signal externe | ⚠️ / 🔬 | 📕 | — |
| D5 | Sentinelle / liste de contrôle | ⚠️ / 🔬 | — | Complétude |
| D6 | RAG / ancrage | ⚠️ / 🔬 | 📗 (QA documentaire) | Faits |
| E1 | Pensée + budget | ⚠️ | 📗 / 📙 | Raisonnement |
| E2 | Chain of Draft / TALE | — | 📗 | Latence |
| E3 | Plafonds par catégorie + pénalités | 🔬 | — | Latence, boucles |
| E4 | Troncature / élagage agressif | ❌ **RÉFUTÉ** | — | — |
| F1 | llama.cpp vs Ollama vs MLX | ✅ (llama.cpp) / 🔬 (MLX) | — | Débit |
| F2 | Quantification poids / KV | ✅ (réglage) / 🔬 (niveaux) | 📗 | Débit, mémoire |
| F3 | FlashAttention | ✅ activé | 📗 | Préremplissage |
| F4 | Décodage parallèle `-np` / lots | 🔬 | 📗 | **Latence du MoA** |
| F5 | Cache de préfixe partagé | ✅ TTFT / 🔬 bout en bout | 📗 | Latence |
| F6 | Décodage spéculatif | — | 📗 | Latence (sans perte) |
| F7 | Cascades spéculatives | — | 📗 | Pareto |
| F8 | Résidence multi-modèles / contention | ✅ (règle) | — | Stabilité |
| F9 | Modèle MoE comme étage | 🔬 | 📗 | Débit, qualité |
| F10 | LM à diffusion | 🔬 | 📗 vitesse / 📙 qualité | Débit |
| F11 | Compression du prompt d'agrégation | — | 📗 | Préremplissage |
| F12 | Sortie anticipée (CALM) | hors de portée | 📗 | — |
| G1 | Choix du meilleur membre (4–8 B manquants) | 🔬 | 📗 | Qualité |
| G2 | Distillation / LoRA | — | 📗 | Qualité à latence mono |
| G3 | Fusion de modèles | — | 📗 | Qualité à latence mono |
| H1 | JTMS / AGM / tableau noir | 🔬 (décoratif) | 📓 | Cohérence multi-tours |
| H2 | Shards WARM | ❌ **INVALIDE** | — | — |
| H3 | RSI / hill climbing (System-3) | ❌ RÉFUTÉ / 🔬 méthode | 📗 (Archon, avec holdout) | Conception |
| I | Idées Co-Scientist (faisceaux, sagas, GDKRE) | 🔬 | 📓 | — |

**Bilan** : sur 49 techniques, **0 validée** pour l'objectif « MoA de petits modèles meilleur que le mono ». 5 sont validées comme réglages d'infrastructure (F1, F2, F3, F5-TTFT, F8), et 6 sont négatives, réfutées ou invalides (B1, B5, B6, E4, H2, H3-System-3). **Nouveau** : la cascade (B3) et le routage (B2) **vers le 27B brut** sont bornés négativement ou marginalement par l'analyse oracle (§3.2) ; ils restent à démontrer vers un étage plus rapide.

---

## 6. Classement par niveau d'impact attendu

**Critère** : impact attendu sur l'objectif, c'est-à-dire **qualité ≥ au meilleur mono à latence ≤**, pondéré par la **confiance** (littérature + physique d'Apple Silicon + indices du dépôt), avec le **coût d'implémentation** en indication. Estimations d'expert, à confirmer par le programme du §7.

> [!NOTE]
> **Révision du 2026-09-27, 14 h 45** (données `ref1` + analyse oracle du §3.2) : G1 et F9 (étage fort **rapide**) montent ; la cascade B3 descend au rang 5 et ne vise plus le 27B brut ; F6 monte au rang 4, couplé au contrôle de longueur ; A7 descend au niveau 4 ; l'orchestration à personas autour d'un grand modèle rejoint le niveau 0.

### 🥇 Niveau 1 — Impact très élevé (fondations, à faire en premier)

| Rang | Technique | Pourquoi | Effet attendu (ordre de grandeur) | Confiance | Coût |
|:---:|---|---|---|:---:|:---:|
| 1 | **F4 + F5 — Décodage parallèle (`-np N`) + préfixe partagé** | Physique : décodage limité par la bande passante, donc N séquences ≈ le prix d'une. C'est **la condition** pour qu'un MoA ne soit pas N fois plus lent. | Latence d'un MoA à N proposeurs divisée par ≈ 2 à 3,5 (à mesurer) | Élevée (physique, serveurs GPU) | Faible (configuration + micro-banc) |
| 2 | **G1 + F9 — Choisir le meilleur membre et l'étage fort rapide (4–8 B, MoE 35B-A3B)** | Self-MoA : la qualité du membre domine. **Confirmé localement** : complémentarité 3B/27B quasi nulle (oracle 83,7 contre 82,8), et le 27B est trop lent (0,38 pt/s contre 0,8 requis). Un 7–8 B ou le MoE 35B-A3B est probablement le vrai mono à battre **et** le seul étage fort rentable. | Détermine le plafond de toute l'architecture ; Q ≥ 73 à 15 s battrait le mono 3B | Élevée | Faible (téléchargement + `dev42`) |
| 3 | **A2 + A4/C2 + C3 — Self-MoA du meilleur membre, sélection courte, arrêt anticipé** | Littérature la plus solide pour les modèles ouverts ; compatible avec le lot et le cache ; l'arrêt anticipé coupe la latence sur les questions faciles. | +3 à +8 points (transposition prudente de +6,6 % AlpacaEval) pour ≈ +30 à 60 % de latence avec `-np` | Moyenne à élevée | Faible à moyen |
| 4 | **F6 + E3 — Décodage spéculatif et contrôle de longueur du grand modèle** | Sans perte de qualité par construction (F6) ; attaque le goulot à 12 tok/s du 27B et ses 871 tokens par réponse. C'est la **seule voie** pour que le 27B (82,8, le meilleur score mesuré) redevienne rentable : il faut ×2,3. | ×1,5 à ×2,5 (spéculatif) × 1,3 à 1,8 (longueur) : le seuil ×2,3 est atteignable | Moyenne à élevée ; compatibilité du vocabulaire Qwen3.8 / Qwen2.5 à vérifier | Faible (options llama-server) |
| 5 | **B3 + B4 — Cascade à escalade sur confiance vers un étage rapide** (3B → 7–8 B ou 35B-A3B ; 27B seulement s'il est accéléré) | Vise directement la frontière de Pareto. **Borne oracle** : vers le 27B brut, même une cascade parfaite perd (42,4 contre 46,0). Elle ne devient viable qu'avec un étage fort au-delà de 0,8 pt/s. | Dépend entièrement de G1/F9/F6 ; gain nul vers le 27B brut | Moyenne à faible (calibration du signal + étage fort à trouver) | Moyen |

### 🥈 Niveau 2 — Impact élevé

| Rang | Technique | Pourquoi | Confiance | Coût |
|:---:|---|---|:---:|:---:|
| 6 | **B6 / E1 — Prompt générique sans persona, pensée seulement sur les routes vérifiables** | **Confirmé face au 27B seul** : personas −20 à −25 points sur les mêmes items ; la route générique égale le 27B seul. La pensée à 12 tok/s coûte 30 à 40 points de composite. Gain gratuit, à appliquer à toute architecture existante. | Élevée | Très faible |
| 7 | **D1 / D2 — Vérification exécutable (PAL, tests, AST) sur le sous-ensemble vérifiable** | Asymétrie générer / vérifier : le seul oracle fiable pour que des petits modèles battent un grand (maths, code). Imposer une reformulation après outil (échecs `alpaca:410/313`). | Élevée sur tâches vérifiables ; nulle ailleurs | Moyen |
| 8 | **B2 — Routeur appris sur données dev** | Remplace un routeur lexical biaisé ; entraînable sans fuite sur les énoncés dev de ref2/ref1. **Plafond oracle** 3B/27B brut : +5,0 points de composite ; plus élevé si l'étage fort est rapide. | Moyenne à faible | Moyen |
| 9 | **E2 — Chain of Draft / budgets par problème** | Moins de tokens = moins de latence, linéairement. | Moyenne (surtout raisonnement) | Très faible |
| 10 | **G2 — Distillation / LoRA du membre (mlx-lm)** | Ramène la qualité d'un pipeline à la latence d'un mono. | Moyenne | Élevé (données hors évaluation) |

### 🥉 Niveau 3 — Impact moyen (après les niveaux 1–2)

A1 MoA classique 3B×3 → 3B (dilution probable) · A8 squelette de pensée (réponses listables) · D3 CoVe (hallucinations de listes du 3B) · G3 fusion TIES/DARE (latence nulle) · C1 vote majoritaire (sous-ensemble à réponse exacte) · C5 best-of-N avec modèle de récompense · F7 cascades spéculatives · F11 compression du prompt d'agrégation · F2 niveau de quantification des petits modèles (Q4 contre Q8). *(F9 est monté au niveau 1 avec G1.)*

### Niveau 4 — Impact faible ou très incertain

A7 grand agrégateur + petits proposeurs (complémentarité 3B/27B quasi nulle, 27B non rentable ; §3.2) · A3 essaim hétérogène de modèles de 0,5 à 1,7 B (membres trop faibles, Self-MoA) · A6 débat (séquentiel, conformiste) · A5 LLM-Blender (entraînement requis) · C4 Nitzan-Paroush sans calibrage ni indépendance · D4 réflexion sans signal externe · D5 liste de contrôle (risque de bourrage de mots-clés) · D6 RAG sur instructions générales · H1 JTMS / AGM / tableau noir (utile hors AlpacaEval) · F10 diffusion sur Metal (immature) · Famille I (Co-Scientist) · F12 sortie anticipée (hors de portée).

### ⛔ Niveau 0 — Négatif, invalide ou à abandonner

E4 troncature / élagage agressif (**−10,1**) · H2 shards WARM (mémorisation) · H3 System-3 tel quel (**−10,1**, branches codées en dur) · B5 fast-path lexical sans contrôle (0 gain ; −20 face au 27B) · B6 personas par rôle (refus ; −20 à −25 face au 27B seul) · **orchestration routeur + personas autour d'un grand modèle** (ref3 : −12,8 face au 27B seul) · **cascade séquentielle vers le 27B non accéléré** (perd même en oracle) · budget de pensée global imposé (35–45 s perdues par prompt) · réflexion multi-passes à niveau fixe.

### 6.1 Architecture cible recommandée (synthèse des niveaux 1–2, **à démontrer**)

Nom proposé : **« Cascade Self-MoA parallèle »**.

1. **Prompt système générique**, format adapté à la demande, sans persona ; langue de la consigne imposée.
2. **Étage 1** : le meilleur petit ou moyen membre (3B aujourd'hui, 4–8 B après G1) génère **k = 2 à 4 réponses en parallèle** (`-np 4`, préfixe commun, CoD si raisonnement, plafond adapté).
3. **Signal de confiance** : accord entre les k réponses (vote exact si la réponse est courte, similarité sémantique sinon) ; arrêt anticipé dès que 2 réponses concordent.
4. **Si confiance haute** : sélection USC par un appel court → réponse (latence ≈ t(membre) + 1–2 s).
5. **Si tâche vérifiable** : sélection par exécution (PAL, tests) plutôt que par le modèle.
6. **Si confiance basse** : escalade vers l'**étage fort le plus rentable mesuré en E0** : 7–8 B ou MoE 35B-A3B en priorité ; le 27B **uniquement** avec décodage spéculatif (brouillon 0,5B) **et** plafond de longueur, car il ne rapporte que 0,38 pt/s à l'état brut. Les k brouillons sont fournis comme contexte (agrégation) ou pas (réponse directe) : deux variantes à comparer. D'après §3.2, la réponse directe est probablement suffisante.
7. **Garde-fous** : aucune sortie d'outil brute, contrôle de langue, pas de troncature du contenu.

**Latence cible** : ≈ 10–20 s en moyenne (contre 39 s pour ref3, 73 s pour le 27B seul et 7 s pour le mono 3B). **Qualité cible** : au moins celle du mono 3B + 0,8 point par seconde ajoutée (par exemple ≥ 73 à 15 s sur s808), et au moins celle du meilleur mono de latence équivalente.

**Alternative mono à tester en parallèle** (issue de §3.2) : le **27B seul, générique, spéculatif et plafonné** en longueur. S'il atteint ≈ 30 s sans perdre plus de quelques points, il bat le mono 3B en composite **sans aucune orchestration**. Tout MoA devra alors le battre lui aussi.

---

## 7. Programme expérimental recommandé (ordre, protocole, critères)

Toutes les mesures passent par le harnais (`preflight.py` → `moa_bench.py` → `compare_runs.py`). On itère sur `dev42` (×2 pour σ_noise) et on confirme **une seule fois par hypothèse** sur `holdout60` (`--hypothesis H-… --confirm-holdout`). Sonde contrefactuelle avant toute adoption.

| Étape | Expérience | Critère de décision |
|:---:|---|---|
| E0 | **Baselines mono** : qwen2.5:3b ✅ (s808) puis ×2 sur `dev42` → σ_noise ; Qwen3.8-27B (`ref1`, **en cours** : 204/808) ; MoE 35B-A3B ; 2 à 3 modèles de 4–8 B (G1) | Frontière de Pareto mono (qualité, latence) ; rendement en pt/s de chaque modèle face au 3B |
| E1 | **Micro-banc physique** `-np 1/2/4/8` × {0,5B ; 3B ; 27B} (débit agrégé, latence par requête) ; spéculatif 27B + brouillon 0,5B (α, tok/s) ; 27B avec plafond de longueur (Q et latence sur `dev42`) | Accélération mesurée ; le 27B accéléré atteint-il ×2,3 (seuil de rentabilité, §3.2) ? |
| E2 | **Prompt générique contre personas** (ablation B6/E1/E3 sur ref3) — prédiction pré-enregistrable : ref3 générique ≈ 27B seul (−12,8 → ≈ 0) | ΔQ > 2·σ_noise, IC95 > 0 |
| E3 | **Self-MoA k = 3/5** du meilleur membre + sélection USC + arrêt anticipé, `-np` | Bat le mono du même modèle en qualité **et** en composite |
| E4 | **Cascade à confiance vers l'étage fort retenu en E0/E1** (seuil balayé sur dev, un seul point confirmé sur holdout) ; au préalable, recalcul de la borne oracle avec cet étage | Borne oracle > mono 3B d'abord ; puis composite > mono 3B + σ, IC95 > 0 |
| E5 | **Vérification exécutable** sur le sous-ensemble vérifiable (calcul, code) | ΔQ positif sur le sous-ensemble ; aucune régression ailleurs |
| E6 | **MoA classique 3B×3 → 3B** (contrôle négatif attendu, Self-MoA) | Confirme ou infirme la dilution |
| E7 | **Distillation / fusion** (G2/G3) si E3–E4 plafonnent | Qualité du pipeline à la latence du mono |

Chaque hypothèse est pré-enregistrée (`research_journal.py add`) avec sa prédiction chiffrée, puis close par `decide`. Les rapports suivent la convention `output/YYYY-MM-DD_<sujet>.md`.

---

## 8. Bibliographie (identifiants vérifiés le 2026-09-27)

**MoA, systèmes composés, calcul d'inférence** — Wang et al. 2024, *Mixture-of-Agents Enhances LLM Capabilities*, ICLR 2025, arXiv:2406.04692 · Li W. et al. 2025, *Rethinking Mixture-of-Agents: Is Mixing Different LLMs Beneficial?*, arXiv:2502.00674 · Li D. et al. 2024, *SMoA*, arXiv:2411.03284 · Wolf et al. 2025, *Deception and Robustness in Mixture of LLMs*, arXiv:2503.05856 · Saad-Falcon et al. 2024, *Archon*, arXiv:2409.15254 · Li J. et al. 2024, *More Agents Is All You Need*, TMLR, arXiv:2402.05120 · Chen L. et al. 2024, *Are More LLM Calls All You Need?*, NeurIPS 2024, arXiv:2403.02419 · Jiang D. et al. 2023, *LLM-Blender*, ACL 2023, arXiv:2306.02561 · Brown et al. 2024, *Large Language Monkeys*, arXiv:2407.21787 · Snell et al. 2024, *Scaling LLM Test-Time Compute Optimally…*, arXiv:2408.03314 · Liu R. et al. 2025, *Can 1B LLM Surpass 405B LLM?*, arXiv:2502.06703 · Wu Y. et al. 2024, *Inference Scaling Laws*, ICLR 2025, arXiv:2408.00724.

**Ensembles et vote** — Wang X. et al. 2022, *Self-Consistency*, ICLR 2023, arXiv:2203.11171 · Chen X. et al. 2023, *Universal Self-Consistency*, arXiv:2311.17311 · Aggarwal et al. 2023, *Adaptive-Consistency*, EMNLP 2023, arXiv:2305.11860 · Li Y. et al. 2024, *Early-stopping Self-Consistency*, ICLR 2024, arXiv:2401.10480 · Condorcet 1785, *Essai sur l'application de l'analyse…* · Nitzan & Paroush 1982, *Int. Economic Review* 23(2), DOI:10.2307/2526438 · Kuncheva & Whitaker 2003, *Machine Learning* 51, DOI:10.1023/A:1022859003006.

**Routage, cascades, confiance** — Chen L. et al. 2023, *FrugalGPT*, arXiv:2305.05176 · Ong et al. 2024, *RouteLLM*, arXiv:2406.18665 · Ding et al. 2024, *Hybrid LLM*, ICLR 2024, arXiv:2404.14618 · Aggarwal et al. 2023, *AutoMix*, NeurIPS 2024, arXiv:2310.12963 · Narasimhan et al. 2024, *Faster Cascades via Speculative Decoding*, ICLR 2025, arXiv:2405.19261 · Hu et al. 2024, *RouterBench*, arXiv:2403.12031 · Feng et al. 2024, *GraphRouter*, ICLR 2025, arXiv:2410.03834 · Zhang H. et al. 2025, *Router-R1*, arXiv:2506.09033 · Kuhn, Gal, Farquhar 2023, *Semantic Uncertainty*, ICLR 2023, arXiv:2302.09664 · Farquhar et al. 2024, *Detecting hallucinations… semantic entropy*, Nature 630, DOI:10.1038/s41586-024-07421-0.

**Vérification et raisonnement** — Lightman et al. 2023, *Let's Verify Step by Step*, ICLR 2024, arXiv:2305.20050 · Zhang L. et al. 2024, *Generative Verifiers*, arXiv:2408.15240 · Gao et al. 2022, *PAL*, ICML 2023, arXiv:2211.10435 · Chen W. et al. 2022, *Program of Thoughts*, TMLR 2023, arXiv:2211.12588 · Schick et al. 2023, *Toolformer*, NeurIPS 2023, arXiv:2302.04761 · Shen W. et al. 2024, *Small LLMs Are Weak Tool Learners*, arXiv:2401.07324 · Madaan et al. 2023, *Self-Refine*, NeurIPS 2023, arXiv:2303.17651 · Shinn et al. 2023, *Reflexion*, NeurIPS 2023, arXiv:2303.11366 · Dhuliawala et al. 2023, *Chain-of-Verification*, arXiv:2309.11495 · Du et al. 2023, *Multiagent Debate*, ICML 2024, arXiv:2305.14325 · Liang et al. 2023, *Divergent Thinking via Multi-Agent Debate*, EMNLP 2024, arXiv:2305.19118 · Huang J. et al. 2023, *LLMs Cannot Self-Correct Reasoning Yet*, ICLR 2024, arXiv:2310.01798 · Yao et al. 2023, *Tree of Thoughts*, NeurIPS 2023, arXiv:2305.10601 · Ning et al. 2023, *Skeleton-of-Thought*, ICLR 2024, arXiv:2307.15337 · Xu S. et al. 2025, *Chain of Draft*, arXiv:2502.18600 · Han et al. 2024, *Token-Budget-Aware LLM Reasoning*, arXiv:2412.18547.

**Inférence rapide** — Leviathan et al. 2022, *Speculative Decoding*, ICML 2023, arXiv:2211.17192 · Chen C. et al. 2023, *Speculative Sampling*, arXiv:2302.01318 · Cai et al. 2024, *Medusa*, ICML 2024, arXiv:2401.10774 · Li Y. et al. 2024, *EAGLE*, arXiv:2401.15077 ; *EAGLE-2*, arXiv:2406.16858 ; 2025, *EAGLE-3*, arXiv:2503.01840 · Fu et al. 2024, *Lookahead Decoding*, ICML 2024, arXiv:2402.02057 · Saxena 2023, *Prompt Lookup Decoding*, github.com/apoorvumang/prompt-lookup-decoding · Kwon et al. 2023, *PagedAttention / vLLM*, SOSP 2023, arXiv:2309.06180 · Zheng L. et al. 2023, *SGLang*, NeurIPS 2024, arXiv:2312.07104 · Dao et al. 2022, *FlashAttention*, arXiv:2205.14135 ; Dao 2023, *FlashAttention-2*, arXiv:2307.08691 · Yu G.-I. et al. 2022, *Orca*, OSDI 2022 · Alizadeh et al. 2023, *LLM in a flash*, ACL 2024, arXiv:2312.11514 · Hannun et al. 2023, *MLX*, github.com/ml-explore/mlx · Gerganov et al., *llama.cpp / GGUF*, github.com/ggml-org/llama.cpp · Frantar et al. 2022, *GPTQ*, arXiv:2210.17323 · Lin J. et al. 2023, *AWQ*, arXiv:2306.00978 · Xiao et al. 2022, *SmoothQuant*, arXiv:2211.10438 · Tseng et al. 2024, *QuIP#*, arXiv:2402.04396 · Liu Z. et al. 2024, *KIVI*, arXiv:2402.02750 · Jiang H. et al. 2023, *LLMLingua*, arXiv:2310.05736 ; *LongLLMLingua*, arXiv:2310.06839 · Pan et al. 2024, *LLMLingua-2*, arXiv:2403.12968 · Schuster et al. 2022, *CALM*, arXiv:2207.07061 · Shazeer et al. 2017, *Sparsely-Gated MoE*, arXiv:1701.06538 · Jiang A. et al. 2024, *Mixtral*, arXiv:2401.04088.

**Diffusion discrète** — Sahoo et al. 2024, *MDLM*, arXiv:2406.07524 · Lou et al. 2023, *SEDD*, arXiv:2310.16834 · Arriola et al. 2025, *Block Diffusion*, arXiv:2503.09573 · Nie et al. 2025, *LLaDA*, arXiv:2502.09992 · Inception Labs 2025, *Mercury*, arXiv:2506.17298 · Ye et al. 2025, *Dream 7B*, arXiv:2508.15487.

**Fusion et distillation** — Ilharco et al. 2022, *Task Arithmetic*, arXiv:2212.04089 · Yadav et al. 2023, *TIES-Merging*, arXiv:2306.01708 · Yu L. et al. 2023, *DARE*, arXiv:2311.03099 · Wortsman et al. 2022, *Model Soups*, arXiv:2203.05482 · Hinton et al. 2015, *Distilling the Knowledge…*, arXiv:1503.02531 · Hsieh et al. 2023, *Distilling Step-by-Step*, arXiv:2305.02301 · DeepSeek-AI 2025, *DeepSeek-R1*, arXiv:2501.12948, Nature 645, DOI:10.1038/s41586-025-09422-z.

**Évaluation et biais** — Dubois et al. 2023, *AlpacaFarm*, arXiv:2305.14387 · Dubois et al. 2024, *Length-Controlled AlpacaEval*, arXiv:2404.04475 · Zheng L. et al. 2023, *LLM-as-a-Judge / MT-Bench*, arXiv:2306.05685 · Wang P. et al. 2023, *LLMs are not Fair Evaluators*, arXiv:2305.17926 · Ye J. et al. 2024, *Justice or Prejudice?*, arXiv:2410.02736 · Panickssery et al. 2024, *LLM Evaluators Favor Their Own Generations*, arXiv:2404.13076 · Sainz et al. 2023, arXiv:2310.18018 · Oren et al. 2023, arXiv:2310.17623 · Zhang H. et al. 2024, *GSM1k*, arXiv:2405.00332 · Mirzadeh et al. 2024, *GSM-Symbolic*, arXiv:2410.05229 · Xu C. et al. 2024, *Contamination Survey*, arXiv:2406.04244.

**Représentation des connaissances** — Doyle 1979, DOI:10.1016/0004-3702(79)90008-0 · de Kleer 1986, DOI:10.1016/0004-3702(86)90080-9 · Alchourrón, Gärdenfors, Makinson 1985, DOI:10.2307/2274239 · Erman et al. 1980, *Hearsay-II*, DOI:10.1145/356810.356816 · Nii 1986, *Blackboard Systems*, AI Magazine 7(2–3) (DOI non vérifié) · Hansen & Ghrist 2019, arXiv:1808.01513 · Hansen & Gebhart 2020, *Sheaf Neural Networks*, arXiv:2012.06333 · Bodnar et al. 2022, *Neural Sheaf Diffusion*, arXiv:2202.04579 · Garcia-Molina & Salem 1987, *Sagas*, DOI:10.1145/38713.38742 · Gottweis et al. 2025, *AI co-scientist*, arXiv:2502.18864.

**Petits modèles** — Qwen2.5, arXiv:2412.15115 · Qwen3, arXiv:2505.09388 · Llama 3, arXiv:2407.21783 · SmolLM2, arXiv:2502.02737 · Phi-3, arXiv:2404.14219 · Phi-4, arXiv:2412.08905 · Gemma 3, arXiv:2503.19786 · revues SLM : arXiv:2409.15790, arXiv:2411.03350, arXiv:2410.20011 · Burns et al. 2023, *Weak-to-Strong Generalization*, arXiv:2312.09390.

*Non vérifiés ici* : TextGrad (arXiv:2406.07496), Nii 1986 (DOI). DSPy (arXiv:2310.03714) a été vérifié le 2026-09-28.

> [!IMPORTANT]
> **Complément du 2026-09-28** : [2026-09-28_complement_etat_art_conception_moa_archives_podcasts.md](2026-09-28_complement_etat_art_conception_moa_archives_podcasts.md). Il contient :
> - plus de 60 références 2022–2026 vérifiées (plafond de co-défaillance β, n_eff, votes pivots, cascade à accord ABC, consensus ≠ vérification) ;
> - 20 techniques à ajouter au catalogue §5 (C7–C10, B7–B10, A9–A10, D7–D9, F13–F15, G4, J, H4) ;
> - deux corrections : §6.1 étape 3 (accord par NLI ou égalité exacte, pas par cosinus) et F5 (pas de partage du cache KV entre modèles différents) ;
> - quatre défauts de mesure historiques supplémentaires (R1–R4).

---

## 9. Sources du dépôt

- Runs du harnais : `output/moa_runs/ref2_mono_qwen25_3b_808/`, `output/moa_runs/ref3_topo_google_adk_supreme_qwen38_moa_808/`, `output/moa_runs/ref4_topo_supreme_omega_m100_system3_v5_808/`, `output/moa_runs/moa_qwen38_supreme_200_acc/`, `output/moa_runs/moa_qwen38_supreme_808prompts/`. Comparaison appariée recalculée le 2026-09-27 à 14 h 45 avec [`compare_runs.py`](../.agents/skills/moa-bench-harness/scripts/compare_runs.py) (ref2 complet : 808/808 ; `output/moa_runs/ref1_mono_qwen38_27b_808/` partiel : 204/808). Analyses oracle et par route : recalcul *a posteriori* en lecture seule des fichiers `responses.jsonl` et `judgements__gemini__gemini-3.8-flash__t0__ref2.jsonl`, partition via `partition_of` de [`moa_lab.py`](../.agents/skills/moa-bench-harness/scripts/moa_lab.py).
- Rapports : [comparatif ref3/ref4](2026-09-27_comparatif_etape1_ref3_vs_etape2_ref4_808.md) · [causes racines](rapport_analyse_causes_racines_scores_faibles_moa_2026-09-26.md) · [optimisation de vitesse](rapport_optimisation_vitesse_moa_asymetrique_2026-09-26.md) · [audit anti-fuite](rapport_audit_fuites_reponses_2026-09-26.md) · [llama.cpp contre Ollama](rapport_benchmark_llama_cpp_vs_ollama.md) · [Qwen3.8 27B](rapport_benchmark_qwen3_8_27b_50.md) · [Qwen3.6 35B](rapport_benchmark_qwen3_6_35b.md).
- Acquis empiriques : [`empirical_learnings.md`](../.agents/skills/moa-research-loop/references/empirical_learnings.md).
- Code clé : [`google_adk_supreme_moa.py`](../local_llm_adk/architectures/google_adk_supreme_moa.py) · [`llama_server_manager.py`](../local_llm_adk/inference/llama_server_manager.py) · [`topo_supreme_omega_m100_system3_v5.py`](../local_llm_adk/architectures/topo_supreme_omega_m100_system3_v5.py) · [`moa_lab.py`](../.agents/skills/moa-bench-harness/scripts/moa_lab.py).
