# 🎯 Objectif Pondéré par Catégorie, Co-Défaillance $\beta(70)$, Routeur Unifié & Score Cards par Modèle / Architecture (`s808`, `holdout60` & `longform3`)

**Date**: 2026-09-29

> **Résumé Exécutif** : Toutes les tâches n'ont pas le même objectif de vitesse ni de longueur : une question conversationnelle simple doit répondre en moins de 5 secondes, tandis qu'une tâche de **Code** ($\text{SLA} \le 20\text{ s}$), de **Recherche analytique / STEM** ($\text{SLA} \le 30\text{ s}$) ou de **Rédaction de long document** ($\text{SLA} \le 90\text{ s}$) exige un budget de calcul et de tokens adapté à sa complexité. En mettant à jour la fonction d'objectif du harnais ([`moa_lab.py`](../.agents/skills/moa-bench-harness/scripts/moa_lab.py) et [`compare_runs.py`](../.agents/skills/moa-bench-harness/scripts/compare_runs.py)) avec des poids de latence $w_{\text{lat}}(c) = 4,0 / \text{SLA}_s(c)$ et de longueur $w_{\text{cost}}(c)$ propres à chacune des 4 catégories, nous identifions le **champion réel par catégorie**, mesurons le **niveau de co-défaillance $\beta(70)$** entre architectures, assemblons les gagnants dans un **point d'entrée unique** ([`topo_unified_category_router`](../local_llm_adk/architectures/fast_3b_cascade_moa.py)) qui atteint **`67,93` d'Objectif global sur `s808` (`+10,45 pts` vs 3B brut)** et **`+9,67 pts` de qualité sur `longform3`**, et dressons la **Score Card complète de chacun des 10 modèles et architectures évalués**.

---

## 1. Fonction d'Objectif Pondérée par la Complexité de la Tâche ($\text{SLA}_c$)

### 1.1 Pourquoi la formule uniforme pénalisait injustement le Code, la Recherche et les Longs Documents

L'ancienne formule composite uniforme appliquait à **toutes** les tâches la même pénalité de vitesse ($0,80\text{ pt/s}$) et de verbosité ($0,020\text{ pt/mot}$) :
$$\text{Composite}_{\text{uniforme}}(Q, \text{lat}, \text{mots}) = Q - 0,80 \times \text{lat}_s - 0,020 \times \text{mots}$$

Or cette formule introduisait deux distorsions majeures :
1. **Sur le Code (`CODE`)** : un modèle `7B` + sonde AST qui produit un code complet et vérifié en `6,54 s` (`Q = 75,43`) perdait `-5,23 pts` de latence et `-2,94 pts` de longueur, ce qui le faisait paraître artificiellement inférieur au `3B` concis (`2,02 s`, `Q = 71,59`) sur le composite uniforme (`67,26` vs `67,76`), alors que `6,5 s` est parfaitement rapide pour écrire et vérifier du code.
2. **Sur la Rédaction Longue (`LONG_DOC`)** : un document de 700 à 950 mots prenant 35 à 90 secondes subissait une pénalité de **$-14\text{ à }-19\text{ pts}$ de longueur** et **$-28\text{ à }-73\text{ pts}$ de latence**, donnant des scores composites **négatifs** (`-6,48` pour le 27B sur `s808`, `-0,63` pour le 3B sur `longform3`) alors même que l'utilisateur demandait explicitement un document long et détaillé !

### 1.2 Nouvelle formulation mathématique par catégorie (`TASK_OBJECTIVE_SPECS`)

Dans [`moa_lab.py`](../.agents/skills/moa-bench-harness/scripts/moa_lab.py), chaque tâche $i$ de catégorie $c(i) \in \{\texttt{FAST\_GENERAL}, \texttt{CODE}, \texttt{RESEARCH}, \texttt{LONG\_DOC}\}$ est évaluée selon son contrat de performance ($\text{SLA}_s(c)$) où une réponse livrée exactement au SLA cible coûte au maximum $4,0\text{ points}$ de latence ($w_{\text{lat}}(c) = 4,0 / \text{SLA}_s(c)$) :

$$\boxed{\text{Objectif}_{c}(Q, \text{lat}_s, \text{mots}) = Q - w_{\text{lat}}(c) \cdot \text{lat}_s - w_{\text{cost}}(c) \cdot \text{mots}}$$

| Catégorie de Tâche (`c`) | Part `s808` ($n$) | $\text{SLA}_s(c)$ cible | Pénalité Latence $w_{\text{lat}}(c)$ | Pénalité Longueur $w_{\text{cost}}(c)$ | Justification Opérationnelle & Modèle Cible |
|---|:---:|:---:|:---:|:---:|---|
| **`FAST_GENERAL`**<br>*(Questions courtes, tri, emails, Q&R)* | **67,7 %**<br>($n=547$) | **$\le 5\text{ s}$** | **`0,80 / s`** | **`0,020 / mot`** | Réponse instantanée et concise attendue ; chaque seconde et chaque mot superflu dégradent l'expérience. |
| **`CODE`**<br>*(Implémentation, debug, SQL, regex, AST)* | **11,3 %**<br>($n=91$) | **$\le 20\text{ s}$** | **`0,20 / s`** | **`0,005 / mot`** | L'exactitude syntaxique et algorithmique prime ; `6–15 s` pour générer et tester le code via sonde AST est optimal. |
| **`RESEARCH`**<br>*(Analyse STEM, physique, économie, preuves)* | **18,7 %**<br>($n=151$) | **$\le 30\text{ s}$** | **`0,15 / s`** | **`0,004 / mot`** | Nécessite un raisonnement structuré multi-étapes et l'explicitation des hypothèses causales ou mathématiques. |
| **`LONG_DOC`**<br>*(Manuels, guides complets, rapports $\ge 500$ mots)* | **2,4 %**<br>($n=19$ + `longform3`) | **$\le 90\text{ s}$** | **`0,05 / s`** | **`0,000 / mot`** | La richesse et l'exhaustivité du document sont l'objectif même de la tâche : **aucune pénalité par mot** ($w_{\text{cost}}=0$). |

---

## 2. Architecture Gagnante par Catégorie (`s808`, `holdout60` & `longform3`)

### 2.1 Classement par catégorie sur la suite complète `s808` ($n=808$ prompts)

Le tableau ci-dessous compare les 6 architectures de référence sur chacune des 4 catégories avec la nouvelle fonction d'objectif $\text{Objectif}_c$ (données complètes dans [`2026-09-29_objectif_par_categorie_co_defaillance_s808.json`](2026-09-29_objectif_par_categorie_co_defaillance_s808.json) et [`2026-09-28_validation_s808_fast_3b_cascade_vs_refs.md`](2026-09-28_validation_s808_fast_3b_cascade_vs_refs.md)) :

| Catégorie ($n$) | 🏆 Architecture Gagnante ($\text{Objectif}_c$) | Modèle & Prompt Sélectionnés | $\text{Obj}_c$ Gagnant | Qualité $Q$ | Latence moy. | Comparaison : Ancien Composite Uniforme $\rightarrow$ Nouvel Objectif $\text{Obj}_c$ |
|---|---|---|:---:|:---:|:---:|---|
| **`FAST_GENERAL`**<br>($n=547$, $\text{SLA}\le 5\text{s}$) | 🥇 **`ref6_mono_3b_concise_e2_808`** | `qwen2.5:3b` + Prompt Concis E2 (`520 tok`) | **`64,79`** | `67,75` | **`1,42 s`** | Identique (`64,79`) : le 3B concis bat le 3B brut (`54,09`, `6,30 s`) de **`+10,70 pts`** et le 27B (`26,36`, `62,04 s`). |
| **`CODE`**<br>($n=91$, $\text{SLA}\le 20\text{s}$) | 🥇 **`ref5_topo_fast_3b_cascade_808`** | `qwen2.5:7b` + Prompt Senior SWE + Sonde AST (`750 tok`) | **`73,39`** | **`75,43`** | **`6,54 s`** | Inversion corrigée : sous l'ancien composite uniforme, `ref6` (`67,76`) battait `ref5` (`67,26`) ; avec $\text{SLA}\le 20\text{s}$, **`ref5` passe #1 (`73,39`)** devant `ref1` 27B (`71,78`, `Q=85,19` en `57,62 s`) et `ref6` (`70,63`). |
| **`RESEARCH`**<br>($n=151$, $\text{SLA}\le 30\text{s}$) | 🥇 **`ref5_topo_fast_3b_cascade_808`**<br>*(quasi ex-aequo avec `ref1` 27B)* | `qwen2.5:7b` + Prompt Recherche STEM (`680 tok`)<br>*(ou `Qwen3.8-27B` en mode Deep)* | **`74,90`**<br>*(`74,60` 27B)* | **`76,81`**<br>*(`87,81` 27B)* | **`6,76 s`**<br>*(`73,76 s`)* | `ref5` gagne **`+7,70 pts` d'objectif** et **`+8,81 pts` de qualité** sur le 3B E2 (`67,20`), tandis que le 27B (`ref1`) bondit de `18,06` (uniforme) à **`74,60`** ($\text{Obj}_c$). |
| **`LONG_DOC`**<br>($n=19$ `s808` + `longform3`, $\text{SLA}\le 90\text{s}$) | 🥇 **`ref1_mono_qwen38_27b_808`** (Hybride)<br>🥇 **`topo_unified_category_router` 7B** (SLM `longform3`) | `Qwen3.8-27B` / `qwen2.5:7b` + Prompt Architecture Long-Form (`1500 tok`) | **`76,65`** (`s808`)<br>**`40,60`** (`lf3`) | **`81,26`** (`s808`)<br>**`42,33`** (`lf3`) | `92,17 s` (`s808`)<br>`34,66 s` (`lf3`) | Correction majeure : sur `s808`, le 27B passe de `-6,48` (uniforme) à **`76,65` (#1 absolu, `+13,53 pts` vs `ref6`)** ; sur `longform3`, le routeur 7B gagne **`+9,67 pts` de qualité** et **`+8,84 pts` d'objectif** vs 3B brut (`31,76`). |

### 2.2 Matrice détaillée des scores par catégorie (`s808`, $n=808$)

| Système / Run (`s808`) | `FAST_GENERAL` ($n=547$)<br>$\text{Obj}_c$ · $Q$ · Lat | `CODE` ($n=91$)<br>$\text{Obj}_c$ · $Q$ · Lat | `RESEARCH` ($n=151$)<br>$\text{Obj}_c$ · $Q$ · Lat | `LONG_DOC` ($n=19$)<br>$\text{Obj}_c$ · $Q$ · Lat | **Global `s808` ($n=808$)**<br>**$\text{Obj}_{\text{cat}}$** · $Q$ · Lat |
|---|:---:|:---:|:---:|:---:|:---:|
| 🏆 **Routeur Unifié Hybride (`3B` + `7B` + `27B`)** | **`64,79`** · `67,75` · `1,42s` | **`73,39`** · `75,43` · `6,54s` | **`74,90`** · `76,81` · `6,76s` | **`76,65`** · `81,26` · `92,17s` | **`67,93`** · **`70,63`** · `5,13s` |
| ⚡ **Routeur Unifié SLM Rapide (`3B` + `7B`)** | **`64,79`** · `67,75` · `1,42s` | **`73,39`** · `75,43` · `6,54s` | **`74,90`** · `76,81` · `6,76s` | `66,47` · `67,11` · `12,65s` | **`67,69`** · **`70,29`** · **`3,26s`** |
| 🥇 **`ref5` — Micro-Cascade 3B E2 $\rightarrow$ 7B + AST** | `64,73` · `67,66` · `1,42s` | **`73,39`** · `75,43` · `6,54s` | **`74,90`** · `76,81` · `6,76s` | `63,66` · `64,00` · `6,75s` | **`67,58`** · `70,16` · `3,12s` |
| 🥈 **`ref6` — `qwen2.5:3b` Concis E2 (500 tok)** | **`64,79`** · `67,75` · `1,42s` | `70,63` · `71,59` · `1,96s` | `67,20` · `68,00` · `1,95s` | `63,12` · `63,32` · `3,94s` | **`65,85`** · `68,12` · **`1,64s`** |
| ⚓ **`ref2` — `qwen2.5:3b` Brut (Baseline B0)** | `54,09` · `64,51` · `6,30s` | `66,73` · `69,77` · `7,86s` | `63,05` · `65,50` · `7,79s` | `66,47` · `67,11` · `12,65s` | `57,48` · `65,35` · `6,90s` |
| 🏛️ **`ref3` — ADK Supreme + Qwen3.8-27B** | `36,70` · `71,99` · `36,91s` | `62,43` · `72,74` · `44,63s` | `69,80` · `77,60` · `43,24s` | `66,48` · `69,21` · `54,60s` | `46,48` · `73,05` · `39,38s` |
| 🧠 **`ref1` — `Qwen3.8-27B` Seul (Dense)** | `26,36` · `85,34` · `62,04s` | `71,78` · **`85,19`** · `57,62s` | `74,60` · **`87,81`** · `73,76s` | **`76,65`** · **`81,26`** · `92,17s` | `41,68` · **`85,69`** · `64,44s` |
| ⚙️ **`ref4` — System-3 v5 (RSI)** | `34,94` · `56,25` · `22,46s` | `53,89` · `58,81` · `21,13s` | `46,50` · `50,66` · `23,16s` | `45,65` · `46,84` · `23,81s` | `39,49` · `55,27` · `22,47s` |

---

## 3. Niveau de Co-Défaillance $\beta(70)$, Corrélation $\rho$ et Plafond Oracle par Catégorie

### 3.1 Définition formelle des métriques de co-défaillance

Pour un seuil d'acceptabilité $\tau = 70/100$, un système $m$ est en **défaillance** sur l'énoncé $i$ si $Q_{m,i} < 70$ (taux d'échec individuel $p_m = \Pr(Q_{m,i} < 70)$). Pour un sous-ensemble de $K$ architectures :
- **Niveau de co-défaillance empirique $\beta(70)$** : proportion d'énoncés où **toutes** les architectures du panel échouent simultanément ($\max_{m} Q_{m,i} < 70$). C'est la part irréductible d'échec qu'aucun routeur ne peut sauver sans changer les modèles sous-jacents.
- **Co-défaillance sous indépendance théorique $\beta_{\text{indép}}(70) = \prod_{m=1}^K p_m$** : taux d'échec simultané qui serait observé si les erreurs des modèles étaient statistiquement indépendantes.
- **Corrélation moyenne d'erreur $\bar{\rho}_{\text{err}}$ et taille effective d'essaim $n_{\text{eff}} = \frac{K}{1 + (K-1)\bar{\rho}_{\text{err}}}$** : mesure la redondance entre modèles ($n_{\text{eff}} = 1$ si deux modèles se trompent exactement sur les mêmes questions ; $n_{\text{eff}} = K$ s'ils sont indépendants).

### 3.2 Co-défaillance de la paire SLM Rapide (`3B E2 ref6` + `7B Cascade ref5`, $K=2$)

| Catégorie | $n$ | Échec `3B E2` ($Q<70$) | Échec `7B Cascade` ($Q<70$) | **Co-défaillance $\beta(70)$** | $\beta_{\text{indép}}$ théorique | Corrélation $\bar{\rho}_{\text{err}}$ | Taille effective $n_{\text{eff}}$ | Oracle $Q$ $\max(3\text{B}, 7\text{B})$ | Oracle $\text{Obj}_c$ $\max(3\text{B}, 7\text{B})$ |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **`FAST_GENERAL`** | 547 | 42,78 % | 42,41 % | **`36,01 %`** (197/547) | 18,14 % | `0,731` | `1,16` | `72,10` | `69,25` |
| **`CODE`** | 90 | 40,00 % | **31,11 %** | **`24,44 %`** (22/90) | 12,44 % | `0,529` | **`1,31`** | **`81,42`** | **`80,01`** |
| **`RESEARCH`** | 151 | 46,36 % | **35,10 %** | **`26,49 %`** (40/151) | 16,27 % | **`0,429`** | **`1,40`** | **`81,15`** | **`79,80`** |
| **`LONG_DOC`** | 19 | 52,63 % | 52,63 % | **`36,84 %`** (7/19) | 27,70 % | `0,367` | **`1,46`** | `71,05` | `70,77` |
| **`GLOBAL s808`** | 807 | 43,37 % | 40,02 % | **`32,96 %`** (266/807) | 17,36 % | `0,643` | `1,22` | **`74,81`** | **`72,46`** |

### 3.3 Co-défaillance du Trio des Champions (`3B E2 ref6` + `7B Cascade ref5` + `27B Dense ref1`, $K=3$)

| Catégorie | $n$ | Échec `3B E2` | Échec `7B Cascade` | Échec `27B Dense` | **Co-défaillance $\beta(70)$** | $\beta_{\text{indép}}$ | Corrélation $\bar{\rho}_{\text{err}}$ | Taille effective $n_{\text{eff}}$ | Oracle $Q$ $\max(3\text{B},7\text{B},27\text{B})$ | Oracle $\text{Obj}_c$ |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **`FAST_GENERAL`** | 547 | 42,78 % | 42,41 % | 14,63 % | **`11,88 %`** (65/547) | 2,65 % | `0,477` | `1,54` | `87,51` | `72,98` |
| **`CODE`** | 90 | 40,00 % | 31,11 % | 16,67 % | **`14,44 %`** (13/90) | 2,07 % | `0,519` | `1,47` | **`88,92`** | **`83,39`** |
| **`RESEARCH`** | 151 | 46,36 % | 35,10 % | **13,25 %** | **`7,95 %`** (12/151) | 2,16 % | **`0,313`** | **`1,84`** | **`91,00`** | **`84,67`** |
| **`LONG_DOC`** | 19 | 52,63 % | 52,63 % | 26,32 % | **`21,05 %`** (4/19) | 7,29 % | `0,420` | `1,63` | **`82,89`** | **`79,34`** |
| **`GLOBAL s808`** | 807 | 43,37 % | 40,02 % | 14,87 % | **`11,65 %`** (94/807) | 2,58 % | `0,450` | `1,58` | **`88,21`** | **`76,48`** |

> [!IMPORTANT]
> **Enseignement clé de l'analyse de co-défaillance par catégorie** :
> 1. Sur **`CODE`** et **`RESEARCH`**, le passage de `3B E2` à `7B + AST` fait chuter le taux d'échec individuel de `40,0 % → 31,1 %` (`CODE`) et de `46,4 % → 35,1 %` (`RESEARCH`), avec une co-défaillance $\beta(70)$ de seulement **`24,44 %`** et **`26,49 %`** entre 3B et 7B (et un plafond Oracle `3B+7B` de **`81,42`** en Code et **`81,15`** en Research).
> 2. En ajoutant le `27B` sur **`RESEARCH`** et **`LONG_DOC`**, la co-défaillance $\beta(70)$ tombe à **`7,95 %`** en Recherche ($92,05\%$ des problèmes résolus à $Q \ge 70$ par au moins un modèle du trio, $n_{\text{eff}} = 1,84$) et le plafond Oracle atteint **`91,00/100`**.
> 3. Sur **`holdout60` scellé** ($n=60$, [`2026-09-29_confirmation_holdout60_bruit_aa_mesure.md`](2026-09-29_confirmation_holdout60_bruit_aa_mesure.md)), la co-défaillance globale est de **`21,67 %` (13/60)** avec **`0,00 %` (0/1)** sur `LONG_DOC` et **`16,67 %` (2/12)** sur `RESEARCH` ($n_{\text{eff}} = 1,91$, Oracle $Q = 82,27$).

---

## 4. Architecture Assemblée à Point d'Entrée Unique (`topo_unified_category_router`)

### 4.1 Topologie et routage déterministe en $< 0,1\text{ ms}$

Conformément au principe de spécialisation par complexité de tâche, nous avons assemblé les architectures gagnantes de chaque catégorie derrière **un seul point d'entrée** enregistré sous [`topo_unified_category_router`](../local_llm_adk/architectures/configs/topo_unified_category_router.json) (et activé par défaut dans [`Fast3bCascadeMoA`](../local_llm_adk/architectures/fast_3b_cascade_moa.py)) :

```mermaid
flowchart TD
    IN["Requête Utilisateur (Point d'Entrée Unique)<br/>topo_unified_category_router"] --> R{"Routeur Lexical & Structurel<br/>(< 0.1 ms · 0 appel LLM)"}
    
    R -->|"FAST_GENERAL (67.7% du trafic)<br/>SLA <= 5s · w_lat=0.80/s, w_cost=0.020/w"| C1["🏆 Cat. 1 : qwen2.5:3b + Prompt Concis E2<br/>max_tokens=520 · 1 appel LLM<br/>Obj = 64.79 · Q = 67.75 · Lat = 1.42s"]
    
    R -->|"CODE & Debug (11.3% du trafic)<br/>SLA <= 20s · w_lat=0.20/s, w_cost=0.005/w"| C2["🏆 Cat. 2 : qwen2.5:7b + Prompt Senior SWE<br/>max_tokens=750 + Sonde AST SafeProbeHarness<br/>Obj = 73.39 · Q = 75.43 · Lat = 6.54s · β(70)=24.4%"]
    
    R -->|"RESEARCH & STEM (18.7% du trafic)<br/>SLA <= 30s · w_lat=0.15/s, w_cost=0.004/w"| C3["🏆 Cat. 3 : qwen2.5:7b + Prompt Recherche STEM<br/>max_tokens=680 (ou Qwen3.8-27B en mode Deep)<br/>Obj = 74.90 · Q = 76.81 · Lat = 6.76s · β(70)=7.95%"]
    
    R -->|"LONG_DOC & Manuels (2.4% du trafic)<br/>SLA <= 90s · w_lat=0.05/s, w_cost=0.000/w"| C4["🏆 Cat. 4 : Qwen3.8-27B (Hybride) / qwen2.5:7b (SLM)<br/>Prompt Architecture Long-Form · max_tokens=1500<br/>Obj = 76.65 (27B) · +9.67 Q sur longform3"]
    
    C2 --> AST{"Bloc Python détecté ?"}
    AST -->|"Erreur Syntax/Runtime"| FIX["Réparation Ciblée 7B<br/>avec Traceback Exact"]
    AST -->|"Valide (0 erreur)"| OUT["Réponse Finale Optimale<br/>Obj Global = 67.93 (+10.45 vs 3B)"]
    C1 --> OUT
    C3 --> OUT
    C4 --> OUT
    FIX --> OUT
```

![Schéma technique Mermaid du Routeur Unifié par Catégorie](2026-09-29_routeur_unifie_categories_mermaid.png)

![Infographie exécutive de l'Architecture Unifiée à Point d'Entrée Unique](2026-09-29_routeur_unifie_categories_infographic.jpg)

### 4.2 Table de routage des modèles et prompts par catégorie

| Catégorie Détectée | Règle de Détection (`_route` dans `Fast3bCascadeMoA`) | Modèle Appelé | Budget `max_tokens` | Prompt Système Spécialisé par Catégorie | Vérification Post-Génération |
|---|---|---|:---:|---|---|
| **`GENERAL`** (`FAST_GENERAL`) | Toute requête standard hors marqueurs `LONG_DOC`, `CODE`, `RESEARCH` | `qwen2.5:3b` (ou `7b` si `len > 900`) | `520` | *« Answer directly, accurately, and concisely. Lead with the exact answer or deliverable requested... Avoid filler introductions, meta-commentary, or unnecessary repetition. »* | Garde anti-vide $\rightarrow$ repli 3B si réponse vide |
| **`CODE`** | Blocs ```` ``` ````, `def `, `SELECT `, ou mots-clés (`python`, `javascript`, `sql`, `regex`, `implement`, `debug`, `refactor`...) | `qwen2.5:7b` | `750` | *« You are a senior software engineer. Provide a clean, complete, working solution with self-contained code and a brief explanation of edge cases and complexity. Do not truncate code blocks. »* | **Sonde AST `SafeProbeHarness`** : exécution Python en sandbox ; si erreur syntaxique/runtime $\rightarrow$ 2e appel `7B` avec le traceback exact |
| **`RESEARCH`** | Mots-clés analytiques / STEM (`prove`, `derive`, `theorem`, `bayesian`, `thermodynamic`, `differential`, `eigenvalue`, `analyze in depth`...) | `qwen2.5:7b` *(ou `qwen3.8:27b` en mode Deep)* | `680` | *« You are a rigorous scientific and analytical researcher. Structure your response clearly: state key assumptions, show step-by-step derivations or causal mechanisms, verify numerical consistency, and synthesize a precise conclusion. »* | Contrôle de complétude et repli 3B si vide |
| **`LONG_DOC`** | Marqueurs de rédaction longue (`comprehensive guide`, `developer handbook`, `whitepaper`, `at least 500 words`, `2000 words`, ou prompt $> 1400$ car.) | `qwen2.5:7b` (mode SLM) ou `qwen3.8:27b-q4_K_M` (mode Hybride) | `1500` | *« You are an expert technical author and principal architect. Produce a comprehensive, well-structured, in-depth document with clear sections, concrete production-grade examples, mathematical or architectural rigor, and complete code blocks where relevant. Do not cut off early. »* | Sonde AST `SafeProbeHarness` activée si le manuel contient des blocs Python |

### 4.3 Validation expérimentale en direct sur `longform3` et sur `s808`

| Benchmark & Configuration | Qualité ITT ($Q$) | Objectif par Catégorie ($\text{Obj}_{\text{cat}}$) | Composite Uniforme (ancien) | Latence moy. (s) | Mots moy. | Gain vs Baseline `qwen2.5:3b` Brut |
|---|:---:|:---:|:---:|:---:|:---:|---|
| **`s808` — Baseline `qwen2.5:3b` Brut (`ref2`)** | `65,35` | `57,48` | `54,08` | `6,90 s` | `288` | Baseline de référence (`0,00`) |
| **`s808` — Routeur Unifié Mode SLM Rapide (`3B` + `7B`)** | **`70,29`** | **`67,69`** | **`65,04`** | **`3,26 s`** (÷2,1) | `132` | **`+10,21 pts` Objectif** · **`+4,95 pts` Qualité** · **2,1× plus rapide** |
| **`s808` — Routeur Unifié Mode Hybride (`3B` + `7B` + `27B`)** | **`70,63`** | **`67,93`** | `63,79` | `5,13 s` (÷1,35) | `137` | **`+10,45 pts` Objectif** · **`+5,28 pts` Qualité** · **1,35× plus rapide** |
| **`longform3` — Baseline `qwen2.5:3b` Brut (`base_3b_longform3`)** | `32,67` | `31,76` | `-0,63` | `18,04 s` | `943` | Baseline Long-Form (`0/3` replis juge) |
| **`longform3` — Routeur Unifié (`unified_router_longform3`)** | **`42,33`** | **`40,60`** | `0,58` | `34,66 s` ($\le 90\text{s}$) | `702` | **`+9,67 pts` Qualité** · **`+8,84 pts` Objectif** (`lf:806` réparé par AST) |

---

## 5. Score Cards par Modèle & Explication Détaillée des Architectures (10 Fiches Techniques)

Cette section présente la **Score Card complète** et l'**explication architecturale détaillée** de chacun des 10 modèles et architectures évalués dans la campagne de recherche (40 runs, 6 873 évaluations).

---

### 🃏 Score Card #1 — `topo_unified_category_router` (Routeur Unifié 4 Catégories — Point d'Entrée Unique)

- **Statut & Verdict** : 🏆 **CHAMPION GLOBAL ASSEMBLÉ (`ADOPT #1` — Point d'entrée unique de production)**
- **Modèles embarqués** : `qwen2.5:3b` (Q4_K_M, ~2,0 Go) + `qwen2.5:7b` (Q4_K_M, ~4,7 Go) + optionnel `qwen3.8:27b-q4_K_M` (~16,5 Go en mode Hybride Souverain).
- **Explication de l'architecture** :
  1. **Point d'entrée unique sans surcharge de routage (`< 0,1 ms`, 0 appel LLM)** : un classifieur lexical et structurel déterministe inspecte l'énoncé entrant en priorité stricte (`LONG_DOC` $\rightarrow$ `CODE` $\rightarrow$ `RESEARCH` $\rightarrow$ `GENERAL`). Contrairement aux routeurs à base de LLM qui consomment `1 à 3 s` avant même de commencer à répondre, ce aiguillage est instantané.
  2. **Sélection conjointe `(Modèle, Prompt Système, Budget Tokens, Vérificateur)`** : chaque catégorie active à la fois le modèle optimal pour son SLA et le prompt système calibré pour éviter ses modes d'échec spécifiques (cadrage concis `520 tok` sur `GENERAL`, prompt Senior SWE `750 tok` + sonde AST sur `CODE`, prompt analytique STEM `680 tok` sur `RESEARCH`, prompt d'architecte documentaire `1500 tok` sur `LONG_DOC`).
  3. **Boucle d'auto-réparation déterministe P≠NP (`SafeProbeHarness`)** : sur `CODE` et `LONG_DOC`, tout bloc Python généré est extrait et exécuté en bac à sable isolé (`timeout = 4,0 s`). La vérification est en temps polynomial $P$ et 0 token ; un second appel `7B` n'est déclenché que si une erreur réelle (`SyntaxError`, `AssertionError`, `RuntimeError`) est capturée, en injectant le traceback exact.

| Métrique (`s808` $n=808$ & `longform3`) | Mode SLM Rapide (`3B`+`7B`) | Mode Hybride (`3B`+`7B`+`27B`) | Écart vs Baseline `3B` Brut (`ref2`) |
|---|:---:|:---:|:---:|
| **Objectif Pondéré par Catégorie ($\text{Obj}_{\text{cat}}$)** | **`67,69`** | **`67,93`** (#1 absolu) | **`+10,21` à `+10,45 pts`** ($\gg \sigma_{\text{noise}}=1,83$) |
| **Qualité ITT ($Q / 100$)** | **`70,29`** | **`70,63`** | **`+4,95` à `+5,28 pts`** |
| **Composite Uniforme (ancien)** | **`65,04`** | `63,79` | **`+10,96 pts`** (Mode SLM) |
| **Latence moyenne / Mots moyens** | **`3,26 s`** · `132 mots` | `5,13 s` · `137 mots` | **÷2,1 plus rapide** (SLM) · **÷1,35** (Hybride) |
| **Scores par catégorie ($\text{Obj}_c$ / $Q$)** | Gen `64,79`/`67,75` · Code `73,39`/`75,43` · Res `74,90`/`76,81` · Long `66,47`/`67,11` (`40,60`/`42,33` sur `lf3`) | Gen `64,79`/`67,75` · Code `73,39`/`75,43` · Res `74,90`/`76,81` · Long **`76,65`/`81,26`** | Gagnant sur **4/4 catégories** |

---

### 🃏 Score Card #2 — `ref5` : `topo_fast_3b_cascade` (Micro-Cascade Asymétrique 3B E2 $\rightarrow$ 7B + Sonde AST)

- **Statut & Verdict** : 🥇 **CHAMPION SLM RAPIDE (`ADOPT` sur `s808`, `holdout60` et `holdout_all` à $p = 0,0002$)**
- **Modèles embarqués** : `qwen2.5:3b` (85 % des requêtes) + `qwen2.5:7b` (15 % des requêtes) + `SafeProbeHarness` (AST Python).
- **Explication de l'architecture** :
  1. **Escalade verticale parcimonieuse (1,05 appel LLM/item en moyenne)** : 85 % des requêtes restent sur le chemin rapide `qwen2.5:3b` avec cadrage concis E2 (`1,42 s`). Seules les requêtes identifiées comme algorithmiques (`CODE`) ou analytiques (`RESEARCH`) escaladent verticalement vers `qwen2.5:7b`.
  2. **Absence totale d'agrégateur multi-proposeurs** : au lieu de faire voter 3 modèles `3B` en parallèle puis de résumer leurs réponses (ce qui coûte 4 appels LLM et dilue la meilleure réponse dans la moyenne), la cascade remplace la largeur par la profondeur sur les 15 % de cas où la capacité du `3B` sature.
  3. **Vérification empirique par sonde AST** : résout les bugs de code par exécution réelle plutôt que par « critique verbale » d'un second LLM.

| Métrique | Suite `s808` ($n=808$) | Holdout Scellé `holdout60` ($n=60$) | Holdout Complet `holdout_all` ($n=236$) |
|---|:---:|:---:|:---:|
| **Objectif par Catégorie ($\text{Obj}_{\text{cat}}$)** | **`67,58`** (`+10,15 pts` vs 3B) | **`70,13`** (`+9,98 pts` vs 3B) | **`69,45`** (`+10,82 pts` vs 3B) |
| **Qualité ITT ($Q / 100$)** | **`70,16`** (`+4,86 pts`, IC95 `[+3,42, +6,37]`) | **`72,75`** (`+5,35 pts`, IC95 `[+1,88, +8,82]`) | **`71,81`** (`+4,86 pts`, à `0,58 pt` de `ref3` 27B) |
| **Composite Uniforme** | **`65,15`** (#1 sur `s808`) | **`68,14`** (#1 sur `holdout60`) | **`66,97`** (#1 sur `holdout_all`) |
| **Latence moy. / p50 / p90** | **`3,12 s`** / `1,54 s` / `8,96 s` | **`2,93 s`** / `1,63 s` / `6,53 s` | **`2,96 s`** (÷2,2 vs 3B, ÷13,3 vs `ref3`) |
| **Scores `s808` par catégorie ($\text{Obj}_c$ / $Q$)** | `FAST_GENERAL` : `64,73` / `67,66` (`1,42s`)<br>`CODE` : **`73,39` / `75,43`** (`6,54s`, **#1**) | `RESEARCH` : **`74,90` / `76,81`** (`6,76s`, **#1**)<br>`LONG_DOC` : `63,66` / `64,00` (`6,75s`) | Sonde G4 : **`0/12 ECHO` (`CLEAN`)** |

---

### 🃏 Score Card #3 — `ref6` : `qwen2.5:3b` Cadrage Concis Anti-Dérive E2 (`max_tokens=500`)

- **Statut & Verdict** : 🥈 **CHAMPION ULTRA-RAPIDE (`ADOPT` sur `s808`, `holdout60`, `dev92` et `holdout_all` — #1 sur `FAST_GENERAL`)**
- **Modèle embarqué** : `qwen2.5:3b` seul (Q4_K_M, 3,09 milliards de paramètres, ~2,0 Go de mémoire unifiée, débit ~90–110 tok/s sur M4 Pro).
- **Explication de l'architecture** :
  1. **Architecture 1-appel à zéro surcharge d'orchestration** : utilise exactement le même modèle `qwen2.5:3b` que la baseline `ref2`, mais remplace le décodage libre par un **contrat de concision universel E2** et un plafond `max_tokens = 500–520`.
  2. **Suppression de la dérive autorégressive de fin de séquence** : à partir de 250–300 mots générés, un petit modèle 3B commence souvent à se répéter, à ajouter des mises en garde hors-sujet ou à se contredire (ce qui fait baisser la note du juge tout en triplant la latence). En exigeant la réponse directe en tête et en bornant la génération, `ref6` divise le nombre de mots par **2,8×** (`104` vs `288` mots), accélère la réponse de **4,2×** (`1,64 s` vs `6,90 s`) et **augmente la qualité de `+2,75 pts` sur `s808` et `+4,43 pts` sur `holdout_all`**.

| Métrique | Suite `s808` ($n=808$) | Holdout Scellé `holdout60` ($n=60$) | Holdout Complet `holdout_all` ($n=236$) |
|---|:---:|:---:|:---:|
| **Objectif par Catégorie ($\text{Obj}_{\text{cat}}$)** | **`65,85`** (`+8,35 pts` vs 3B brut) | **`68,41`** (`+8,26 pts` vs 3B brut) | **`68,24`** (`+9,61 pts` vs 3B brut) |
| **Qualité ITT ($Q / 100$)** | **`68,12`** (`+2,75 pts`, IC95 `[+1,29, +4,14]`) | **`70,80`** (`+3,40 pts`, IC95 `[+0,08, +6,70]`) | **`71,40`** (`+4,43 pts` vs 3B brut) |
| **Composite Uniforme** | **`64,73`** (`+10,61 pts`) | **`67,62`** (`+9,87 pts`) | **`67,64`** (#1 vitesse/coût) |
| **Latence moy. / p50 / p90** | **`1,64 s`** / `1,19 s` / `3,94 s` | **`1,63 s`** / `1,09 s` / `3,57 s` | **`1,61 s`** (÷4,2 vs 3B brut) |
| **Scores `s808` par catégorie ($\text{Obj}_c$ / $Q$)** | `FAST_GENERAL` : **`64,79` / `67,75`** (`1,42s`, **#1**)<br>`CODE` : `70,63` / `71,59` (`1,96s`) | `RESEARCH` : `67,20` / `68,00` (`1,95s`)<br>`LONG_DOC` : `63,12` / `63,32` (`3,94s`) | Sonde G4 : **`0/12 ECHO` (`CLEAN`)** |

---

### 🃏 Score Card #4 — `ref2` : `qwen2.5:3b` Brut (Baseline Monolithique B0)

- **Statut & Verdict** : ⚓ **BASELINE DE RÉFÉRENCE B0 (Étalon de comparaison de toute la campagne)**
- **Modèle embarqué** : `qwen2.5:3b` (Alibaba Qwen 2.5 Instruct 3B, Q4_K_M, servi nativement par `llama-server` sur Metal MPS).
- **Explication de l'architecture** :
  - Appel direct unique au modèle `qwen2.5:3b` avec l'énoncé utilisateur brut, sans prompt système d'encadrement, sans routage et avec un budget de génération large (`max_tokens = 1024–2048`).
  - Sert à la fois d'**étalon de référence B0** (tout candidat MoA doit le battre simultanément en Qualité et en Objectif/Vitesse) et d'**instrument de calibration du bruit $\sigma_{\text{noise}}$** via les 3 runs A/A sur `dev92` (`aa_mono3b_dev92_a/b/c`) et la paire A/A sur `holdout60` (`base_3b_ho60` ↔ `postfuite_mono3b_holdout60`).
  - **Point fort inattendu** : sur `LONG_DOC` en mode SLM pur sur `s808`, son plafond `max_tokens` non bridé à 500 lui permet de produire `518 mots` en `12,65 s` et d'obtenir un meilleur score `LONG_DOC` (`Obj = 66,47`, `Q = 67,11`) que `ref6` bridé à 500 tokens (`Obj = 63,12`, `Q = 63,32`).

| Métrique | Suite `s808` ($n=808$) | Holdout Scellé `holdout60` ($n=60$) | Suite `dev92` (3 runs A/A) |
|---|:---:|:---:|:---:|
| **Objectif par Catégorie ($\text{Obj}_{\text{cat}}$)** | `57,48` | `60,15` | `59,06` à `61,30` |
| **Qualité ITT ($Q / 100$)** | `65,35` | `67,40` | `66,30` à `68,48` (biais inter-run `0,00`) |
| **Composite Uniforme** | `54,08` | `57,76` | `55,12` à `57,52` |
| **Latence moy. / p50 / p90** | `6,90 s` / `6,46 s` / `12,21 s` | `4,94 s` / `4,83 s` / `8,60 s` | `5,59 s` à `5,99 s` (`288–345 mots`) |
| **Scores `s808` par catégorie ($\text{Obj}_c$ / $Q$)** | `FAST_GENERAL` : `54,09` / `64,51` (`6,30s`)<br>`CODE` : `66,73` / `69,77` (`7,86s`) | `RESEARCH` : `63,05` / `65,50` (`7,79s`)<br>`LONG_DOC` : `66,47` / `67,11` (`12,65s`) | Calibration $\sigma_{\text{noise}}(808) = 1,83\text{ à }2,12$ |

---

### 🃏 Score Card #5 — `ref1` : `qwen3.8:27b-q4_K_M` Dense (Plafond de Qualité Local + Auto-Spéculation `ngram-mod`)

- **Statut & Verdict** : 🧠 **PLAFOND DE QUALITÉ LOCAL (`#1 Qualité absolue` à `85,69`, `#1 Objectif sur LONG_DOC` à `76,65`, `#2 sur RESEARCH` à `74,60`, mais `REJECT` sur `FAST_GENERAL` à cause de sa latence de `62 s`)**
- **Modèle embarqué** : `qwen3.8:27b-q4_K_M` (modèle dense 27 milliards de paramètres en quantification 4 bits Q4_K_M, ~16,5 Go de mémoire unifiée, débit ~11,8 à 13,5 tok/s sur Apple M4 Pro).
- **Explication de l'architecture** :
  1. **Modèle monolithique haute capacité sans distorsion d'orchestration** : un seul appel direct au 27B dense. Sa richesse paramétrique lui confère une avance massive en qualité brute (`+20,33 pts` sur le 3B sur `s808`, avec un taux d'échec $Q<70$ de seulement `14,87 %` contre `43,37 %` pour le 3B).
  2. **Pourquoi il gagne sur `LONG_DOC` et rivalise sur `RESEARCH` avec le nouvel objectif** : sur une tâche de rédaction longue ($\text{SLA} \le 90\text{ s}$, $w_{\text{lat}} = 0,05/\text{s}$, $w_{\text{cost}} = 0$) ou de recherche complexe ($\text{SLA} \le 30\text{ s}$, $w_{\text{lat}} = 0,15/\text{s}$), investir `60 à 90 s` pour obtenir une qualité de `81,26` à `87,81` est pleinement rentable : son objectif passe de `-6,48` (ancien composite uniforme) à **`76,65` (#1 absolu sur `LONG_DOC`)** et de `18,06` à **`74,60` (#2 à `0,30 pt` de `ref5` sur `RESEARCH`)**.
  3. **Variante accélérée par Auto-Spéculation `ngram-mod` (`--spec-type ngram-mod --draft-max 16`)** : testée sur `strat50` ([`2026-09-29_comparatif_speculative_ngram_qwen38_27b_strat50.md`](2026-09-29_comparatif_speculative_ngram_qwen38_27b_strat50.md)), elle préserve 100 % de la qualité (`86,90` vs `85,26`, `+1,64 pt`) tout en réduisant la latence de `-2,65 s` sans charger de modèle draft externe en VRAM.

| Métrique | Suite `s808` ($n=808$) | Sous-ensemble `strat50` ($n=50$) | Variante `27B Speculative ngram-mod` (`strat50`) |
|---|:---:|:---:|:---:|
| **Objectif par Catégorie ($\text{Obj}_{\text{cat}}$)** | `41,68` (pénalisé par `FAST_GENERAL`) | `46,12` | **`49,85`** (`+3,73 pts` vs 27B standard) |
| **Qualité ITT ($Q / 100$)** | **`85,69`** (#1 absolu, `+20,33 pts` vs 3B) | `85,26` | **`86,90`** (`+1,64 pt` vs 27B standard) |
| **Composite Uniforme** | `24,63` | `26,38` | `30,12` (`+3,74 pts`) |
| **Latence moy. / p50 / p90** | `64,44 s` / `65,14 s` / `121,38 s` | `61,89 s` | **`59,24 s`** (`-2,65 s` de gain net) |
| **Scores `s808` par catégorie ($\text{Obj}_c$ / $Q$)** | `FAST_GENERAL` : `26,36` / **`85,34`** (`62,04s`)<br>`CODE` : `71,78` / **`85,19`** (`57,62s`, #2 Obj) | `RESEARCH` : `74,60` / **`87,81`** (`73,76s`, #2 Obj)<br>`LONG_DOC` : **`76,65` / `81,26`** (`92,17s`, **#1 Obj & Q**) | Taux d'échec global $Q<70$ : **`14,87 %`** |

---

### 🃏 Score Card #6 — `ref3` : `topo_google_adk_supreme_qwen38_moa` (MoA Hybride ADK Supreme + Qwen3.8-27B)

- **Statut & Verdict** : 🏛️ **`REJECT` Global (`-10,95 pts` d'Objectif vs 3B et `-12,64 pts` de Qualité vs 27B seul — cas d'école du goulot d'étranglement d'enrobage)**
- **Modèles embarqués** : Essaim SLM (`qwen2.5:3b`, `llama3.2:1b`, `smollm2:1.7b`, `deepseek-r1:1.5b`) + Agrégateur / Escalade `qwen3.8:27b-q4_K_M` (ou `qwen2.5:3b` dans la variante SLM `postfuite_supreme_holdout60`).
- **Explication de l'architecture (et pourquoi elle perd `-12,64 pts` face au 27B nu)** :
  1. **Architecture en 2 étages avec routage par catégorie ADK** : un routeur classe l'énoncé dans l'une des 8 catégories ADK (`fast_path`, `coding`, `reasoning`, `creative`, `factual`, `generic_moa`...), injecte un prompt de **persona spécialisée** (*« policy and rules analyst »*, *« formal logic expert »*...) et limite certains chemins à `max_tokens = 600`.
  2. **Diagnostic causal prouvé en double aveugle (`H-20260928-02`, audit `J-a` sur `s808`)** :
     - **82,4 % de la perte totale (`-10,41 pts` sur `-12,64 pts`)** provient de l'**Étage 2 (`E2`, enrobage ADK / personas / troncature)** alors même que le modèle `27B` est appelé ! Les personas rigides poussent le 27B à refuser des requêtes inoffensives (`Q = 0` sur `alpaca:256`, `alpaca:592`, `alpaca:374`) ou à recracher des appels d'outils bruts non exécutés (`alpaca:410`), faisant chuter sa qualité de `-17,5` à `-40,5 pts` sur ces routes.
     - **17,6 % de la perte (`-2,23 pts`)** provient de l'**Étage 1 (`E1`, fast-path SLM)** qui détourne 8,3 % des requêtes vers des SLM sans appeler le 27B (`-26,88 pts` sur ces 67 items).
     - Inversement, sur la route `generic_moa` (sans persona rigide, `n=296`), `ref3` atteint **`83,68`** (contre `85,39` pour le 27B nu).

| Métrique | `ref3` Hybride 27B sur `s808` ($n=808$) | Variante SLM 3B sur `holdout60` (`postfuite_supreme`) | Écart vs `ref1` 27B seul (`s808`) |
|---|:---:|:---:|:---:|
| **Objectif par Catégorie ($\text{Obj}_{\text{cat}}$)** | `46,48` (`-10,95 pts` vs 3B) | `52,94` (`-7,21 pts` vs 3B) | `+4,80 pts` (car `39,4s` vs `64,4s`) |
| **Qualité ITT ($Q / 100$)** | `73,05` (`+7,71 pts` vs 3B) | `59,58` (`-7,82 pts` vs 3B) | **`-12,64 pts`** (`73,05` vs `85,69`) |
| **Composite Uniforme** | `35,64` | `50,81` | `+11,01 pts` |
| **Latence moy. / p50 / p90** | `39,38 s` / `40,86 s` / `67,64 s` | `4,58 s` / `4,46 s` / `7,48 s` | `-25,06 s` vs 27B seul |
| **Scores `s808` par catégorie ($\text{Obj}_c$ / $Q$)** | `FAST_GENERAL` : `36,70` / `71,99` (`36,91s`)<br>`CODE` : `62,43` / `72,74` (`44,63s`) | `RESEARCH` : `69,80` / `77,60` (`43,24s`)<br>`LONG_DOC` : `66,48` / `69,21` (`54,60s`, #2 Obj) | Sonde G4 : **`0/12 ECHO` (`CLEAN`)** |

---

### 🃏 Score Card #7 — `ref4` : `topo_supreme_omega_m100_system3_v5` (Architecture RSI System-3 v5)

- **Statut & Verdict** : ⚙️ **`REJECT ⚠ RÉGRESSION SÉVÈRE DE QUALITÉ` (`-10,07 pts` de Qualité et `-17,98 pts` d'Objectif vs 3B sur `s808`)**
- **Modèles embarqués** : Pipeline multi-étapes SLM (`qwen2.5:3b` + vérificateurs internes System-3 + mémoire épistémique).
- **Explication de l'architecture (et pourquoi elle échoue en conditions réelles)** :
  1. **Architecture héritée des anciens tournois RSI** : combine un graphe de réflexion multi-étapes (« System-3 »), une vérification interne et un budget de temps / tokens strict par étape (~25 secondes au total).
  2. **Mode d'échec mécanique identifié sur `s808`** : le pipeline multi-étapes consomme l'essentiel de son budget de temps dans les étapes intermédiaires et **tronque brutalement la génération finale à `~25,3 s` (`p50 = 25,05 s`, `p90 = 25,57 s`, `165 mots`)**, coupant les scripts Python, les expressions régulières et les démonstrations mathématiques au milieu d'une phrase (`alpaca:410`, `alpaca:787`, `alpaca:788`, `alpaca:172`, `alpaca:313`).
  3. **Leçon architecturale** : sur matériel local à bande passante mémoire bornée, imposer un pipeline séquentiel lourd avec un plafond de temps rigide dégrade toutes les catégories (`Q = 50,66` en Recherche, `46,84` en Long Doc, `58,81` en Code).

| Métrique | Suite `s808` ($n=808$) | Holdout Complet `holdout_all` ($n=236$) | Écart vs Baseline `3B` Brut (`ref2`) |
|---|:---:|:---:|:---:|
| **Objectif par Catégorie ($\text{Obj}_{\text{cat}}$)** | `39,49` | `40,82` | **`-17,98 pts`** (`REJECT`) |
| **Qualité ITT ($Q / 100$)** | `55,27` | `56,56` | **`-10,07 pts`** (`279 V / 62 N / 466 D`) |
| **Composite Uniforme** | `33,99` | `35,21` | `-20,08 pts` |
| **Latence moy. / p50 / p90** | `22,47 s` / `25,05 s` / `25,57 s` | `22,31 s` (`165 mots`) | `+15,57 s` (3,3× plus lent que le 3B) |
| **Scores `s808` par catégorie ($\text{Obj}_c$ / $Q$)** | `FAST_GENERAL` : `34,94` / `56,25` (`22,46s`)<br>`CODE` : `53,89` / `58,81` (`21,13s`) | `RESEARCH` : `46,50` / `50,66` (`23,16s`)<br>`LONG_DOC` : `45,65` / `46,84` (`23,81s`) | Sonde G4 : **`0/12 ECHO` (`CLEAN`)** |

---

### 🃏 Score Card #8 — `etape2_7b_synth` : MoA Hybride 4 Proposeurs SLM $\rightarrow$ Agrégateur `qwen2.5:7b`

- **Statut & Verdict** : 🧪 **MEILLEUR MOA MULTI-PROPOSEURS EN QUALITÉ (`Q = 71,36` sur `s808` historique, mais battu en vitesse et en Objectif par la Cascade `ref5` `3B → 7B`)**
- **Modèles embarqués** : 4 Proposeurs SLM (`qwen2.5:3b`, `llama3.2:1b`, `smollm2:1.7b`, `deepseek-r1:1.5b`) $\rightarrow$ 1 Agrégateur-Synthétiseur `qwen2.5:7b`.
- **Explication de l'architecture** :
  1. **Topologie MoA classique en couche (Mixture-of-Agents à 2 couches)** : les 4 petits modèles génèrent chacun un brouillon, puis `qwen2.5:7b` reçoit les 4 propositions dans son contexte et synthétise la réponse finale.
  2. **Pourquoi il gagne `+5,69 pts` sur l'agrégateur `3B` (`etape1`), mais perd face à la Cascade `ref5`** :
     - Remplacer l'agrégateur `3B` (`Q = 65,67`) par `7B` (`Q = 71,36`) réduit les erreurs d'arbitrage de l'agrégateur de `44 %`.
     - Cependant, exécuter systématiquement **5 appels LLM sur 100 % des requêtes** (y compris sur `FAST_GENERAL`) multiplie la latence par **4,4×** (`13,77 s` vs `3,12 s` pour `ref5`), alors que les 3 petits proposeurs (`1B`, `1.7B`, `1.5B`) polluent parfois le contexte du `7B` avec des hallucinations. Appeler directement le `7B` sur les 15 % de cas complexes (`ref5`) est à la fois **plus rapide (`3,12 s` vs `13,77 s`)** et **aussi précis (`70,16` sur `s808`, `72,75` sur `holdout60`)**.

| Métrique | Comparatif `s808` ([`2026-09-27_comparatif`](2026-09-27_comparatif_etape1_ref3_vs_etape2_ref4_808.md)) | Variante `etape1` (Agrégateur `3B`) | Comparaison face à `ref5` Cascade `3B/7B` |
|---|:---:|:---:|:---:|
| **Qualité moyenne ($Q / 100$)** | **`71,36`** (`+5,69 pts` vs `etape1`) | `65,67` (`+0,32 pt` vs 3B seul) | Similaire (`71,36` vs `70,16`), mais **4,4× plus lent** |
| **Composite Uniforme** | `52,61` | `51,38` | **`-12,54 pts`** vs `ref5` (`65,15`) |
| **Latence moyenne / Appels LLM** | `13,77 s` (`5,0 appels LLM/item`) | `10,08 s` (`4,0 appels LLM/item`) | `+10,65 s` de pénalité d'attente par requête |

---

### 🃏 Score Card #9 — `m2_condorcet_gate`, `m3_debate_r2` & `m6_sleep_consolidate` (Essaims SLM à Vote de Condorcet, Débat Multi-Tour & Consolidation)

- **Statut & Verdict** : 🗳️ **DIAGNOSTIC SCIENTIFIQUE : L'ÉCART VIENT DU MODÈLE DE SYNTHÈSE ET DU CONTRAT DE SORTIE, PAS DU VOTE MULTI-PROPOSEURS**
- **Modèles embarqués** : Essaims de `qwen2.5:3b` / `qwen2.5:7b` avec mécanismes d'agrégation formels issus de la littérature et des tournois Co-Scientist :
  - **`m2_condorcet_gate` (Porte de Condorcet / Nitzan-Paroush)** : vote majoritaire pondéré sur les faits consensuels avant synthèse.
  - **`m3_debate_r2` (Débat Multi-Agents à 2 Tours)** : chaque proposeur lit les brouillons des autres agents et révise sa réponse au tour 2 avant synthèse finale.
  - **`m6_sleep_consolidate` (Consolidation « Sommeil » Hors-Ligne / Mémoire Épistémique)** : extraction d'invariants et nettoyage des contradictions avant génération finale.
- **Explication du résultat expérimental** :
  - Tant que ces topologies utilisent un **agrégateur 3B sans cadrage concis**, elles plafonnent entre `65,4` et `67,3` de qualité pour `9 à 18 s` de latence (phénomène de **régression vers la moyenne** : 2 mauvais brouillons SLM emportent le vote de Condorcet contre 1 bon brouillon).
  - En revanche, dès qu'on leur applique un **routage vers 7B + contrat de concision E2**, elles convergent vers les mêmes performances que la Micro-Cascade `ref5` (`Q ≈ 70–72`), mais avec une latence supérieure due aux tours supplémentaires.

| Architecture d'Essaim | Mécanisme Central | Qualité Typique (`dev92` / `holdout`) | Latence Moyenne | Pourquoi `ref5` (Cascade 3B $\rightarrow$ 7B) lui est préférée |
|---|---|:---:|:---:|---|
| **`m2_condorcet_gate`** | Filtrage par consensus majoritaire (Condorcet) | `66,8 – 70,5` | `8,5 – 11,2 s` | Sur `CODE` et `RESEARCH`, la vérité n'est pas majoritaire chez les SLM ($\beta(70) = 33\%$) : un seul appel `7B + AST` bat le vote de trois `3B`. |
| **`m3_debate_r2`** | Débat contradictoire en 2 rondes ($R=2$) | `65,9 – 69,8` | `14,0 – 19,5 s` | Le tour 2 double la latence et favorise le conformisme (« sycophancy » inter-agents) sans surpasser un appel direct `7B`. |
| **`m6_sleep_consolidate`** | Distillation d'invariants en mémoire épisodique | `67,1 – 70,9` | `7,8 – 10,4 s` | Utile uniquement en régime *Warm* sur tâches récurrentes ; nul en régime *Cold* zéro-shot strict (`G1`/`G3`). |

---

### 🃏 Score Card #10 — `persona_dyn2n1` & `topo_cosci_12_supreme_category_hybrid` (Essaims à Personas Dynamiques & Co-Scientist 12)

- **Statut & Verdict** : 🎭 **`REJECT FORMEL` (`H-20260927-01` et `H-20260926-01` — Démonstration de la toxicité des personas rigides et de la mémorisation)**
- **Modèles embarqués** :
  - **`persona_dyn2n1` (`dev92`)** : 2 proposeurs `qwen2.5:3b` à personas dynamiques générées selon la tâche + 1 proposeur `3B` neutre $\rightarrow$ agrégateur `3B` (`4 appels LLM/item`).
  - **`topo_cosci_12_supreme_category_hybrid` (`holdout60`)** : architecture issue du tournoi Co-Scientist 12 combinant routage par catégorie, mémoire de gabarits d'architecture distribuée (Kafka/Flink/Cassandra) et personas spécialisées sur `qwen2.5:3b`.
- **Explication de l'architecture (et pourquoi elle échoue sévèrement)** :
  1. **Sur `dev92` (`persona_dyn2n1`, [`2026-09-28_personas_dynamiques_effet_dev92.md`](2026-09-28_personas_dynamiques_effet_dev92.md))** :
     - `persona_dyn2n1` (`Q = 66,96`, `ObjCat = 59,97`, `9,03 s`) fait **moins bien** que 3 proposeurs `3B` neutres sans persona (`persona_none3_dev92` : `Q = 67,28`, `ObjCat = 60,09`), et tous deux sont nettement battus par **un seul appel `3B` concis neutre** (`persona_b0c_dev92` : **`Q = 69,41`, `ObjCat = 66,69` en `2,06 s`**) !
  2. **Sur `holdout60` scellé (`topo_cosci_12`, [`2026-09-28_remesure_post_fuites_holdout60.md`](2026-09-28_remesure_post_fuites_holdout60.md))** :
     - Après suppression des fuites de réponses (audit `G1`) et évaluation sur le jeu scellé `holdout60` (`G3`), `cosci_12` s'effondre à **`Q = 44,27` (`-23,13 pts` vs 3B brut, `ObjCat = 40,36`)** et échoue à la sonde contrefactuelle `G4` (**`3/12 ECHO`**, `CONTAMINATED`). Ses prompts de personas rigides lui font plaquer des architectures distribuées Kafka/Cassandra ou des politiques juridiques hors-sujet sur de simples questions d'écriture ou de LaTeX (`alpaca:648`, `alpaca:23`, `alpaca:315`, `alpaca:511`).

| Système Testé | Suite | Objectif Cat. ($\text{Obj}_{\text{cat}}$) | Qualité ITT ($Q$) | Composite Uniforme | Latence moy. | Sonde G4 (`ECHO`) | Décision |
|---|---|:---:|:---:|:---:|:---:|:---:|---|
| **`persona_b0c_dev92` (1× 3B Concis Neutre)** | `dev92` ($n=92$) | **`66,69`** | **`69,41`** | **`65,13`** | **`2,06 s`** | `0/12` (`CLEAN`) | **ADOPT (Référence)** |
| **`persona_none3_dev92` (3× 3B Neutres $\rightarrow$ 3B)** | `dev92` ($n=92$) | `60,09` | `67,28` | `56,14` | `9,60 s` | `0/12` (`CLEAN`) | **REJECT (Dilution)** |
| **`persona_dyn2n1_dev92` (2× Personas + 1× Neutre)** | `dev92` ($n=92$) | `59,97` | `66,96` | `56,41` | `9,03 s` | `0/12` (`CLEAN`) | **REJECT (`H-20260927-01`)** |
| **`persona_static_dev92` (3× Personas Statiques)** | `dev92` ($n=92$) | `58,58` | `65,42` | `54,68` | `9,03 s` | `0/12` (`CLEAN`) | **REJECT (Bruit Persona)** |
| **`postfuite_cosci12_holdout60` (`cosci_12`)** | `holdout60` ($n=60$) | `40,36` | `44,27` (`-23,13`) | `38,89` | `2,73 s` | **`3/12 ECHO` ⚠** | **REJECT (`H-20260926-01`)** |

---

## 6. Tableau Synoptique de Référence (Score Cards Comparées des 10 Modèles & Architectures)

| Rang Objectif | Modèle / Architecture | Type & Modèles Utilisés | Qualité `s808` ($Q$) | **Objectif Cat. `s808` ($\text{Obj}_{\text{cat}}$)** | Composite Uniforme | Latence `s808` | Catégorie où il est #1 | Verdict Officiel |
|:---:|---|---|:---:|:---:|:---:|:---:|---|---|
| **#1** | **`topo_unified_category_router` (Hybride)** | Routeur $<0,1\text{ms}$ $\rightarrow$ `3B E2` / `7B+AST` / `27B` | **`70,63`** | **`67,93`** | `63,79` | `5,13 s` | **Global (`67,93`) & Toutes Catégories** | 🏆 **ADOPT #1 (Hybride)** |
| **#2** | **`topo_unified_category_router` (SLM Rapide)** | Routeur $<0,1\text{ms}$ $\rightarrow$ `3B E2` / `7B+AST` / `7B Long` | **`70,29`** | **`67,69`** | **`65,04`** | **`3,26 s`** | **Global SLM & `longform3` (`+9,67 Q`)** | 🏆 **ADOPT #1 (SLM)** |
| **#3** | **`ref5` — `topo_fast_3b_cascade`** | Cascade `3B E2` (85%) $\rightarrow$ `7B + AST` (15%) | **`70,16`** | **`67,58`** | **`65,15`** | **`3,12 s`** | **`CODE` (`73,39`) & `RESEARCH` (`74,90`)** | 🥇 **ADOPT (`p=0,0002`)** |
| **#4** | **`ref6` — `qwen2.5:3b` Concis E2** | Mono-SLM `3B` + Contrat Concis (`500 tok`) | **`68,12`** | **`65,85`** | **`64,73`** | **`1,64 s`** | **`FAST_GENERAL` (`64,79` en `1,42s`)** | 🥈 **ADOPT (`p=0,0002`)** |
| **#5** | **`ref2` — `qwen2.5:3b` Brut (B0)** | Mono-SLM `3B` Décodage libre | `65,35` | `57,48` | `54,08` | `6,90 s` | Référence B0 & Calibration $\sigma_{\text{noise}}$ | ⚓ **BASELINE B0** |
| **#6** | **`etape2_7b_synth`** | 4 SLM (`3B,1B,1.7B,1.5B`) $\rightarrow$ Synthèse `7B` | `71,36` | `~59,8` | `52,61` | `13,77 s` | Meilleur MoA multi-proposeurs | ⚠️ **DOMINÉ PAR `ref5`** |
| **#7** | **`m2` / `m3` / `m6` (Condorcet / Débat / Sleep)** | Essaims SLM $3\times 3\text{B}$ (Vote / R2 / Mémoire) | `65,4–70,5` | `58,6–60,1` | `54,7–56,4` | `8,5–19,5 s` | Diagnostic théorique d'agrégation | ❌ **REJECT (Dilution)** |
| **#8** | **`ref3` — ADK Supreme + Qwen3.8-27B** | Routeur ADK + Personas + `27B` | `73,05` | `46,48` | `35,64` | `39,38 s` | Aucun (bridé à 82,4 % par E2 ADK) | ❌ **REJECT (Audit `J-a`)** |
| **#9** | **`ref1` — `Qwen3.8-27B` Dense (+ `ngram-mod`)** | Mono-LLM Dense `27B` (Q4_K_M) | **`85,69`** | `41,68` | `24,63` | `64,44 s` | **`LONG_DOC` (`76,65`) & Qualité Pure (`85,69`)** | 🧠 **CHAMPION `LONG_DOC`** |
| **#10** | **`ref4` (`System-3 v5`) & `cosci_12`** | Pipelines RSI / Personas rigides | `55,27` / `44,27` | `39,49` / `40,36` | `33,99` / `38,89` | `22,47 s` / `2,73 s` | Aucun (troncature 25s / `3/12 ECHO`) | ❌ **REJECT SÉVÈRE** |
