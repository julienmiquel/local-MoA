# 🗂️ Backlog d'expériences MoA : une série de nuits batch de 8 h, toutes théories du dépôt
**Date**: 2026-10-03

> **Objet** : transformer **toutes** les théories du dépôt en un backlog priorisé d'expériences falsifiables, puis les répartir en **5 nuits batch de 8 h** exécutables par le harnais (`moa_bench.py` → `compare_runs.py`), sous les garde-fous G1–G6.
>
> Sources :
> - acquis empiriques L1–L32 et questions ouvertes ;
> - catalogue SOTA du 27/09 (familles A–J, programme E0–E7) ;
> - complément du 28/09 (C7, J-a, A9, C8–C10, B7–B10, D7–D9, F13) ;
> - tournois Co-Scientist (JTMS/AGM, P≠NP, Saga, Sheaf, DGEI, KSER/GDKRE) ;
> - taxonomie des échecs M1–M6 du 02/10 ;
> - journal de recherche.
>
> **Livrables** :
> - le runner [`work/night_batch_runner.py`](../work/night_batch_runner.py) ;
> - les tranches DEV [`work/build_dev_slices.py`](../work/build_dev_slices.py) ;
> - l'analyse offline [`work/o1_oracle_router.py`](../work/o1_oracle_router.py) ;
> - 4 hypothèses pré-enregistrées (`H-20261003-01` à `-04`).

---

## 0. Résumé exécutif

| Élément | Valeur |
|---|---|
| Expériences au backlog | **41**, dont 35 avec GPU et 6 offline. Elles viennent de **9 sources théoriques**. |
| Nuits planifiées | **5 × 8 h**, soit ~34 h de GPU estimées, avec un coupe-circuit à T0 + 7 h 40 et reprise par `--run-id` |
| Exécutables **dès ce soir** | **Nuit 1** (fondation `dev_all`, 7,2 h) et **Nuit 2** (variantes de routes, 6,9 h) : aucun code à écrire, seulement des variantes `--arch-kwargs` |
| À construire avant les nuits 3–4 | **8 architectures** via `moa-architecture-builder`, ≈ 1 journée. Tant qu'elles manquent, les étapes sont sautées (`BLOCKED`) sans arrêter la nuit. |
| Hypothèses pré-enregistrées | `H-20261003-01` (O1 oracle/routeur), `-02` (spéculatif 27B), `-03` (RESEARCH → 27B), `-04` (CODE → coder 1.5B) |
| ✅ **P0 levé** (10 h 58) | **15,6 Go de disque libre**, contre 9,7 Go avant nettoyage. `~/.ollama/models` a perdu 6,1 Go : 4 petits modèles inutilisés et le projecteur vision du 27B. Le seuil des étapes 27B du runner est abaissé à 14 Go, avec l'accord de l'utilisateur. `preflight --arch ref12` est ✅ avec `LLAMA_MODELS_MAX=2`. **La nuit 1 a été lancée le 2026-10-03 à 10 h 58.** À 12 h 07, le nettoyage de `~/.cache/huggingface` (−21 Go d'anciens modèles HF) a porté l'espace libre à **35 Go**. |
| Baseline de toutes les décisions | `ref12` (`topo_unified_7b_gemma3n_e2_router`, champion Low-RAM) **remesuré sur `dev_all` (566 items)** en nuit 1, et non sur s808 (contaminé) |
| Holdout | **Une seule** confirmation `holdout_fresh` dans toute la série : le composé `ref14`, en nuit 5 (§7) |

> [!IMPORTANT]
> **Idée directrice** : la nuit 1 produit une **matrice membre × item** sur les 566 prompts DEV : 7B E2, Gemma3n E2, 3B E2, 27B E2 et `ref12`. Les nuits 2–3 y ajoutent des échantillons à t = 0,7.
>
> Une large part des théories se teste ensuite **sans GPU** par simulation appariée sur ces réponses déjà jugées (`o1_oracle_router.py`) :
> - routage (B2, C7, G1) ;
> - cascade (B4, B7, B8) ;
> - Self-MoA, MBR, best-of-N (A2, C5, C10).
>
> Les nuits suivantes ne servent qu'à **confirmer en conditions réelles** les variantes que la simulation désigne.

---

## 1. Inventaire des sources théoriques

| # | Source | Contenu exploité | Exp. dérivées |
|---|---|---|---|
| S1 | [`empirical_learnings.md`](../.agents/skills/moa-research-loop/references/empirical_learnings.md) | Acquis à exploiter :<br>- L22 levier E2 ;<br>- L24 plafonds par route ;<br>- L26 synergie inter-familles ;<br>- L27/L31 qualité brute du 27B ;<br>- L29 27B sur LONG_DOC ;<br>- L32 plafond physique du spéculatif.<br>À ne pas reproduire : L21 (essaims), L28 (A9). | 12 |
| S2 | [SOTA 27/09](2026-09-27_analyse_exhaustive_techniques_moa_rapide_apple_silicon.md) §4–§7 | Familles A (Self-MoA), B (routage/cascade), C (vote/sélection), D (vérification/outils), E (budget), F (serving), G (membres) | 17 |
| S3 | [Complément 28/09](2026-09-28_complement_etat_art_conception_moa_archives_podcasts.md) §4 et §8 | C7, J-a, C8 (vote pivot), C10 (MBR), B7 (NLI/accord), B8 (conforme), B9 (logprobs), D7 (retrait), D8 (traceback), F13 et J-b (SPRT/Shapley) | 9 |
| S4 | [Taxonomie M1–M6](2026-10-02_taxonomie_echecs_et_audit_biais_longueur_champions.md) | Échecs de `ref12` :<br>- **M1 hallucinations : 98/126 (77,8 %)** ;<br>- M3 : 11 ;<br>- M6 troncatures : 9 ;<br>- M4 : 4 ;<br>- M2 : 3 ;<br>- M5 : 1. | 8 |
| S5 | Co-Scientist (`coscientist_digest.py`, [`idea_to_hypothesis.md`](../.agents/skills/moa-research-loop/references/idea_to_hypothesis.md)) | Idées traduites :<br>- JTMS/AGM → retrait (D7) ;<br>- P≠NP → best-of-K + vérificateur ;<br>- Sheaf-Laplacian → désaccord des proposeurs ;<br>- Saga/DGEI → reprise ciblée d'une section tronquée ;<br>- passage au crible des modèles < 1B → routeur léger. | 5 |
| S6 | Journal de recherche (`research_journal.py list`) | Pistes à ne pas rejouer :<br>- `-np 4` ;<br>- spéculatif 7B ;<br>- personas ;<br>- inter-familles v1 ;<br>- réparation AST (D8 v1).<br>Pistes à poursuivre : 27B sur route ; holdout_fresh consommé une fois. | — (filtre) |
| S7 | [Marathons s808](2026-10-02_comparatif_s808_marathons_ref1_a_ref12.md) | Part de trafic par catégorie : FAST_GENERAL 547, RESEARCH 151, CODE 91, LONG_DOC 19. Sert à pondérer le gain attendu. | — (pondération) |
| S8 | [Serving np4](2026-10-02_serving_np4_slots_paralleles_ref12_dev92.md) | Plateforme liée par la bande passante. Conséquence : tout échantillonnage k > 1 est **séquentiel**, donc son coût est ×k. | — (coûts) |
| S9 | `moa-test-protocol` / `moa-scientific-rigor` | Mesures transverses : σ A/A du champion, tranches de puissance, SPRT/Shapley, budget holdout | 4 |

---

## 2. Méthode de priorisation et règles de conception

1. **Score de priorité** :

   $P = \Delta\text{ObjCat attendu} \times \text{part de trafic} \times \Pr(\text{succès}) / \text{heures GPU}$

   Cette valeur est corrigée par la **valeur d'information** : une expérience qui conditionne plusieurs autres (la matrice de la nuit 1, le spéculatif 27B) passe en tête.
2. **Tranches DEV par route** ([`work/slices/`](../work/slices/)) : elles reproduisent exactement la décision du routeur lexical déterministe de `ref12`, sans aucun appel LLM. Une variante qui ne modifie qu'une route se mesure sur sa tranche, ce qui donne plus de puissance pour le même coût, puis s'apparie par id avec `n1_ref12_devall`. `compare_runs.py` ne retient alors que les paires communes.

   | Tranche | n | Usage |
   |---|---|---|
   | `dev_general.ids` | 412 | Budget, température et Chain-of-Draft de la route GENERAL |
   | `dev_research.ids` | 104 | CoVe, Self-MoA, 27B, escalade |
   | `dev_code.ids` | 35 | coder 1.5B, D8 (complété par `deepswe16`) |
   | `dev_long_doc.ids` | 15 | LONG_DOC v2, SoT, ref13 (complété par `longform5`) |
   | `dev_numeric.ids` | 49 | PAL (D1), self-consistency (C1) |
   | `dev_longreq.ids` | 2 | Demandes explicites ≥ 500 mots : **trop rares en DEV** → diagnostic seulement |

3. **Garde-fous intégrés au runner** :
   - **G1** : `preflight.py --arch` (inclut `leak_scan`) en tête de chaque nuit ;
   - **G3** : `--confirm-holdout` sur une seule étape de toute la série ;
   - **G4** : `perturbation_probe --with-originals` avant adoption ;
   - σ du **champion lui-même** (A/A `ref12` × 2 sur dev92, nuit 2) utilisé comme `--noise` de toutes les comparaisons suivantes.
4. **Contraintes matérielles** (S8, L12, L32) :
   - un seul processus GPU ;
   - `-np 1` ;
   - `LLAMA_MODELS_MAX=2` explicite ;
   - redémarrage propre de `llama-server` à chaque changement de famille ;
   - les blocs 27B sont regroupés **en fin de nuit**, pour un seul rechargement ;
   - le décodage spéculatif du 27B n'est activé que si la nuit 1 a mesuré un gain de latence ≥ 25 % (`SPEC27=auto`). Deux modes sont mesurés : `ngram` (`--spec-default`, ngram-mod sans modèle draft) et `draft` (qwen2.5:0.5b attaché au seul 27B via [`configs/llama_preset_spec27_draft05.ini`](../configs/llama_preset_spec27_draft05.ini), configuration L12).
5. **Coûts unitaires utilisés** (latence par item mesurée, jugement Gemini en parallèle) :

   | Configuration | Latence par item |
   |---|---|
   | 3B E2 | ≈ 1,6 s |
   | 7B E2 | ≈ 4,6 s |
   | `ref12` | ≈ 5,5 s |
   | Gemma3n E2 | ≈ 5,0 s |
   | 27B E2 concis | ≈ 37 s, ≈ 20 s attendu avec spéculatif |
   | `ref13` sur LONG_DOC | ≈ 65 s |

   Pour l'échantillonnage k = 3, le coût est ×3 (séquentiel).

---

## 3. Prérequis (à lever **avant** la nuit 1)

| ID | Prérequis | Statut 2026-10-03 | Action |
|---|---|---|---|
| **P0** | Disque ≥ 20 Go libres (30 Go recommandés). Le swap macOS est sur disque. | ⚠️ **14,7 Go** | `~/.ollama/models` est passé de 29 à 25 Go (`deepseek-r1:1.5b`, `smollm2:1.7b`, `llama3.2:1b` et `qwen2.5-coder:1.5b` q4 supprimés). Tous les modèles restants servent le backlog. Le dernier levier dans Ollama est le projecteur vision du 27B (0,9 Go) ; sinon, il faut libérer de l'espace hors dépôt (~417 Go utilisés). |
| P1 | `llama-server` 8088 libre pour le runner : il le redémarre avec `models_max=2`. | ⚠️ Le serveur utilisateur (PID 28100) tourne. | Accepter son redémarrage par le runner, ou l'arrêter avant de lancer. |
| P2 | Tranches DEV | ✅ Générées (`work/build_dev_slices.py`) | — |
| P3 | Hypothèses pré-enregistrées | ✅ `H-20261003-01…04` ; les autres (`H-TBD`) sont à enregistrer la veille de leur nuit | `research_journal.py add` |
| P4 | Quota API Gemini (juge) | ≈ 2 900 jugements en nuit 1, ≈ 2 600 en nuit 2 | Vérifier le quota |
| P5 | 8 architectures des nuits 3–4 | ❌ À construire (§6) | `moa-architecture-builder`, en journée |
| P6 | Ne pas lancer deux nuits en parallèle ni d'autre job GPU | — | — |

---

## 4. Catalogue des expériences (théorie → hypothèse → expérience)

Les colonnes sont les mêmes pour toutes les familles :

- **Type** :
  - **V** : variante `--arch-kwargs`, aucun code ;
  - **C** : architecture à construire ;
  - **O** : offline, 0 GPU.
- **Source** : renvoie au §1. « ⚠️ » signale une réserve.
- **Critère** :
  - ADOPT provisoire sur DEV : ΔObjCat > σ_ref12 et borne basse de l'IC95 % > 0 ;
  - toute contrainte de SLA ou de latence s'ajoute.

### 4.1 Fondation, données et méthode

| ID | Théorie (source) | Hypothèse falsifiable | Type | Suite | GPU | Critère | Nuit | Prio |
|---|---|---|:---:|---|---:|---|:---:|:---:|
| E01 | L12 vs L32 (S1) : spéculatif 27B | Le spéculatif (bras `ngram` et bras draft 0.5B) réduit la latence du 27B d'au moins 25 % à qualité égale | V | dev42[:12] ×3 bras | 23 min | Lat ≤ 0,75× et ΔQ ≥ −σ (`H-20261003-02`) | 1 | **P1** |
| E02 | Baseline DEV large (S9) | `ref12` sur `dev_all` : référence appariée de toute la série | V | dev_all | 57 min | — | 1 | **P1** |
| E03–E06 | C7, B2, G1, L26 (S2, S3) | Matrice des membres 7B, Gemma3n, 3B et 27B en E2 780t | V | dev_all | 47 + 51 + 19 + 230 min | Données de O1 | 1 | **P1** |
| O1 | C7 + B2 (S3) : oracle et routeur appris | L'oracle par item dépasse `ref12` d'au moins 3 pts ObjCat, et un routeur appris sur l'énoncé en récupère au moins 30 % | O | dev_all | 0 | Critère `H-20261003-01` | après 1 | **P1** |
| O2 | B4, B7, B8 (S3) : désaccord et seuil conforme | Le désaccord 7B ↔ Gemma3n prédit l'échec de `ref12` (AUROC ≥ 0,65), d'où un seuil d'escalade à 20 % | O | dev_all | 0 | AUROC, taux d'échec escaladé / gardé | après 1 | P1 |
| O4 | J-a (S3) + taxonomie M1–M6 (S4) | Attribution des échecs `ref12` par route et par mode, sur DEV (et non plus sur s808) | O | dev_all | 0 | Part de M1 par route | après 1 | P2 |
| E07 | J-b (S3, S9) : σ du champion | Deux runs A/A `ref12` donnent σ_ref12, à utiliser dans toutes les décisions | V | dev92 ×2 | 18 min | — | 2 | **P1** |
| E10/E26 | A2, C5, C10, B4 (S2, S3) | Échantillons t = 0,7 n° 1 et n° 2 (7B sur dev_all, Gemma3n sur dev_research) → Self-MoA offline | V | dev_all, dev_res | 2 × 59 min | Données de O3 | 2, 3 | P1 |
| O3 | A2, C10, C5 (S2, S3) | MBR (sans appel LLM) > aléatoire de 2σ ; oracle best-of-3 = borne supérieure de C5 | O | dev_all, dev_res | 0 | Q_MBR − Q_rand > 2σ | après 3 | P1 |
| O5 | L31 (S1) : robustesse au juge | Re-jugement `gemini-2.5-pro` de `n1_ref12_devall` et des gagnants | O (API) | — | 0 | Même signe de Δ | n'importe quand | P2 |
| O6 | L32 (S1) : biais de longueur | OLS ΔQ ~ Δmots pour chaque candidat adopté | O | — | 0 | α(Δmots = 0) > 0 | rapports | P2 |

### 4.2 Routes : variantes sans code (nuit 2)

| ID | Théorie (source) | Hypothèse falsifiable | Type | Suite | GPU | Critère | Nuit | Prio |
|---|---|---|:---:|---|---:|---|:---:|:---:|
| E08 | M6 (S4), L24 (S1) | RESEARCH Gemma3n 780 → 1000t supprime les troncatures sans dégrader le SLA | V | dev_research | 12 min | ΔObjCat(RES) > σ, Lat ≤ 30 s | 2 | P2 |
| E09 | M1 (S4), D-prompt (S2) | Le prompt « verify every law/unit/fact » sur Gemma3n réduit M1 | V | dev_research | 12 min | ΔObjCat(RES) > σ | 2 | P2 |
| E11 | L22, L24 (S1) : frontière E2 | Courbe 520 / 650 / 780 / 900t de la route GENERAL (68 % du trafic) : optimum ≠ 780 ? | V | dev_general | 3 × 30 min | Pareto Q / latence | 2 | **P1** |
| E12 | C1 / déterminisme (S2) | GENERAL à T = 0 : même Q, variance réduite | V | dev_general | 30 min | \|ΔQ\| < σ et σ_AA ↓ | 2 | P3 |
| E13 | E2 Chain-of-Draft (S2) | CoD sur GENERAL : latence −20 % à ΔQ ≥ −σ | V | dev_general | 32 min | Lat ↓ et ΔObjCat ≥ 0 | 2 | P2 |
| E14 | G1, F2 (S2) | CODE → `qwen2.5-coder:1.5b` : latence CODE ↓ à qualité exécutable égale | V | dev_code + deepswe16 | 17 min | `H-20261003-04` | 2 | P3 ⚠️ |
| E15 | L27, L31 (S1) | RESEARCH → 27B E2-verify 700t (spéculatif) sous le SLA de 30 s | V | dev_research | 60 min | `H-20261003-03` | 2 | **P1** |
| E16 | L27 (S1) | CODE → 27B 600t sous le SLA de 20 s | V | dev_code | 20 min | ΔObjCat(CODE) > σ | 2 | P3 |
| E17 | F6, L29 (S1, S2), M6 (S4) | `ref13` (27B LONG_DOC) vs `ref12` sur `dev_long_doc` et `longform5` | V | dev_long, lf5 | 57 min | ΔObjCat(LONG) > σ | 2 | P2 |

> ⚠️ E14 : les essaims coder-1.5B ont été rejetés (`H-20260929-01`), mais en essaim et non comme membre unique de la route CODE.

### 4.3 Attaque M1 et outils exacts (nuit 3, à construire)

| ID | Théorie (source) | Hypothèse falsifiable | Type | Suite | GPU | Critère | Nuit | Prio |
|---|---|---|:---:|---|---:|---|:---:|:---:|
| E18 | D3 CoVe (S2), M1 (S4) | Brouillon → 3 questions de vérification indépendantes → révision : M1 ↓ sur RESEARCH | C | dev_research | 32 min | ΔObjCat(RES) > σ, Lat ≤ 30 s | 3 | **P1** |
| E19 | D7, JTMS/AGM (S3, S5) | Variante « retrait » : supprimer les affirmations contredites plutôt que réécrire. Exactitude ≥ E18 à ≤ 0,6× sa latence. | C | dev_research | 32 min | idem | 3 | P2 |
| E20 | A2 + C2/C3 USC (S2) | Self-MoA k = 3 Gemma3n + sélection USC, avec arrêt anticipé | C | dev_research | 42 min | ΔObjCat > σ | 3 | P2 |
| E21 | C5, P≠NP (S2, S5) | Best-of-3 + vérificateur 7B (grille « erreurs factuelles ») | C | dev_research | 44 min | ΔObjCat > σ | 3 | P2 |
| E22 | C8, Sheaf-Laplacian (S3, S5) | CoVe **seulement** si 7B et Gemma3n divergent. Cible : ≥ 80 % du gain de E18 pour ≤ 30 % des appels. | C | dev_research | 28 min | Gain / appel | 3 | P1 |
| E23 | C1 (S2) | Self-consistency k = 3 sur réponses exactes (arrêt si 2 concordent) | C | dev_numeric | 25 min | ΔQ > σ | 3 | P3 |
| E24 | D1 PAL (S2) | Code Python exécuté dans SafeProbe puis résultat réinjecté sur les énoncés calculables | C | dev_numeric | 15 min | ΔQ > σ | 3 | P2 |
| E25 | D8 v2 (S3) | Sans réessai < réessai aveugle < réessai avec traceback exact (≤ 2), test de McNemar | C | deepswe16 + dev_code | 60 min | Q_exec ↑ | 3 | P3 |

### 4.4 Routage appris et cascade vers le 27B (nuit 4)

| ID | Théorie (source) | Hypothèse falsifiable | Type | Suite | GPU | Critère | Nuit | Prio |
|---|---|---|:---:|---|---:|---|:---:|:---:|
| E27 | O1 → table statique (S3) | La meilleure table route → membre issue de O1, mesurée en réel | V\* | dev_all | 60 min | ΔObjCat > σ | 4 | P1\* |
| E28 | B2 (S2) | Routeur appris en réel, **seulement si** O1 satisfait le critère des 30 % | C | dev_all | 60 min | ΔObjCat > σ | 4 | P2\* |
| E29 | B9 (S3) | Passe logprobs (16 tokens, `n_probs`) → AUROC ≥ 0,7 pour prédire Q < 60 | C | dev_all | 8 min | AUROC | 4 | P2 |
| E30 | M6 (S4), Saga/DGEI (S5) | LONG_DOC v2 : motif « N mots ≥ 500 » + continuation si `finish_reason=length` | C | dev_long + lf5 | 37 min | 0 troncature, ΔObjCat ≥ 0 | 4 | P2 |
| E31 | A8 SoT (S2) | Plan puis sections 7B séquentielles : alternative low-RAM à `ref13` sur LONG_DOC | C | dev_long | 15 min | ObjCat(LONG) ≥ `ref13` − σ | 4 | P3 |
| E32 | B3/B4 + B8 (S2, S3) | Escalade vers le 27B si désaccord ≥ seuil conforme (O2) | C | dev_research | 45 min | ΔObjCat(RES) > σ, Lat ≤ 30 s | 4 | **P1** |
| E33 | B9 (S3) | Escalade vers le 27B si la confiance pré-génération est basse | C | dev_research | 40 min | idem | 4 | P2 |
| E34 | L29 (S1) | Baseline `ref13` sur `dev_all` (référence DEV du champion souverain) | V | dev_all | 65 min | — | 4 | P2 |
| E35 | F6, L27 (S1, S2) | Plafond de qualité : 27B E2 mono (spéculatif) | V | dev92 | 40 min | Borne du Pareto | 4 | P2 |

\* E27 et E28 dépendent du résultat de O1 (voir §9).

### 4.5 Consolidation (nuit 5)

| ID | Théorie (source) | Hypothèse falsifiable | Type | Suite | GPU | Critère | Nuit | Prio |
|---|---|---|:---:|---|---:|---|:---:|:---:|
| E36–E40 | Toutes | `ref14` = composition des ADOPT provisoires :<br>- run `dev_all` ;<br>- A/A ×2 ;<br>- G4 ;<br>- deepswe16 ;<br>- longform5 ;<br>- **`holdout_fresh` ×1** ;<br>- s808 (diagnostic) ;<br>- second juge. | C | — | ≈ 4 h | ADOPT holdout, 0 ECHO | 5 | **P1** |
| E41 | — | Rattrapage automatique des étapes GPU inachevées des nuits 1–4 | — | — | reste | — | 5 | — |

---

## 5. Plan nuit par nuit

```mermaid
flowchart LR
    P0["P0 Disque >= 20 Go<br/>P1 serveur 8088 libre"] --> N1
    N1["Nuit 1 - Fondation<br/>matrice membres dev_all<br/>+ spéculatif 27B"] --> O12["O1/O2/O4 offline<br/>oracle, table statique,<br/>seuil de désaccord"]
    N1 --> N2["Nuit 2 - Routes sans code<br/>A/A ref12, budgets GENERAL,<br/>RESEARCH 27B, coder, ref13"]
    N2 --> O3["O3 offline<br/>Self-MoA MBR / best-of-N"]
    B["Construction 8 architectures<br/>moa-architecture-builder"] --> N3
    N2 --> N3["Nuit 3 - Attaque M1<br/>CoVe, Self-MoA, PAL, D8"]
    N3 --> O3
    O12 --> N4["Nuit 4 - Routage appris<br/>+ cascade 27B calibrée<br/>+ LONG_DOC v2"]
    O3 --> N4
    B --> N4
    N4 --> C["Composition ref14<br/>ADOPT provisoires DEV"]
    N3 --> C
    N2 --> C
    C --> N5["Nuit 5 - Consolidation<br/>dev_all, G4, holdout_fresh x1,<br/>s808, rattrapage"]
```

````carousel
![Diagramme Mermaid des dépendances entre nuits](2026-10-03_backlog_nuits_batch_8h_mermaid.png)
<!-- slide -->
![Infographie de la série de nuits batch 8 h](2026-10-03_backlog_nuits_batch_8h_infographie.jpg)
````

### Nuit 1 : fondation `dev_all` (7,2 h, **exécutable dès que P0 est levé**)

| Cumul | Étape | Durée | Rôle |
|---:|---|---:|---|
| 3 min | `preflight` `ref12` (G1) | 3 | Fuites, disque, modèles |
| 12 min | `n1_spec27_off_dev42l12` | 9 | E01, bras sans spéculatif |
| 20 min | `n1_spec27_ngram_dev42l12` | 8 | E01, bras `--spec-default` (ngram-mod) |
| 26 min | `n1_spec27_draft_dev42l12` | 6 | E01, bras draft qwen2.5:0.5b (preset L12) |
| 83 min | `n1_ref12_devall` | 57 | E02, baseline de la série |
| 130 min | `n1_mono7b_e2_devall` | 47 | E03 |
| 181 min | `n1_monogemma_e2_devall` | 51 | E04 |
| 200 min | `n1_mono3b_e2_devall` | 19 | E05 |
| 430 min | `n1_mono27b_e2_devall` | ≤ 230 | E06 : 27B dans le meilleur mode spéculatif (`SPEC27=auto`). Prend le temps restant ; reprise automatique les nuits suivantes. |
| fin | `cmp_n1_spec27`, `cmp_n1_devall_members`, réindexation | 3 | Rapports `compare_runs` |

**Le matin** : lancer `.venv/bin/python work/o1_oracle_router.py`. Il produit O1, O2 et O4, puis écrit `configs/o1_best_routes.json` et `configs/conformal_threshold.json`.

**Règles de décision** :
- si `H-20261003-01` échoue (oracle < +3 pts), **abandonner la famille B2** : E28 n'est pas construite ;
- si `H-20261003-02` échoue, les étapes 27B tournent sans spéculatif. Il faut alors réduire E15 à `--limit 60`, sinon E15 seule déborde à ~65 min.

### Nuit 2 : routes sans code (6,9 h, exécutable)

| Bloc | Étapes | Durée |
|---|---|---:|
| Bruit | A/A `ref12` dev92 ×2 (E07) | 18 min |
| RESEARCH Gemma3n | 1000t (E08), prompt verify (E09), échantillon t = 0,7 n° 1 (E10) | 36 min |
| GENERAL (68 % du trafic) | 520 / 650 / 900t (E11), T = 0 (E12), Chain-of-Draft (E13) | 152 min |
| Données | 7B t = 0,7 n° 1 sur `dev_all` (E10), `ref12` longform5 | 67 min |
| CODE | coder 1.5B sur `dev_code` + deepswe16, baseline `ref12` deepswe16 (E14) | 17 min |
| **Bloc 27B (fin de nuit)** | RESEARCH → 27B (E15), CODE → 27B (E16), `ref13` `dev_long_doc` + longform5 (E17) | 117 min |
| Rapports | A/A, routes (Holm sur 11 candidats), deepswe16, longform5 | 4 min |

### Nuit 3 : attaque M1 et outils exacts (5,7 h + comblement)

- **Étapes C** (sautées si l'architecture est absente) :
  - CoVe en réécriture et en retrait (E18, E19) ;
  - Self-MoA USC et vérificateur (E20, E21) ;
  - CoVe déclenché par désaccord (E22) ;
  - SC numérique (E23) ;
  - PAL (E24) ;
  - D8 en 3 bras (E25).
- **Comblement toujours exécutable** : échantillons t = 0,7 n° 2 (E26, 59 min), ce qui permet de lancer O3 ensuite.
- **Le matin** : relancer `o1_oracle_router.py`, qui ajoute O3 (Self-MoA k = 3 sur 7B et Gemma3n).

### Nuit 4 : routage appris, cascade 27B, LONG_DOC (6,2 h)

- E27 (table O1, si `configs/o1_best_routes.json` existe) ;
- E28 (routeur appris) ;
- E29 (logprobs) ;
- E30 et E31 (LONG_DOC v2, SoT) ;
- **bloc 27B** : E32 et E33 (escalades), E34 (`ref13` `dev_all`), E35 (plafond 27B).

### Nuit 5 : consolidation `ref14` + rattrapage (≥ 4 h + rattrapage jusqu'au coupe-circuit)

- **Composer `ref14` en journée** à partir des seuls ADOPT provisoires DEV, avec des effets supposés additifs **par route** puisque les routes sont disjointes.
- Pré-enregistrer `H_REF14`, puis lancer `REF14_TAG=<tag> H_REF14=<H-…> work/night_batch_runner.py --night 5`.
- Ordre des étapes :
  1. `dev_all` ;
  2. A/A ×2 ;
  3. G4 ;
  4. deepswe16 ;
  5. longform5 ;
  6. **`holdout_fresh` (seule confirmation de la série)** ;
  7. s808 (diagnostic, contaminé).
- Le reste de la nuit rejoue automatiquement les étapes GPU inachevées des nuits 1–4.
- Optionnel, si du temps reste : attribution de Shapley (J-b) des ≤ 3 composants de `ref14` par ablations 2³ sur dev92, ≈ 72 min.

---

## 6. Architectures à construire (`moa-architecture-builder`, avant les nuits 3–4)

Toutes héritent de `Fast3bCascadeMoA` (config `ref12`) et ne modifient **qu'une route**. Elles ne reçoivent que l'énoncé (G1) et journalisent chaque appel dans `traces` (`llm_calls` exact).

| Tag | Expériences | Mécanisme | Paramètres `--arch-kwargs` |
|---|---|---|---|
| `topo_ref12_cove_research` | E18, E19 | RESEARCH :<br>1. brouillon Gemma3n ;<br>2. le 7B génère 3 questions de vérification ;<br>3. réponses courtes indépendantes, sans le brouillon ;<br>4. révision par Gemma3n (`rewrite`) ou retrait des affirmations contredites (`retract`). | `revise_mode` |
| `topo_ref12_sample_select` | E20, E21, E23 | k échantillons à t = 0,7 ; sélection `usc` (un appel), `mbr` (sans appel) ou `verifier` (7B, score d'erreurs) ; arrêt anticipé si 2 réponses concordent. **Persister les k échantillons** dans les traces. | `k`, `selector`, `route`, `early_stop` |
| `topo_ref12_disagree_gate` | E22, E32 | RESEARCH : Gemma3n et 7B en parallèle logique (séquentiel) ; désaccord = 1 − Jaccard ; au-delà du seuil (`configs/conformal_threshold.json`), lancer CoVe ou escalader vers le 27B. | `signal`, `action`, `threshold_file` |
| `topo_ref12_pal_numeric` | E24 | Énoncés calculables (motif `dev_numeric`) : le 7B écrit du Python, exécuté par `SafeProbeHarness` ; le résultat est réinjecté dans la réponse finale. Repli vers `ref12` en cas d'échec. | — |
| `topo_ref12_code_traceback` | E25 | CODE : sonde stricte ; en cas d'échec, `none`, réessai `blind` ou `traceback` exact (≤ 2) | `retry`, `max_retries` |
| `topo_ref12_logprob_gate` | E29, E33 | Requête `n_probs` sur les 16 premiers tokens ; marge top-1 / top-2 → confiance ; en dessous du seuil, escalade. **Nécessite d'exposer les logprobs** dans `query_local_ollama`. | `mode`, `escalate_to` |
| `topo_ref12_longdoc_v2` | E30 | Motif générique `(\d{3,4})[- ]?(words\|mots)` ≥ 500 → LONG_DOC ; si `finish_reason == length`, une continuation « continue exactly where you stopped » (Saga/DGEI) | — |
| `topo_ref12_sot_longdoc` | E31 | LONG_DOC : plan de 4–6 sections (7B) puis rédaction séquentielle de chaque section (7B, ≈ 200 mots) | — |
| `topo_ref12_learned_router` | E28 | Routeur Naive Bayes entraîné sur `dev_all` (labels O1), sérialisé en JSON. **Seulement si O1 satisfait le critère des 30 %.** | — |
| `topo_ref14_candidate` | E36–E40 | Composition des ADOPT provisoires | — |

---

## 7. Budget holdout (G3)

| Suite | Usage passé | Usage autorisé dans la série |
|---|---|---|
| `holdout60` | Consommé par ≥ 13 hypothèses (phases 6–9) : **risque de sur-ajustement adaptatif** | **Aucun.** Gelé. |
| `holdout_fresh` (179) | Un tour, par 9 architectures (02/10) | **Une seule confirmation** : `ref14` en nuit 5, avec `--hypothesis H_REF14 --confirm-holdout` |
| `holdout_all` / `holdout120` | Recouvrent les deux précédents | Aucun |
| `s808` | Contient des items holdout et canoniques : **contaminé** | Diagnostic de comparaison historique seulement (nuit 5) |

> [!WARNING]
> Après la nuit 5, le dépôt n'aura plus de holdout vierge issu d'Alpaca : 566 DEV + 239 HOLDOUT = 805 prompts. Toute nouvelle série d'hypothèses exigera une **nouvelle partition scellée issue d'une autre source**, par exemple des prompts publics de type Arena ou MT-Bench importés et scellés avec un nouveau sel.
>
> Ce travail de données ne demande pas de GPU et est à planifier avant la série suivante.

---

## 8. Hors périmètre de la série

### 8.1 Déjà réfuté (ne pas reproposer)

| Piste | Preuve |
|---|---|
| Personas dynamiques | `H-20260927-01` REJECT |
| Essaims multi-tours / ADK Supreme / Omega System-3 | L21 ; `ref3` −10,95 et `ref4` −17,98 ObjCat sur s808 |
| A9 (brouillon 3B → édition 7B) | L28, `H-20260929-07` |
| Réparation AST v1 | L25, `H-20260929-07` |
| Slots parallèles `-np 4` | `H-20261002-03`, ΔObjCat −6,36 |
| Spéculatif sur le 7B | L32, `H-20261002-02` |
| Inter-familles v1 (3B sur GENERAL) | `H-20260929-05` |
| WARM / shards | Mémorisation des prompts de test |
| Vote horizontal 3B×3 | Rapports de phase 5 |

### 8.2 Non testable localement ou rendement trop faible

| Piste | Raison |
|---|---|
| F2 Q8 vs Q4 (7B), qwen3.6-35B-A3B | +8 Go / +23 Go de disque : après P0 étendu seulement. Le lien symbolique qwen3.6 est cassé. |
| G2/G3/F15 LoRA, fusion, multi-LoRA | Budget d'entraînement et de disque |
| F14 ensemble au niveau du token | Tokenizers 7B et Gemma3n différents |
| D6 RAG | Aucun corpus pertinent ; Alpaca est en domaine ouvert |
| F13 recouvrement préremplissage / décodage | Exige `-np > 1`, réfuté |
| F11 compression de prompt | Les prompts Alpaca sont courts |
| D9 GBNF | Formats JSON/SQL imposés rares dans Alpaca : à réserver à un banc structuré |
| B10 Step-back | Le sur-refus vient surtout des personas, déjà retirées |
| A10 Reasoning Consensus | Coût d'extraction trop élevé pour des SLM |
| G4 vecteurs de contrôle | Identifiabilité contestée |
| Tableau noir compact | Multi-tours, cf. L21 |
| Cinétiques KSER/GDKRE | Pas de mécanisme mesurable sans accès aux latents |
| Essaim latent asynchrone ALBS | Pas d'accès aux latents |

---

## 9. Diagnostic préliminaire O1 (s808, **contaminé : non probant pour décider**)

Test à blanc de `o1_oracle_router.py` sur des runs s808 existants :
- baseline `ref12` ;
- membres `ref10` 7B E2 520t, `ref6` 3B E2 et `ref1` 27B brut ;
- n = 807 ;
- Gemma3n absent.

Les sorties ont été écrites dans le dossier `scratch/` de la conversation et non dans `output/`.

| Mesure | Valeur | Lecture pour le backlog |
|---|---:|---|
| ObjCat `ref12` | 73,75 | — |
| Oracle par item (3 membres) | **79,40 (+5,65)** | Il existe une marge par item. Sur ces 807 items, l'oracle choisit le 3B 324 fois : une bonne part de cette marge est un **arbitrage de latence** 3B/7B sur les items faciles. |
| Meilleure table statique route → membre | 72,63 (−1,11) | Sans Gemma3n sur RESEARCH, la table statique perd : **L26 confirmé**. |
| Routeur Naive Bayes sur l'énoncé (CV 5 plis) | 69,01 | **B2 naïf échoue** (part du gain : −84 %) : le gain par item n'est pas prévisible à partir de mots. E28 n'est donc construite que si O1 sur DEV contredit ce signal. |
| β co-défaillance (Q < 60) | 7B+3B 17,1 % ; **7B+27B 8,7 %** | Le 27B est le complément le plus orthogonal du 7B, ce qui **soutient E15 / E32** (escalade vers le 27B sur RESEARCH). |
| 27B brut sur RESEARCH (sans E2, 70 s) | ObjCat 74,5 vs 83,1 pour `ref12` | La pénalité de latence domine : E15 n'a de chance que **si** le spéculatif (le bras draft 0.5B reproduisant L12) et E2 ramènent le 27B sous ~25 s (d'où E01 en tête de la nuit 1). |

---

## 10. Commandes

```bash
# 0. Prérequis : disque (P0) puis tranches (déjà fait)
df -h /System/Volumes/Data
.venv/bin/python work/build_dev_slices.py

# 1. Plan et ETA d'une nuit (aucun appel GPU)
.venv/bin/python work/night_batch_runner.py --night 1 --plan

# 2. Lancer une nuit (coupe-circuit à T0 + 8 h − 20 min ; reprise idempotente)
nohup .venv/bin/python work/night_batch_runner.py --night 1 --hours 8 > work/logs/night_01.out 2>&1 &
tail -f work/logs/night_01.log

# 3. Le matin : analyses offline (0 GPU), puis rapport de nuit
.venv/bin/python work/o1_oracle_router.py
.venv/bin/python build_rapport_index.py

# 4. Avant chaque nuit : pré-enregistrer les hypothèses H-TBD de la nuit
.venv/bin/python .agents/skills/moa-research-loop/scripts/research_journal.py add --title "…" --component "…" \
  --metric "…" --constraint "…" --mechanism "…" --source "backlog 2026-10-03 E.." --baseline "ref12"
```

Les états de nuit (`work/night_NN_state.json`) et les journaux (`work/logs/night_NN.log`) permettent de reprendre ou de rejouer n'importe quelle étape. Une étape `BLOCKED` (architecture absente) est automatiquement rejouée par le rattrapage de la nuit 5 dès que l'architecture existe.
