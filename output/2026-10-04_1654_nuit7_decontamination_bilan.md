# Nuit 7 — Bilan de la décontamination des énoncés (H-20261004-04)

**Date**: 2026-10-04 16:54

> **Question.** Les LLM ont pu mémoriser les réponses des benchmarks publics (Alpaca). Nos scores et notre champion (Gemma3n mono E2) tiennent-ils quand on reformule légèrement les énoncés ?
> **Réponse courte : oui.** La baisse est commune à tous les modèles (≈ −1,5 pt ObjCat, non significative), aucune chute propre à un modèle n'est détectée, le classement est strictement conservé (tau de Kendall = 1,0) et l'avance du champion sur ref12 tient sur les énoncés décontaminés : **+3,56 ObjCat [1,94 ; 5,19], p = 0,0002**.

## 1. Protocole

| Élément | Détail |
|---|---|
| Énoncés | `data/perturbed/alpaca_perturbed_v1.json` : 804 / 805 items Alpaca reformulés par `gemini-3.8-flash` (t = 0,5), **à partir de l'instruction seule** (jamais la référence). Similarité médiane 0,595. Types : sujet 261, paraphrase 176, mixte 163, entités 129, contenu 57, valeurs 18. |
| Suites | `pdev_all` (565 items, partition dev), `pdev92` (A/A et 27B). `pholdout_fresh` (179) réservée à la confirmation unique. |
| Juge | `gemini-3.8-flash`, t = 0, **sans référence** (`…ref2-noref`) des deux côtés : la référence Alpaca ne correspond plus à l'énoncé perturbé. Les runs originaux `dev_all` ont été re-jugés en `noref` pour une comparaison à juge identique. |
| Serveur | llama-server relancé à neuf avant chaque test et arrêté après (nouvelle règle). |
| Pré-enregistrement | H-20261004-04 : (P1) baisse commune ≤ 3 pts ; (P2) aucun \|DiD\| > 2 hors IC ; (P3) gemma ≥ ref12 + σ sur `pdev_all` ; (P4) taux de mémorisation ≤ A/A + 2. Réfutée si un DiD < −2 avec IC95 < 0 ou si gemma > ref12 s'inverse. |

## 2. Résultats sur énoncés décontaminés (`pdev_all`, juge noref)

Rapport : [`2026-10-04_1504_nuit7_pdev_all_membres_vs_ref12.md`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-10-04_1504_nuit7_pdev_all_membres_vs_ref12.md) — base ref12 ObjCat 70,34 ; A/A gemma `pdev92` : s_AA = 14,6, σ = 1,0.

| Candidat | ObjCat | ΔObjCat vs ref12 [IC95] | p | Décision |
|---|---:|---|---:|---|
| **gemma3n mono E2** | **73,90** | **+3,56 [1,94 ; 5,19]** | 0,0002 | **ADOPT** |
| qwen2.5:7b mono | 70,25 | −0,09 | — | REJECT |
| qwen2.5:3b mono | 65,12 | −5,22 | — | REJECT |

Témoin à juge identique sur les énoncés **originaux** re-jugés noref ([`2026-10-04_1504_nuit7_temoin_dev_all_noref.md`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-10-04_1504_nuit7_temoin_dev_all_noref.md)) : gemma +3,63 (ADOPT), 7B +0,12, 3B −6,68. **L'écart champion/référence est quasi identique avant et après décontamination (+3,63 → +3,56).**

## 3. Effet de contamination par modèle

Rapport final (inclut le 27B) : [`2026-10-04_1636_contamination_nuit7_decontamination_dev_all.md`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-10-04_1636_contamination_nuit7_decontamination_dev_all.md) — remplace la version préliminaire de 15:04.

| Modèle | n | ObjCat orig → décont. | ΔObjCat [IC95] | DiD vs ref12 [IC95] | Mémo. % |
|---|---:|---|---|---|---:|
| ref12 | 565 | 71,68 → 70,34 | −1,34 [−3,16 ; 0,56] | — | 4,6 |
| gemma3n:e4b | 565 | 75,34 → 73,90 | −1,44 [−3,12 ; 0,07] | −0,10 [−2,14 ; 1,92] | 3,9 |
| qwen2.5:7b | 564 | 71,89 → 70,37 | −1,52 [−3,10 ; 0,07] | −0,19 [−1,80 ; 1,38] | 3,0 |
| qwen2.5:3b | 564 | 64,97 → 65,21 | +0,24 [−1,48 ; 1,97] | +1,45 [−0,74 ; 3,69] | 3,4 |
| qwen3.8:27b | 61 | 43,01 → 43,56 | +0,54 [−5,95 ; 7,28] | +1,43 [−6,6 ; 9,99] | 1,6 |

- **Effet du juge sans référence** (ΔQ, mêmes réponses) : −1,22 / −0,22 / −0,95 / −0,69 / −0,18. Faible et de même signe pour tous : retirer la référence ne change pas le classement.
- **Stabilité du classement** (n ≥ 200) : tau de Kendall = **1,0**.
- **27B** : seulement 61 items appariés (`pdev92` ∩ run original) et ObjCat bas des deux côtés (troncature à 780 tokens connue) ; IC très large, **non concluant** — mais aucune trace de chute propre.

## 4. Verdict pré-enregistré

| Prédiction | Observé | Statut |
|---|---|---|
| P1 — baisse commune ≤ 3 pts | −1,3 à −1,5 (3B/27B ≈ 0) | ✅ |
| P2 — aucun \|DiD\| > 2 hors IC | max \|DiD\| = 1,45, tous les IC contiennent 0 | ✅ |
| P3 — gemma ≥ ref12 + σ sur `pdev_all` | +3,56 ≫ σ = 1,0 (IC95 > 0) | ✅ |
| P4 — mémorisation ≤ A/A + 2 (= 3,09 %) | 7B 3,0 ✅, 27B 1,6 ✅ ; ref12 4,6, gemma 3,9, 3B 3,4 ❌ | ⚠️ partiel |
| Critères de réfutation | aucun DiD < −2 significatif ; pas d'inversion gemma/ref12 | non réfutée |

**Décision : H-20261004-04 SOUTENUE** (P1–P3 validées, aucun critère de réfutation atteint). P4 n'est que partiellement vérifiée, mais le témoin A/A est mal calibré pour ce test : il compare deux tirages du **même** énoncé, alors qu'original et perturbé sont des énoncés **différents** (difficulté légèrement modifiée). Les taux de 3–4,6 % ne se concentrent d'ailleurs pas sur un modèle en particulier (DiD ≈ 0).

## 5. Signal exploratoire (non pré-enregistré, preuve faible)

La catégorie **RESEARCH** (n = 98) chute nettement plus que les autres, et d'autant plus que le modèle est gros : ref12 −8,95, gemma −7,44, 7B −4,60, 3B −0,89 (FAST_GENERAL ≈ 0 pour tous). Interprétation possible : les plus gros modèles restituent mieux des réponses factuelles mémorisées, ou les reformulations RESEARCH (sujet/entités changés) sont intrinsèquement plus dures. **À tester comme hypothèse dédiée** (énoncés RESEARCH reformulés à difficulté contrôlée) avant toute conclusion.

## 6. Complémentarité 7B vs Gemma3n (rappel)

[`2026-10-04_1504_codefaillance_7b_vs_gemma3n_pdev_all.md`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-10-04_1504_codefaillance_7b_vs_gemma3n_pdev_all.md) : co-défaillance 0,117 vs 0,043 sous indépendance (×2,7), κ = 0,445 ; oracle 79,04 vs gemma 73,90. La complémentarité existe mais un routeur pré-génération n'a jamais su l'exploiter (pistes mortes) ; seul un routage post-génération (vérification) pourrait capter une partie des +5 pts d'oracle.

## 7. Conséquences et suite

1. **Les scores sur `dev*` restent exploitables** pour classer des architectures ; à partir de maintenant, itérer de préférence sur les suites `p*` (juge noref) pour neutraliser la mémorisation.
2. **Confirmation unique du champion** (H-20261004-02) : la lancer sur **`pholdout_fresh`** (holdout décontaminé, 179 items) plutôt que `holdout_fresh` — en attente de ton accord.
3. Ouvrir une hypothèse dédiée sur la chute RESEARCH (§5).
4. Les nuits 3–4 (architectures à construire) devront utiliser `pids:` / `p*`.
