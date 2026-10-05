# Bilan de la nuit 2 — Routes sans code, bruit A/A et co-défaillance 7B / Gemma3n

**Date**: 2026-10-04

> **Exécution** : `work/night_batch_runner.py --night 2`, du 2026-10-03 à 19 h 55 au 2026-10-04 à 02 h 03 (6 h 08).
> **Bilan du runner** : **29 étapes OK, 0 échec, 0 bloquée.** Aucune erreur backend ni repli. Le 27B a tourné en `SPEC27 auto → off`.
> **Juge** : `gemini-3.8-flash` (t=0, réf. 2).
> **Objectif** : `category`.
> **Suites** : DEV uniquement (`dev92`, tranches de `dev_all`, `deepswe16`, `longform5`) ; aucun holdout n'a été consommé (G3).
> **Rapports du harnais** :
> - [bruit A/A](2026-10-04_bruit_aa_ref12_dev92.md)
> - [variantes de routes](2026-10-04_nuit2_variantes_routes_tranches_dev.md)
> - [coder 1.5B sur deepswe16](2026-10-04_nuit2_coder15_deepswe16.md)
> - [longform5 ref12 vs ref13](2026-10-04_nuit2_longform5_ref12_ref13.md)
>
> **Co-défaillance** (`work/cofailure_analysis.py`, ajoutée à la demande de l'utilisateur) :
> - [7B vs Gemma3n](2026-10-03_codefaillance_7b_vs_gemma3n_dev_all.md)
> - [témoin 7B t=0.2 vs t=0.7](2026-10-04_codefaillance_temoin_7b_t02_vs_t07_dev_all.md)
> - [témoin Gemma3n t=0.2 vs t=0.7](2026-10-04_codefaillance_temoin_gemma3n_t02_vs_t07_dev_research.md)
> - [témoin A/A ref12](2026-10-04_codefaillance_temoin_aa_ref12_dev92.md)
>
> **Nuit précédente** : [2026-10-03_nuit1_fondation_dev_all_bilan.md](2026-10-03_nuit1_fondation_dev_all_bilan.md).

---

## 0. Résumé exécutif

| # | Constat | Chiffre clé | Conséquence |
|---|---|---|---|
| 1 | **Le bruit A/A de ref12 est faible** | s_AA = 10,7 pt/item, σ_noise = **1,00** (n ≥ 92), 1,32 (n = 42), biais 0,00 | Les décisions de la nuit 1, prises avec σ = 1, sont **confirmées** : l'ADOPT provisoire de Gemma3n seul (+2,63, IC95 [0,94 ; 4,38]) tient |
| 2 | **Aucune variante de la route GENERAL du 7B ne gagne** | 650t +0,39, 900t +0,17, t=0 −0,10 (INCONCLUSIVE ou REJECT) ; 520t −1,00 ; Chain-of-Draft **−7,24** | La route GENERAL du 7B est à son optimum local. Le levier est le **changement de membre** (Gemma3n : 72,87 sur la même tranche, contre 69,55) |
| 3 | RESEARCH → Gemma3n 1000t : neutre | +0,10 [−1,96 ; 2,09] | La route RESEARCH actuelle de ref12 est déjà au niveau de Gemma3n 780t sur cette tranche |
| 4 | **Prompt « E2-verify » sur RESEARCH : régression** | ΔObj **−8,69**, +4,2 s | Rejeté. L'auto-vérification dans le prompt dégrade un petit modèle (cohérent avec L-« verify ») |
| 5 | **CODE → qwen2.5-coder 1.5B : régression** | dev_code −13,91 ; deepswe16 −8,79 (1 victoire, 12 défaites) | **H-20261003-04 REJECT** |
| 6 | **RESEARCH → 27B : régression** | ΔQ −6,90, ΔObj −12,54, +33,5 s | **H-20261003-03 REJECT**. Le 27B Q4 sans spéculatif n'est ni meilleur ni assez rapide sur RESEARCH |
| 7 | CODE → 27B 600t : régression | ΔObj −9,41, +26 s | Rejeté |
| 8 | LONG_DOC → 27B (ref13) | dev_long : ΔQ +7,7 mais ΔObj +4,0 INCONCLUSIVE (n = 15, +45 s) ; longform5 : −4,41 | Pas d'adoption. Le gain de qualité est réel mais coûte trop en latence avec le SLA actuel |
| 9 | **Co-défaillance 7B / Gemma3n vs témoins** | Inter-modèles : β/β_ind **2,9**, κ **0,43**, sauvetage **42–50 %**. Témoins intra-modèle et A/A : β/β_ind 3,9–4,3, κ 0,74–0,83, sauvetage 11–21 % | **La diversité de famille est réelle.** Mais une part (~+2,9 pt) de tout « oracle » est un artefact du bruit du juge (§3) |

**Décision principale, inchangée et renforcée** : le candidat **ref15 « Gemma3n-first »** (`configs/o1_best_routes.json`) est la prochaine mesure live prioritaire sur `dev_all`. Elle doit être suivie de la sonde G4, puis d'une confirmation unique sur `holdout_fresh`.

---

## 1. Bruit A/A du champion (σ_noise)

| Paire A/A | Items | ΔQ | ΔObjectif | ΔLatence |
|---|:---:|:---:|:---:|:---:|
| `n1_ref12_devall` ↔ `n2_aa_ref12_dev92_a` | 92 | +0,98 | +1,00 | +0,16 s |
| `n1_ref12_devall` ↔ `n2_aa_ref12_dev92_b` | 92 | +0,63 | +0,64 | +0,02 s |
| `n2_aa_ref12_dev92_a` ↔ `n2_aa_ref12_dev92_b` | 92 | −0,35 | −0,37 | −0,13 s |

**Poolé** : s_AA objectif = 10,73 pt/item, qualité = 10,61, latence = 1,48 s, biais systématique 0,00. On en tire σ_noise(n) = 1,32 / 1,00 / 1,00 pour n = 42 / 92 / ≥ 120.

Le seuil d'égalité du harnais (|ΔQ| ≤ 2) est donc ~2σ au-dessus du bruit pour toutes les suites ≥ 92 items.

## 2. Variantes de routes (appariées par id contre `n1_ref12_devall`, Holm sur 11)

| Candidat | Tranche | n | ΔQ [IC95] | ΔObjectif [IC95] | ΔLat. | V/N/D | Décision |
|---|---|:---:|:---:|:---:|:---:|:---:|---|
| RESEARCH → Gemma3n 1000t | dev_research | 104 | +0,23 [−1,86 ; 2,23] | +0,10 [−1,96 ; 2,09] | +0,5 s | 28/59/17 | INCONCLUSIVE (neutre) |
| RESEARCH → Gemma3n « E2-verify » | dev_research | 104 | −7,61 | **−8,69** [−12,80 ; −4,93] | +4,2 s | 20/40/44 | REJECT ⚠ |
| GENERAL 7B 520t | dev_general | 412 | −1,13 | −1,00 [−2,27 ; 0,38] | −0,1 s | 118/166/128 | REJECT |
| GENERAL 7B 650t | dev_general | 412 | +0,36 | +0,39 [−0,77 ; 1,50] | 0,0 s | 119/195/98 | INCONCLUSIVE (égalité) |
| GENERAL 7B 900t | dev_general | 412 | +0,12 | +0,17 [−1,00 ; 1,37] | 0,0 s | 122/184/106 | INCONCLUSIVE (égalité) |
| GENERAL 7B t=0.0 | dev_general | 412 | −0,06 | −0,10 [−1,18 ; 1,01] | 0,0 s | 119/177/116 | REJECT (égalité) |
| GENERAL 7B Chain-of-Draft | dev_general | 412 | −9,74 | **−7,24** [−9,31 ; −5,12] | −1,6 s | 87/43/282 | REJECT ⚠ |
| CODE → coder 1.5B | dev_code | 35 | −14,54 | **−13,91** [−22,67 ; −5,86] | −3,4 s | 6/11/18 | REJECT ⚠ |
| RESEARCH → 27B 700t (E2-verify) | dev_research | 104 | −6,90 | **−12,54** [−16,94 ; −8,09] | +33,5 s | 31/24/49 | REJECT ⚠ |
| CODE → 27B 600t | dev_code | 35 | −4,14 | −9,41 [−18,21 ; −1,33] | +26,1 s | 17/7/11 | REJECT |
| LONG_DOC → 27B (ref13) | dev_long_doc | 15 | **+7,73** [0,33 ; 15,67] | +3,96 [−4,28 ; 12,57] | +45,5 s | 10/2/3 | INCONCLUSIVE |

| Hors tranches | n | Baseline | Candidat | ΔObjectif | Décision |
|---|:---:|:---:|:---:|:---:|---|
| deepswe16 : CODE → coder 1.5B | 16 | ref12 23,00 | 14,21 | −8,79 [−14,20 ; −4,07] | REJECT ⚠ (1 V / 3 N / 12 D) |
| longform5 : ref13 (27B) vs ref12 | 5 | ref12 46,34 | 41,92 | −4,41 [−12,15 ; 4,28] | REJECT (qualité −2,2, +44 s) |

**Lecture** :
- **Le 27B Q4 est en échec dans tous les rôles testés à SLA ≤ 30 s.** Sur RESEARCH, la régression de qualité (−6,9) peut venir en partie du prompt E2-verify, qui fait aussi régresser Gemma3n (−7,6). L'effet du prompt et celui du modèle sont confondus. Un bras « 27B + prompt E2 standard » serait nécessaire pour les séparer, mais le coût en latence (+33 s) suffit déjà au REJECT.
- **Seul LONG_DOC montre un gain de qualité au 27B** (+7,7, IC95 > 0), sur 15 items et pour +45 s. À reconsidérer seulement si le SLA LONG_DOC est assoupli ou si le spéculatif est réparé (cf. nuit 1 §2, vérification du draft).

## 3. Co-défaillance et complémentarité 7B / Gemma3n (demande utilisateur)

Méthode : un échec est un score Q < 60 du juge. On compare la paire inter-modèles à trois témoins qui mesurent la co-défaillance « de base » entre deux réponses d'un même système :
- même modèle à t = 0.2 vs t = 0.7 ;
- deux runs A/A identiques.

| Paire | Suite | n | Échec A / B | **β** (les deux) | β_indép | **β/β_ind** | κ | Sauvetage A→B / B→A | ρ(Q) | n_eff | Gain oracle de la paire |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **7B vs Gemma3n** (inter-familles) | dev_all | 566 | 20,1 % / 17,3 % | **10,1 %** | 3,5 % | **2,89** | **0,43** | **50,0 % / 41,8 %** | 0,55 | **1,29** | **+5,80** |
| Témoin 7B t=0.2 vs t=0.7 | dev_all | 566 | 20,1 % / 20,1 % | 15,9 % | 4,1 % | 3,92 | 0,74 | 21,1 % / 21,1 % | 0,85 | 1,08 | +3,74 |
| Témoin Gemma3n t=0.2 vs t=0.7 | dev_research | 104 | 10,6 % / 7,7 % | 6,7 % | 0,8 % | 8,27 | 0,71 | 36,4 % / 12,5 % | 0,74 | 1,15 | +2,81 |
| Témoin A/A ref12 (bruit pur) | dev92 | 92 | 20,7 % / 19,6 % | 17,4 % | 4,0 % | 4,30 | 0,83 | 15,8 % / 11,1 % | 0,89 | 1,06 | +2,91 |

**Ce qu'on apprend** :
1. **Les deux familles sont réellement complémentaires.** Leurs échecs se recouvrent bien moins que ceux d'un même modèle ré-échantillonné : κ 0,43 contre 0,74–0,83, et sauvetage 42–50 % contre 11–21 %. Sur les échecs du 7B, Gemma3n réussit **un cas sur deux**, alors que le 7B ré-échantillonné n'en rattrape qu'**un sur cinq**.
2. **Elles restent loin de l'indépendance.** β/β_ind = 2,9 : il existe un noyau de **57 items (10 %) que les deux ratent**. Ce sont les items intrinsèquement difficiles, où le témoin A/A échoue aussi (β/β_ind 4,3). Aucun routage entre ces deux membres ne les récupérera : il faut un troisième membre, un outil exact ou une vérification externe.
3. **Une part de tout « oracle » est un artefact du juge.** Deux runs *identiques* de ref12 donnent déjà un « oracle » à +2,9 pt, simplement en prenant le max de deux mesures bruitées (s_AA = 10,7 pt/item). La complémentarité *exploitable* entre 7B et Gemma3n est donc de l'ordre de **+5,8 − 2,9 ≈ +2,9 pt** au-dessus de Gemma3n seul, et non +5,8. De même, l'oracle à 4 membres de la nuit 1 (+12,2) est surestimé d'au moins ~3 à 4 pt.
4. **Par route (voir le rapport détaillé)** :
   - RESEARCH est la route la plus redondante : β/β_ind 5,5 inter-modèles, contre 8,3 pour le témoin Gemma3n. Le gain d'un routeur y est faible.
   - GENERAL (412 items) concentre l'essentiel du gain exploitable : oracle +6,0, sauvetage du 7B par Gemma3n 50,5 %.
   - CODE est la seule route où le 7B fait mieux (82,1 contre 77,9). Gemma3n y rattrape 50 % des échecs du 7B, et le 7B 62,5 % de ceux de Gemma3n.
5. **Le signal « désaccord lexical » est faible.** AUROC 0,59–0,62 inter-modèles, du même ordre que les témoins (0,54–0,66). Le désaccord mesure surtout la variabilité de surface, pas l'échec. Un sélecteur a posteriori devra s'appuyer sur un juge ou vérificateur local, pas sur le Jaccard.

**Profils d'erreurs complémentaires** (items à |ΔQ| maximal) :
- Le 7B gagne sur les **refus injustifiés** de Gemma3n (`alpaca:260`), la **classification** (`alpaca:639`, `alpaca:637`), du code Java/TypeScript et le Git (`alpaca:566`, `alpaca:417`, `alpaca:500`).
- Gemma3n gagne sur les **hallucinations factuelles** du 7B (`alpaca:9`, `alpaca:72`, `alpaca:207`), le calcul de fuseaux horaires (`alpaca:133`), les contraintes de format (`alpaca:661`) et le multilingue (`alpaca:598`).

**Piste concrète** : un garde-fou « refus détecté sur Gemma3n → 7B » est peu coûteux (regex sur la sortie, un second appel seulement sur les refus). Il vise exactement la pire régression de ref15.

## 4. Journal et suite

| Hypothèse | Décision | Rapport |
|---|---|---|
| H-20261003-03 RESEARCH → 27B | **REJECT** (ΔObj −12,54, +33,5 s) | [variantes de routes](2026-10-04_nuit2_variantes_routes_tranches_dev.md) |
| H-20261003-04 CODE → coder 1.5B | **REJECT** (dev_code −13,91 ; deepswe16 −8,79) | idem + [deepswe16](2026-10-04_nuit2_coder15_deepswe16.md) |
| Variantes `H-TBD` (budgets GENERAL, t=0, CoD, verify, 1000t, ref13) | REJECT ou INCONCLUSIVE neutre ; aucune adoption | idem |
| H-20261004-01 ref15 Gemma3n-first | **REJECT (dominé)**, voir §5 | [ref15 vs ref12](2026-10-04_ref15_gemmafirst_vs_ref12_dev_all.md) |

## 5. Complément post-nuit : ref15 « Gemma3n-first » live sur `dev_all` (2026-10-04, de 02 h 52 à 03 h 58)

Run `n3pre_ref15_gemmafirst_devall`. C'est ref12 avec `configs/o1_best_routes.json` : GENERAL, RESEARCH et LONG_DOC vers Gemma3n, CODE vers le 7B. Hypothèse H-20261004-01 ; 566/566 items, 0 erreur ; σ A/A = 1,00.

| Run | Qualité | **ObjCat** | Lat. moy. | p90 | Mots | ΔObj vs ref12 [IC95] | V/N/D | Décision |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| `n1_ref12_devall` | 77,96 | 72,94 | 5,25 s | 10,87 | 169 | — | — | baseline |
| `n3pre_ref15_gemmafirst_devall` | 81,06 | 75,08 | 6,68 s | 14,20 | 188 | +2,14 [0,27 ; 3,95] | 230/202/134 | ADOPT provisoire vs ref12… |
| `n1_monogemma_e2_devall` (Gemma3n mono) | **81,40** | **75,57** | **6,04 s** | 12,60 | 166 | **+2,63** [0,94 ; 4,38] | 248/196/122 | **… mais dominé par Gemma3n mono** |

**Co-défaillance Gemma3n mono vs ref15** ([rapport](2026-10-04_codefaillance_gemma3n_seul_vs_ref15_dev_all.md)) :
- κ = 0,80, ρ(Q) = 0,88, sauvetage 13–20 % ;
- oracle de la paire +2,69, soit **le niveau du témoin A/A (+2,91)**.

ref15 et Gemma3n mono sont **statistiquement le même système**. Le routage CODE → 7B (78,06 contre 78,45 pour Gemma3n sur CODE) et la machinerie de ref12 (sonde, garde-fou qualité, route LONG_DOC 1500t, escalade) n'apportent rien et coûtent +0,6 s.

La table statique de l'O1 (+2,9 simulé) ne survit pas au live au-delà de ce que donne déjà le membre unique. C'est cohérent avec le §3.3 : le gain par route était dans le bruit du juge.

**Conclusion** : le candidat champion est **Gemma3n E4B mono E2 780t**, l'architecture la plus simple : un seul modèle, aucun routage, la latence la plus basse des candidats Gemma3n. Il est enregistré comme H-20261004-02, config `configs/mono_gemma3n_e2.json` sur `topo_unified_7b_e2_router`. **Sonde G4 : CLEAN** (`perturbation_probe --with-originals`, 04 h 02).
- 0 ECHO sur 12 jumeaux ; 50 % de jumeaux PASS.
- Les originaux sont ratés sur les mêmes familles que leurs jumeaux (Kepler, géostationnaire, code), donc **aucun signal de surapprentissage**.
- Les MISS relèvent de la capacité de calcul numérique : c'est la cible des outils exacts.
- [JSON](2026-10-04_perturbation_probe_mono_gemma3n_e2.json).

**Prochaines étapes**, par ordre de priorité :
1. ~~G4~~ ✅ CLEAN. **Confirmation unique sur `holdout_fresh`** (`--hypothesis H-20261004-02 --confirm-holdout`), à décider par l'utilisateur.
2. Gemma3n mono + garde-fou anti-refus → 7B : vise la pire régression (`alpaca:260`, refus injustifiés). Faible effort.
3. Les items difficiles communs (~10 %) exigent un 3ᵉ mécanisme : outils exacts (nuit 3), vérification externe. Le 27B ne convient pas avec le SLA actuel.
4. Spéculatif 27B : vérifier que le draft est bien attaché (`/props`) avant tout nouvel investissement 27B. Le rattrapage 27B de la nuit 5 passe en basse priorité.
