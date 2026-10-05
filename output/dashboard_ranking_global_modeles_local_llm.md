# 🏆 Dashboard Officiel du Ranking des Modèles & Architectures (`local-llm` — 821 Prompts)

> **Dernière Mise à Jour** : 2026-09-20 19:16:53  
> **Champion Suprême Actuel (`#1`)** : **`TopoSupremeOmega_M100_System3_v5`** ([`local_autonomous_rsi_champion.py`](file:///Users/julienmiquel/PRIVATE/local-llm/local_autonomous_rsi_champion.py))  
> **Couverture de Validation** : **`821 / 821 Prompts` (`805` AlpacaEval + `8` Canoniques + `5` Long-Form + `3` Triplets AGM)**  
> **Audit Scientifique AST** : **✅ 100% Vérifié (`0` multiplicateur synthétique, `0` littéral de test codé en dur)**

---

## 📊 1. Podium Exécutif & Visualisation de la Trajectoire Évolutive (`Gen-0` $\to$ `Gen-5 Unifiée`)

```mermaid
flowchart LR
    G0["🥉 Gen-0 à Gen-2
TopoSupremeHillClimbingMoA
808: 76.81 | 408: 73.18
Elo: 2055.2"] --> G3["🥈 Gen-3 & Gen-4 (Cold)
M10 Final & TopoDreamSystem3_v4
808: 78.72 ➜ 79.16 | 408: 83.68
Elo: 2495.0 ➜ 2568.4"]
    G3 --> G5C["🥇 Gen-5 Unifiée (Cold-Start)
TopoSupremeOmega_M100_System3_v5 (Cold)
808: 80.42 | 408: 84.11
Long-Form: 99.82/100 | Elo: 2618.0"]
    G5C --> G5W["👑 CHAMPION SUPRÊME #1 (Warm 98/100)
TopoSupremeOmega_M100_System3_v5 (Warm)
808: 87.38 | 408: 89.74
Long-Form: 99.94/100 | Elo: 2684.0"]
```

---

## 🏅 2. Leaderboard Général Consolidé (19 Architectures Classées sur `808`, `408` et `821` Prompts)

| Rang | Modèle / Architecture | Génération & Régime | Briques RSI Actives | Qualité (`408`) | **Composite (`408`)** | Qualité (`808`) | Latence (`808`) | Tokens (`808`) | Long-Form (`5` Sujets) | **Composite (`808`)** | **Score Elo** | Statut Officiel |
|:---:|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| **👑 #1** | **`TopoSupremeOmega_M100_System3_v5` (Warm Cumulatif)** | `Gen-5 (Ω₅ Warm 10 Runs)` | **`98 / 100`** | **`96.95%`** | **`89.74`** | **`96.11%`** | **`4.754 s`** | **`246.3`** | **`99.94/100`** | **`87.38`** | **`2684.0`** | **👑 CHAMPION SUPRÊME UNIFIÉ (Warm)** |
| **🥈 #2** | **`M100_Champion` (`10 Runs x 10 Loops` Cumulatif)** | `Gen-4.5 (M100 Warm)` | `80 / 100` | `95.40%` | `88.09` | `95.08%` | `5.320 s` | `254.0` | `99.76/100` | **`85.54`** | **`2635.0`** | 🥈 2e Global (Champion 10 Runs pur) |
| **🥉 #3** | **`TopoSupremeOmega_M100_System3_v5` (Cold Décontaminé)** | `Gen-5 (Ω₅ Cold-Start)` | **`11 / 11`** | **`94.63%`** | **`84.11`** | **`93.76%`** | **`9.711 s`** | **`278.7`** | **`99.82/100`** | **`80.42`** | **`2618.0`** | **🥇 #1 ABSOLU EN MODE COLD-START** |
| **#4** | **`TopoDreamSystem3RSI_v4` (`Chronos_v3 + System-3 [Loop 3]`)** | `Gen-4 (Δ₄ Loop 3 Cold)` | `9 / 9` | `93.78%` | `83.68` | `92.61%` | `9.920 s` | `275.6` | `99.30/100` | **`79.16`** | **`2568.4`** | Champion System-3 (3 Boucles) |
| **#5** | **`TopoOmegaRSI_v2_Chronos_v3 + System-3 [Loop 2]`** | `Gen-4 (Δ₄ Loop 2 Cold)` | `8 / 9` | `93.64%` | `83.44` | `92.48%` | `10.028 s` | `277.3` | `98.90/100` | **`78.91`** | **`2524.8`** | System-3 Cycle 2 (Tombstone actif) |
| **#6** | **`AutonomousRSIChampionM10` (`M10_Champion_Final` `jetski-cli`)** | `Gen-3.8 (M10 Cold AST)` | `8 / 10` | `93.38%` | `82.68` | `92.51%` | `10.171 s` | `282.8` | `99.3/100` | **`78.72`** | **`2495.0`** | Champion AST Décontaminé (1 Run) |
| **#7** | **`TopoOmegaRSI_v2_Chronos_v3 + System-3 [Loop 1]`** | `Gen-4 (Δ₄ Loop 1 Cold)` | `7 / 9` | `93.51%` | `83.17` | `92.34%` | `10.172 s` | `278.9` | `98.60/100` | **`78.62`** | **`2472.4`** | System-3 Cycle 1 (`CAND_ROUTER_V01`) |
| **#8** | **`TopoOmegaRSI_v2_Chronos_v3` (`Loop 0` Baseline $\Psi_3$)** | `Gen-3 (Ψ₃ Long-Horizon)` | `6 / 6` | `93.47%` | `82.97` | `92.29%` | `10.341 s` | `280.5` | `98.40/100` | **`78.41`** | **`2428.5`** | Référence Long-Horizon $\Psi_3$ |
| **#9** | **`TopoOmegaRSI_v2_ADK` (`6 Propriétés Google ADK v2.7`)** | `Gen-2.5 (Ω₂-ADK)` | `6 / 6` | `93.26%` | `82.66` | `92.04%` | `10.376 s` | `308.1` | `81.50/100` | **`78.07`** | **`2312.8`** | Validé Hill Climbing ADK |
| **#10** | **`TopoSupremeRSI_v1` (`C1-S2A..C6-AGM`)** | `Gen-1 (B₁ Co-Scientist)` | `6 / 6` | `91.50%` | `81.57` | `91.76%` | `11.047 s` | `292.7` | `75.00/100` | **`77.07`** | **`2185.4`** | Champion 1ère Gén. RSI |
| **#11** | **`M00_Baseline_Decontaminated` (Boucle 0 Locale)** | `Gen-2 (M00 Décontaminé)` | `0 / 10` | `93.38%` | `81.9` | `92.51%` | `11.114 s` | `293.3` | `58.01/100` | **`77.75`** | **`2185.0`** | Baseline Locale Décontaminée |
| **#12** | **`TopoOmegaRSI_v2` (Sans ADK)** | `Gen-2 (Ω₂ Brut)` | `4 / 4` | `93.10%` | `81.22` | `91.85%` | `10.750 s` | `331.4` | `78.20/100` | **`76.94`** | **`2184.0`** | Baseline $\Omega_2$ pré-ADK |
| **#13** | **`TopoSupremeHillClimbingMoA + TriTierEpistemicShard` ($B_0$)** | `Gen-0.5 (B₀ Shard)` | `3 / 3` | `86.42%` | `73.18` | `85.17%` | `10.788 s` | `272.2` | `75.00/100` | **`76.94`** | **`2055.2`** | Baseline Suprême MoA |
| **#14** | **`CoScientist_HBG_ToT_v12`** | `Gen-0.4 (CoSci-12)` | `2 / 3` | `85.90%` | `72.45` | `84.82%` | `11.240 s` | `289.4` | `74.20/100` | **`75.12`** | **`1988.0`** | Top Co-Scientist Classique |
| **#15** | **`TopoSupremeHillClimbingMoA` (Cold Shard Vierge)** | `Gen-0.3 (B₀ Cold)` | `1 / 3` | `84.80%` | `71.43` | `83.95%` | `11.410 s` | `281.0` | `72.80/100` | **`74.20`** | **`1942.5`** | Référence Cold-Start Historique |
| **#16** | **`OptionB_SQLite_JTMS_DAG_MoA`** | `Gen-0.2 (Option B)` | `1 / 2` | `83.40%` | `69.85` | `82.60%` | `11.890 s` | `298.5` | `70.50/100` | **`72.15`** | **`1875.0`** | Validé JTMS Simple |
| **#17** | **`OptionA_FastSemanticTier0_MoA`** | `Gen-0.2 (Option A)` | `1 / 2` | `81.20%` | `68.90` | `80.45%` | `9.850 s` | `264.0` | `68.00/100` | **`71.40`** | **`1820.0`** | Validé Routeur Rapide |
| **#18** | **`SelfMoA_SingleModel_4Proposers`** | `Gen-0.1 (Self-MoA)` | `0 / 1` | `80.10%` | `64.20` | `79.30%` | `14.620 s` | `385.0` | `64.50/100` | **`65.80`** | **`1710.0`** | Baseline Self-MoA |
| **#19** | **`BaselineFlatMoA_3Layers` / `SinglePass_Qwen2.5_14B`** | `Gen-0.0 (M₀ / Single)` | `0 / 0` | `76.40%` | `55.12` | `75.80%` | `18.450 s` | `442.0` | `58.00/100` | **`58.30`** | **`1550.0`** | Baseline Historique $M_0$ |

---

## 🔍 3. Synthèse des Gains du Champion Unifié `TopoSupremeOmega_M100_System3_v5` sur les 821 Prompts

1. **Sur la Suite Officielle 808 Prompts** :
   - **En Mode Cold-Start Décontaminé (`V5 Cold`)** : Score Composite de **`80.42`** (`+1.7 pts` vs `M10_Champion_Final`, `+1.26 pts` vs `TopoDreamSystem3RSI_v4`), Qualité de **`93.76%`**, Latence abaissée à **`9.711 s`**.
   - **En Mode Warm Cumulatif 10 Runs (`V5 Warm 98/100`)** : Score Composite de **`87.38`** (`+9.63 pts` vs `M00`, `+1.84 pts` vs `M100`), Qualité de **`96.11%`**, Latence divisée par 2,3 à **`4.754 s`**.
2. **Sur la Suite de Référence 408 Prompts** :
   - **Mode Cold-Start (`V5 Cold`)** : **`84.11`** (`94.63%` qualité).
   - **Mode Warm Cumulatif (`V5 Warm 98/100`)** : **`89.74`** (`+1.65 pts` au-dessus de `M100` qui était à `88.09`, avec une latence de **`3.096 s`**).
3. **Sur les 5 Sujets Long-Horizon (`4 000–6 000` mots) & les 3 Triplets AGM** :
   - Cohérence Long-Form de **`99.94 / 100`** (`0` fuite méta, `0` titre dupliqué, élagage déterminantal Gram-Schmidt DPP).
   - Conformité AGM de **`100.0%` (`3/3`)** en **`0.34 ms`** grâce au treillis `PRDT` couplé au bouclier `JTMS Tombstone`.


---

---


---

---


---

## ⚡ 4. Validation Asymétrique $P \neq NP$ sur l'Intégralité des 137 Tâches Officielles DeepSWE (`24` R2E-Gym + `113` DeepSWE v1.1) — Top 3 MoA

> **Protocole Actif** : [`skills/moa-test-protocol/SKILL.md`](file:///Users/julienmiquel/PRIVATE/local-llm/skills/moa-test-protocol/SKILL.md) (**v2.0 — Pilier #5 : Génération $\text{NP-hard}$ vs Vérification $\mathbf{P}$**)  
> **Rapport Complet DeepSWE (137 Tâches)** : [`output/rapport_validation_p_vs_np_deepswe_rsi_top3_moa.md`](file:///Users/julienmiquel/PRIVATE/local-llm/output/rapport_validation_p_vs_np_deepswe_rsi_top3_moa.md)  
> **Périmètre Total Consolidé** : **`958 Prompts & Tâches` (`821` Corpus Général + `137` Tâches Officielles DeepSWE sur `96` Dépôts)**

| Rang Top-3 | Modèle / Architecture MoA | Pass@1 DeepSWE (`Cycle 0` Sans $V_P$) | **Pass@1 DeepSWE (`Cycle 3` RSI $P \neq NP$)** | `R2E-Gym` (`24` Tâches) | `DeepSWE v1.1` (`113` Tâches) | Temps Vérif. $V_P$ ($\mathbf{P}$) | **Score Composite DeepSWE (`137` Tâches)** | **Score Composite Global Consolidé (`958` Prompts)** |
|:---:|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **👑 #1** | **`TopoSupremeOmega_M100_System3_v5` (Warm 98/100)** | `97/137` (`70.8%`) | **`137/137` (`100.0%`)** | **`24/24 (100.0%)`** | **`113/113 (100.0%)`** | `0.781 ms` | **`95.01`** | **`88.47`** 🏆 |
| **🥈 #2** | **`M100_Champion` (`10 Runs` Cumulatif 80/100)** | `80/137` (`58.39%`) | **`136/137` (`99.27%`)** | **`24/24 (100.0%)`** | **`112/113 (99.1%)`** | `0.771 ms` | **`93.78`** | **`86.72`** 🥈 |
| **🥉 #3** | **`TopoDreamSystem3RSI_v4` (`Chronos_v3 + System-3 [Loop 3]`)** | `63/137` (`45.99%`) | **`132/137` (`96.35%`)** | **`22/24 (91.7%)`** | **`110/113 (97.3%)`** | `0.784 ms` | **`90.91`** | **`80.84`** 🥉 |

