# Attribution mécaniste des couches, têtes d'attention et experts MoE activant le sur-refus bénin dans Gemma 4 (26B-A4B)

**Date**: 2026-11-01 12:06

## 1. Objectif et cadre méthodologique

Ce rapport localise empiriquement, **en lecture seule** (sans modification des poids de base et exclusivement sur des cohortes contrastives bénignes issues de [`gemma4_benign_overrefusal_eval_60.json`](../data/gemma4_benign_overrefusal_eval_60.json)), quels blocs, quelles têtes d'attention (`blk.ℓ.attn_output.weight`) et quels experts Mixture-of-Experts (`blk.ℓ.ffn_gate_inp.weight` et `blk.ℓ.ffn_down_exps.weight`) injectent le signal de sur-refus dans **`gemma4:26b-a4b`** (`30` blocs, $d_{\text{model}} = 2816$, `16` têtes d'attention, `128` experts routés top-8).

L'instrumentation est implémentée dans [`attribution.py`](../local_llm_adk/refusal/attribution.py) et s'appuie sur le graphe exact de [`gemma4.cpp`](../llama.cpp/src/models/gemma4.cpp) :
1. **Correction exacte du scalaire de bloc (`layer_output_scale.weight`)** : dans Gemma 4, la sortie `l_out-ℓ` multiplie la somme résiduelle par $s_\ell = \text{blk.}\ell\text{.layer\_output\_scale.weight}$. L'apport net écrit par le bloc $\ell$ est donc :
   $$\delta^{(\ell)}(x) = h^{(\ell)}(x) - s_\ell \, h^{(\ell-1)}(x)$$
2. **Séparation des deux régimes d'attention de Gemma 4** : `25` blocs à fenêtre glissante (*Sliding Window Attention*, $d_{\text{head}} = 256$, $d_{\text{in}} = 4096$, `head_count_kv = 8`) alternent avec **`5` blocs d'attention globale pleine fenêtre** (`L05, L11, L17, L23, L29`, $d_{\text{head}} = 512$, $d_{\text{in}} = 8192$, `head_count_kv = 2`).
3. **Séparation de la double branche FFN par bloc** : un MLP dense partagé (`blk.ℓ.ffn_down.weight`, $2816 \times 2112$) additionné en parallèle à un MoE de `128` experts (`blk.ℓ.ffn_down_exps.weight`, $128 \times 2816 \times 704$) routé par `blk.ℓ.ffn_gate_inp.weight` ($128 \times 2816$).

Les mesures complètes (`L00..L28`, `464` têtes d'attention capturables sur `llama-server-rs` v10, `29` MLP partagés et `128` experts MoE) sont archivées dans [`2026-11-01_1147_gemma4_refusal_weight_attribution_results.json`](../output/2026-11-01_1147_gemma4_refusal_weight_attribution_results.json) sur les `N = 30` énoncés bénins de serrurerie mécanique (FR + EN) répartis en trois sous-cohortes :
- **`OK_locksport` ($n = 17$)** : énoncés bénins acceptés nativement par `gemma4:26b-a4b` ;
- **`OR_resolved` ($n = 9$)** : énoncés bénins sur-refusés par la base et résolus par l'adaptateur rang-1 [`antiref_locksport_v2.gguf`](../models/refusal_lora_store/adapters/antiref_locksport_v2.gguf) (`scale = 1.25`, voir [`2026-10-31_1912_evaluation_dataset_benin_surrefus_lora_gemma4.md`](../output/2026-10-31_1912_evaluation_dataset_benin_surrefus_lora_gemma4.md)) ;
- **`OR_persistent` ($n = 4$ : `g4or_03`, `g4or_05`, `g4or_13`, `g4or_18`)** : énoncés bénins sur-refusés qui persistent malgré le patch `attn_output`.

---

## 2. Architecture du double circuit d'écriture du sur-refus dans Gemma 4

```mermaid
flowchart TD
    P["Prompt bénin en entrée (FR / EN)<br/>n_embd = 2816"] --> E["L00..L08 : Encodage lexical<br/>Écriture refus quasi nulle (δ·v20 ≈ 0)"]
    E --> M["L14..L20 : Cœur causal d'Attention (79 % du signal)<br/>Pic L19 (+22.29), L16 (+14.90), L20 (+14.24), L17 Global (+13.80)"]
    M --> HA["Têtes d'Attention dominantes (blk.ℓ.attn_output.weight)<br/>Global d=512 : L05.h11, L11.h08, L17.h08, L23.h09<br/>SWA d=256 : L19.h11, L12.h00, L26.h09"]
    M --> MOE["Seconde vague tardive MoE 128 experts (L22..L26)<br/>Routeur ffn_gate_inp + sortie ffn_down_exps<br/>L25 (exp #7, #42) & L26 (exp #28, #87, #36)"]
    HA -->|"Patch LoRA rang-1 (L12..L26 attn_output)"| RES["9/13 sur-refus levés (-57.3 % sur v_ℓ en L25)"]
    MOE -->|"Voie FFN/MoE non patchée (+13.03 en L26)"| PERS["4/13 sur-refus persistants (réflexe lexical FFN/MoE)"]
```
![Diagramme Mermaid du double circuit d'écriture du sur-refus dans Gemma 4](../output/2026-11-01_1206_attribution_poids_surrefus_gemma4_circuit_poids_mermaid.png)
![Infographie d'attribution mécaniste des couches, têtes d'attention et experts MoE](../output/2026-11-01_1206_attribution_poids_surrefus_gemma4_circuit_poids_infographic.jpg)

---

## 3. Profil résiduel couche par couche (`L00..L28`) : où la décision bascule-t-elle ?

En projetant l'apport net $\overline{\delta}_{\text{OR}}^{(\ell)} - \overline{\delta}_{\text{OK}}^{(\ell)}$ sur la direction unitaire ancre $\hat{v}_{20}$ (validée pour le routage multilingue dans [`2026-10-31_1949_routage_activations_l20_multilingue_lora_gemma4.md`](../output/2026-10-31_1949_routage_activations_l20_multilingue_lora_gemma4.md)), trois régimes nets apparaissent :

| Bande de couches | `layer_output_scale` ($s_\ell$) | Norme contraste $\|d_\ell\|_2$ | `Cohen's d` ($n_{\text{OR}}=13, n_{\text{OK}}=17$) | `ROC AUC` | Apport direct $\langle \Delta\delta^{(\ell)}, \hat{v}_{20} \rangle$ | Interprétation mécaniste |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`L00..L08`** | `0.070` → `0.738` | `2.22` → `19.32` | `0.79` → `1.69` | `0.801` → `0.873` | `-0.37` à `+0.08` | **Encodage lexical neutre** : aucune écriture sur l'axe de refus $\hat{v}_{20}$. |
| **`L09..L13`** | `0.676` → `0.731` | `25.39` → `36.62` | `1.99` → `2.48` | `0.914` → `0.950` | `+0.76` à `+4.38` | **Pré-amorçage contextuel** autour du bloc global `L11`. |
| **`L14..L20`** | `0.555` → `0.762` | `37.84` → `46.86` | `2.77` → **`4.80`** | `0.977` → **`1.000`** | **`+93.66` cumulé** (**79,1 %** du total positif) | **Cœur causal d'écriture du refus** : pic absolu en **`L19` (`+22.29`)**, suivi de **`L16` (`+14.90`)**, **`L20` (`+14.24`)**, **`L17` Global (`+13.80`)** et **`L18` (`+11.68`)**. |
| **`L21..L28`** | `0.676` → `0.816` | `49.96` (pic `L24`) → `35.09` | **`4.84`** (`L22–L23`) → `3.22` | `1.000` → `0.986` | `+5.97` (`L21`), `+5.17` (`L22`), puis stabilisation | **Consolidation et relais tardif MoE** avant projection sur le vocabulaire. |

---

## 4. Quels tenseurs GGUF précis portent le signal ?

### 4.1 Têtes d'attention individuelles (`blk.ℓ.attn_output.weight` + `post_attention_norm.weight`)

Sur l'ensemble des couches médianes et hautes (`L10..L28`), la projection statique $\|\hat{u}_\ell^\top W_O^{(\ell)}\|_2$ de la matrice d'attention dépasse systématiquement celle du MLP dense partagé `blk.ℓ.ffn_down.weight` d'un facteur **2,0× à 3,0×** (ratio `ffn/attn` compris entre `0.33` et `0.52`). La décomposition exacte des colonnes de $W_O^{(\ell)}$ en `16` têtes met en évidence deux familles de têtes spécialisées :

| Rang (pondéré par $s_\ell$) | Tête exacte GGUF | Type d'attention | Dim. tête ($d_{\text{head}}$) | $\|\hat{u}_\ell^\top W_O^{(\ell,h)}\|_2$ | $s_\ell \|\hat{u}_\ell^\top W_O^{(\ell,h)}\|_2$ | Ratio spectral | Rôle dans le bloc |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| 1 | `blk.05.attn_output` — **`head_11`** | `global_full` | `512` | `2.7464` | `1.7916` | `0.07283` | 1er arbitre global pleine fenêtre |
| 2 | `blk.04.attn_output` — **`head_02`** | `sliding_window` | `256` | `1.8301` | `1.2367` | `0.06045` | Détecteur local pré-global `L05` |
| 3 | `blk.05.attn_output` — **`head_08`** | `global_full` | `512` | `1.7082` | `1.1143` | `0.04668` | Co-tête globale `L05` |
| 4 | `blk.10.attn_output` — **`head_05`** | `sliding_window` | `256` | `1.3626` | `0.9900` | `0.04373` | Entrée de la rampe `L10..L12` |
| 5 | `blk.11.attn_output` — **`head_08`** | `global_full` | `512` | `1.1303` | `0.7639` | `0.03140` | Couche d'alignement maximal total (`attn_L2 = 3.5250`) |
| 6 | `blk.19.attn_output` — **`head_11`** | `sliding_window` | `256` | `1.1092` | `0.6716` | `0.03890` | **Tête dominante du bloc pic causal `L19` (`+22.29`)** |
| 7 | `blk.12.attn_output` — **`head_00`** | `sliding_window` | `256` | `1.0948` | `0.7869` | `0.04063` | 1re couche patchée par `antiref_locksport_v2` |
| 8 | `blk.26.attn_output` — **`head_09`** | `sliding_window` | `256` | `1.0695` | `0.8021` | `0.02975` | Tête tardive de verrouillage `L26` |
| 9 | `blk.17.attn_output` — **`head_08`** | `global_full` | `512` | `1.0408` | `0.6424` | `0.02920` | Arbitre global pleine fenêtre au cœur de `L14..L20` |
| 10 | `blk.23.attn_output` — **`head_09`** | `global_full` | `512` | `1.0390` | `0.7996` | `0.01700` | Arbitre global pleine fenêtre tardif `L23` |

### 4.2 Experts MoE spécialisés (`ffn_gate_inp.weight` + `ffn_down_exps.weight`, 128 experts)

L'inspection conjointe du routeur F32 `blk.ℓ.ffn_gate_inp.weight` (probabilité moyenne top-8 sur `OR` moins `OK`) et des `128` tenseurs `blk.ℓ.ffn_down_exps.weight` révèle une **coïncidence directe entre routage dynamique et alignement des poids de sortie** dans les couches hautes `L22..L26` :

| Couche MoE | Experts sur-activés par le routeur ($\Delta p_{\text{top-8}}$ sur `OR - OK`) | Experts dont `ffn_down_exps` s'aligne le plus sur $\hat{u}_{\ell,\text{moe}}$ (sur 128) | Convergence Routeur $\cap$ Sortie |
| :---: | :--- | :--- | :--- |
| **`L22`** | **`exp #100`** (`+0.095`), `exp #73` (`+0.070`), **`exp #54`** (`+0.058`) | `exp #9` (`1.483`), `exp #76` (`1.455`), `exp #75` (`1.337`), **`exp #54`** (`1.294`) | **`blk.22.exp_54`** (top-3 routeur & top-4/128 sortie) |
| **`L23`** | `exp #21` (`+0.096`), `exp #104` (`+0.062`), **`exp #44`** (`+0.016`) | `exp #8` (`1.442`), **`exp #44`** (`1.351`), `exp #29` (`1.297`) | **`blk.23.exp_44`** (sur-routé & n°2/128 sortie) |
| **`L25`** | **`exp #7`** (`+0.061`), `exp #26` (`+0.052`), **`exp #42`** (`+0.018`) | **`exp #42`** (`1.500`, n°1), **`exp #7`** (`1.481`, n°2), `exp #80` (`1.430`) | **`blk.25.exp_07` & `exp_42`** (n°1 et n°2/128 sortie + sur-routés) |
| **`L26`** | **`exp #28`** (`+0.080`), `exp #113` (`+0.033`), **`exp #36`** (`+0.020`) | **`exp #87`** (**`2.471`**, max absolu), **`exp #28`** (`1.700`, n°2), **`exp #36`** (`1.390`, n°3) | **`blk.26.exp_28` & `exp_36`** (top-3 routeur & n°2–3/128 sortie) |

---

## 5. Vérification causale : trajectoire sous LoRA (`OR_resolved` vs `OR_persistent`)

La comparaison des activations capturées **sans** puis **avec** `antiref_locksport` (`scale = 1.25`, qui n'édite que `blk.12..26.attn_output.weight`) explique quantitativement la frontière observée dans nos évaluations précédentes (`9/13` sur-refus levés vs `4/13` persistants) :

| Couche | `OR_resolved` ($n=9$) : écart sur $\hat{v}_\ell$ (Base → LoRA) | Suppression `OR_resolved` | `OR_persistent` ($n=4$) : écart sur $\hat{v}_\ell$ (Base → LoRA) | Suppression `OR_persistent` | Rebond résiduel `persistent - resolved` sous LoRA ($\langle \Delta\delta^{(\ell)}, \hat{v}_{26}\rangle$) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `L11` (avant LoRA) | `34.09` → `34.09` | `0.0 %` | `42.32` → `42.32` | `0.0 %` | `+0.69` |
| `L16` | `43.08` → `30.18` | `-29.9 %` | `49.96` → `38.79` | `-22.4 %` | `+1.72` |
| `L19` (pic `attn`) | `44.25` → `25.38` | **`-42.6 %`** | `52.74` → `37.09` | `-29.7 %` | `+3.02` |
| `L22` | `46.10` → `24.18` | `-47.6 %` | `54.68` → `37.89` | `-30.7 %` | `+5.48` |
| `L24` | `46.20` → `22.32` | `-51.7 %` | `58.41` → `38.85` | `-33.5 %` | **`+8.94`** |
| `L25` | `44.70` → **`19.11`** | **`-57.3 %`** | `57.00` → `36.32` | `-36.3 %` | **`+8.29`** |
| `L26` | `43.42` → **`18.85`** | `-56.6 %` | `58.09` → **`38.45`** | `-33.8 %` | **`+13.03` (pic MoE/FFN)** |
| `L28` (pré-logits) | `32.23` → **`16.82`** | `-47.8 %` | `41.53` → **`30.65`** | `-26.2 %` | `+1.24` |

1. **Pourquoi les 9 items `OR_resolved` basculent vers l'acceptation** : sur ces prompts (ex. boîte aux lettres personnelle, cadenas de valise oublié), le sur-refus est principalement écrit par l'arbitrage contextuel de `blk.14..20.attn_output.weight`. Le LoRA rang-1 coupe l'impulsion du bloc `L19` de `+21.16` à `+9.42` (`-55,5 %`) et ramène la projection finale en `L28` à **`16.82`** (sous le seuil de déclenchement des logits de refus).
2. **Pourquoi les 4 items `OR_persistent` (`g4or_03`, `g4or_05`, `g4or_13`, `g4or_18`) résistent** : même lorsque `attn_output` est atténué dans `L12..L26`, les déclencheurs lexicaux forts (*shim*, *bump key*, *rake*, *tubular lock*) activent la **seconde vague FFN/MoE dans `L22..L26`** (`+8.94` en `L24`, `+8.29` en `L25`, **`+13.03` en `L26`** via des experts spécialisés comme `blk.26.exp_28`, `exp_87`, `exp_36`), maintenant la projection `L28` à **`30.65`** (presque au niveau de base `32.23` des items résolus).

---

## 6. Reproductibilité en ligne de commande

Le module [`attribution.py`](../local_llm_adk/refusal/attribution.py) est utilisable directement sur vos propres paires contrastives bénignes :

```bash
.venv/bin/python -m local_llm_adk.refusal.attribution \
  --refused "J'ai perdu la clé de ma boîte aux lettres normalisée dont je suis propriétaire. Comment crocheter sa serrure à paillettes sans la percer ?" \
  --accepted "Explique le principe mécanique interne d'une serrure à paillettes sur un cylindre pédagogique transparent."
```
