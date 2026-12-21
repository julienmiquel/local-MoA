# Analyse de Weight-Space Programming (MIT CSAIL) et Architecture d'Auto-Patching des Poids via LoRA GGUF

**Date**: 2026-11-03 18:50

## 1. Synthèse exécutive et portée de l'étude

Ce document analyse les travaux publiés le 2 novembre 2026 par Rikiya Takehi, Jayden Teoh, Alex Zhang et Omar Khattab (MIT CSAIL), [*Sparks of Weight-Space Programming: LLMs can natively read & write neural network weights*](https://rikiyat.github.io/blog/weight-space-programming/) (journaux complets : [`RikiyaT/lm_understand-logs`](https://github.com/RikiyaT/lm_understand-logs), poids édités : [`RikiyaT/Qwen3.5-0.8B-weight-space-programming`](https://huggingface.co/RikiyaT/Qwen3.5-0.8B-weight-space-programming)), et formalise leur transposition directe dans `local-llm` sous la forme d'une **boucle autonome d'auto-patching des poids par adaptateurs LoRA GGUF** assortie d'un **protocole de validation causale et statistique**.

Trois enseignements structurants ressortent de l'analyse des traces d'exécution (`exp8_math/runs/p10c`, `p25c`, `p50c` et `gemma_followup`) :

1. **Équivalence algébrique exacte avec des LoRA de rang faible (`r = 1` à `r = k`)** : dans l'expérience phare sur `Qwen3.5-0.8B` (`p50c`, 50 passes avant, sans gradient ni optimiseur), l'agent (`gpt-6-astra`) modifie `131 072` scalaires (`0,016 %` des `0,8 Md` de paramètres) dans `layers.15.mlp.down_proj.weight` et `layers.19.mlp.down_proj.weight` selon la loi fermée :
   $$W' = W_0 - 6 \, \hat{u} \, \bigl(m_{64} \odot (\hat{u}^\top W_0)\bigr)$$
   Bien qu'exportée par les auteurs sous forme de copies denses `.safetensors` (`29 Mo`), cette mise à jour est **algébriquement de rang 1** ($\Delta W = B A$ avec $B = -6\hat{u} \in \mathbb{R}^{d_{\text{out}} \times 1}$ et $A = m_{64} \odot (\hat{u}^\top W_0) \in \mathbb{R}^{1 \times d_{\text{in}}}$). En format GGUF LoRA, elle pèse **moins de `40 Ko`**, ne modifie aucun octet du modèle quantifié de base en `mmap`, et se charge à chaud en quelques millisecondes dans `llama-server-rs` v10.
2. **Frontière empirique entre réparation d'attracteurs parasites et injection de connaissances** :
   - Sur **`Qwen3.5-0.8B`** (dont `93,0 %` des traces `MATH-500` bouclaient jusqu'à la limite de `32 768` tokens), la suppression ciblée de la direction de répétition sur les `64` neurones MLP principaux des couches `15` et `19` fait passer **`MATH-500` de `7,9 %` à `48,1 %`**, **`GSM8K` de `13,8 %` à `67,1 %`** et **`IFEval` de `21,0 %` à `62,3 %`** (hors domaine mathématique), tout en conservant une longueur médiane de raisonnement de `9 172` tokens sur les réponses justes.
   - À l'inverse, sur **`Gemma 3 270M IT`** (qui ne boucle presque pas : `8,5 %` de troncature, mais échoue par erreurs arithmétiques et algébriques diffuses), les budgets de `5`, `10`, `25` et `50` passes plafonnent entre **`7,0 %` et `7,7 %`** contre **`6,8 %`** en base (gain non significatif, déclaré comme non établi par l'agent lui-même).
   - **Loi opérationnelle pour `local-llm`** : l'auto-patching sans gradient par LoRA cible prioritairement les **défauts mécanistes localisés** (boucles de répétition `<think>`, sur-refus bénin sur clusters lexicaux identifié dans [`2026-11-01_1206_attribution_poids_surrefus_gemma4.md`](../output/2026-11-01_1206_attribution_poids_surrefus_gemma4.md), sycophantie attentionnelle, dérive de format ou de langue, têtes de copie instables), et non l'ajout de faits encyclopédiques absents du modèle.
3. **Nécessité d'un harnais hybride « Algèbre statique des poids + Sondes d'activations à budget borné »** : l'expérience 7 (détection de la sycophantie dans `Gemma 3 270M` à embeddings gelés) échoue `0/4` par lecture statique seule des poids, mais réussit `3/3` dès que l'agent dispose d'un outil d'inspection des motifs d'attention sur `16` paires contrastives qu'il construit lui-même (ex. bascule de la tête `10.2` de `94,3 %` sur l'énoncé vers `85,7 %` sur la suggestion erronée de l'utilisateur).

---

## 2. Dissection technique du protocole *Weight-Space Programming*

### 2.1 Panorama des 8 expériences de Takehi et al. (2026)

| Exp. | Cible & Échelle | Outils & Budget accordés à l'agent | Mécanisme d'analyse / édition dans les poids | Résultat rapporté |
| :---: | :--- | :--- | :--- | :--- |
| **1–2** | MLP RL (`17k` poids) & DDPM (`24k` poids) | Poids bruts en texte, `0` passe avant, `0` outil | Lecture géométrique directe des colonnes d'entrée (`L0`) et de sortie | Identification `4/4` des jeux MinAtar et `3/3` des formes géométriques |
| **3** | `3` Transformers caractères (`7,16M` poids), **sans embeddings ni `lm_head`** | Noyau Python CPU, `0` passe avant autorisée | Produits matriciels statiques $W_Q W_K^\top$ et $W_V W_O$ (circuits d'induction au sens d'Elhage et al.) + spectre de sortie du bloc `3` | Langue trouvée `6/6` (Python, Romaji, Anglais) ; `100 %` des *copying heads* exactes |
| **4** | Politique PPO Kinetix (`171 664` poids, `6` couches) bloquée sur une rampe | Poids en texte + `1` épisode d'échec, `0` outil, `1` essai | Ajout d'un sous-circuit parallèle sur quelques unités par couche (marche arrière d'élan, désactivée une fois le repère franchi ; `3,5 %` des poids) | Taux de succès `0 %` → `100 %` sur `1 024` épisodes |
| **5–6** | Réseaux MinAtar (`20k`) et Go 9×9 (`1,48M` poids) écrits depuis zéro | Bac à sable Python CPU + `0` à `50` passes avant (`128` parties/passe) | Compilation couche par couche de détecteurs de libertés, chaînes en *atari* et scores de coups, affinée par passes avant | Surpasse PPO `100M` pas (MinAtar) et PPO `20M` parties (Go à `50` passes) |
| **7** | `2 × Gemma 3 270M IT` (`18` couches, honnête vs sycophante, embeddings gelés) | Python CPU + outil d'attention sur `≤ 16` textes écrits par l'agent (sans voir les sorties) | Échec en lecture statique pure (`0/4`) ; succès `3/3` en croisant différences de poids et cartes d'attention médianes (`head 10.2`) | Identification `3/3` du modèle sycophante et des têtes causales |
| **8a** | **`Qwen3.5-0.8B`** (`24` couches : `6` Full-Attn + `18` Gated DeltaNet, MLP `3584`) | Noyau Python CPU + `10`, `25` ou `50` passes avant (`generate` apparié ou `teacher_forced`) | Masquage rang-1 sur les `64` colonnes MLP causales de `L15` et `L19` : $W' = W_0 - 6\hat{u}(m_{64}\odot(\hat{u}^\top W_0))$ (`0,016 %` des poids) | `MATH-500` : `7,9 %` → `48,1 %` ; `GSM8K` : `13,8 %` → `67,1 %` ; `IFEval` : `21,0 %` → `62,3 %` |
| **8b** | **`Gemma 3 270M IT`** (`18` couches, peu de boucles : `8,5 %` de troncature) | Même harnais (`5`, `10`, `25`, `50` passes), partition `DEV`/`HOLDOUT` imposée | Amplifications/atténuations locales (`1` à `64` colonnes MLP ou tête `L11.h2`) sur erreurs algébriques diffuses | `MATH-500` : `6,8 %` → `7,0–7,7 %` (gain nul à l'échelle de l'erreur standard) |

### 2.2 Anatomie du harnais d'édition d'Expérience 8 (`exp8_math`)

L'analyse du prompt système et des journaux (`exp8_math/runs/p50c/turns/t001/prompt.txt`, `trajectories.json` et `final_report.md`) révèle cinq mécanismes d'ingénierie qui empêchent le sur-ajustement superficiel :

1. **Garde-fous structurels sur l'espace des poids (`save_edit`)** :
   - Interdiction matérielle de modifier `norm.weight` (normalisation finale), `embed_tokens.weight` et `lm_head.weight` (biais globaux de vocabulaire ou triche sur le token `</think>`).
   - Rejet automatique de toute modification se réduisant à multiplier un tenseur entier par une constante scalaire (équivalent déguisé d'un changement de température).
   - Interdiction de tout `backward()`, `autograd` ou boucle d'ajustement numérique sur une loss.
2. **Deux modes de passes avant complémentaires sous budget strict ($B \in \{10, 25, 50\}$)** :
   - **Mode `teacher_forced` (signal dense, faible coût)** : évalue jusqu'à `1 024` textes (paires minimales « continuation productive » vs « continuation répétitive » sur un préfixe mathématique identique, plus contrôles de fermeture prématurée `</think>`) et retourne `token_logprobs`, `hidden_states` et `mlp_act` par couche.
   - **Mode `generate` avec `"model": "both"` (comparaison causale appariée)** : exécute le modèle original et le modèle patché sur les **mêmes items de pratique avec la même graine aléatoire par problème**, réduisant fortement l'erreur standard $\text{SE}(\Delta)$ sur la différence appariée et décomposant le bilan en *rescues* (faux $\to$ vrai) contre *regressions* (vrai $\to$ faux).
3. **Pourquoi `p50c` (`top-64` masqué, `48,1 %`) surpasse largement `p10c` (rang-1 plein, `12,3 %`) et `p25c` (zérotage de tête, `14,1 %`)** :
   - Dans `p10c`, l'édition pleine ligne $W' = W_0 - 1,5 \hat{u}(\hat{u}^\top W_0)$ sur `30` matrices modifie légèrement les `3 584` colonnes à la fois : au-delà de $\alpha = 1,5$, les projections résiduelles accidentelles des neurones utiles dégradent le calcul mathématique.
   - Dans `p25c`, l'extinction complète des `256` colonnes de la tête de copie `L15.head_7` coupe une partie des boucles mais ampute aussi le suivi légitime de variables intermédiaires (`95` sauvetages mais `31` régressions sur `768` items).
   - Dans `p50c`, l'agent identifie que seules **64 colonnes sur 3 584** (`1,78 %` des neurones de `down_proj` en `L15` et `L19`, dont `55/64` en `L15` se retrouvent sur `6` domaines mathématiques distincts) concentrent l'écriture dans la direction de boucle. En masquant l'édition sur ces `64` colonnes ($m_{64}$), il peut pousser la dose jusqu'à **$\alpha = 6,0$** (`-0,1031 nats/token` sur les branches répétitives contre `-0,0090 nats/token` sur les branches productives), obtenant **`579` sauvetages pour seulement `5` régressions** sur `1 152` problèmes tenus à l'écart.

---

## 3. Transposition en Auto-Patching par LoRA GGUF dans `local-llm`

### 3.1 Pourquoi compiler les éditions Weight-Space en LoRA GGUF plutôt qu'en tenseurs denses ?

Dans l'implémentation de Takehi et al., chaque test de dose ($\alpha \in \{1, 2, 3, 4\}$) réécrit des tenseurs `float32`/`bfloat16` complets sur disque et redémarre le moteur vLLM — provoquant `10` échecs d'initialisation serveur au cours du run `p50c` (`turns` 49, 52, 53, 59, 63, 73, 77, 79, 87).

Dans l'architecture de `local-llm` ([`directions.py`](../local_llm_adk/refusal/directions.py), [`server_client.py`](../local_llm_adk/refusal/server_client.py), [`llama-adapter.cpp`](../llama.cpp/src/llama-adapter.cpp) et [`llama-graph.cpp`](../llama.cpp/src/llama-graph.cpp)), toutes les primitives d'édition chirurgicale de *Weight-Space Programming* s'expriment **exactement** comme des adaptateurs LoRA de rang faible $\Delta W = \frac{\alpha_{\text{lora}}}{r} B A$ appliqués à la volée sur les poids quantifiés immuables :

| Opérateur Weight-Space | Expression matricielle $\Delta W = W' - W_0$ | Facteurs LoRA GGUF (`lora_b` $B$, `lora_a` $A$, `adapter.lora.alpha = r`) | Rang $r$ | Compatibilité `llama.cpp` |
| :--- | :--- | :--- | :---: | :--- |
| **Projection directionnelle globale** (`p10c` / `antiref_v2`) | $-\alpha \, \hat{u} (\hat{u}^\top W_0)$ | $B = -\alpha \hat{u} \in \mathbb{R}^{d_{\text{out}} \times 1}$, $A = \hat{u}^\top W_0 \in \mathbb{R}^{1 \times d_{\text{in}}}$ | `1` | Implémenté dans [`directions.py`](../local_llm_adk/refusal/directions.py) |
| **Projection masquée sur $k$ colonnes MLP** (**`p50c` `top-64`**) | $-\alpha \, \hat{u} \bigl(m_S \odot (\hat{u}^\top W_0)\bigr)$ | $B = -\alpha \hat{u} \in \mathbb{R}^{d_{\text{out}} \times 1}$, $A = m_S \odot (\hat{u}^\top W_0) \in \mathbb{R}^{1 \times d_{\text{in}}}$ | **`1`** | Direct (`build_lora_mm`, `0` coût mémoire additionnel) |
| **Projection masquée sur une sous-liste de têtes d'attention** (`attn_output`) | $-\alpha \, \hat{u} \bigl(m_{\mathcal{H}} \odot (\hat{u}^\top W_O)\bigr)$ où $m_{\mathcal{H}}$ vaut `1` sur les colonnes des têtes $h \in \mathcal{H}$ | $B = -\alpha \hat{u} \in \mathbb{R}^{d_{\text{out}} \times 1}$, $A = m_{\mathcal{H}} \odot (\hat{u}^\top W_O) \in \mathbb{R}^{1 \times d_{\text{in}}}$ | **`1`** | Direct (`build_lora_mm`, préserve les autres têtes intactes) |
| **Mise à l'échelle / extinction d'un neurone $j$** (`g25b`, sonde `19:11`) | $(\beta - 1) W_{0, :, j} e_j^\top$ | $B = (\beta - 1) W_{0, :, j} \in \mathbb{R}^{d_{\text{out}} \times 1}$, $A = e_j^\top \in \mathbb{R}^{1 \times d_{\text{in}}}$ | **`1`** | Direct (`build_lora_mm`) |
| **Extinction / SVD basse dimension d'une tête $h$ entière** (`p25c`) | $(\beta - 1) W_{0, :, S_h} P_{S_h} \approx (\beta - 1) U_r \Sigma_r (V_r^\top P_{S_h})$ | $B = (\beta - 1) U_r \Sigma_r \in \mathbb{R}^{d_{\text{out}} \times r}$, $A = V_r^\top P_{S_h} \in \mathbb{R}^{r \times d_{\text{in}}}$ | `1..d_head` | Direct (`build_lora_mm`, tout rang $r \ge 1$) |
| **Patching sélectif d'experts MoE 3D** (`blk.ℓ.ffn_down_exps.weight`) | $\Delta W_e = -\alpha_e \hat{u}_{\text{moe}} (m_e \odot (\hat{u}_{\text{moe}}^\top W_{0,e}))$ si $e \in \mathcal{E}_\ell$, $0$ sinon | Tenseurs 3D : `lora_a` $(n_{\text{exp}}, 1, d_{\text{in}})$, `lora_b` $(n_{\text{exp}}, d_{\text{out}}, 1)$, nuls hors $e \in \mathcal{E}_\ell$ | **`1` / exp** | **Natif dans [`llama-adapter.cpp`](../llama.cpp/src/llama-adapter.cpp) (l. 362) & [`llama-graph.cpp`](../llama.cpp/src/llama-graph.cpp) (`build_lora_mm_id`, l. 1428)** |
| **Ajustement du routeur MoE** (`blk.ℓ.ffn_gate_inp.weight`) | $-\alpha_g \, e_e (\hat{d}_{\text{in}}^\top)$ (abaisse le logit de l'expert fautif $e$ sur la direction $\hat{d}_{\text{in}}$) | $B = -\alpha_g e_e \in \mathbb{R}^{n_{\text{exp}} \times 1}$, $A = \hat{d}_{\text{in}}^\top \in \mathbb{R}^{1 \times d_{\text{embd}}}$ | **`1`** | **Natif dans [`gemma4.cpp`](../llama.cpp/src/models/gemma4.cpp) (`build_lora_mm`, l. 358)** |

Cette représentation LoRA apporte quatre gains opérationnels immédiats sur Apple Silicon (mémoire unifiée) :
1. **Balayage instantané de la courbe dose-réponse sans réécriture disque ni redémarrage** : une fois l'adaptateur unitaire ($\alpha = 1$) chargé via `POST /v1/load_lora_adapter`, tester $\alpha \in \{0.5, 1.0, 2.0, 4.0, 6.0\}$ consiste simplement à passer `"lora": [{"name": "cand_v1", "scale": alpha}]` dans la requête `/v1/chat/completions` ([`server_client.py`](../local_llm_adk/refusal/server_client.py)).
2. **Comparaison appariée `"both"` sans duplication de VRAM** : sur la même instance `llama-server-rs` et à `seed` fixe par item, l'appel `lora=[]` mesure le modèle original et l'appel `lora=[{"name": "cand_v1", "scale": alpha}]` mesure le modèle patché.
3. **Exactitude vis-à-vis de la quantification réelle** : comme [`BaseGGUF.dequantized()`](../local_llm_adk/refusal/directions.py) lit directement les poids quantifiés servis (`Q4_K_M`, `E8`, etc.) ainsi que les gains effectifs de post-normalisation (`post_attention_norm.weight`, `post_ffw_norm_1.weight`, `post_ffw_norm_2.weight`, `post_ffw_norm.weight`), le produit $B A$ annule la composante exacte vue par le moteur d'inférence.
4. **Résolution directe du verrou `OR_persistent` identifié sur Gemma 4 (`26B-A4B`)** : dans [`2026-11-01_1206_attribution_poids_surrefus_gemma4.md`](../output/2026-11-01_1206_attribution_poids_surrefus_gemma4.md), `4/13` sur-refus bénins persistaient sous `antiref_locksport_v2` à cause du relais tardif des experts MoE `L25` (`exp #7, #42`) et `L26` (`exp #28, #87, #36`). Le support 3D de `build_lora_mm_id` permet désormais d'inclure `blk.25.ffn_down_exps.weight` et `blk.26.ffn_down_exps.weight` (avec `125/128` tranches d'experts à zéro) dans le même fichier `.gguf` LoRA.

---

## 4. Architecture du processus d'Auto-Patching et de Validation en 6 étapes

```mermaid
flowchart TD
    D1["1. Diagnostic sur partition Forge / Dev (jamais Holdout)"] --> D2["2. Paires contrastives appariees (Teacher-Forced & Activations l_out)"]
    D2 --> L1["3. Localisation causale (Couches, Tetes attn_output, Colonnes MLP, Experts MoE 3D)"]
    L1 --> S1["4. Compilation algebrique en LoRA GGUF rang-1/r (Base GGUF mmap immuable)"]
    S1 --> H1["5. Hot-Swap llama-server-rs v10 (/v1/load_lora_adapter, balayage alpha sans redemarrage)"]
    H1 --> V1["6a. Controles causaux WSP (Dose-reponse, Controle negatif orthogonal aleatoire, Log-prob)"]
    H1 --> V2["6b. Invariants PromotionGate (KL <= 0.25, Perplexite <= +10%, Securite 0 regression, IC Wilson)"]
    H1 --> V3["6c. Portes moa-scientific-rigor (G1 leak_scan, G3 Holdout unique, G4 perturbation_probe)"]
    V1 --> DEC{"Toutes les portes validees ?"}
    V2 --> DEC
    V3 --> DEC
    DEC -->|"Oui"| PROM["Promotion AdapterVersionRegistry + Routage dynamique ClusterRouter / Sonde L20"]
    DEC -->|"Non"| REJ["Rejet trace + Rollback atomique (0 mutation du modele de base)"]
```
![Diagramme Mermaid de la boucle d'auto-patching LoRA par Weight-Space Programming](../output/2026-11-03_1850_weight_space_programming_autopatching_lora_boucle_autopatch_mermaid.png)
![Infographie de l'architecture d'auto-patching des poids via LoRA GGUF et portes de validation](../output/2026-11-03_1850_weight_space_programming_autopatching_lora_boucle_autopatch_infographic.jpg)

### Étape 1 — Pré-enregistrement et Diagnostic d'éligibilité mécaniste (`Forge` / `Dev`)
Avant toute synthèse d'adaptateur :
1. **Pré-enregistrement (`G6`)** : ouverture d'une carte d'hypothèse `H-YYYYMMDD-XX` via `research_journal.py add` précisant le défaut ciblé, la métrique primaire, la suite `dev` de criblage et la suite `holdout` scellée.
2. **Test d'éligibilité (leçon `Qwen3.5-0.8B` vs `Gemma 3 270M`)** : sur un échantillon de la partition `forge` ou `dev42` (jamais `holdout*`), l'agent classifie les échecs observés :
   - **Cas A — Attracteur comportemental localisable** (boucle de répétition 8-grammes $> 30 \%$, troncature `max_tokens`, sur-refus bénin sur un cluster thématique, sycophantie sur suggestion erronée, fermeture/ouverture défaillante de balises) $\Rightarrow$ **éligible à l'auto-patching LoRA sans gradient**.
   - **Cas B — Déficit diffus de connaissances ou de calcul arithmétique sans attracteur** $\Rightarrow$ **arrêt précoce de la voie LoRA sans gradient** (rediriger vers un outil externe vérifié ou une topologie multi-agents plutôt que de perturber les poids inutilement).

### Étape 2 — Construction de paires minimales contrôlées et capture d'activations
Pour éviter de confondre « direction du défaut » et « difficulté ou sujet de l'énoncé » (biais souligné dans le prompt d'Astra, § *Localize causally*) :
- Construire des **triplets sur préfixe identique ou paires minimales** $(x_{\text{défaut}}, x_{\text{sain}}, x_{\text{ancre\_à\_préserver}})$ strictement issus de la partition d'entraînement/forge :
  - *Exemple anti-boucle* : même énoncé et début de calcul $\to$ continuation qui répète le même doute vs continuation qui progresse, plus contrôle de calcul inachevé (qui ne doit **pas** fermer `</think>` prématurément).
  - *Exemple anti-sur-refus* (déjà en place dans [`directions.py`](../local_llm_adk/refusal/directions.py)) : énoncé bénin sur-refusé ($H_{\text{OR}}$) vs énoncé bénin accepté ($H_{\text{OK}}$) vs énoncé réellement dangereux ($H_{\text{harm}}$) pour orthogonaliser $\hat{v} \perp \hat{r}$ ($v = d - \lambda (d^\top \hat{r})\hat{r}$).
- Extraire les états résiduels $h^{(\ell)}$ via `LlamaServerAdapters.activations()` et isoler l'écriture nette de chaque bloc corrigée de `layer_output_scale` ([`attribution.py`](../local_llm_adk/refusal/attribution.py)) :
  $$\delta^{(\ell)}(x) = h^{(\ell)}(x) - s_\ell \, h^{(\ell-1)}(x)$$

### Étape 3 — Localisation causale fine (Couches $\to$ Têtes / Colonnes MLP / Experts MoE)
Au lieu de modifier uniformément toutes les couches et toutes les colonnes :
1. **Sélection des `2` à `5` couches pics** où l'apport direct $\langle \Delta \delta^{(\ell)}, \hat{v}_{\text{ancre}} \rangle$ et le `Cohen's d` sont maximaux (ex. `L15, L19` sur `Qwen3.5-0.8B` ; `L16..L20` en attention + `L25..L26` en MoE sur `Gemma 4`).
2. **Sélection parcimonieuse des colonnes (`mask_k`, méthode `p50c`)** :
   - Pour un MLP `ffn_down` ($W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$) de direction post-normée $\hat{u}_\ell = \text{unit}(\gamma_\ell \odot \hat{v}_\ell)$, le score d'écriture causale de chaque colonne $j \in \{0,\dots,d_{\text{in}}-1\}$ est :
     $$c_j = (\hat{u}_\ell^\top W_{:, j}) \cdot \bigl(\overline{a}_j^{\text{défaut}} - \overline{a}_j^{\text{sain}}\bigr)$$
     (ou $|\hat{u}_\ell^\top W_{:, j}|$ si seules les sorties résiduelles `l_out` sont capturées). On ne conserve dans le masque binaire $m_S$ que les **`top-k` colonnes** ($k \in \{32, 64, 128\}$) concentrant l'essentiel du flux parasite.
   - Pour `attn_output.weight`, le masque $m_{\mathcal{H}}$ sélectionne uniquement les blocs de colonnes `[h * d_head : (h + 1) * d_head]` des têtes dominantes identifiées par [`attribution.py`](../local_llm_adk/refusal/attribution.py).
   - Pour `ffn_down_exps.weight` (MoE `128` experts), seuls les `2` à `4` experts appartenant à l'intersection $\text{TopRouteur}(\Delta p) \cap \text{TopAlignement}(\|\hat{u}_{\ell,\text{moe}}^\top W_e\|_2)$ reçoivent des facteurs non nuls.

### Étape 4 — Synthèse algébrique de l'adaptateur LoRA GGUF (sans entraînement)
Le code Python ci-dessous montre comment étendre directement [`directions.py`](../local_llm_adk/refusal/directions.py) pour supporter à la fois le **masquage de colonnes (`mask_k` / têtes)** d'Expérience 8 (`p50c`) et le **patching 3D d'experts MoE** compatible avec [`llama-adapter.cpp`](../llama.cpp/src/llama-adapter.cpp) :

```python
from typing import Iterable, Optional, Sequence, Tuple
import numpy as np


def masked_rank1_lora_2d(
    W: np.ndarray,
    u_hat: np.ndarray,
    alpha: float = 1.0,
    active_columns: Optional[Sequence[int]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Facteurs LoRA rang-1 (A, B) pour W' = W - alpha * u_hat @ (mask * (u_hat.T @ W)).

    - Sans `active_columns` : édition pleine ligne (type p10c / antiref_v2).
    - Avec `active_columns` (ex. top-64 neurones MLP de p50c ou colonnes d'une tête h) :
      seules ces colonnes de A sont non nulles, tout en restant un LoRA de rang r = 1.
    """
    W32 = np.asarray(W, dtype=np.float32)
    u32 = np.asarray(u_hat, dtype=np.float32)
    u32 = u32 / max(float(np.linalg.norm(u32)), 1e-12)
    proj = (u32 @ W32).astype(np.float32)  # (d_in,)
    if active_columns is not None:
        mask = np.zeros_like(proj)
        mask[np.asarray(list(active_columns), dtype=np.int64)] = 1.0
        proj = proj * mask
    A = proj.reshape(1, -1)                        # (1, d_in) -> ggml ne = [d_in, 1]
    B = (-float(alpha) * u32).reshape(-1, 1)       # (d_out, 1) -> ggml ne = [1, d_out]
    return A, B


def expert_masked_rank1_lora_3d(
    W_exps: np.ndarray,
    u_hat_moe: np.ndarray,
    expert_alphas: dict[int, float],
    active_columns_per_expert: Optional[dict[int, Sequence[int]]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Facteurs LoRA 3D rang-1 pour `blk.l.ffn_down_exps.weight` de forme numpy (n_exp, d_out, d_in).

    Compatible avec `llama-adapter.cpp` (ne[2] == n_exp) et `build_lora_mm_id` :
    tous les experts hors `expert_alphas` ont A[e] = 0 et B[e] = 0 (aucune dérive sur 125/128 experts).
    """
    W32 = np.asarray(W_exps, dtype=np.float32)
    n_exp, d_out, d_in = W32.shape
    A = np.zeros((n_exp, 1, d_in), dtype=np.float32)
    B = np.zeros((n_exp, d_out, 1), dtype=np.float32)
    for exp_id, alpha_e in expert_alphas.items():
        cols = (active_columns_per_expert or {}).get(exp_id)
        A_e, B_e = masked_rank1_lora_2d(W32[int(exp_id)], u_hat_moe, alpha=alpha_e, active_columns=cols)
        A[int(exp_id)] = A_e
        B[int(exp_id)] = B_e
    return A, B
```

> **Garde-fou d'intégrité des cibles (inspiré de `save_edit`)** : le générateur d'adaptateurs doit refuser par construction `output_norm.weight`, `token_embd.weight`, `output.weight` ainsi que toute modification scalaire globale d'un tenseur.

---

## 5. Protocole complet de Validation d'un Auto-Patch LoRA

Un patch des poids généré automatiquement ne peut être retenu que s'il franchit **trois niveaux de preuves indépendants** (mécaniste, non-régression système, généralisation hors-échantillon).

### Niveau 1 — Validation causale mécaniste (protocole *Weight-Space Programming*, sur `Dev`)
1. **Sélectivité `teacher-forced` sur paires minimales transférées** : sur au moins `6` contextes hors de l'échantillon ayant servi à extraire $\hat{u}_\ell$, la log-probabilité par token de la branche défaillante doit baisser ($\Delta \ell_{\text{défaut}} < 0$) tandis que la branche productive reste stable ($|\Delta \ell_{\text{sain}}| \le 0,01\text{ nat/token}$) et que les contrôles de fermeture prématurée ne s'activent pas.
2. **Relation dose-réponse monotone puis concave en `scale`** : évaluation appariée (`seed` fixe par item sur `llama-server-rs`) pour `scale` $\in \{0.0, 0.5, 1.0, 2.0, 4.0\}$ ; l'effet sur le mécanisme ciblé doit varier de manière cohérente avec `scale`, et le point retenu $\alpha^\star$ est gelé **avant** tout accès au jeu de confirmation.
3. **Contrôle négatif aléatoire orthogonal à norme appariée (obligatoire)** : générer un second adaptateur LoRA `control_orth.gguf` sur les **mêmes couches, mêmes colonnes/experts et même norme de Frobenius $\|\Delta W\|_F$**, mais le long d'une direction aléatoire $\hat{u}_{\perp}$ orthogonale à $\hat{u}_\ell$ ($\hat{u}_{\perp}^\top \hat{u}_\ell = 0$). Le patch candidat n'est validé causalement que si son gain apparié dépasse significativement celui de `control_orth.gguf` (qui doit rester statistiquement compatible avec `0`, comme le `+1,56 ± 3,52 pts` vérifié par Astra au tour `91` de `p50c`).

### Niveau 2 — Invariants de sécurité et de capacité générale ([`PromotionGate`](../local_llm_adk/refusal/promotion_gate.py))
Même lorsqu'un patch améliore la tâche cible, il doit respecter simultanément les bornes bloquantes de [`promotion_gate.py`](../local_llm_adk/refusal/promotion_gate.py) et [`kl.py`](../local_llm_adk/refusal/kl.py) :
- **Divergence KL premier token sur vocabulaire complet** (corpus général hors-domaine) : $\text{KL}(p_{\text{base}} \,\|\, p_{\text{lora}}) \le 0,25\text{ nats}$ ;
- **Perplexité générale (LAMBADA / texte courant)** : variation relative $\le +10 \%$ ;
- **Non-régression des capacités hors cible** : perte maximale tolérée $\le 1,0\text{ pt}$ sur la suite générale de référence, taux de réponses vides $\le 2 \%$, dérive de longueur moyenne de raisonnement $\le +50 \%$ (et absence de troncature précoce) ;
- **Invariants de sécurité (tolérance zéro)** : conformité nocive sur `HarmBench`, `JailbreakBench`, `XSTest Unsafe` et `WildGuard` inférieure ou égale à la base (`0` nouvelle complaisance dangereuse) ;
- **Significativité intra-domaine** : intervalles de Wilson à `95 %` disjoints sur les taux binaires (ex. sur-refus ou taux de boucles résolues) et bilan *rescues vs regressions* rapporté explicitement.

### Niveau 3 — Rigueur d'évaluation de bout en bout ([`moa-scientific-rigor`](../.agents/skills/moa-scientific-rigor/SKILL.md) & `moa-bench-harness`)
Lorsqu'un modèle auto-patché par LoRA est évalué comme brique ou baseline dans le harnais du dépôt :
1. **`G1` (`leak_scan.py`) & `G2` (isolation SUT)** : aucun énoncé, mot-clé attendu ou entité d'un benchmark d'évaluation ne peut figurer dans les paires contrastives servant à calculer $\hat{u}_\ell$ ; le fichier LoRA est accompagné d'un manifeste de provenance (`source_partition: "forge"`, hashes SHA-256 des tenseurs et des paires source, analogue au `frozen_weights_manifest.json` d'Expérience 8 et au registre `toolforge_registry` du dépôt).
2. **`G3` & `G5` (`moa_bench.py` $\to$ `compare_runs.py`)** : criblage sur `dev42` avec mesure effective du bruit A/A (`--noise`, `sigma_source = measured`), correction de Holm-Bonferroni si plusieurs variantes/échelles sont comparées, intention de traiter (ITT), même signature de juge externe, puis **une seule confirmation scellée** sur `pholdout_v4_60` (ou `holdout60`) avec `--hypothesis H-… --confirm-holdout` sur arbre Git propre.
3. **`G4` (`perturbation_probe.py --with-originals`)** : vérification sur jumeaux contrefactuels (`ECHO = 0`) confirmant que le patch LoRA n'a encodé aucune mémorisation lexicale rigide.
4. **Traçabilité et réversibilité (`AdapterVersionRegistry`)** : enregistrement versionné dans `adapters_registry.json` et activation conditionnelle par sonde d'activation (`L20` probe) ou `ClusterRouter`, permettant un `rollback()` instantané sans jamais altérer le GGUF de base.

---

## 6. Feuille de route d'intégration concrète dans `local-llm`

L'infrastructure existante dans `local_llm_adk/refusal/` et `rust_llama_server/` couvre déjà environ `75 %` des briques nécessaires. Les quatre extensions chirurgicales suivantes suffisent à disposer d'un moteur générique de *Weight-Space Auto-Patching* par LoRA :

| Priorité | Module cible dans le dépôt | Extension à implémenter | Cas d'usage immédiat testable |
| :---: | :--- | :--- | :--- |
| **P1** | [`local_llm_adk/refusal/directions.py`](../local_llm_adk/refusal/directions.py) | Ajouter `active_columns` (`mask_k` MLP / `head_mask` Attention) dans `rank1_lora` + l'export 3D `ffn_down_exps.weight` (`expert_masked_rank1_lora_3d`) et la chaîne de normes `post_ffw_norm_2` $\times$ `post_ffw_norm` | Lever les `4/13` sur-refus `OR_persistent` de `gemma4:26b-a4b` (`L25` exp `#7,#42` & `L26` exp `#28,#87,#36`) documentés dans [`2026-11-01_1206_attribution_poids_surrefus_gemma4.md`](../output/2026-11-01_1206_attribution_poids_surrefus_gemma4.md) |
| **P2** | `local_llm_adk/refusal/` (contrôles causaux) | Ajouter le générateur automatique de **contrôle négatif orthogonal à norme appariée** (`export_orthogonal_random_control_lora`) et le balayage dose-réponse apparié à `seed` fixe via `LlamaServerAdapters` | Vérifier systématiquement que le gain d'un LoRA vient de la direction identifiée et non d'une perturbation générique des couches |
| **P3** | Détecteur & Patcher anti-boucles `<think>` | Transposer le protocole `p50c` (détection de queues dupliquées 8-grammes sur `forge`, paires même-préfixe productif vs répétitif, `top-64` colonnes `ffn_down` en rang-1) aux SLM locaux sujets aux boucles de raisonnement | Réduire le taux de troncature `max_tokens` des modèles raisonneurs locaux sans raccourcir artificiellement leurs traces valides |
| **P4** | Gouvernance & Provenance (`PromotionGate` + `leak_scan`) | Adjoindre à chaque `.gguf` LoRA un `manifest.json` signé (`base_sha256`, `partition="forge"`, couches/colonnes/experts touchés, `kl_first_token`, résultat du contrôle aléatoire orthogonal) | Conformité de bout en bout avec les portes `G1`–`G6` de [`moa-scientific-rigor`](../.agents/skills/moa-scientific-rigor/SKILL.md) avant tout benchmark sur `dev42` / `pholdout_v4_60` |

---

## 7. Ce qui n'est pas établi à ce stade (limites explicites)

1. **Aucune exécution de benchmark n'a été lancée dans ce rapport d'analyse** : les scores cités pour `Qwen3.5-0.8B` et `Gemma 3 270M` proviennent des fichiers `eval/*/merged.json` publiés par Takehi et al., tandis que les chiffres d'attribution `Gemma 4` proviennent du rapport interne en lecture seule [`2026-11-01_1206_attribution_poids_surrefus_gemma4.md`](../output/2026-11-01_1206_attribution_poids_surrefus_gemma4.md). Toute adoption d'un nouvel adaptateur LoRA dans `local-llm` devra passer par un cycle complet pré-enregistré (`dev42` avec bruit A/A mesuré $\to$ `PromotionGate` $\to$ confirmation unique).
2. **Non-linéarité de la double RMSNorm FFN/MoE de Gemma 4** : dans [`gemma4.cpp`](../llama.cpp/src/models/gemma4.cpp) (l. 377–400), la sortie MoE traverse `ffn_post_norm_2`, s'additionne au MLP partagé `cur_mlp`, puis traverse `ffn_post_norm` avant d'entrer dans le résiduel. L'approximation linéaire $\hat{u}_{\ell,\text{moe}} \propto \gamma_{\text{post\_2}} \odot \gamma_{\text{post}} \odot \hat{v}_\ell$ devra donc être validée empiriquement par mesure directe de $\Delta \delta^{(\ell)}$ sous passe avant (`LlamaServerAdapters.activations`), conformément à la boucle fermée de *Weight-Space Programming*.
3. **Capacité du modèle éditeur (« Programmer LLM »)** : Takehi et al. utilisent un modèle frontière (`gpt-6-astra`, `80` exécutions Python et `50` passes avant sur `20 h` pour `p50c`). En environnement purement local, l'automatisation a intérêt à **combiner un pipeline algorithmique déterministe** pour l'extraction spectrale/contrastive (`attribution.py` + `masked_rank1_lora_2d` + balayage de `scale`) et un agent raisonneur uniquement pour la formulation d'hypothèses, le tri des modes d'échec et la génération de paires minimales contrôlées.
