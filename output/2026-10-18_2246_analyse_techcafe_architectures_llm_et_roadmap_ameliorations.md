# Analyse du Corpus Tech Café (376 Transcriptions, 2023–2026) : Architectures LLM, Efficience d'Inférence & Roadmap d'Améliorations

**Date**: 2026-10-18 22:46
**Corpus analysé**: `/Users/julienmiquel/dev/podcasts/transcripts/techcafe/markdown/*.md` (`376` fichiers Markdown / `308` épisodes uniques, sept. 2023 – mars 2026)
**Cible d'application**: Pipeline locale `local_llm_adk` + `llama-server` sur Apple Silicon M4 Pro (48 Go de mémoire unifiée) & module d'incertitude `U-Space / U-Lens` (`uspace_v4`)

---

## 1. Synthèse Exécutive & Topologie des Techniques Identifiées

L'exploration intégrale des **376 transcriptions du podcast Tech Café** (`308` épisodes uniques de Guillaume Vendé et Guillaume Poggiaspalla entre septembre 2023 et mars 2026) met en évidence **12 techniques architecturales et d'inférence majeures** directement transposables pour démultiplier l'efficience de notre pipeline locale (`local_llm_adk` + `llama-server` sur Mac M4 Pro 48 Go).

Le constat physique central qui traverse l'ensemble du corpus — de l'épisode fondateur *LLamasté* (`2023-09-16`) jusqu'aux analyses de `Qwen3-Next` (`2025-09-20`), `GLM-5` et `Taalas` (`2026-02-27`) — est que **l'inférence locale d'un LLM autorégressif n'est presque jamais limitée par la puissance de calcul (ALU), mais par le mur de la bande passante mémoire (Von Neumann bottleneck)** : générer 1 token impose de lire la totalité des poids actifs et du KV-cache depuis la RAM unifiée.

Toutes les innovations architecturales recensées dans Tech Café convergent vers **quatre leviers physiques** :
1. **Réduire les octets de poids lus par token** : MoE ultra-sparse (`Qwen3-Next` à `3,7 %` de paramètres actifs), quantification `QAT` / `iMatrix` / `BitNet 1.58b`, ou adaptateurs `LoRA` permutables à chaud sur un modèle de base unique en RAM (*Apple Intelligence*).
2. **Réduire ou linéariser l'empreinte du KV-Cache** : Attention hybride `75 % Linéaire / 25 % Standard` (`Qwen3-Next`), `MLA` (*Multi-Head Latent Attention* de `DeepSeek V3/R1` et `GLM-5`), hybrides SSM-Transformer (`Mamba` / `Jamba` ratio `1:8`), et quantification du KV-cache.
3. **Amortir chaque lecture mémoire sur plusieurs tokens** : *Multi-Token Prediction* (`MTP`), *Speculative Decoding* (4 tokens vérifiés pour 1 seule lecture des poids), et *Diffusion Textuelle par Masquage* (`LLaDA`, `Mercury-Coder`).
4. **Allouer sélectivement le calcul test-time (System 2) et la mémoire épisodique** : déclenchement conditionnel du raisonnement `think` (`o1` / `DeepSeek-R1`), mémoire neurale pilotée par la **Surprise** (`Google Titans`), et vérification externe déterministe (`MCP` / simulateurs).

```mermaid
flowchart TB
    subgraph CORPUS["Corpus Tech Café (376 transcriptions / 308 épisodes, 2023-2026)"]
        T1["Qwen3-Next & GLM-5\nUltra-Sparse MoE (3.7% actif)\nAttention Hybride 75% Linéaire / 25% Std\nMulti-Token Prediction (MTP)"]
        T2["DeepSeek V3/R1 & MLA\nMulti-Head Latent Attention\nCompression KV Cache & GRPO\nDistillation de distributions"]
        T3["Google Titans\nMémoire neurale long-terme\nMise à jour pilotée par la Surprise\n(Gradient / Entropie U-Space)"]
        T4["LLaDA & Mercury-Coder\nDiffusion textuelle par masquage\nDébruitage global parallèle\n(700-1100 tok/s)"]
        T5["Inférence & Silicium\nSpeculative Decoding, GBNF,\nQAT / BitNet 1.58b, LoRA Hot-Swap,\nIn-Memory Compute (Groq/Taalas)"]
    end

    subgraph PIPELINE["Pipeline Actuelle : local_llm_adk + llama-server (M4 Pro 48 Go)"]
        P1["Axe 1 : Efficience Pragmatique (ROI Immédiat)\n1. Gating System 2 (think=false par défaut + escalade U-Space)\n2. KV Cache Quantifié (-ctk q8_0 -ctv q8_0 -fa) & Prefix Caching\n3. Speculative Decoding / MTP & Grammaires GBNF\n4. Migration MoE Ultra-Sparse Hybride (type Qwen3-Next)"]
        P2["Axe 2 : Frontière Intellectuelle (Ruptures de Paradigme)\n1. Mémoire Épisodique Titans pilotée par la Surprise U-Space\n2. Planificateur par Diffusion Textuelle (LLaDA) + Vérifieur AR\n3. Distillation de Vecteurs Logprobs (27B -> 4B)\n4. Transformer comme Machine Virtuelle à Trace d'Exécution"]
    end

    T1 --> P1
    T2 --> P1
    T5 --> P1
    T3 --> P2
    T4 --> P2
    T2 --> P2
```

![Diagramme technique Mermaid de la synthèse Tech Café](../output/2026-10-18_2246_analyse_techcafe_architectures_llm_et_roadmap_ameliorations_techcafe_llm_roadmap_mermaid.png)

![Infographie exécutive de la roadmap d'architectures LLM issue de Tech Café](../output/2026-10-18_2246_analyse_techcafe_architectures_llm_et_roadmap_ameliorations_techcafe_llm_roadmap_infographic.jpg)

---

## 2. Catalogue Exhaustif des 12 Techniques Architecturales Évoquées dans Tech Café

| # | Technique / Architecture | Épisode(s) Tech Café & Timestamps | Mécanisme Physique & Architectural | Application Directe à Notre Pipeline (`local_llm_adk`) |
|---|---|---|---|---|
| **T1** | **Ultra-Sparse MoE (`3,7 %` actif) + Attention Hybride (`75 %` Linéaire / `25 %` Standard) + Multi-Token Prediction (`MTP`)** | `2025-09-20_Qwen3_next..._gemini.md` (`[00:06:21–00:13:33]`)<br>`2026-02-27_Taalas..._gemini.md` (`[00:08:21–00:15:20]`, GLM-5) | `Qwen3-Next` (80B total, **3B actifs = 3,7 %**) égale un 235B pour 10 % du coût d'un 32B dense :<br>• **MoE granulaire** : petits experts très nombreux.<br>• **Attention Hybride 3:1** : 75 % d'attention linéaire $O(N)$ + 25 % d'attention quadratique exacte.<br>• **MTP** : prédit plusieurs tokens d'un coup (accélère l'inférence et force la planification à moyen terme). | Remplacer ou compléter `Qwen3.5-27B` dense (qui lit 100 % de ses 27B paramètres à chaque token) par un MoE ultra-sparse hybride (`Qwen3-30B-A3B` / `Qwen3-Next`) : vitesse d'un 3B (`> 90 tok/s` sur M4 Pro) avec la capacité d'un grand modèle. |
| **T2** | **Multi-Head Latent Attention (`MLA`) & Compression du KV-Cache** | `2026-02-27_Taalas..._gemini.md` (`[00:11:38–00:11:55]`)<br>`2025-01-25_Les_secrets_de_Deepseek.md` (`[00:13:50]`) | Compresse les matrices Clé-Valeur (KV) dans un vecteur latent de bas rang (`DeepSeek-V2/V3/R1`, `GLM-5`), réduisant de `70–85 %` l'empreinte RAM du contexte long et la bande passante mémoire par token généré. | Dans `llama-server`, activer systématiquement FlashAttention (`-fa`) + la quantification du KV-cache (`--cache-type-k q8_0 --cache-type-v q8_0` ou `q4_0`) + le partage de slots (`--cache-reuse`). |
| **T3** | **Allocation Sélective du Test-Time Compute (`System 2` / `o1` / `DeepSeek-R1` GRPO)** | `2024-09-17_o1_et_autres_sorties_historiques.md` (`[00:08:01–00:13:52]`)<br>`2025-02-04_DeepSeek___la_baleine_dans_la_mare.md` (`[00:19:24–00:31:30]`)<br>`2025-03-25_Nvidia_et_les_usines_à_tokens.md` (`[00:33:18–00:34:15]`) | Le podcast souligne deux lois empiriques cruciales :<br>1. `System 2` (`think`) apporte `+24` à `+34 pts` en **Maths / Code / Logique** (`GPQA`, `MATH`), mais **0 gain sur le style/rédaction**.<br>2. **« Quand tu ne sais pas la date de la mort de Napoléon, tu as beau réfléchir une heure, tu ne la sais toujours pas »** : réfléchir sur un trou de connaissance factuel pur gaspille 10× les tokens sans améliorer le score. | **Constat déjà vérifié sur notre pipeline !** Notre `U-Space` distingue déjà l'**aléatorique / épistémique factuel** (où il faut appeler `web_fetch` / `python_exec`, pas `think=true`) du **raisonnement déductif** (où il faut `think=true`). Mettre `think=false` par défaut et n'activer `think=true` que par routage/escalade ciblée. |
| **T4** | **Mémoire Neurale Long-Terme Pilotée par la « Surprise » (`Google Titans`)** | `2025-01-25_Les_secrets_de_Deepseek.md` (`[00:14:15–00:21:15]`) | Les Transformers ont une « mémoire de poisson rouge » hors de leur fenêtre de contexte coûteuse. `Titans` ajoute un module de mémoire à long terme mis à jour à l'inférence **uniquement en fonction de la surprise** (fort gradient / forte entropie ou NLL), tout en oubliant progressivement le prévisible. | **Synergie directe avec `U-Space` (`local_llm_adk/uncertainty/uspace.py`)** : nous calculons déjà la surprise exacte token par token (`NLL`, entropie de Shannon $H$, marge) ! Utiliser ce signal de surprise `U-Space` pour compresser le contexte multi-tours et ne mémoriser que les segments à haute surprise. |
| **T5** | **Diffusion Textuelle par Masquage (`LLaDA` & `Mercury-Coder`)** | `2025-03-15_Le_chat_qui_a_du_flow.md` (`[00:09:11–00:13:12]`) | Au lieu de générer de gauche à droite (où le 4e mot ignore où sera le 400e), `LLaDA` et `Mercury-Coder` (`700–1100 tok/s`) partent d'un bloc masqué et débruissent **tous les tokens en parallèle** en quelques passes : cohérence bidirectionnelle globale, inversion de raisonnement native et gain de vitesse 10×. | Utiliser un modèle de diffusion textuelle (ou un drafter parallèle) comme **Architecte / Squelette global** (`Plan` + structure de code), puis affiner localement les zones à haute incertitude avec le modèle autorégressif. |
| **T6** | **Décodage Spéculatif (*Speculative Decoding*) & Amortissement Bande Passante** | `2023-09-16_Tuto_IA___LLamasté__ChatGPT_sur_ton_PC.md` (`[00:20:02–00:24:13]`, `[01:38:40]`)<br>`2025-09-20_Qwen3_next..._gemini.md` (`[00:10:00–00:10:37]`) | Sur CPU/GPU unifié, vérifier 4 tokens brouillons en parallèle coûte **1 seule lecture des 17 Go de poids en RAM** au lieu de 4 lectures séquentielles, doublant ou triplant la vitesse de décodage sans aucune perte mathématique de qualité. | Activer le décodage spéculatif natif dans `llama-server` (`--model-draft` avec `Qwen3.5-0.8B` ou `n-gram` cache lookup `--lookup-ngram-min`) pour le serveur `27B` sur le port `8091`. |
| **T7** | **Échantillonnage Contraint par Grammaire (`GBNF` / Regex Sampler)** | `2023-09-16_Tuto_IA___LLamasté__ChatGPT_sur_ton_PC.md` (`[00:22:47–00:23:12]`) | Forcer les probabilités des tokens invalides à zéro directement dans le *sampler* de `llama.cpp` selon une grammaire formelle (JSON Schema, Regex, AST Python) garantit 100 % de validité syntaxique pour `< 5 %` de surcoût. | Remplacer le parsing regex tolérant des appels d'outils `[TOOL: python_exec(...)]` et des sorties structurées dans `uspace_v4` par une contrainte de grammaire GBNF / `json_schema` native dans `llama-server`. |
| **T8** | **Distillation de Distributions de Probabilités Complètes (Logprob Vectors)** | `2025-02-04_DeepSeek___la_baleine_dans_la_mare.md` (`[00:30:49–00:31:30]`) | La vraie distillation ne consiste pas à entraîner un petit modèle sur le texte final d'un grand modèle, mais sur **son vecteur complet de probabilités (`top_logprobs`) à chaque token**, ce qui transfère « toute la richesse de ce qui a failli être choisi ». | Nous extrayons déjà `top_logprobs=10` sur `Qwen3.5-27B` via `U-Space` ! Enregistrer ces distributions complètes dans nos traces pour distiller/calibrer le routeur local ou un adaptateur LoRA sur le `4B`. |
| **T9** | **Hybrides SSM / Mamba + Transformer (`Mamba` S6, `Jamba` 1:8, `Griffin`)** | `2024-01-19_Supplément___Le_serpent_fait_ssss___.md` (`[00:32:23–00:40:08]`)<br>`2024-04-16_Hatsune_Miku...md` (`[00:24:52–00:30:00]`)<br>`2024-06-21_Showrunner...md` (`[00:33:47–00:39:15]`) | `Mamba` offre une inférence $O(1)$ en mémoire par token (pas de KV-cache qui grossit), mais a une mémoire « floue » pour la copie exacte (*problème de l'annuaire*). L'hybride `Jamba` (1 couche Transformer toutes les 8 couches Mamba + MoE) combine mémoire exacte et contexte géant en basse RAM. | Pour les pipelines à très long contexte (ex: transcription/synthèse d'épisodes entiers de podcasts de 2h dans `/Users/julienmiquel/dev/podcasts`), utiliser un modèle hybride SSM-Attention pour éviter l'explosion du KV-cache. |
| **T10** | **Adaptateurs LoRA Compressés Permutables à Chaud (*Apple Intelligence*)** | `2024-06-14_Computex_2024.md` (`[00:38:30–00:41:40]`)<br>`2024-02-16_Tuto_IA...md` (`[01:08:42]`) | Au lieu de charger plusieurs modèles spécialisés en RAM, garder **1 seul modèle de base figé** en mémoire unifiée et permuter dynamiquement de minuscules adaptateurs `LoRA` (quelques dizaines de Mo) par tâche. | Utiliser le support multi-LoRA par requête de `llama-server` (`--lora-init-without-apply` + champ `lora` par requête API) sur un socle unique au lieu de multiplier les démons lourds. |
| **T11** | **Quantification `QAT` (Quantization-Aware Training), `iMatrix` & `BitNet 1.58-bit`** | `2023-10-27_Supplément...md` (`[00:43:38]`, BitNet)<br>`2024-02-16_Tuto_IA...md` (`[00:42:22]`, GGUF K-quants)<br>`2025-09-20_Qwen3_next..._gemini.md` (`[00:05:10]`, QAT) | La quantification post-entraînement (`PTQ`) dégrade les petits modèles sous 4 bits, tandis que le `QAT` (entraînement conscient de la quantification) et `iMatrix` préservent la perplexité à 3–4 bits, réduisant de `25–35 %` le volume mémoire lu par token. | Privilégier systématiquement les checkpoints `QAT` / `IQ4_XS` avec matrice d'importance (`iMatrix`) calibrée sur nos domaines (code/français/math) pour gagner `+20 %` de `tok/s` sur M4 Pro à qualité constante. |
| **T12** | **Le Transformer comme Machine Virtuelle à Trace d'Exécution & Vérifieurs Déterministes (`Will Wonder` / `MCP`)** | `2025-01-17_Vidéos_de_minions_gores.md` (`[00:16:25–00:16:55]`)<br>`2026-03-13_Les_fourmidables_modèles..._gemini.md` (`[00:07:33–00:09:35]`)<br>`2024-12-03_Revival...md` (`[00:48:10]`, MCP) | Un Transformer autorégressif est une **machine virtuelle dans l'espace du prompt** : le contexte sert de RAM et la chaîne de pensée est la trace d'exécution. Coupler cette VM à un simulateur déterministe en amont (« super-prompt » vérifié) élimine les hallucinations physiques/logiques. | Formaliser la passe de remédiation de `uspace_v4` comme une **exécution de sous-routine vérifiée** où seules les variables d'état incertaines sont recalculées par l'outil puis réinjectées dans le registre de contexte. |

---

## 3. Liste Structurée des Améliorations à Tester (Hypothèses Falsifiables pour `moa_bench.py`)

Conformément au protocole scientifique du dépôt (`moa-scientific-rigor`, séparation stricte `dev200` / `holdout200`, `leak_scan.py`, `perturbation_probe.py`), voici la liste opérationnelle des **10 améliorations concrètes** à tester sur notre pipeline :

### Bloc A — Optimisations du Moteur d'Inférence (`llama-server` sur M4 Pro 48 Go)
* **`IMP-01` — Décodage Spéculatif Hybride (`N-gram Lookup` + `Draft Model 0.8B`)** :
  * *Implémentation* : Configurer le serveur `27B` (port `8091`) avec `--lookup-ngram-min 3 --draft-max 8` (zéro VRAM supplémentaire, idéal pour le code et le JSON/refactoring) ou `--model-draft Qwen3.5-0.8B-Q4_K_M.gguf`.
  * *Hypothèse (`H-TC-01`)* : Réduction de la latence médiane du `27B` de **-30 % à -45 %** sur `dev50` (notamment en génération de code et remédiation) avec une dérive de qualité strictement nulle ($\Delta Q = 0{,}0$ pt, car le décodage spéculatif est mathématiquement sans perte).
* **`IMP-02` — Compression Latente du KV-Cache (`-fa -ctk q8_0 -ctv q8_0` + Slot Prefix Caching)** :
  * *Implémentation* : Inspiré de `MLA` (`DeepSeek V3` / `GLM-5`), activer `-fa --cache-type-k q8_0 --cache-type-v q8_0 --cache-reuse 256` dans `ensure_servers.py` et figer le préfixe système entre la passe 1 et la passe 2 de `uspace_v4` pour que `llama-server` réutilise 100 % du KV-cache du prompt initial lors de la remédiation.
  * *Hypothèse (`H-TC-02`)* : Temps de *prefill* (Time-To-First-Token) de la passe 2 réduit de **-70 %** et économie de **3,5 Go de RAM unifiée** sous contexte `16k–32k`.
* **`IMP-03` — Grammaires GBNF Natives dans le Sampler pour les Appels d'Outils (`uspace_v4`)** :
  * *Implémentation* : Lorsque l'entropie `U-Space` déclenche un besoin d'outil dans `uspace_v4`, contraindre l'appel de planification d'outil par une grammaire GBNF stricte (`python_exec` / `web_fetch` / `calc`) directement dans le sampler de `llama-server`.
  * *Hypothèse (`H-TC-03`)* : Taux d'erreur de syntaxe d'outil ramené à **0 %**, suppression des tokens de bavardage autour de l'appel d'outil (**-60 % de tokens** sur l'étape de décision d'outil).

### Bloc B — Architecture Cognitive & Routage Test-Time Compute (`local_llm_adk`)
* **`IMP-04` — Gating Sélectif du `System 2` (`think`) par Typologie Cognitive (Loi « Date de Napoléon »)** :
  * *Implémentation* : Appliquer directement l'enseignement de l'épisode `2024-09-17` (*o1*) et `2025-02-04` (*DeepSeek*) : désactiver `think` par défaut (`chat_template_kwargs={"enable_thinking": False}`) sur toutes les requêtes factuelles, stylistiques ou créatives, et n'activer `enable_thinking: True` **que** lorsque le prompt relève d'une déduction formelle (Math/Logique/Algorithmique) **et** que l'incertitude `U-Space` est de type *logique/déductive* (haute entropie sur les connecteurs/étapes de calcul) et non *factuelle* (où l'outil `web_fetch` remplace avantageusement 1 500 tokens de réflexion stérile).
  * *Hypothèse (`H-TC-04`)* : Division par **2,5× à 3×** de la latence globale par rapport à un modèle `thinking` permanent, tout en conservant **100 % des gains** sur `math` et `reasoning`.
* **`IMP-05` — Migration du Modèle Lourd vers un MoE Ultra-Sparse à Attention Hybride (`Qwen3-30B-A3B` / `Qwen3-Next`)** :
  * *Implémentation* : Tester dans le harnais un checkpoint GGUF d'architecture MoE ultra-sparse (`30B total / 3B actifs`, ~16 Go en Q4_K_M, tenant aisément dans les 48 Go du M4 Pro aux côtés du `4B`).
  * *Hypothèse (`H-TC-05`)* : Débit de génération multiplié par **3× à 4×** (`~85–110 tok/s` contre `~22–28 tok/s` pour le `27B` dense) pour une qualité supérieure ou égale ($\Delta Q \ge 0$) sur `dev200`.
* **`IMP-06` — Chirurgie Localisée par Masquage / Infilling (inspirée de `LLaDA`) au lieu d'une Régénération Complète** :
  * *Implémentation* : En passe 2 de `uspace_v4`, lorsque seuls 1 ou 2 spans du brouillon 4B ont une incertitude `U-Space` élevée ($U > \tau$), ne pas régénérer les 400 tokens de la réponse : masquer uniquement les spans incertains (`[MASK_SPAN_1]`) en conservant à gauche et à droite les paragraphes validés ($U < 0{,}15$), et demander au `27B` de ne générer **que** les remplacements des spans masqués.
  * *Hypothèse (`H-TC-06`)* : Réduction de **-65 % des tokens générés par le 27B** en passe 2 et élimination totale du risque de régression sur les parties déjà correctes du brouillon 4B.

### Bloc C — Architectures de Rupture & Apprentissage Local
* **`IMP-07` — Mémoire Épisodique « Titans » Pilotée par la Surprise `U-Space`** :
  * *Implémentation* : Créer un gestionnaire de mémoire de session/contexte (`SurpriseEpisodicMemory`) qui filtre les longs historiques ou documents en ne conservant dans le KV-cache actif que les propositions où le modèle a éprouvé une **forte surprise** ($\text{NLL}_t > \mu + 1{,}5\sigma$ mesurée via `uspace.py`), résumant agressivement les passages à faible surprise.
* **`IMP-08` — Distillation de Distributions Logprobs (`27B -> 4B`) sur Traces Locales** :
  * *Implémentation* : Exploiter les vecteurs `top_logprobs=10` déjà capturés lors des escalades vers le `27B` pour entraîner (via MLX LoRA sur Mac M4 Pro) un adaptateur léger sur le `4B` par minimisation de la divergence KL ($D_{\text{KL}}(P_{27B} \parallel P_{4B})$) — transférant la distribution de probabilité complète comme décrit dans l'épisode `2025-02-04`.
* **`IMP-09` — Brouillon par Diffusion Textuelle Parallèle (`LLaDA-8B`) + Vérifieur Autorégressif `U-Space`** :
  * *Implémentation* : Utiliser un modèle de diffusion textuelle masquée (`LLaDA-8B-Instruct`) pour produire en `~5` étapes parallèles le plan global bidirectionnel de la réponse, puis utiliser la sonde `U-Space` d'un modèle autorégressif pour vérifier/corriger localement les détails précis.
* **`IMP-10` — Optimisation de la Pipeline de Transcription Podcast (`/Users/julienmiquel/dev/podcasts`)** :
  * *Implémentation* : Pour la post-correction, le résumé et le chapitrage des longues transcriptions Whisper/Pyannote (`8 000+` lignes par épisode), remplacer les appels LLM classiques à fenêtre glissante par un modèle à **Attention Hybride Linéaire/MLA** + **Compression de contexte pilotée par la surprise `U-Space`** (qui détecte automatiquement les changements de sujet et les noms propres techniques mal transcrits comme *« Dipsy »* $\to$ *DeepSeek*, *« Cérébrasse »* $\to$ *Cerebras*, *« Couenne »* $\to$ *Qwen* grâce aux pics de NLL sur ces tokens !).

---

## 4. Axe de Priorisation 1 : Les Features les Plus Prometteuses (ROI Pragmatique & Efficience Immédiate)

Ce premier classement ordonne les améliorations selon leur **rendement pragmatique immédiat** ($\text{Gain Qualité} \times \text{Gain Latence} / \text{Effort d'implémentation}$) sur notre matériel actuel (Mac M4 Pro 48 Go) :

| Rang | Feature | Gain Attendu (Vitesse / Qualité) | Effort | Pourquoi c'est la priorité pragmatique |
|---|---|---|---|---|
| **🥇 #1** | **Remplacement / Complément du `27B` Dense par un MoE Ultra-Sparse Hybride (`Qwen3-30B-A3B` / `Qwen3-Next`)** (`IMP-05`) | **3× à 4× plus rapide** (`~90 tok/s` vs `25 tok/s`) à qualité $\ge$ 27B dense | Faible (1 fichier GGUF + flag `ensure_servers.py`) | S'attaque directement à la physique du M4 Pro : lire `3B` de paramètres actifs en RAM par token au lieu de `27B` élimine 88 % du goulot de bande passante mémoire lors des escalades. |
| **🥈 #2** | **Chirurgie Localisée par Span-Infilling (`IMP-06`) + Réutilisation du Préfixe KV-Cache (`IMP-02`) dans `uspace_v4`** | **-65 % de tokens 27B** en passe 2 & **-70 % de TTFT** | Faible à Moyen (~80 lignes dans `uspace_arch.py`) | Aujourd'hui, quand `uspace_v4` escalade vers le 27B, le 27B régénère toute la réponse. Ne régénérer que les spans où $U > \tau$ tout en partageant le KV-cache quantifié (`-fa -ctk q8_0 -ctv q8_0`) divise par 3 le coût d'une escalade. |
| **🥉 #3** | **Gating Sélectif du `System 2` (`think`) selon la Loi « Date de Napoléon » (`IMP-04`)** | **2,5× plus rapide**, zéro gaspillage de tokens de réflexion sur les trous factuels | Faible (~40 lignes dans `uspace_arch.py`) | Exploite la distinction fondamentale relevée dans Tech Café : `think=true` uniquement sur incertitude *déductive* (math/code/logique), jamais sur incertitude *factuelle* (où `web_fetch` résout en 1 appel ce que 2 000 tokens de réflexion ne résoudront jamais) ni sur les tâches de style. |
| **#4** | **Décodage Spéculatif (`N-gram Lookup` + `Draft 0.8B`) sur `llama-server`** (`IMP-01`) | **+35 % à +50 % `tok/s`** sur code/JSON, **0 perte de qualité** | Très faible (flags CLI `llama-server`) | Amortit gratuitement chaque lecture des poids en RAM sur plusieurs tokens vérifiés en parallèle par le GPU Metal du M4 Pro. |
| **#5** | **Grammaires GBNF dans le Sampler pour les Appels d'Outils** (`IMP-03`) | **100 % de fiabilité d'appel d'outil**, **-60 % de tokens** de décision | Faible (schéma GBNF dans `client.py`) | Élimine toute erreur de formatage `[TOOL: ...]` et accélère la prise de décision de l'agent. |

---

## 5. Axe de Priorisation 2 : Les Features les Plus Intéressantes Intellectuellement (Ruptures de Paradigme)

Ce second classement ordonne les pistes selon leur **profondeur conceptuelle, leur originalité scientifique et leur potentiel de publication / percée architecturale** :

### 🧠 #1. La Mémoire Épisodique « Titans » Pilotée par la Surprise `U-Space` (`IMP-07`)
* **Pourquoi c'est fascinant intellectuellement** : Dans l'épisode du `2025-01-25` (*Les secrets de DeepSeek*), Guillaume Poggiaspalla analyse l'architecture **Titans** de Google, qui résout l'amnésie des Transformers en imitant la mémoire humaine : nous oublions 99 % des événements routiniers mais gravons instantanément en mémoire à long terme ce qui provoque une **surprise** (écart par rapport aux attentes).
* **Le pont inédit avec nos travaux** : Dans une architecture Transformer standard, mesurer la « surprise » pendant l'inférence semblait nécessiter un calcul de gradient coûteux (*Test-Time Training*). Or, notre sonde **`U-Space` (`local_llm_adk/uncertainty/uspace.py`)** extrait déjà sans aucun surcoût la surprise théorique de l'information exacte ($\text{NLL}_t = -\ln p(y_t \mid y_{<t})$ et l'entropie de Shannon $H_t$) à chaque token !
* **Ce que cela permet de construire** : Un **compresseur cognitif de contexte** (et un correcteur de transcriptions de podcasts) où la probabilité de rétention d'un fait en mémoire à long terme est directement proportionnelle à son intégrale de surprise `U-Space`.

### 🌊 #2. L'Hybridation Diffusion Textuelle Bidirectionnelle (`LLaDA`) + Vérification Autorégressive Locale (`IMP-06` / `IMP-09`)
* **Pourquoi c'est fascinant intellectuellement** : Comme l'explique brillamment l'épisode du `2025-03-15` (*Le chat qui a du flow*), la génération autorégressive gauche-droite souffre d'une cécité téléologique fondamentale : *« quand le modèle écrit son quatrième mot, il n'a aucune idée de où sera le 400e »*. À l'inverse, la diffusion par masquage (`LLaDA`, `Mercury-Coder`) sculpte l'ensemble de la réponse simultanément comme une image qui devient nette, garantissant une cohérence globale bidirectionnelle mais manquant parfois de précision chirurgicale sur un calcul local.
* **Le pont inédit avec nos travaux** : Combiner la **topologie globale bidirectionnelle** (un brouillon qui « voit la fin dès le début » ou un masquage bidirectionnel de spans incertains) avec la **vérification locale dirigée par `U-Space` et outils déterministes** réconcilie les deux grands paradigmes de l'IA générative (Diffusion et Autorégression).

### 🔬 #3. La Distillation Fonctionnelle par Vecteurs de Probabilités Complets ($D_{\text{KL}}$ sur `top_logprobs` `27B -> 4B`) (`IMP-08`)
* **Pourquoi c'est fascinant intellectuellement** : L'épisode du `2025-02-04` (*DeepSeek : la baleine dans la mare*) met en lumière pourquoi la distillation classique par texte échantillonné est pauvre : *« dans une vraie distillation, tu n'entraînes pas l'élève sur le mot choisi par le maître, mais sur tout le vecteur de probabilités — y compris tous les mots qui ont failli être choisis »*.
* **Le pont inédit avec nos travaux** : Puisque notre architecture `uspace_v4` collecte déjà les distributions `top_logprobs` du `4B` et du `27B` sur les mêmes prompts, chaque exécution de la pipeline génère naturellement des paires $(P_{4B}, P_{27B})$ exactement là où le `4B` s'est trompé ou a douté ($U_{4B}$ élevé). Cela ouvre la voie à une **boucle d'auto-distillation continue locale** où le `4B` apprend la géométrie d'incertitude du `27B` sur ses propres faiblesses.

### 💻 #4. Le Transformer comme Machine Virtuelle à Trace d'Exécution Vérifiée (`IMP-12`)
* **Pourquoi c'est fascinant intellectuellement** : L'épisode du `2025-01-17` formule une intuition profonde d'informatique théorique : un LLM avec chaîne de pensée n'est plus un simple prédicteur statistique, c'est un **interpréteur de machine virtuelle dont la fenêtre de contexte est la RAM**, où chaque token généré modifie les registres d'état jusqu'à l'instruction d'arrêt. En y greffant `U-Space` comme **signal d'interruption matériel (Hardware Interrupt / Page Fault)** dès que l'entropie dépasse un seuil critique pour déléguer le calcul à un coprocesseur déterministe (`python_exec`, `calc`, `web_fetch`) avant de reprendre l'exécution, `uspace_v4` devient formellement un **processeur hybride neuro-symbolique à interruption d'incertitude**.
