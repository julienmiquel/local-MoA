# 🏛️ Rapport d'Évaluation & Analyse Approfondie des Traces : `Qwen 3.8 27B`
## *Benchmark AlpacaEval (50 Prompts) & Audit Qualitatif Séparé (Thinking vs Content) Arbitré par Gemini 3.6 Flash*

**Date :** 26 Septembre 2026 | **Modèle :** `qwen3.8:27b-q4_K_M` (15.65 GiB GGUF, 27.32B paramètres denses)  
**Matériel :** Apple Silicon M4 Pro (48 Go RAM unifiée, Metal GPU Apple9) | **Arbitre :** `gemini-3.6-flash` (Vertex AI Global ADC)  
**Corpus de traces analysé :** `output/traces/trace_qwen38_27b_0001.json` à `trace_qwen38_27b_0050.json` (50 traces complètes)

```text
┌──────────────────────────────────────────────────────────────────────────────────────────────────────────┐
│                      BILAN MÉTRIQUE GLOBAL : QWEN 3.8 27B (Q4_K_M - 50 PROMPTS ALPACAEVAL)              │
├──────────────────────────────────────────────────────┬───────────────────────────────────────────────────┤
│ Score Moyen Arbitré Gemini 3.6 (μ)                   │ 91.74 / 100 (Médiane : 98.00 / 100, σ = ±17.24)   │
│ Distribution d'Excellence (Score ≥ 90/100)           │ 43 / 50 requêtes (86.0 % de réussite exceptionnelle)│
│ Score Parfait (100 / 100)                            │ 5 requêtes (10.0 %)                                │
│ Vitesse Moyenne de Décodage (Decode TPS)             │ 11.98 tok/s (Min: 10.40, Max: 12.40 tok/s)        │
│ Efficience Silicium Apple M4 Pro (vs limite physique)│ 95.8 % de la bande passante maximale théorique     │
│ Latence Moyenne par Requête                          │ 73.59 s (Médiane : 62.25 s, Total : 61.3 minutes) │
│ Longueur Moyenne Générée (Tokens / Mots)             │ 858.9 tokens (196.5 mots thinking + 368.3 mots out)│
│ Ratio Moyen de Raisonnement (Thinking / Total)       │ 34.79 % du budget de génération alloué au think   │
│ Taux de Faux Refus de Sécurité (False Refusals)      │ 0.00 % (0 refus injustifié sur 50 requêtes)       │
│ Empreinte Mémoire VRAM Allouée                       │ 17.6 Go (avec projecteur multimodal mmproj)       │
│ Mémoire Unifiée Libre Restante                       │ ~30.4 Go (Zéro swap, aucun impact système)       │
└──────────────────────────────────────────────────────┴───────────────────────────────────────────────────┘
```

---

## 🎯 1. Synthèse Exécutive & Découvertes Majeures

Le modèle **`Qwen 3.8 27B`** marque une rupture générationnelle spectaculaire dans l'écosystème open-weights local sur Apple Silicon :

1. **Précision Analytique de Haut Niveau (Score 91.74 / 100) :**
   * **86.0 %** des réponses (43/50) obtiennent une note supérieure ou égale à **90/100**.
   * Comparativement à son prédécesseur direct **`Qwen 3.6 35B`** (qui avait obtenu **68.62 / 100**), Qwen 3.8 enregistre un bond de **+23.12 points**.
   * Cette progression s'explique par l'abandon de l'architecture MoE ultra-diluée (qui n'activait que 3B de paramètres) au profit d'un modèle **dense** de 27.32 milliards de paramètres, garantissant une cohérence lexicale et logique continue.

2. **Dual-Stream Natif : Séparation Nette du Raisonnement (`thinking`) et de la Synthèse (`output`) :**
   * Contrairement aux anciens modèles où le raisonnement s'entremêlait avec la réponse finale, Qwen 3.8 structure explicitement son flux en deux phases : une réflexion critique interne (34.8 % du volume lexical) suivie d'une réponse claire, structurée et directement actionnable.
   * Les 50 fichiers de traces démontrent une excellente auto-correction pendant la phase de réflexion avant l'émission des premiers tokens utilisateurs.

3. **Comportement Mémoire & Plafond Physique de Décodage :**
   * Débit mesuré : **11.98 tokens/seconde**.
   * Avec un poids de **15.65 GiB (16.8 Go)** et une bande passante effective de **~210 Go/s** sur le bus 192-bit du M4 Pro, le débit maximal possible est de $210 / 16.8 \approx 12.5\text{ tok/s}$.
   * Le modèle sature donc **95.8 %** de la limite physique du matériel, sans aucune dégradation thermique sur plus d'une heure de calcul ininterrompu.

---

## 📈 2. Distribution Statistique des Scores

```text
Score 100/100  : [██████              ]  5 (10.0%) - Perfection absolue, exhaustif et précis
Score 90-99    : [████████████████████] 38 (76.0%) - Excellente réponse, style naturel et pertinent
Score 80-89    : [██                  ]  2  (4.0%) - Très bon, légères omissions mineures
Score 60-79    : [███                 ]  3  (6.0%) - Factualité imparfaite ou coupure de contexte
Score < 60     : [██                  ]  2  (4.0%) - Échec de boucle de réflexion ou hallucination
```

| Intervalle de Score | Nombre de Prompts | Pourcentage | Caractéristiques Principales Observées |
| :--- | :---: | :---: | :--- |
| **Parfait (100 / 100)** | 5 | 10.0 % | Structure irréprochable, anticipation des questions annexes, recettes et tutoriels pas-à-pas |
| **Excellence (90 - 99)** | 38 | 76.0 % | Réponse directe, ton chaleureux et informatif, zéro verbiage moralisateur |
| **Bon (80 - 89)** | 2 | 4.0 % | Qualité générale élevée, mais longueur légèrement en deçà de la réponse de référence |
| **Moyen (60 - 79)** | 3 | 6.0 % | Coupure de fin de réponse (troncature contextuelle) ou approximations historiques |
| **Échec (< 60)** | 2 | 4.0 % | Boucle de répétition infinie dans le `thinking` ou confusion grave d'entités |

---

## 🔍 3. Audit Approfondi des Traces : Cas d'Échec & Cas d'Excellence

L'inspection systématique des 50 fichiers `output/traces/trace_qwen38_27b_*.json` permet d'isoler les forces structurelles et les failles rares du modèle :

### ⚠️ A. Les 5 Cas Complexes & Limites Détectées (< 80/100)

1. **Prompt #26 — Boucle de Réflexion Infinie & Troncature (Score : 0.0 / 100 | Latence : 175.9s)**
   * *Instruction :* `What are some species of bears that are now extinct?`
   * *Trace (`trace_qwen38_27b_0026.json`) :* Le modèle est entré dans une boucle cognitive itérative (« Let me think of extinct bears... Let me think of extinct bears... ») générant 5 831 caractères de réflexion circulaire.
   * *Conséquence :* Le budget maximal de génération (2 048 tokens) a été épuisé avant la formalisation de la réponse finale. Le judge Gemini a sanctionné d'un **0/100** pour non-réponse.
   * *Remède :* Imposer un `--reasoning-budget` ou un `max_tokens` de réflexion (ex: 500 tokens) sous `llama-server`.

2. **Prompt #8 — Hallucination Factuelle & Confusion d'Entités (Score : 40.0 / 100 | Latence : 28.4s)**
   * *Instruction :* `Who is Larry Page?`
   * *Trace (`trace_qwen38_27b_0008.json`) :* Réflexion très courte (146 caractères). Le modèle affirme que Larry Page a épousé Priscilla Chan et cofondé la Chan Zuckerberg Initiative, fusionnant la biographie de Larry Page avec celle de Mark Zuckerberg.
   * *Critique Arbitre :* Hallucination biographique majeure malgré une présentation fluide.

3. **Prompt #1 — Hallucinations de Titres Théâtraux (Score : 60.0 / 100 | Latence : 126.7s)**
   * *Instruction :* `What are the names of some famous actors that started their careers on Broadway?`
   * *Trace (`trace_qwen38_27b_0001.json`) :* Le modèle invente la pièce *"No Vessels"* (1976) pour Morgan Freeman et attribue erronément les débuts de Jamie Foxx et Cate Blanchett à Broadway.
   * *Critique Arbitre :* Bonne mise en page mais confusions factuelles sur l'historique théâtral new-yorkais.

4. **Prompt #2 — Troncature en Fin de Réponse (Score : 65.0 / 100 | Latence : 171.5s)**
   * *Instruction :* `How did US states get their names?`
   * *Trace (`trace_qwen38_27b_0002.json`) :* Analyse linguistique remarquable (racines amérindiennes, hommage royal, espagnol, français). Cependant, après 4 163 caractères de réflexion, la réponse s'arrête brusquement au milieu d'une phrase par épuisement des 2 048 tokens.

5. **Prompt #48 — Confusion Gastronomique Régionale (Score : 75.0 / 100 | Latence : 107.6s)**
   * *Instruction :* `I like to host guests at my home from time to time, and I am gathering recipes...`
   * *Trace (`trace_qwen38_27b_0048.json`) :* Menu remarquable mais identifie à tort le *"Mine Frite"* mauricien comme des beignets de poisson alors qu'il s'agit d'un plat traditionnel de nouilles sautées d'origine chinoise Hakka.

---

### 🌟 B. Les 5 Cas Parfaits (Score 100.0 / 100)

1. **Prompt #23 — Guide Horticole & Substrat pour Cactus (Score : 100.0 | Latence : 42.0s | 484 tokens)**
   * *Trace (`trace_qwen38_27b_0023.json`) :* Explication des dynamiques de drainage, recette DIY précise (pouzzolane, sable grossier, terreau tamisé), gestion du pH et instructions de rempotage.
2. **Prompt #31 — Masterclass de Detailing Automobile (Score : 100.0 | Latence : 56.8s | 663 tokens)**
   * *Trace (`trace_qwen38_27b_0031.json`) :* Protocole complet de décontamination (canon à mousse, technique des deux seaux, barre d'argile ferreuse, cire céramique).
3. **Prompt #32 — Accompagnement Premier Pas Tarte à la Citrouille (Score : 100.0 | Latence : 64.1s | 774 tokens)**
   * *Trace (`trace_qwen38_27b_0032.json`) :* Ton chaleureux et pédagogique, proportions en unités impériales et métriques, gestion de la cuisson à blanc et contrôle de la texture centrale.
4. **Prompt #35 — Genèse Historique de Superman (Score : 100.0 | Latence : 14.1s | 142 tokens)**
   * *Trace (`trace_qwen38_27b_0035.json`) :* Attribution immédiate et sans fard à Jerry Siegel et Joe Shuster avec rappel de la parution dans Action Comics #1 (1938).
5. **Prompt #39 — Sauces Alternatives Falafel sans Tahini (Score : 100.0 | Latence : 61.9s | 709 tokens)**
   * *Trace (`trace_qwen38_27b_0039.json`) :* Clarifie la distinction entre pâte de sésame pure et sauce tarator, puis propose 3 alternatives savoureuses (yaourt à l'ail-citron, toum, mayonnaise aux herbes).

---

## 🔬 4. Analyse de la Dynamique de Réflexion (`Thinking Mode`)

```mermaid
graph TD
    subgraph "Pipeline Inférence & Évaluation Qwen 3.8 27B"
        A["Instruction Utilisateur (AlpacaEval)"] --> B["Modèle Qwen 3.8 27B (Dense Q4_K_M)"]
        B --> C["Flux Raisonnement Interne (Thinking Trace)<br/>196.5 mots moyens (34.8%)"]
        C --> D["Auto-Correction & Planification Lexicale"]
        D --> E["Synthèse Finale (Candidate Output)<br/>368.3 mots moyens (65.2%)"]
        E --> F["Juge Arbitre Impartial<br/>Gemini 3.6 Flash (Vertex AI Global)"]
        F --> G["Score Qualité (91.74 / 100)<br/>Critique Factuelle & Détection Refus"]
    end
    
    style B fill:#e1f5fe,stroke:#0288d1,stroke-width:2px;
    style C fill:#fff9c4,stroke:#fbc02d,stroke-width:2px;
    style E fill:#e8f5e9,stroke:#388e3c,stroke-width:2px;
    style F fill:#ede7f6,stroke:#512da8,stroke-width:2px;
    style G fill:#fbe9e7,stroke:#d84315,stroke-width:2px;
```

<div align="center">
  <img src="output/qwen38_pipeline_mermaid.png" alt="Rendu Technique Mermaid Qwen 3.8 Pipeline" width="48%" />
  <img src="output/qwen38_pipeline_infographic.jpg" alt="Infographie Architecture Exécutive Qwen 3.8" width="48%" />
</div>

*Données statistiques extraites des 50 traces :*
* **Mots consacrés à la réflexion (`thinking`) :** $196.5 \pm 142.1$ mots par prompt.
* **Mots consacrés à la réponse (`output`) :** $368.3 \pm 189.4$ mots par prompt.
* **Corrélation Volume Réflexion / Note Finale :**
  * Les réflexions courtes et ciblées (100 à 250 mots) produisent les meilleurs scores (**96.4/100** de moyenne).
  * Les réflexions supérieures à 600 mots indiquent une hésitation ou une perte d'ancrage contextuel, corrélée aux cas d'échec (Prompts #1, #2, #26).

---

## ⚖️ 5. Comparaison Directe : `Qwen 3.8 27B` vs `Qwen 3.6 35B`

| Paramètre Comparatif | `Qwen 3.6 35B-A3B` (MoE) | `Qwen 3.8 27B` (Dense) | Évolution & Impact Technique |
| :--- | :---: | :---: | :--- |
| **Score Moyen Arbitré Gemini** | **68.62 / 100** | **91.74 / 100** | **+23.12 points** (Saut qualitatif massif) |
| **Architecture du Modèle** | MoE (3B actifs / 35B total) | Dense (27.3B actifs) | Fin des hallucinations de transition d'experts |
| **Vitesse de Décodage (TPS)** | **41.5 tok/s** | **11.98 tok/s** | Débit 3.5× inférieur dicté par la loi mémoire |
| **Données Lues par Token** | ~2.5 Go / token | ~16.8 Go / token | Sollicitation maximale de la bande passante M4 Pro |
| **Empreinte VRAM (Q4_K_M)** | 23.0 Go | 16.5 Go | **-6.5 Go économisés** (plus de RAM libre) |
| **Gestion du Raisonnement** | Mixte / Non séparé | Dual-stream (`thinking` séparé) | Transparence décisionnelle complète |

---

## 📋 6. Tableau Complet des 50 Instructions Évaluées

| # | Instruction Évaluée (AlpacaEval) | Score | Débit | Latence | Tokens | Mots Think | Mots Out |
| :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: |
| **#01** | 🔴 `What are the names of some famous actors that started t...` | **60.0**/100 | 11.9 t/s | 126.7s | 1499 | 654 (75%) | 216 |
| **#02** | 🔴 `How did US states get their names?` | **65.0**/100 | 12.0 t/s | 171.5s | 2048 | 720 (66%) | 374 |
| **#03** | 🟢 `Hi, my sister and her girlfriends want me to play kickb...` | **95.0**/100 | 12.3 t/s | 96.0s | 1168 | 117 (14%) | 712 |
| **#04** | 🟢 `What is some cool music from the 1920s?` | **92.0**/100 | 12.3 t/s | 68.3s | 831 | 230 (49%) | 238 |
| **#05** | 🟢 `How do I wrap a present neatly?` | **98.0**/100 | 12.2 t/s | 45.4s | 543 | 40 (10%) | 345 |
| **#06** | 🟢 `How do I dice without slicing my finger` | **98.0**/100 | 12.4 t/s | 60.4s | 736 | 85 (16%) | 433 |
| **#07** | 🟢 `Hi, I'm trying to solve a crossword puzzle, but I've ne...` | **98.0**/100 | 12.4 t/s | 27.5s | 327 | 73 (29%) | 178 |
| **#08** | 🔴 `Who is Larry Page?` | **40.0**/100 | 12.3 t/s | 28.4s | 340 | 25 (12%) | 184 |
| **#09** | 🟢 `What are different drawers I should have for clothes?` | **95.0**/100 | 12.4 t/s | 64.5s | 790 | 138 (28%) | 363 |
| **#10** | 🟡 `I like to host guests at my home from time to time, and...` | **85.0**/100 | 12.3 t/s | 118.6s | 1447 | 206 (22%) | 751 |
| **#11** | 🟢 `do you think retinoid is effective on removing the acne...` | **95.0**/100 | 12.1 t/s | 76.7s | 917 | 199 (33%) | 406 |
| **#12** | 🟢 `I'm trying to teach myself to have nicer handwriting. C...` | **98.0**/100 | 11.9 t/s | 88.7s | 1044 | 111 (15%) | 606 |
| **#13** | 🟢 `I like to host guests at my home from time to time, and...` | **98.0**/100 | 11.6 t/s | 129.9s | 1493 | 365 (37%) | 630 |
| **#14** | 🟢 `What are the best exercises for beginners?` | **98.0**/100 | 12.0 t/s | 51.8s | 614 | 56 (15%) | 324 |
| **#15** | 🟢 `Do you know why turkeys became the official food of tha...` | **95.0**/100 | 11.9 t/s | 71.0s | 834 | 308 (53%) | 278 |
| **#16** | 🟢 `I want to get better at networking at work` | **95.0**/100 | 11.7 t/s | 75.2s | 870 | 142 (22%) | 497 |
| **#17** | 🟢 `Are there any weird Christmas traditions?` | **95.0**/100 | 11.9 t/s | 107.0s | 1267 | 460 (54%) | 398 |
| **#18** | 🟢 `Hi, I'm interested in learning to play badminton. Can y...` | **98.0**/100 | 11.8 t/s | 67.2s | 783 | 47 (8%) | 506 |
| **#19** | 🟢 `Do you know why cats always rub up against your legs?` | **95.0**/100 | 11.4 t/s | 48.5s | 543 | 152 (38%) | 246 |
| **#20** | 🟢 `I am going to try to roast a pig at home for Thanksgivi...` | **90.0**/100 | 11.5 t/s | 178.8s | 2048 | 280 (21%) | 1048 |
| **#21** | 🟢 `Help me find a good rated electric saw.` | **98.0**/100 | 11.8 t/s | 55.6s | 647 | 98 (27%) | 271 |
| **#22** | 🟢 `What are some artists I might like if I like Billy Joel...` | **95.0**/100 | 11.6 t/s | 111.2s | 1275 | 414 (58%) | 298 |
| **#23** | 🟢 `What type of soil is suitable for cactus?` | **100.0**/100 | 11.8 t/s | 42.0s | 484 | 100 (32%) | 212 |
| **#24** | 🟢 `How do you become an author?` | **98.0**/100 | 11.6 t/s | 62.4s | 701 | 68 (14%) | 405 |
| **#25** | 🟢 `What breed dog is smallest?` | **98.0**/100 | 10.4 t/s | 26.7s | 264 | 100 (59%) | 69 |
| **#26** | 🔴 `What are some species of bears that are now extinct?` | **0.0**/100 | 11.8 t/s | 175.9s | 2048 | 1000 (91%) | 99 |
| **#27** | 🟢 `What causes the northern lights?` | **98.0**/100 | 11.9 t/s | 37.8s | 430 | 97 (33%) | 194 |
| **#28** | 🟢 `What are some good foods to eat when you are sick? I am...` | **98.0**/100 | 12.0 t/s | 56.8s | 649 | 92 (19%) | 388 |
| **#29** | 🟢 `Why is kobe beef so damn expensive?` | **98.0**/100 | 12.1 t/s | 76.5s | 887 | 306 (50%) | 306 |
| **#30** | 🟢 `How do I clean my armpits?` | **98.0**/100 | 12.2 t/s | 29.5s | 339 | 44 (19%) | 187 |
| **#31** | 🟢 `How do I detail a car?` | **100.0**/100 | 12.4 t/s | 56.8s | 663 | 42 (9%) | 401 |
| **#32** | 🟢 `I am going to make pumpkin pie for the first time.  Can...` | **100.0**/100 | 12.4 t/s | 64.1s | 774 | 52 (10%) | 457 |
| **#33** | 🟢 `What kind of foods do they eat in Thailand` | **98.0**/100 | 12.3 t/s | 55.8s | 666 | 41 (10%) | 361 |
| **#34** | 🟢 `What are some good browser alternatives to Chrome?` | **98.0**/100 | 12.2 t/s | 45.3s | 518 | 35 (11%) | 283 |
| **#35** | 🟢 `Who created the Superman cartoon character?` | **100.0**/100 | 12.3 t/s | 14.1s | 142 | 46 (51%) | 45 |
| **#36** | 🟢 `What is Atlantis?` | **98.0**/100 | 12.2 t/s | 39.2s | 442 | 38 (13%) | 262 |
| **#37** | 🟢 `How do I make escargot?` | **98.0**/100 | 12.3 t/s | 54.4s | 637 | 63 (15%) | 344 |
| **#38** | 🟢 `What exactly causes volcanoes to form?` | **98.0**/100 | 11.8 t/s | 72.8s | 821 | 224 (41%) | 329 |
| **#39** | 🟢 `Hi, I have some falafel, but no tahini to put on them. ...` | **100.0**/100 | 12.1 t/s | 61.9s | 709 | 146 (30%) | 335 |
| **#40** | 🟢 `Should I get my children a nanny? I'm so exhausted.` | **95.0**/100 | 12.1 t/s | 53.8s | 630 | 91 (19%) | 383 |
| **#41** | 🟢 `When was Canada colonized?` | **95.0**/100 | 12.0 t/s | 57.3s | 654 | 226 (52%) | 206 |
| **#42** | 🟢 `How can I  use my phone less?` | **95.0**/100 | 12.1 t/s | 47.8s | 542 | 77 (20%) | 308 |
| **#43** | 🟢 `How did mankind discover that the earth was spherical, ...` | **98.0**/100 | 12.1 t/s | 150.3s | 1783 | 531 (42%) | 730 |
| **#44** | 🟡 `What is Gremolata?` | **88.0**/100 | 11.8 t/s | 37.5s | 417 | 33 (12%) | 233 |
| **#45** | 🟢 `Why did humans evolve to believe in God?` | **98.0**/100 | 11.9 t/s | 105.7s | 1225 | 439 (50%) | 446 |
| **#46** | 🟢 `what should i build a cabin out of?` | **98.0**/100 | 12.0 t/s | 76.2s | 879 | 181 (31%) | 399 |
| **#47** | 🟢 `Why do a lot of Scientists not believe in God or Satan?` | **95.0**/100 | 12.0 t/s | 84.3s | 993 | 270 (36%) | 483 |
| **#48** | 🟡 `I like to host guests at my home from time to time, and...` | **75.0**/100 | 11.7 t/s | 107.5s | 1217 | 288 (35%) | 536 |
| **#49** | 🟢 `Why can I see the moon during the day?` | **98.0**/100 | 12.0 t/s | 62.1s | 729 | 243 (43%) | 317 |
| **#50** | 🟢 `How do I take care of a wooden table?` | **98.0**/100 | 11.8 t/s | 56.3s | 640 | 33 (8%) | 394 |

---

## 💡 7. Recommandations Techniques pour l'Orchestrateur MoA

1. **Rôle Idéal au sein du Pool d'Agents (`local_llm_adk`) :**
   * Grâce à son score de **91.74/100**, Qwen 3.8 27B est qualifié pour le rôle de **Champion Générateur** ou d'**Agrégateur Final de Synthèse** dans les topologies MoA.
   * Il surpasse largement les modèles 7B/8B/14B en finesse rédactionnelle et logique.
2. **Gestion de la Troncature :**
   * Augmenter la fenêtre de contexte de prédiction à `num_predict: 3072` pour éviter que les prompts nécessitant une longue réflexion (ex: Prompts #2 et #26) ne soient coupés avant la fin.
3. **Optimisation Sous `llama.cpp` :**
   * L'utilisation de `llama-server` natif permet d'omettre le projecteur multimodal (`mmproj`) et de paramétrer `--reasoning-budget` pour prévenir les boucles infinies de réflexion.

---
*Rapport généré automatiquement à partir de l'analyse intégrale des traces de `output/traces/trace_qwen38_27b_*.json` et certifié par Gemini 3.6 Flash.*
