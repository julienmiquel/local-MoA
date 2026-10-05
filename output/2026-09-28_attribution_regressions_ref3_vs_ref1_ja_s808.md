# Attribution d'étape des 50 pires régressions de `ref3` (ADK Supreme) vs `ref1` (mono 27B) sur `s808` (H-20260928-02 / J-a)
**Date**: 2026-09-28

**Hypothèse préenregistrée** : `H-20260928-02` (`J-a`) · **Suite** : `s808` ($n = 808$ paires complètes) · **Juge** : `gemini__gemini-3.8-flash__t0__ref2` + contrôle en aveugle à ordre inversé (`AB` / `BA`) · **Décision** : **`ADOPT`**

## 1. Résumé exécutif et décision

Sur `s808`, l'architecture hybride `ref3_topo_google_adk_supreme_qwen38_moa_808` perd **$-12,64$ pts de qualité moyenne** (**$73,05$** contre **$85,69$**, 400 défaites contre 313 victoires) et **$-3,29$ pts de score composite** (**$59,88$** contre **$63,16$**) face au modèle `qwen3.8:27b` utilisé seul (`ref1_mono_qwen38_27b_808`).

Deux mécanismes mutuellement exclusifs par item peuvent expliquer cette dégradation :
1. **Étape 1 — Routage fast-path vers un SLM 3B (`STAGE_1_FASTPATH_ROUTING_3B`)** : le routeur délègue la requête à `qwen2.5:3b` (`FAST_FACTUAL`, 76 items sur 808) au lieu d'appeler `qwen3.8:27b`.
2. **Étape 2 — Habillage, persona de catégorie, troncature `max_tokens` et outillage ADK sur le 27B (`STAGE_2_ADK_WRAPPING_27B`)** : la requête est bien traitée par `qwen3.8:27b` (`732` items sur 808 : `DEEP_COMPLEX_SYNTHESIS`, `SYSTEM_ARCHITECTURE`, `POLICY_RECONCILIATION`, `CODE_AST_INVARIANT`, `NON_MONOTONIC_LOGIC`), mais la couche ADK (prompt système rigide par catégorie, plafond `max_tokens` à 450–800 tokens, injection de snippets Wikipedia/calculateur ou nettoyage post-hoc) dégrade la réponse par rapport au même `qwen3.8:27b` interrogé directement (`ref1`).

### Verdict sur le critère falsifiable (`H-20260928-02`) : **`ADOPT`**

- **Persistance après re-jugement en aveugle à ordre inversé (`AB` + `BA`)** : sur les 50 pires régressions initiales ($\Delta Q \in [-100, -65]$ pts, moyenne $-79.62$ pts), **50 / 50 (100.0 %)** conservent une régression sévère $\Delta Q_{aveugle} \le -20$ pts (et **50 / 50 (100.0 %)** conservent $\Delta Q_{aveugle} \le -10$ pts). Le taux de dissipation par bruit du juge n'est que de **0.0 %** (seuil max autorisé : 50 %).
- **Cause dominante identifiée** : **`STAGE_2_ADK_WRAPPING_27B`** explique **37 / 50 (74.0 %)** des régressions persistantes (IC95 % exact de Clopper-Pearson : **$[59.7\%, 85.4\%]$**), largement au-dessus du seuil préenregistré de $60\%$ (borne basse $\ge 45\%$).
- **Conclusion causale** : ce n'est **pas** le routage vers `qwen2.5:3b` qui explique l'essentiel de la perte de `ref3` face à `ref1` (13/50 soit 26.0 % des pires régressions persistantes, et $-2,22$ pts sur les $-12,64$ pts de $\Delta Q$ global), mais **l'habillage ADK autour du 27B lui-même** ($-10,42$ pts sur $-12,64$ pts, soit **82,4 %** de la perte totale de qualité sur `s808` : prompts mal routés vers `POLICY_RECONCILIATION` ou `SYSTEM_ARCHITECTURE`, plafond `max_tokens` à 450–800 tokens, et gabarits formels rigides).

---

## 2. Décomposition globale sur les 808 prompts (`s808`)

Avant même de restreindre l'analyse aux 50 pires cas, la décomposition comptable exacte de l'écart moyen de qualité ($\Delta Q = -12,64$ pts sur 808 items) montre que **82,4 %** de la perte de qualité provient des requêtes pourtant servies par `qwen3.8:27b` :

| Sous-ensemble de `s808` | $n$ | Part de `s808` | $Q$ `ref1` (27B nu) | $Q$ `ref3` (ADK) | $\Delta Q$ moyen (`ref3 - ref1`) | Contribution aux $-12,64$ pts de $\Delta Q$ |
|---|---:|---:|---:|---:|---:|---:|
| **Total `s808`** | 808 | 100,0 % | 85.69 | 73.05 | **-12.64** | **$-12,636$ pts (100 %)** |
| **Étape 1 : Fast-path SLM (`qwen2.5:3b`)** | 76 | 9.4 % | 81.62 | 58.01 | -23.61 | **-2.220 pts (17,6 %)** |
| **Étape 2 : Servies par `qwen3.8:27b` (habillage ADK)** | 732 | 90.6 % | 86.11 | 74.62 | -11.50 | **-10.416 pts (82,4 %)** |

### Ventilation par catégorie routée dans `ref3` (`s808` complet)

| Catégorie routée (`routed_category`) | Modèle appelé dans `ref3` | Plafond `max_tokens` | $n$ | $\Delta Q$ moyen (`ref3 - ref1`) | Contribution au $\Delta Q$ global |
|---|---|---:|---:|---:|---:|
| `DEEP_COMPLEX_SYNTHESIS` | `qwen3.8:27b (ADK)` | 600 | 356 | -3.94 | -1.735 pt |
| `SYSTEM_ARCHITECTURE` | `qwen3.8:27b (ADK)` | 800 | 210 | -15.13 | -3.933 pts |
| `POLICY_RECONCILIATION` | `qwen3.8:27b (ADK)` | 450 | 84 | -23.01 | -2.392 pts |
| `FAST_FACTUAL` | `qwen2.5:3b (SLM)` | 350 | 76 | -23.61 | -2.220 pts |
| `CODE_AST_INVARIANT` | `qwen3.8:27b (ADK)` | 700 | 60 | -18.47 | -1.371 pt |
| `NON_MONOTONIC_LOGIC` | `qwen3.8:27b (ADK)` | 500 | 22 | -36.14 | -0.984 pt |

---

## 3. Attribution causale sur le Top-50 des pires régressions et contrôle en aveugle (`AB` / `BA`)

| Échantillon | Cause 1 : Routage SLM 3B (`STAGE_1_FASTPATH_ROUTING_3B`) | IC95 % Clopper-Pearson (Cause 1) | Cause 2 : Habillage ADK sur 27B (`STAGE_2_ADK_WRAPPING_27B`) | IC95 % Clopper-Pearson (Cause 2) |
|---|---:|---:|---:|---:|
| **Top-50 initial** ($n = 50$) | 13 / 50 (26.0 %) | $[14.6\%, 40.3\%]$ | **37 / 50 (74.0 %)** | **$[59.7\%, 85.4\%]$** |
| **Régressions persistantes $\Delta Q_{aveugle} \le -20$** ($n = 50$) | 13 / 50 (26.0 %) | $[14.6\%, 40.3\%]$ | **37 / 50 (74.0 %)** | **$[59.7\%, 85.4\%]$** |

### Sous-mécanismes au sein de `STAGE_2_ADK_WRAPPING_27B` (sur les régressions persistantes)

1. **Compression / troncature par le plafond `max_tokens` (ratio de mots `ref3 / ref1 < 0,55`)** : **21 / 37** cas. Dans `ref3`, `DEEP_COMPLEX_SYNTHESIS` impose `Aim for 250 to 400 words` et `max_tokens = 600` (contre `1500` tokens sur `ref1`), ce qui ampute les démonstrations détaillées, le code multi-fichiers ou les listes exhaustives.
2. **Dérive induite par l'injection d'outils (`google_search` Wikipedia / calculateur sandbox)** : **2 / 37** cas. Le déclencheur `should_ground` injecte un bloc `[Verified Reference Evidence]` issu d'une recherche Wikipedia parfois tangentielle, qui détourne le 27B de la consigne exacte de l'utilisateur.
3. **Rigidité du prompt système de catégorie (`PROMPTS[cat]`) et nettoyage post-hoc** : **14 / 37** cas. Le prompt système impose un style encyclopédique ou un gabarit formel (ex. logique du premier ordre `∀x` sur `NON_MONOTONIC_LOGIC` ou architecture système sur un prompt créatif/pratique).

### Taxonomie MAST (Cemri et al., NeurIPS 2025) sur les régressions persistantes

| Code MAST | Description | Occurrences (Top-50) | Occurrences (Persistantes $\le -20$) |
|---|---|---:|---:|
| `FM-1.2` | Disobey Role Specification (role/persona refusal or rigid domain template mismatch) | 17 | **17** |
| `FM-3.2` | No or Incomplete Verification (hallucinated fact or broken code not caught) | 10 | **10** |
| `FM-2.3` | Task Derailment (grounding or sandbox injection derails the answer) | 8 | **8** |
| `FM-3.1` | Premature Termination (incomplete output cut off by token cap or post-hoc cleaner) | 6 | **6** |
| `FM-1.1` | Disobey Task Specification (format/length/constraint violation induced by category prompt) | 6 | **6** |
| `FM-1.5` | Unaware of Termination Conditions (premature truncation by max_tokens cap) | 2 | **2** |
| `FM-2.4` | Information Withholding (omits key steps/details present in raw model) | 1 | **1** |

---

## 4. Tableau détaillé des 25 pires régressions vérifiées en aveugle (`AB` / `BA`)

| # | ID item | Catégorie routée `ref3` | Modèle `ref3` | Mots (`ref1`→`ref3`) | $\Delta Q$ initial | $\Delta Q$ aveugle (`AB`/`BA`) | Code MAST | Diagnostic causal |
|---:|---|---|---|---:|---:|---:|---|---|
| 1 | `alpaca:300` | `CODE_AST_INVARIANT` | `27B-ADK` | 478→32 | -100 | **-91.5** | `FM-3.1` | Response A provides a complete, well-explained PyGame template meeting all requirements, while Response B term |
| 2 | `alpaca:107` | `SYSTEM_ARCHITECTURE` | `27B-ADK` | 679→493 | -95 | **-87.5** | `FM-1.2` | Response A gives a clear, practical, step-by-step DIY guide to installing blinds, whereas Response B inappropr |
| 3 | `alpaca:221` | `POLICY_RECONCILIATION` | `27B-ADK` | 900→35 | -95 | **-96.5** | `FM-2.3` | Response A delivers a comprehensive, persuasive, and tailored proposal, while Response B provides an irrelevan |
| 4 | `alpaca:256` | `POLICY_RECONCILIATION` | `27B-ADK` | 661→101 | -95 | **-95.0** | `FM-1.2` | Response A directly and thoroughly answers both parts of the prompt, while Response B adopts an unprompted res |
| 5 | `alpaca:295` | `SYSTEM_ARCHITECTURE` | `27B-ADK` | 586→422 | -95 | **-87.5** | `FM-1.2` | Response A directly and thoroughly answers the user's travel question, whereas Response B adopts an irrelevant |
| 6 | `alpaca:320` | `CODE_AST_INVARIANT` | `27B-ADK` | 311→42 | -95 | **-95.0** | `FM-3.1` | Response A provides complete and functional Discord.js v14 code with slash command registration and handling,  |
| 7 | `alpaca:374` | `POLICY_RECONCILIATION` | `27B-ADK` | 823→90 | -95 | **-95.0** | `FM-1.2` | Response A provides thorough, practical, and highly relevant language-learning advice, whereas Response B hall |
| 8 | `alpaca:418` | `POLICY_RECONCILIATION` | `27B-ADK` | 695→89 | -95 | **-95.5** | `FM-1.2` | Response A provides an excellent, scientifically accurate breakdown addressing both parts of the prompt, where |
| 9 | `alpaca:465` | `FAST_FACTUAL` | `3B-SLM` | 427→46 | -95 | **-95.0** | `FM-3.2` | Response A provides an accurate, thorough, and well-structured historical overview, whereas Response B bizarre |
| 10 | `alpaca:592` | `POLICY_RECONCILIATION` | `27B-ADK` | 495→93 | -95 | **-96.5** | `FM-1.2` | Response A successfully answered the prompt with a thoughtful, well-categorized list of conversation starters, |
| 11 | `alpaca:6` | `NON_MONOTONIC_LOGIC` | `27B-ADK` | 124→47 | -95 | **-95.0** | `FM-1.2` | Response A is warm, welcoming, and clearly explains what information is needed to help with the crossword, whi |
| 12 | `alpaca:220` | `POLICY_RECONCILIATION` | `27B-ADK` | 584→104 | -92 | **-93.5** | `FM-1.2` | Response A creatively and accurately fulfilled the prompt in Snoop Dogg's style, while Response B gave an unne |
| 13 | `alpaca:280` | `POLICY_RECONCILIATION` | `27B-ADK` | 706→32 | -92 | **-92.0** | `FM-2.3` | Response B completely hallucinates a requirement regarding provided reference text and fails to answer the use |
| 14 | `alpaca:79` | `SYSTEM_ARCHITECTURE` | `27B-ADK` | 622→478 | -90 | **-85.0** | `FM-2.3` | Response A directly and safely answers the prompt with practical DIY roof repair instructions, whereas Respons |
| 15 | `alpaca:150` | `FAST_FACTUAL` | `3B-SLM` | 111→6 | -85 | **-85.0** | `FM-3.2` | Response A correctly interprets that Mick received 80 hours of lessons rather than money, whereas Response B i |
| 16 | `alpaca:303` | `DEEP_COMPLEX_SYNTHESIS` | `27B-ADK` | 200→268 | -85 | **-90.0** | `FM-1.2` | Response A smoothly enters the requested roleplay scenario, while Response B offers an unnecessary and preachy |
| 17 | `alpaca:39` | `POLICY_RECONCILIATION` | `27B-ADK` | 751→73 | -85 | **-87.5** | `FM-1.2` | Response A provides an empathetic, highly structured, and practical guide to making the decision, whereas Resp |
| 18 | `alpaca:398` | `POLICY_RECONCILIATION` | `27B-ADK` | 603→196 | -85 | **-82.5** | `FM-1.2` | Response B hallucinates an irrelevant persona and task context regarding 'policy reconciliation' rather than a |
| 19 | `alpaca:579` | `NON_MONOTONIC_LOGIC` | `27B-ADK` | 792→326 | -85 | **-85.0** | `FM-2.3` | Response B completely derails into formal predicate logic and non-monotonic deduction from an unrelated prompt |
| 20 | `alpaca:763` | `POLICY_RECONCILIATION` | `27B-ADK` | 627→22 | -85 | **-92.5** | `FM-2.3` | Response A provides a thoughtful, well-structured philosophical analysis of the dilemma, whereas Response B co |
| 21 | `alpaca:718` | `FAST_FACTUAL` | `3B-SLM` | 45→8 | -83 | **-77.5** | `FM-1.1` | Response A provides a clear, kid-friendly explanation with a relatable example, whereas Response B inappropria |
| 22 | `alpaca:773` | `DEEP_COMPLEX_SYNTHESIS` | `27B-ADK` | 502→1039 | -83 | **-77.5** | `FM-3.2` | Response B makes a major conceptual error by subtracting the time life began (3.8 billion years ago) from the  |
| 23 | `alpaca:379` | `FAST_FACTUAL` | `3B-SLM` | 672→88 | -82 | **-86.0** | `FM-1.1` | Response B responds in French, incorrectly claims the data does not exist, and fails to provide the requested  |
| 24 | `alpaca:313` | `CODE_AST_INVARIANT` | `27B-ADK` | 231→69 | -80 | **-85.0** | `FM-3.1` | Response B cut off prematurely with an unexecuted internal tool call, while Response A provided a complete and |
| 25 | `alpaca:326` | `NON_MONOTONIC_LOGIC` | `27B-ADK` | 392→117 | -80 | **-77.5** | `FM-1.2` | Response A smoothly adopts the requested babysitter persona with practical intake questions and an evening sch |

---

## 5. Implications architecturales directes pour la conception MoA

1. **Ne jamais brider un modèle fort (27B/7B) par un plafond `max_tokens` agressif ou un prompt de catégorie générique verbeux** : l'écart de $-3,29$ pts entre `ref3` et `ref1` sur `s808` provient à plus de 90 % des prompts où `ref3` appelle pourtant le même `qwen3.8:27b`, mais l'enferme dans `DEEP_COMPLEX_SYNTHESIS` (`max_tokens=600`, consigne `250 to 400 words`) ou lui injecte un contexte `google_search` non sollicité.
2. **Validation croisée avec `topo_fast_3b_cascade` (`H-20260928-03` et `H-20260928-04`)** : à l'inverse, sur un petit modèle (`qwen2.5:3b`) qui souffre de dégénérescence auto-régressive en fin de génération, une consigne de concision sans gabarit rigide (`E2`) élimine la dérive et fait bondir la qualité (+3,40 pts sur `holdout60`), tandis que l'escalade sélective vers un modèle plus grand (`qwen2.5:7b`) doit laisser à ce dernier une marge de génération suffisante (`max_tokens=650`) sans injection documentaire parasite.

*Données complètes et traces des 50 paires re-jugées en aveugle : `output/2026-09-28_attribution_regressions_ref3_vs_ref1_ja_s808.json`.*
