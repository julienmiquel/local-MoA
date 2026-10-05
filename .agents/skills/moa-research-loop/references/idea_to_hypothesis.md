# 🔁 Traduire une idée Co-Scientist en hypothèse testable localement

Les idées gagnantes des tournois (`coscientist_digest.py top`) ont souvent une complexité d'implémentation 4–5
(noyaux Metal, manipulation de KV-cache, SAE). Règle : **extraire le mécanisme causal**, puis l'approximer avec les briques
Python existantes pour obtenir un test en ≤ 1 journée. Si le mécanisme ne survit pas à l'approximation, le noter au journal
(`--note "non testable localement : ..."`) plutôt que de construire une coquille qui porte seulement le nom.

| Concept Co-Scientist | Mécanisme causal à tester | Approximation faisable (briques) | Métrique décisive |
|---|---|---|---|
| JTMS / ATMS, révision non-monotone (DGBS, DGEI, SDE) | Rétracter une prémisse fausse sans tout régénérer | `DisjunctiveJTMS` + `EpistemicBlackboard` ; triplets AGM | Taux de succès sonde AGM, pas de régression Alpaca |
| Asymétrie P≠NP (Omega-RSI, EDB) | Générer K candidats, garder celui qui passe un vérificateur déterministe | best-of-K + `SafeProbeHarness` / `AdkSandboxCodeCalculator` / vérif numérique | ΔQ sur code + canoniques scientifiques vs coût K |
| Saga / transactions compensables (LDSL, Spectral Saga) | Réparer localement l'étape fautive au lieu de relancer le pipeline | Étapes avec validation ; sur échec : régénérer seulement l'étape (retry ciblé) | Latence et Q vs relance complète |
| Blackboard asynchrone / swarm (ALBS, RSB) | Les agents lisent un état partagé au lieu de concaténer du texte | Blackboard compact (faits vérifiés seulement) injecté aux proposeurs | Tokens de prompt ↓ à Q constante |
| Routage par capacité / gating latent sub-1B | Allouer le calcul selon la difficulté | Routeur lexical + qwen0.5b ; seuil de confiance → escalade | Latence p50 ↓, Q sur catégories dures ≥ baseline |
| Troncature KV O(1), zéro-copie | Réutiliser le préfixe au lieu de re-préfiller | Prompts système stables + `cache_prompt` de llama-server (prefix cache) ; mesurer `prompt_eval_count` | Latence prefill ↓ |
| Diffusion / infilling (DGEI) | Réviser des blocs au milieu d'une réponse | Réécriture ciblée de sections signalées par le vérificateur ; Diffusion Gemma CLI = trop lent pour un bench | Q long-form, troncatures ↓ |
| SAE steering / control vectors | Spécialiser sans changer de modèle | Non testable proprement dans ce harnais (llama-server `--control-vector` possible mais pas de vecteurs disponibles) → journaliser | — |
| Laplacien de faisceaux / consensus topologique (HLS, SCSL) | Détecter l'incohérence entre agents | Proxy : désaccord entre proposeurs (similarité / réponses numériques divergentes) → déclenche vérification | Précision du déclencheur vs coût |

Formulation standard (template du protocole) à saisir via `research_journal.py add` :
> *Si je modifie [composant], alors [métrique] s'améliorera tandis que [contrainte] sera préservée, parce que [mécanisme].*

Pour **formuler un nouveau tournoi** Co-Scientist (amont), utiliser le skill `coscientist-research-architect`.
