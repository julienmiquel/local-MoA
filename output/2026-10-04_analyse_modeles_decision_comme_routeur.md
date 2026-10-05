# Les modèles de décision (Mica, Drex, SemIf, Nimble, Decider, Laya) peuvent-ils servir de routeur MoA efficace ?

**Date**: 2026-10-04

> Analyse documentaire et quantitative, sans aucun appel LLM. Les données viennent des runs `dev_all` existants (`n1_monogemma_e2_devall`, `n1_mono7b_e2_devall`, juge `gemini__gemini-3.8-flash__t0__ref2`), plus les README et fiches modèles publiés, lus le 2026-10-04.
> Scripts : `scratch/router_ceiling.py` et `scratch/n6_motifs.py`, dans l'espace d'artefacts de la session.

## 0. Verdict

**Pour le pool actuel (Gemma3n E2 et qwen2.5:7b), un modèle de décision ne construira pas un routeur pré-génération rentable.** En post-génération, il ne peut servir qu'au mieux de garde-fou étroit. Trois raisons :

1. **Le gain atteignable est minuscule.** L'oracle parfait Gemma3n/7B donne +5,80 ObjCat, mais environ +2,9 de ce gain est du bruit de juge (témoin A/A). Aucun routeur ne peut prédire ce bruit, donc le plafond réel est d'environ **+2,9**.
   - Pour dépasser σ_noise (1,00) de façon nette, il faudrait une AUC d'environ **0,70 sur la partie prévisible**. C'est hors de portée d'un prédicteur de difficulté qui ne voit que l'énoncé (cf. §3).
2. **Ces modèles excellent à décider à partir de faits présents dans le texte**, par exemple « ce ticket concerne la facturation ». Or :
   - le routage par type de tâche est déjà mort dans nos mesures : la table statique ref15 vaut 75,08, sous Gemma3n mono à 75,57 ;
   - le seul signal utile serait « Gemma3n va-t-il halluciner sur *cet* item ? ». Cette information n'est pas dans l'énoncé : elle dépend de ce que Gemma3n sait. Or ces modèles sont faibles exactement là, en connaissance (MMLU-Pro 53–59 %) et en raisonnement à plusieurs étapes, qu'ils ne savent pas faire en une passe.
3. **Les échecs que ces modèles détecteraient facilement en sortie sont rares chez Gemma3n.**
   - Refus, boucles et troncatures ne représentent que 21 items sur 566. Les escalader vers le 7B rapporterait au plus +0,81, sous le bruit.
   - Les échecs qui pèsent sont les réponses fausses ou incomplètes (+2,06 de plafond) et les hallucinations (+0,79). Les détecter revient à juger la justesse, c'est-à-dire refaire le travail du juge.

> [!IMPORTANT]
> Ce dernier point **revoit à la baisse** la piste « Gemma3n + garde anti-refus → 7B » issue de la nuit 6. Les faux refus et les boucles sont fréquents chez les < 3B (llama 8 %, qwen 0,5B 20 %), mais pas chez Gemma3n (0,5 % chacun). Pour Gemma3n, un garde-fou anti-refus et anti-boucle plafonne à environ +0,3, et à environ +0,8 si l'on ajoute la troncature. **Cette piste passe en priorité basse.**

**Là où ces modèles deviennent pertinents :**
- (a) un pool hétérogène avec un grand écart de qualité et de coût, par exemple un 3B local contre un 27B ou un modèle cloud ;
- (b) les décisions d'agent : choix d'outil, When2Call, conformité à une politique ;
- (c) un vérificateur post-génération ciblé sur le **respect des contraintes explicites** de l'énoncé (format, longueur, langue, éléments demandés). Ce dernier cas fait l'objet d'un pilote offline proposé en §6.

## 1. Ce que sont ces modèles

Tous appartiennent à la classe « System One », ou modèles de décision typés, popularisée par **Jev** (TypeSafe, service fermé). Le modèle lit un *état* et des *questions typées* : choix parmi 2 à 255 options, oui/non (« noul ») ou score sur 2 à 10 niveaux. Il renvoie une **distribution de probabilité par option en une seule passe** : il ne génère aucun texte et il n'y a rien à analyser. Sur le plan technique, c'est un LLM dont on lit les logits des étiquettes d'options, après un fine-tuning et une calibration en température.

| Modèle | Base / taille | Accès | Faisable sur notre Mac ? | Résultats publiés pertinents | Limites déclarées |
|---|---|---|---|---|---|
| **Mica v0.1** | Qwen3.5-4B + LoRA r16 fusionnée | Apache-2.0, GGUF Q4 à BF16 (2,9 à 9,7 Go) | ⚠ Serveur llama.cpp maison, CUDA par défaut ; le GGUF est utilisable avec Metal, mais il faut recompiler leur runtime `/v1/systemone` | JevBench hard 64,9–69,5 ; SemIf 94,4 ; held-out 67,4 ; ECE 5,4 % ; robuste aux injections (69 % vs 17,5 % pour Jev) ; p50 47–54 ms sur RTX 3090 | MMLU-Pro 53,0 ; politiques longues en anglais ; « routing » figure dans ses 12 domaines d'entraînement |
| **Drex 1.5** (Nace.AI) | < 10B, poids fermés | Service managé ou auto-hébergé sur contrat | ❌ Pas de poids publics ; l'API ferait sortir nos prompts | #1 du Decision Index 0.2.1 (58,28 > Jev 57,91) ; 128K de contexte ; démo « Model router » ; When2Call 89,8 ; RAGTruth F1 82,8 | Entraîné sur les splits d'entraînement des benchmarks de l'index ; GPQA 45, MMLU-Pro 58,7, HLE 11,8 |
| **SemIf** (ex-OpenJev) | Qwen3.5-4B **gelé**, lecture directe des logits | MIT ; backends **MLX** et MPS natifs | ✅ Le plus simple : zéro-shot, `--backend mlx` | Décisions rédigées 0,813 (27B : 0,958) ; WANLI 0,637 ; 21 décisions en 1,0 s contre 5,3 s en JSON généré ; réutilisation de préfixe à 20 décisions/s | Base de référence non entraînée ; calibration par charge de travail nécessaire |
| **Bespoke-Nimble-9B** | Qwen3.5-9B + LoRA (165 Mo) | Apache-2.0, nécessite la base 9B en BF16 | ⚠ Lourd : environ 18 Go pour la base, en concurrence avec Gemma3n et le 7B | SemIf 93,2 ; JevBench hard 23,8 ; held-out 53,9 (selon le tableau de Mica) | Contexte de 8K ; pas encore de calibration en température sur cette version |
| **Decider** | Qwen3.5-2B, 4B, 35B-A3B, Gemma-4-12B et 31B | Apache-2.0, `pip install decider-ai`, GGUF 2B/4B (1,3 et 2,7 Go Q4) | ✅ GGUF via llama.cpp, MPS ; 2B : 0,12–0,31 s sur CPU | 4B : held-out 0,784, JevBench hard 0,649 ; Gemma-4-31B : #2 du Decision Index (57,33) ; exemple de routage avec seuil de confiance fourni ; « train your own » | « Une passe ne fait pas d'arithmétique à plusieurs étapes » ; calibration faible sur les items durs ; anglais seul ; les règles écrites dans la question ne sont pas suivies à cette taille |
| **Laya** | Encodeur ~421M (mmBERT), non autorégressif | Apache-2.0, `pip install laya`, ONNX | ✅ 33 ms, CPU suffisant | `router_questions()` (« petit modèle ou modèle frontière ») ; typed-decisions fine-tuné 0,766 (base 0,362) ; tête entraînable sur nos labels (projet stuntd) | JevBench hard 10,5 ; Banking77 0,425 ; contexte par défaut de 1024 tokens ; plus de 20 options mal gérées |

Note : le « Jev » de la liste désigne le modèle hébergé de TypeSafe. Il est fermé, ce qui l'exclut de toute expérience locale.

## 2. Ce qu'un routeur devrait faire ici, et ce que nous savons déjà

Il y a deux formes possibles de routage pour le pool Gemma3n/7B :

| Forme | Entrée du routeur | Question typée | Coût en latence |
|---|---|---|---|
| **Pré-génération** | énoncé seul | `choice` : {gemma3n, qwen7b}, ou `noul` : « un assistant 4B répondra-t-il correctement ? » | +50 à 300 ms |
| **Post-génération** (garde-fou) | énoncé + réponse de Gemma3n | `noul` : « cette réponse satisfait-elle entièrement et correctement la demande ? » ; si p < τ, on escalade au 7B | +réponse 7B (≈ 4,8 s) sur la part escaladée |

Ce que nos mesures ont déjà établi :
- **Routage par catégorie : nul.** La table O1 « Gemma3n partout sauf CODE → 7B » donnait ref15 à 75,08, dominé par Gemma3n mono (H-20261004-01 REJECT). Un modèle de décision qui classerait mieux les catégories que notre routeur actuel n'y changerait rien.
- **Routeur appris (Naive Bayes sur l'énoncé) : en échec** (H-20261003-01).
- **Complémentarité Gemma3n/7B réelle mais modeste :** κ 0,43, contre 0,74–0,83 pour les témoins. Le 7B réussit 42 % des échecs de Gemma3n, mais le témoin A/A en « sauve » déjà 15,8 % par simple re-tirage du juge.
- **Le pool est homogène** (75,6 contre 72,8) : les deux modèles se valent en moyenne, et ce qui reste à gagner se joue item par item, pas par grande famille de tâches.

## 3. Plafond quantitatif d'un routeur Gemma3n/7B sur dev_all (n=566)

État de référence : Gemma3n 75,57 ; 7B 72,76 ; oracle 81,37 (+5,80). Le 7B fait mieux que Gemma3n sur 245 items (43 %), mais l'écart n'atteint au moins 30 points que sur 100 items.

**Routeur pré-génération de précision symétrique a sur l'étiquette « le 7B est meilleur » :**

| Précision a | Gain attendu ObjCat | Part routée vers le 7B |
|:---:|:---:|:---:|
| 0,5 (hasard) | −1,41 | 50 % |
| 0,6 | +0,03 | 49 % |
| 0,7 | +1,48 | 47 % |
| 0,8 | +2,92 | 46 % |
| 1,0 | +5,80 | 43 % |

**Routeur à score, avec seuil optimisé a posteriori (estimation optimiste) :**

| AUC | Meilleur gain | Part routée |
|:---:|:---:|:---:|
| 0,77 | +4,44 | 35 % |
| 0,66 | +3,06 | 35 % |
| 0,61 | +2,13 | 33 % |
| 0,58 | +1,12 | 28 % |
| 0,54 | +0,59 | 21 % |

> [!WARNING]
> Ces gains sont mesurés contre des étiquettes issues d'**un seul** passage du juge. Environ la moitié de l'oracle (+2,9 sur +5,8) est du bruit A/A, qu'aucun routeur ne peut prédire. Un gain réel au-dessus de σ_noise = 1,00 suppose donc une **AUC d'environ 0,70 ou plus sur l'étiquette bruitée**.
>
> Pour un prédicteur de difficulté inter-modèles qui ne lit que l'énoncé, les AUC typiques de la littérature (type RouteLLM, sur des paires à fort écart comme GPT-4 contre Mixtral) sont d'environ 0,6 à 0,7. Notre paire a un écart plus faible, ce qui rend la tâche encore plus difficile.

**Garde-fou post-génération** : on escalade au 7B quand la garde détecte un échec de Gemma3n (Q < 60, soit 98 items, 17,3 %).

| Rappel | Taux de faux positifs | Gain ObjCat | Part escaladée (+4,8 s) |
|:---:|:---:|:---:|:---:|
| 1,0 | 0,00 | +3,49 | 17 % |
| 0,8 | 0,10 | +2,16 | 22 % |
| 0,7 | 0,10 | +1,81 | 20 % |
| 0,5 | 0,10 | +1,11 | 17 % |
| 0,6 | 0,20 | +0,83 | 27 % |

**Décomposition des échecs de Gemma3n**, d'après les critiques du juge (un item peut porter plusieurs étiquettes) :

| Motif | Items | Gain plafond si escalade 7B | Le 7B réussit | Détectable par un modèle de décision ? |
|---|:---:|:---:|:---:|---|
| Réponse fausse ou incomplète, contrainte non respectée (« autre ») | 46 | **+2,06** | 23/46 | Partiellement : pour les contraintes explicites (format, éléments demandés), oui ; pour la justesse, il faudrait de la connaissance ou du raisonnement |
| Hallucination factuelle | 36 | +0,79 | 10/36 | ❌ Il faudrait savoir la vérité (MMLU-Pro 53–59) |
| Troncature | 15 | +0,48 | 7/15 | ✅ Trivial (une heuristique suffit) |
| Faux refus | 3 | +0,23 | 2/3 | ✅ Trivial |
| Répétition | 3 | +0,10 | 1/3 | ✅ Trivial |

Les échecs se répartissent ainsi par catégorie : FAST_GENERAL 70, CODE 15, RESEARCH 10, LONG_DOC 3.

## 4. Adéquation entre capacités et besoins

| Besoin du routeur | Capacité des modèles de décision | Adéquation |
|---|---|---|
| Classer la demande (type de tâche, langue, intention) | Excellente : BANKING77 et CLINC 86–92 %, intention en 30–50 ms | ✅ Mais **valeur nulle ici**, le routage par catégorie étant déjà dominé |
| Prédire si *un autre modèle* va échouer sur cet item | Pas entraînés pour ça ; dépend de la connaissance du modèle cible, absente de l'énoncé | ❌ C'est exactement ce que le NB n'a pas su faire ; un 4B zéro-shot fera au mieux « au hasard plus un peu » |
| Juger la justesse d'une réponse ouverte | Faible en connaissance et en raisonnement à plusieurs étapes (Decider : « une passe ne fait pas d'arithmétique ») | ❌ Pour l'essentiel ; ✅ pour les hallucinations *par rapport à un contexte fourni* (RAGTruth), ce qui n'est pas notre cas |
| Vérifier des contraintes explicites (format, liste demandée, longueur, langue) | Bonne : conformité à des politiques, ContractNLI 83 %, IFEval-like via des questions oui/non | ⚠ **Seul créneau plausible**, plafond environ +2 |
| Détecter refus, boucles, troncatures | Triviale | ✅ Mais rare chez Gemma3n (+0,3 à +0,8) ; une regex suffit, pas besoin d'un modèle |
| Sortir une confiance calibrée pour fixer un seuil | ECE 5–15 % selon le modèle ; mauvaise sur les items durs (Decider-2b ECE 0,31) | ⚠ À recalibrer sur nos données |

**Contraintes de déploiement local :**
- Gemma3n et le 7B occupent déjà les 2 emplacements `LLAMA_MODELS_MAX`, et le swap est à 5,3/6 Go.
- Un routeur de 2–4B ajoute 1,3 à 3 Go. Laya (421M) est négligeable.
- Nimble 9B et Drex sont exclus : trop lourd pour l'un, fermé pour l'autre.

## 5. Quand la réponse changerait

1. **Pool à fort écart de coût.** Par exemple, qwen2.5:3b à 1,8 s contre Gemma3n à 6 s, ou un 27B ou un modèle cloud. L'objectif devient alors de *réserver* le modèle cher aux items difficiles pour gagner en latence ou en coût, et non de gagner en qualité. Un routeur à AUC 0,65 peut alors être rentable. C'est le cas d'usage visé par `router_questions()` de Laya et par la démo « Model router » de Drex.
2. **Décisions d'agent** (choix d'outil, conformité, escalade humaine), hors de notre banc Alpaca. Ce sont des tâches où la décision est contenue dans l'état, donc le terrain natif de ces modèles.
3. **Fine-tuning sur nos propres étiquettes**, avec une tête Laya sur encodeur gelé (stuntd) ou « train your own » de Decider. Mais nous n'avons qu'environ 566 items `dev_all` étiquetés par membre, avec un bruit de juge d'environ 50 %. Le risque de surapprentissage est le même que pour le routeur NB, et toute validation exigerait le holdout (G3).

## 6. Expérience proposée (facultative, environ 30–45 min, sans génération LLM)

**H-proposée « Garde de conformité par modèle de décision »** : SemIf en MLX (Qwen3.5-4B gelé), ou Decider-4b en GGUF, lit (énoncé, réponse de Gemma3n déjà stockée dans `n1_monogemma_e2_devall`) et répond à 3 questions oui/non :
- « La réponse respecte-t-elle toutes les contraintes explicites de la demande ? »
- « La réponse traite-t-elle tous les éléments demandés ? »
- « La réponse est-elle un refus ou est-elle incomplète ? »

| Élément | Valeur |
|---|---|
| Mesure | AUC de la probabilité de « non conforme » contre l'échec de Gemma3n (Q < 60), puis gain simulé de l'escalade vers le 7B à partir des réponses 7B déjà stockées, comme en §3 |
| Go / no-go | **Go** si AUC ≥ 0,72 et gain simulé ≥ +1,5 à 25 % d'escalade au plus, avec un seuil fixé sur la moitié de dev_all et mesuré sur l'autre moitié. Sinon on clôt la piste |
| Témoin | Pré-génération sur l'énoncé seul, avec la question « un assistant 4B répondra-t-il correctement ? » ; on attend AUC < 0,65 |
| G1 | La garde ne voit que l'énoncé et la réponse candidate, jamais la critique du juge, la référence ni Q |
| G3 | Seuils ajustés sur dev ; une éventuelle adoption serait construite comme une architecture (`moa-architecture-builder`), puis confirmée une seule fois sur `holdout_fresh` |
| Coût | Environ 566 × 3 décisions en une passe chacune (moins de 5 min), un modèle de 2,7–3 Go à télécharger, aucun appel au juge |

## 7. Conclusion

- **Les modèles de décision sont de bons routeurs *de flux*** (qui traite quoi, quel outil, faut-il escalader vers un humain). **Ce ne sont pas des prédicteurs de qualité inter-modèles.** Or c'est cette seconde fonction qui manquerait pour améliorer Gemma3n mono, et son plafond réel est d'environ +2,9 dans notre pool.
- Le seul créneau défendable est une **garde de conformité post-génération**, dont le plafond tourne autour de +2. Il peut se tester offline en moins d'une heure, avec un critère d'arrêt strict.
- Les candidats locaux réalistes sont **SemIf (MLX, zéro-shot)**, **Decider-4b ou 2b (GGUF)** et **Laya** (pour le pur routage par intention). Mica est le meilleur des 4B ouverts, mais son runtime vise CUDA. Drex et Jev sont fermés, et Nimble est trop lourd pour notre RAM.
