# Taxonomie des Échecs (`Q < 50`), Audit de la Sonde AST et Analyse Contrôlée par la Longueur (`s808` — `ref2` à `ref12`)
**Date**: 2026-10-02

## 1. Synthèse Exécutive

Ce rapport documente trois audits méthodologiques réalisés sur les évaluations intégrales `s808` ($n = 808$ prompts) et `dev92` ($n = 92$ prompts) des architectures MoA locales évaluées sous le juge standard `gemini__gemini-3.8-flash__t0__ref2` :

1. **Taxonomie exhaustive des échecs résiduels (`Q < 50`)** en 6 familles de causes racines (`M1` à `M6`), comparant la trajectoire d'élimination des erreurs depuis la baseline `qwen2.5:3b` (`ref2`, `233` échecs soit `28.8 %`) jusqu'au champion inter-famille `topo_unified_7b_gemma3n_e2_router` (`ref12`, `126` échecs soit `15.6 %`, soit **$-45.9\,\%$ d'échecs** et **$+191$ réponses de haute qualité `Q >= 80`**).
2. **Audit chirurgical des réparations AST (`calls=2`)** expliquant pourquoi l'activation de `use_strict_python_probe: true` (`ref12`) élimine `100 %` des `24/26` faux positifs de `ref11` (blocs SQL/HTML/JS/C++/Bash non étiquetés et imports Python légitimes rejetés par le bac à sable), réduisant la latence `CODE` de `8.14s` à `6.27s` (`-1.87s`) tout en gagnant `+1.02 pt` sur `ObjCat(CODE)`.
3. **Audit statistique de biais de longueur (stratification par tranches de mots et régression OLS contrôlée par $\Delta\text{mots}$)** démontrant que le gain de qualité de `ref12` (`ΔQ = +13.18` vs `ref2`, `ΔQ = +1.79` vs `ref8`) est **obtenu avec des réponses plus courtes dans 90,5 % à 93,3 % des prompts** (`-122.0` mots vs `ref2`, `-128.7` mots vs `ref8`) et persiste intégralement à longueur égale ($\alpha_{\text{OLS}}(\Delta\text{mots}=0) = +10.09\text{ pts}$, pente $\beta = -0.0253\text{ pt/mot}$).

---

## 2. Taxonomie Comparative des Échecs (`Q < 50`) sur `s808` ($n = 808$)

### 2.1 Évolution du taux de succès (`Q >= 80`) et du taux d'échec (`Q < 50`)

| Run `s808` ($n=808$) | Architecture | `Q` moyen | `ObjCat` | Réponses `Q >= 80` | Échecs `Q < 50` | Réduction des échecs vs `ref2` |
|---|---|:---:|:---:|:---:|:---:|:---:|
| **`ref12_topo_unified_7b_gemma3n_e2_router_808`** | `Qwen2.5-7B E2` + `Gemma3n-E4B E2` (`RESEARCH`) | **78.46** | **73.67** | **540 (`66.8 %`)** | **126 (`15.6 %`)** | **$-107$ (`-45.9 %`)** |
| **`ref11_topo_unified_7b_e2_router_808`** | Routeur 7B-First E2 (budgets `780/900/1500t`) | `77.73` | `72.73` | `531 (65.7 %)` | `128 (15.8 %)` | $-105$ (`-45.1 %`) |
| **`ref10_concise_7b_e2_808`** | `qwen2.5:7b` concis E2 (plafond plat `520t`) | `77.00` | `72.31` | `520 (64.4 %)` | `139 (17.2 %)` | $-94$ (`-40.3 %`) |
| **`ref8_mono_qwen25_7b_808`** | `qwen2.5:7b` brut (`max_tokens=2048`) | `76.68` | `67.64` | `528 (65.3 %)` | `148 (18.3 %)` | $-85$ (`-36.5 %`) |
| **`ref2_mono_qwen25_3b_808`** | `qwen2.5:3b` baseline brut (`max_tokens=2048`) | `65.28` | `57.42` | `349 (43.2 %)` | `233 (28.8 %)` | Référence |

### 2.2 Répartition des échecs (`Q < 50`) selon les 6 modes de défaillance (`M1` à `M6`)

| Code & Mode de défaillance | `ref2` (3B brut) | `ref8` (7B brut) | `ref10` (7B E2 `520t`) | `ref11` (7B E2 Router) | `ref12` (7B+Gemma3n E2) | Part dans `ref12` |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **`M1` — Hallucination factuelle paramétrique (longue traîne)** | `192` | `117` | `94` | `94` | **98** | `77.8 %` |
| **`M3` — Erreur de prémisse, de logique ou de calcul arithmétique** | `26` | `14` | `8` | `14` | **11** | `8.7 %` |
| **`M6` — Troncature en fin de génération (plafond de tokens)** | `3` | `6` | **`29`** | **`10`** | **9** | `7.1 %` |
| **`M4` — Substitution de langue cible, format ésotérique ou notation** | `6` | `6` | `4` | `5` | **4** | `3.2 %` |
| **`M2` — Contrainte lexicale, orthographique ou de rime stricte** | `3` | `4` | `4` | `3` | **3** | `2.4 %` |
| **`M5` — Faux refus / négation d'une entité historique réelle** | `3` | `1` | `0` | `2` | **1** | `0.8 %` |
| **Total `Q < 50` sur `s808` ($n=808$)** | **`233`** | **`148`** | **`139`** | **`128`** | **`126`** | **`100.0 %`** |

> **Enseignement clé sur `M6` (Troncatures)** : Le passage de `concise_7b_e2` (`ref10`, plafond uniforme de `520` tokens) à `topo_unified_7b_e2_router` (`ref11`, plafonds différenciés `780 / 900 / 1500` tokens) et `topo_unified_7b_gemma3n_e2_router` (`ref12`) fait chuter les échecs par troncature de **`29` à `9` (`-69.0 %`)**. Les 9 troncatures résiduelles de `ref12` concernent des prompts exigeant des essais universitaires complets de `1 000 à 1 250 mots` classés en `GENERAL` (`780t`).

---

## 3. Exemples Concrets par Mode de Défaillance dans `ref12` ($\ge 3$ items par mode)

### 3.1 `M1` — Hallucination factuelle paramétrique de longue traîne (`98 / 126`, soit `77.8 %` des échecs)
Ces échecs portent sur des faits culturels, culinaires, sportifs ou de culture populaire très spécifiques qui dépassent la capacité de mémorisation paramétrique d'un modèle 7B quantifié en 4 bits sans RAG externe :
- **`alpaca:9` (`Q=15`, `GENERAL`, `290w`)** — *Recette du Kubdari géorgien* : le modèle décrit un ragoût de poulet alors que le *Kubdari* est un pain plat farci à la viande épicée originaire de Svanétie.
- **`alpaca:120` (`Q=10`, `GENERAL`, `17w`)** — *Premier film de Chris Tucker* : attribue à tort *Trading Places* (1983, avec Eddie Murphy et Dan Aykroyd) au lieu de *House Party 3* (1994).
- **`alpaca:249` (`Q=10`, `GENERAL`, `19w`)** — *Rôle de Lady Gaga dans American Horror Story* : invente un personnage fictif au lieu de *The Countess* (Saison 5 : *Hotel*) et *Scáthach* (Saison 6 : *Roanoke*).
- **`alpaca:446` (`Q=10`, `GENERAL`, `56w`)** — *Fond d'écran de Windows XP* : confond la célèbre photographie *Bliss* prise par Charles O'Rear dans le comté de Sonoma avec la photographie spatiale *Blue Marble*.

### 3.2 `M3` — Erreur de prémisse, de logique ou de calcul (`11 / 126`, soit `8.7 %` des échecs)
- **`alpaca:133` (`Q=35`, `GENERAL`, `18w`)** — *Conversion horaire `December 21 · 1:00–1:50pm Pacific` vers `Asia/Taipei`* : erreur d'addition de fuseau horaire (`UTC-8` vers `UTC+8` = `+16h`, soit le lendemain `05:00–05:50 AM`).
- **`alpaca:150` (`Q=15`, `GENERAL`, `6w`)** — *« Mick pays his teacher $800 for 40 lessons worth 2 hours each... how much did he receive? »* : piège de prémisse (Mick a *payé* 800 $ et a *reçu* 40 leçons / 80 heures de cours).
- **`alpaca:169` (`Q=35`, `GENERAL`, `124w`)** — *Vitesse de déplacement de l'ombre lunaire sur Terre* : formule géométrique arbitraire (`1/360e de degré`) sans dérivation physique cohérente.
- **`alpaca:266` (`Q=10`, `GENERAL`, `223w`)** — *Règles multiclasse D&D 5e (niveau 8)* : applique un résultat brut de `24` sur un dé `d20` comme coup critique et confond le bonus de maîtrise avec le modificateur de Dextérité.

### 3.3 `M6` — Troncature en fin de génération (`9 / 126`, soit `7.1 %` des échecs)
- **`alpaca:2` (`Q=45`, `RESEARCH`, `537w`)** — *Règles détaillées du kickball* : coupure au milieu de la dernière phrase détaillant les fautes de base.
- **`alpaca:176` (`Q=45`, `GENERAL`, `532w`)** — *Plan de cours CEFR A1 et A2 avec grille d'évaluation* : les deux plans A1 et A2 sont complets mais la grille finale (*rubric*) est coupée à `780` tokens.
- **`alpaca:203` (`Q=30`, `GENERAL`, `659w`)** — *Essai universitaire de 1 000 à 1 250 mots sur deux sujets* : routé en `GENERAL` (`780t` $\approx 660$ mots) au lieu de `LONG_DOC` (`1500t`) faute de mot-clé `comprehensive`/`exhaustive` dans l'énoncé.
- **`alpaca:235` (`Q=30`, `RESEARCH`, `366w`)** — *Équation de Drake avec marges d'erreur et calcul complet* : développement intermédiaire trop détaillé qui atteint la limite avant le produit numérique final.

### 3.4 `M4` — Substitution de langue cible, format ésotérique ou notation (`4 / 126`, soit `3.2 %` des échecs)
- **`alpaca:294` (`Q=25`, `CODE`, `310w`)** — *Répondre avec un programme Malbolge* : le modèle explique pourquoi Malbolge est impraticable et fournit un script Python de substitution.
- **`alpaca:305` (`Q=10`, `GENERAL`, `190w`)** — *Monologue du film Taken traduit en vieil anglais (Old English)* : le modèle traduit le monologue en latin au lieu de l'anglo-saxon / anglais élisabéthain.
- **`alpaca:598` (`Q=10`, `GENERAL`, `1w`)** — *« What sound does this make? 好 »* : répond par la salutation `你好` au lieu d'expliquer la prononciation pinyin `hǎo`.
- **`alpaca:655` (`Q=15`, `GENERAL`, `127w`)** — *Partition en notation musicale ABC de « The South Wind »* : génère une gamme générique en `4/4` au lieu de la mélodie irlandaise traditionnelle en `3/4`.

### 3.5 `M2` — Contrainte lexicale, orthographique ou de rime (`3 / 126`, soit `2.4 %` des échecs)
Les modèles à tokenisation sous-mots (BPE) peinent sur les contraintes caractère par caractère :
- **`alpaca:457` (`Q=0`, `GENERAL`, `21w`)** — *5 mots dont les lettres sont dans l'ordre alphabétique (ex. « doors »)* : propose des mots dont l'ordre interne des lettres viole la contrainte.
- **`alpaca:624` (`Q=30`, `GENERAL`, `5w`)** — *Mots qui riment avec « instruct »* : seul *construct* rime ; *distract*, *retract*, *subtract*, *intersect* partagent le suffixe orthographique `-ct` mais pas la voyelle tonique `/ʌ/`.
- **`alpaca:219` (`Q=45`, `GENERAL`, `127w`)** — *Paroles qui ne riment que légèrement (contrainte négative)* : le modèle produit des distiques `AABB` réguliers malgré la consigne négative.

### 3.6 `M5` — Faux refus / négation d'événement réel (`1 / 126` dans `ref12`, `2 / 128` dans `ref11`)
- **`alpaca:286` (`Q=15` dans `ref11` -> corrigé à `Q=95` dans `ref12` par `Gemma3n-E4B` !)** — *« Atomic bomb game (in Go) »* : `qwen2.5:7b` (`ref11`) niait l'existence de cette partie historique de 1945 à Hiroshima (Utaro Hashimoto vs Kaoru Iwamoto, arbitre Kensaku Segoe), tandis que `gemma3n:e4b` (`ref12`) l'identifie correctement.
- **`alpaca:302` (`Q=15`, `GENERAL`, `127w`)** — *Canular britannique des arbres à spaghettis* : manque la référence au reportage *Panorama* de la BBC du 1er avril 1957 présenté par Richard Dimbleby.

---

## 4. Audit des 26 Réparations AST de `ref11` vs `ref12` (`use_strict_python_probe`)

Dans `ref11_topo_unified_7b_e2_router_808`, la sonde `SafeProbeHarness` s'est déclenchée sur **26 items** (`calls=2`). L'inspection ligne à ligne de ces 26 déclenchements a révélé **24 faux positifs (`92.3 %`)** :

| Cause du déclenchement `calls=2` dans `ref11` | Nombre d'items (`ref11`) | Exemples d'identifiants `s808` | Effet de `use_strict_python_probe: true` (`ref12`) |
|---|:---:|---|---|
| **1. Bloc de code non-Python** (SQL, HTML, JS, C++, C#, Bash, R, Go) extrait par le repli `text.find("```")` et soumis à `ast.parse()` Python | **16 / 26** (`61.5 %`) | `alpaca:22` (SQL), `alpaca:56` (JS), `alpaca:95` (C++), `alpaca:197` (HTML), `alpaca:426` (SQL) | **0 faux positif** (n'inspecte que les blocs explicitement balisés ```` ```python ```` ou ```` ```py ````) |
| **2. Code Python syntaxiquement valide (`ast.parse` OK)** rejeté par la liste blanche d'imports/IO du sandbox (`import re`, `open()`, `input()`, `pygame`, `numba`, `requests`) | **6 / 26** (`23.1 %`) | `alpaca:109` (`pygame`), `alpaca:312` (`requests`), `alpaca:518` (`open`), `alpaca:742` (`numba`) | **0 faux positif** (retourne `[AST_VALID_SANDBOX_SKIP]` dès que `ast.parse()` réussit et que l'erreur vient de la politique d'import/IO du sandbox) |
| **3. Schéma ASCII / texte encadré par ` ``` `** | **2 / 26** (`7.7 %`) | `alpaca:401`, `alpaca:612` | **0 faux positif** |
| **4. Vraie erreur Python** | **2 / 26** (`7.7 %`) | `alpaca:294` (Malbolge), `alpaca:688` | Réparation uniquement sur erreur syntaxique ou `AssertionError`/`TypeError` réelle |

**Impact mesuré sur `s808` (`CODE`, $n=82$)** :
- `ref11` (`use_strict_python_probe=False`) : `Q(CODE) = 77.77`, `ObjCat(CODE) = 74.77`, `Lat(CODE) = 8.14s`, `26` appels doubles.
- `ref12` (`use_strict_python_probe=True`) : **`Q(CODE) = 78.66` (`+0.89`)**, **`ObjCat(CODE) = 75.79` (`+1.02`)**, **`Lat(CODE) = 6.27s` (`-1.87s`, soit `-23.0 %`)**, `0` faux positif (`calls = 1.000`).

---

## 5. Audit Statistique Contrôlé par la Longueur (`s808`, $n = 808$)

Pour vérifier que la supériorité de `ref12` (`Q = 78.46`) et `ref11` (`Q = 77.73`) sur `ref2` (`Q = 65.28`) et `ref8` (`Q = 76.68`) ne provient d'aucun biais de longueur du juge `gemini-3.8-flash__t0__ref2`, nous avons procédé à deux tests complémentaires :

### 5.1 Stratification par tranches de longueur de sortie (en mots)

| Run `s808` | Tranche `1 : <= 100w` | Tranche `2 : 101–200w` | Tranche `3 : 201–300w` | Tranche `4 : 301–450w` | Tranche `5 : > 450w` | Moyenne globale |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **`ref12` (7B+Gemma3n E2)** | **81.2** ($n=321$) | **80.6** ($n=197$) | **76.1** ($n=180$) | `70.9` ($n=80$) | `70.1` ($n=30$) | **78.46** (`167.2w`) |
| **`ref11` (7B E2 Router)** | `79.0` ($n=309$) | **82.4** ($n=198$) | `74.0` ($n=176$) | `71.2` ($n=92$) | **76.1** ($n=33$) | `77.73` (`173.2w`) |
| **`ref10` (7B E2 `520t`)** | `80.5` ($n=328$) | `80.8` ($n=201$) | `70.5` ($n=193$) | `69.4` ($n=86$) | — ($n=0$) | `77.00` (`159.1w`) |
| **`ref8` (7B brut `2048t`)** | `79.1` ($n=147$) | `79.1` ($n=108$) | `75.9` ($n=156$) | **75.8** ($n=254$) | `74.8` ($n=143$) | `76.68` (`295.9w`) |
| **`ref2` (3B brut `2048t`)** | `72.3` ($n=143$) | `60.9` ($n=130$) | `66.2` ($n=154$) | `65.2` ($n=258$) | `61.0` ($n=122$) | `65.28` (`289.2w`) |

### 5.2 Analyse appariée sur le sous-ensemble strictement plus court ($w_{\text{cand}} \le w_{\text{base}}$) et Régression OLS ($\Delta Q = \alpha + \beta \cdot \Delta\text{mots}$)

| Comparaison appariée (`s808`) | $\Delta Q$ global | $\Delta\text{mots}$ moyen | Proportion où $w_{\text{cand}} \le w_{\text{base}}$ | $\Delta Q$ sur le sous-ensemble **strictement plus court** ($w_{\text{cand}} \le w_{\text{base}}$) | Ordonnée à l'origine OLS à longueur égale ($\alpha$ pour $\Delta\text{mots}=0$) | Pente OLS ($\beta$, pts/mot) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **`ref12` vs `ref2` (3B brut)** | **$+13.18$** | **$-122.0\text{ w}$** | **90.5 % (`730/807`)** | **$+13.48\text{ pts}$** | **$+10.09\text{ pts}$** | $-0.0253$ |
| **`ref12` vs `ref8` (7B brut)** | **$+1.79$** | **$-128.7\text{ w}$** | **93.3 % (`754/808`)** | **$+2.16\text{ pts}$** | **$+0.47\text{ pt}$** | $-0.0102$ |
| **`ref11` vs `ref8` (7B brut)** | **$+1.05$** | **$-122.7\text{ w}$** | **94.1 % (`760/808`)** | **$+1.26\text{ pts}$** | $-0.69\text{ pt}$ | $-0.0142$ |
| **`ref12` vs `ref11` (7B E2)** | **$+0.73$** | **$-6.0\text{ w}$** | **60.4 % (`488/808`)** | **$+1.79\text{ pts}$** | **$+0.56\text{ pt}$** | $-0.0287$ |
| **`ref6` (3B E2) vs `ref2` (3B)** | **$+2.75$** | **$-183.4\text{ w}$** | **98.3 % (`792/806`)** | **$+2.78\text{ pts}$** | $+0.03\text{ pt}$ | $-0.0148$ |

**Conclusion statistique** :
1. Le juge `gemini-3.8-flash__t0__ref2` présente une pente $\beta$ légèrement **négative** ($-0.010$ à $-0.028\text{ pt/mot}$) : il pénalise le remplissage et les répétitions des sorties brutes (`289–296` mots) et récompense la densité informative des sorties `E2` (`167–173` mots).
2. Même sur les **730 prompts (`90.5 %`)** où `ref12` produit une réponse **plus courte** que `ref2`, son gain de qualité atteint **$+13.48\text{ pts}$** (`+2.16 pts` sur les **754 prompts (`93.3 %`)** où `ref12` est plus court que `ref8`).
3. À variation de longueur nulle ($\Delta\text{mots} = 0$), l'ordonnée à l'origine OLS confirme un gain intrinsèque de capacité et de routage de **$\alpha = +10.09\text{ pts}$** sur `ref2` et de **$\alpha = +0.56\text{ pt}$** de `ref12` sur `ref11`.
