---
name: python-ast-guard
description: >-
  Validation systématique AST & Bytecode (`ast.parse` + `compile` + `SafeProbeHarness`) de tout code
  Python écrit, modifié ou exécuté (`.py`, cellules `.ipynb`, blocs ```python dans Markdown, et snippets
  `python -c` dans `run_command`). Activer systématiquement dès qu'un code Python est généré, édité ou
  exécuté afin de garantir ZÉRO erreur d'exécution liée à la syntaxe Python.
---

# 🛡️ `python-ast-guard` — Zéro Erreur de Syntaxe Python (Validation AST & Bytecode)

Ce skill transpose au workflow de l'agent (et aux sous-agents) le mécanisme de vérification AST utilisé en interne par le moteur MoA du dépôt ([`SafeProbeHarness`](../../../local_llm_adk/grounding/safe_probe_harness.py) et [`_verify_code_blocks_ast`](../../../local_llm_adk/architectures/adk_reference_moa.py#L223-L246)).

## 🎯 Objectif
**0 % d'erreur d'exécution liée à la syntaxe Python** (`SyntaxError`, `IndentationError`, `TabError`, `return`/`yield` hors fonction, guillemets mal échappés dans `python -c '...'`).

---

## ⚙️ Fonctionnement en 2 niveaux (Automatique + Explicite)

### 1. Garde Automatique `PreToolUse` (Hook Jetski actif en temps réel)
Le script [`ast_validate.py`](scripts/ast_validate.py) est branché en mode `--jetski-hook` sur l'événement **`PreToolUse`** (`hooks.json`) :
- **`write_to_file` (sur `*.py`)** : analyse `CodeContent` via `ast.parse()` + `compile(..., "exec")` **avant** l'écriture sur disque. Bloque immédiatement (`"decision": "deny"`) si l'arbre syntaxique est invalide.
- **`replace_file_content` / `multi_replace_file_content` (sur `*.py`)** : simule le remplacement en mémoire sur le fichier cible et vérifie que le fichier résultant compile sans erreur AST **avant** d'appliquer le diff.
- **`write_to_file` / `replace_file_content` / `multi_replace_file_content` (sur `*.md`, `*.markdown`)** :
  1. Valide l'AST de tous les blocs ` ```python ... ``` `.
  2. Vérifie que chaque bloc ` ```mermaid ... ``` ` est immédiatement suivi des **2 images obligatoires** (`MermaidImageMissingError`) : (a) l'image compilée via `render_mermaid.py` (`*_mermaid.png`) et (b) l'infographie générée par `generate_image` (`*_infographic.jpg` / `.png`).
  3. **Préfixe obligatoire du nom de fichier & Chemins relatifs (`MermaidImageNamingError` & `AbsolutePathInMarkdownError`)** :
     - Chaque fichier image référencé sous un bloc ` ```mermaid ` doit **obligatoirement commencer par le nom (stem) du fichier Markdown qui contient le flowchart**, suivi de `_`.
     - Toutes les références de fichiers et d'images dans les fichiers `.md` du dépôt doivent utiliser des **chemins relatifs au fichier `.md`** (aucun préfixe `/Users/...` ni `file:///...`).
     - Exemple dans `output/2026-10-19_1148_<sujet>.md` :
       - `![](../output/2026-10-19_1148_<sujet>_<diagramme>_mermaid.png)`
       - `![](../output/2026-10-19_1148_<sujet>_<diagramme>_infographic.jpg)`
  4. **Existence sur disque & Zéro Lien Cassé (`MermaidImageFileNotFoundError` & `BrokenMarkdownLinkError`)** :
     - Vérifie que les deux fichiers images Mermaid ainsi que **tous les liens locaux `[texte]({cible})` et images `![]({cible})`** du document Markdown existent réellement sur le disque avant d'autoriser l'écriture ou la modification (`BrokenMarkdownLinkError` bloque avec `"decision": "deny"`).
     - Résout automatiquement (`_resolve_and_autofix_local_link`) le cas où une image `<nom_du_fichier_md>_<nom>` est référencée alors que `<nom>` existe dans le même dossier, en copiant automatiquement le fichier vers le nom préfixé afin de ne jamais casser d'autres références.
- **`notebook_edit` (sur `*.ipynb`, cellules `code`)** : valide la cellule après neutralisation des magics IPython (`%`, `!`).
- **`run_command` (contenant `python -c`, un heredoc `python << 'EOF'` ou `python script.py`)** :
  1. Extrait le snippet via `shlex.split` / regex heredoc et valide son AST (`ast.parse` + `compile`) **avant** l'exécution shell (bloque les `SyntaxError`, `IndentationError` et erreurs d'échappement shell).
  2. Si le snippet inline (`python -c` ou heredoc `<< 'PY'`) est détecté par analyse AST comme un script d'inspection en **lecture seule** (`_is_readonly_inline_python`), exécute un **pré-test à blanc (`_dry_run_inline_python`, timeout 3 s)** dans le hook `PreToolUse` et **bloque la commande (`"decision": "deny"`)** si une exception d'exécution (`KeyError`, `NameError`, `TypeError`, `AttributeError`, `IndexError`, `FileNotFoundError`) se produit.

### 2. Commandes Explicites de Validation (`scripts/ast_validate.py`)

```bash
PY=.venv/bin/python
AST=.agents/skills/python-ast-guard/scripts/ast_validate.py

# 1. Valider un fichier .py ou un répertoire entier (AST + compile bytecode)
$PY $AST local_llm_adk/

# 2. Valider + auditer la sécurité lecture-seule (SafeProbeHarness / ReadOnlyASTGuard)
$PY $AST --check-safety work/mon_script.py

# 3. Valider une commande shell contenant `python -c` avant exécution
$PY $AST --cmd ".venv/bin/python -c 'import math; print(math.sqrt(2))'"

# 4. Extraire et valider tous les blocs ```python d'un rapport Markdown
$PY $AST --markdown output/mon_rapport.md
```

---

## 📏 Règles Anti-Erreur de Syntaxe pour `run_command`

1. **Ne jamais imbriquer `\"` dans un `python -c '...'` entre guillemets simples** :
   - En shell POSIX (`zsh`/`bash`), `'...'` ne traite aucun caractère d'échappement : `\"` transmet un antislash littéral `\` à Python, ce qui déclenche `SyntaxError: unexpected character after line continuation character`.
   - **Bonne pratique** : pour tout script en ligne de plus de 2 lignes ou contenant des f-strings/guillemets, utiliser systématiquement un **heredoc quoté** :
     ```bash
     .venv/bin/python - << 'PY'
     import json
     print(f"Valeur: {json.dumps({'ok': True})}")
     PY
     ```
2. **Après toute création ou modification d'un module Python critique**, exécuter :
   ```bash
   .venv/bin/python .agents/skills/python-ast-guard/scripts/ast_validate.py <chemin_du_fichier.py>
   ```
