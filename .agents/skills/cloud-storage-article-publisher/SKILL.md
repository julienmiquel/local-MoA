---
name: cloud-storage-article-publisher
description: >-
  Met à jour, compile, vérifie (zéro image manquante, zéro référence assistant familial,
  glossaire interactif JSON valide, validation AST/Markdown) et publie les deux versions
  bilingues FR (`site/dist/index.html`, `site/dist/index_fr.html`) et EN (`site/dist/index_en.html`)
  de l'article de synthèse MoA locale sur le bucket Google Cloud Storage
  (`gs://customer-demo-01-moa-research/`). Activer systématiquement dès que l'utilisateur
  demande de mettre à jour, construire ou publier l'article ou le site de lecture sur Cloud Storage.
license: Apache-2.0
metadata:
  version: v2.0
  author: Antigravity AI
---

# ☁️ `cloud-storage-article-publisher` — Mise à Jour & Publication Bilingue (FR / EN) sur Google Cloud Storage

Ce skill orchestre la mise à jour éditoriale, la compilation autonome (46 images WebP + audio MP3 inlinés en `data:` URI, 684 infobulles interactives) et la publication sur Google Cloud Storage des deux éditions (FR et EN) de l'article de lecture unique du projet `local-llm` :
- **Édition Française (FR)** : `https://storage.cloud.google.com/customer-demo-01-moa-research/index.html` (et `index_fr.html`)
- **Édition Anglaise (EN)** : `https://storage.cloud.google.com/customer-demo-01-moa-research/index_en.html`
- **Bucket GCS cible** : `gs://customer-demo-01-moa-research` (Projet GCP : `customer-demo-01`, Compte : `julien-dev@julienmiquel.altostrat.com`)

---

## 🏗️ Architecture des Fichiers Sources (`site/`)

| Fichier | Rôle |
|---|---|
| [`site/glossary_and_i18n.py`](../../../site/glossary_and_i18n.py) | Définit `DOCS_SPEC` (42 rapports avec titres bilingues FR/EN, sans aucun rapport sur l'assistant familial), `strip_family_refs()`, et les 25 familles de termes du glossaire interactif (`GLOSSARY_TERMS` FR & EN) injectées sous forme de `<span class="term-tip" data-term="...">`. |
| [`site/build_site.py`](../../../site/build_site.py) | Compile les 42 rapports via `marked --gfm`, compresse et inline les 46 images en WebP (`cwebp -q 78 -resize 1400 0`), annote les termes techniques et génère `site/dist/index.html` (FR), `site/dist/index_fr.html` (FR) et `site/dist/index_en.html` (EN). |
| [`site/template.html`](../../../site/template.html) | Gabarit HTML/CSS/JS Français : guide « Comprendre en 2 minutes », tableau comparatif cliquable, **13 Fiches Architectures en 3 piliers** (*Concept & Schéma*, *Théorie Mathématique*, *Implémentation Concrète*), popover interactif `#term-popover` (survol + clic pour épingler) et zoom d'image `#img-lightbox`. |
| [`site/template_en.html`](../../../site/template_en.html) | Gabarit HTML/CSS/JS Anglais complet : traduction intégrale du guide, des tableaux, des 13 Fiches Architectures en 3 piliers, du glossaire et des popups interactifs. |
| [`site/publish.sh`](../../../site/publish.sh) | Wrapper shell qui délègue à [`scripts/publish_article.py`](scripts/publish_article.py). |
| [`scripts/publish_article.py`](scripts/publish_article.py) | Script Python validé AST qui audite `DOCS`, exécute [`build_rapport_index.py`](../../../build_rapport_index.py), compile les éditions FR et EN, vérifie `missing_images == 0`, `family_refs == 0`, valide le JSON `#glossary-data` et publie `index.html`, `index_fr.html` et `index_en.html` sur GCS. |


---

## 🔄 Procédure Standard en 4 Étapes

### Étape 1 — Audit des Nouveaux Rapports & Validation Markdown (`--audit`)

Avant de modifier le site, inspecter quels rapports récents de `output/` ne figurent pas encore dans `DOCS` et vérifier que tous les rapports existants de `DOCS` passent [`ast_validate.py`](../python-ast-guard/scripts/ast_validate.py) :

```bash
.venv/bin/python .agents/skills/cloud-storage-article-publisher/scripts/publish_article.py --audit
```

### Étape 2 — Mise à Jour Éditoriale (`site/build_site.py` & `site/template.html`)

Lorsqu'une nouvelle campagne ou hypothèse majeure (`H-YYYYMMDD-XX`) a été tranchée :
1. **Ajouter le(s) nouveau(x) rapport(s) `.md` dans `DOCS`** de [`site/build_site.py`](../../../site/build_site.py) :
   - Groupe `"projet"` pour les bilans expérimentaux, validations holdout et ablations P1/P2/P3 (placés en tête de liste par ordre chronologique inverse).
   - Groupe `"pistes"` pour les explorations Co-Scientist / GDKRE.
   - Groupe `"sota"` pour les analyses d'état de l'art et synthèses de corpus (ex. Tech Café).
2. **Mettre à jour la synthèse en tête de [`site/template.html`](../../../site/template.html)** :
   - `.hero` (`kicker`, `h1.hero-title`, `p.lede`) et `#h-status` (*Le constat en N points clés*) avec les scores exacts ($Q$, $\text{ObjCat}$, IC95, $p$-value, sonde G4 `ECHO`).
   - `#h-refs` et `#h-scorecards` (ajouter ou mettre à jour la Score Card du nouveau champion avec un lien `#<doc_id>` vers la section du rapport).
   - `#h-next` (liste numérotée des hypothèses tranchées `ADOPT` / `REJECT`) et `#h-sota` (lois empiriques établies).

### Étape 3 — Compilation & Contrôle Qualité Local (`--build-only`)

Tester la génération de `site/dist/index.html` sans uploader sur GCP :

```bash
.venv/bin/python .agents/skills/cloud-storage-article-publisher/scripts/publish_article.py --build-only
```

Ce mode vérifie automatiquement :
- La mise à jour préalable de [`_rapport_index.md`](../../../_rapport_index.md) via [`build_rapport_index.py`](../../../build_rapport_index.py).
- **0 image absente** (`title="image absente"` = 0) : toutes les images Mermaid (`*_mermaid.png`) et infographies (`*_infographic.jpg`) référencées dans les rapports sont converties en WebP et encodées en base64 dans `site/dist/index.html` (indispensable car `storage.cloud.google.com` sert chaque objet avec des paramètres d'authentification à usage unique qui cassent les URL relatives d'images).
- La présence effective de chaque `<section id="<doc_id>">` déclarée dans `DOCS`.

### Étape 4 — Publication sur Google Cloud Storage (`--publish`)

Publier `site/dist/index.html` sur `gs://customer-demo-01-moa-research/index.html` (et vérifier l'objet distant via `gcloud storage ls -l`) :

```bash
.venv/bin/python .agents/skills/cloud-storage-article-publisher/scripts/publish_article.py --publish
```

Options supplémentaires :
- `--include-podcast` : ré-uploade également `site/dist/podcast_statut_projet.mp3` (15,6 Mo) si le fichier audio a changé.
- `--bucket gs://...` / `--project ...` / `--account ...` : surcharge les paramètres GCP par défaut.

---

## 🛡️ Garde-Fous Obligatoires

1. **Attribution GCP (`enforcing-resource-attribution`)** : tout appel `gcloud` exécuté par [`scripts/publish_article.py`](scripts/publish_article.py) ou [`site/publish.sh`](../../../site/publish.sh) injecte automatiquement `CLOUDSDK_METRICS_ENVIRONMENT="... datacloud.antigravity"`.
2. **Vérification Auth GCP (`google-cloud-auth-verification`)** : `verify_gcp_auth()` vérifie `gcloud auth list --format=json` avant tout upload et s'arrête proprement si aucun compte actif n'est disponible.
3. **Zéro Regex / Zéro Fuite / Zéro Image Manquante** : chaque rapport ajouté à `DOCS` est validé par [`ast_validate.py`](../python-ast-guard/scripts/ast_validate.py) (chemins relatifs `../output/...`, paires d'images Mermaid existantes sur disque) avant compilation.
