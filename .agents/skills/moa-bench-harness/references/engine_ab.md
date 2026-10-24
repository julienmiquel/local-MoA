# Harnais A/B des moteurs d'inférence (`engine_ab.py`)

**Script** : [`../scripts/engine_ab.py`](../scripts/engine_ab.py)
**Tests unitaires** : [`../../../../tests/test_engine_ab.py`](../../../../tests/test_engine_ab.py)

## Objectif

Comparer en direct (`live`) le serveur C++ (`llama-server`) et le serveur Rust (`llama-server-rs`) à configuration strictement contrôlée, en réponse au point 7 de la revue critique du 2026-10-24 :

1. **Source unique de configuration (`DEFAULT_CONFIG`)** : les deux lignes de commande et le corps JSON `/v1/chat/completions` dérivent d'un seul dictionnaire. Toute asymétrie de drapeau (`--cache-ram`, `--swa-full`, `-kvu`, décodage spéculatif, `seed`, `top-k`, `top-p`, `min-p`) est explicitement recensée dans la table d'audit des options et dans le JSON de sortie.
2. **Ordre entrelacé ABBA et serveur neuf par cellule** : chaque cellule `(répétition, température, moteur)` démarre un processus serveur neuf (table n-gram et cache de prompts vides), exécute 1 requête d'échauffement écartée, puis mesure la suite en **première exposition** (aucune contamination de la table spéculative par une passe antérieure).
3. **Mémoire complète (poids mappés inclus)** : relève `rss_bytes`, `phys_footprint_bytes` et les régions `vmmap` (poids `.gguf` mappés, Metal/IOKit, tas) sur l'arbre de processus complet (routeur + enfants pour le C++), ainsi que l'allocation GPU `ioreg`.
4. **Parité des sorties à $T=0$ et statistiques appariées** : vérifie l'identité exacte des textes et la position du premier token divergent à $T=0$, publie toutes les répétitions et calcule les médianes et IC95 % bootstrap hiérarchiques. Tant que l'IC95 % contient 0, le verdict est `no difference established`.

## Commandes types

```bash
H=.agents/skills/moa-bench-harness/scripts

# Audit à sec des drapeaux et du plan ABBA (sans démarrer de serveur)
.venv/bin/python $H/engine_ab.py --model gemma4:26b-a4b --suite dev42 --limit 10 --reps 5 --dry-run

# Exécution live complète (quand le port d'évaluation est libre)
.venv/bin/python $H/engine_ab.py --model gemma4:26b-a4b --suite dev42 --limit 10 --reps 5

# Régénération du rapport Markdown à partir d'un JSON existant
.venv/bin/python $H/engine_ab.py --report-from output/<YYYY-MM-DD_HHMM>_engine_ab_<sujet>.json
```
