# 📜 Agent Guidelines & Mandatory Hooks

## 🔄 Règle Impérative : Maintenance Automatique de `_rapport_index.md`

À chaque fois qu'un rapport de benchmark, de recherche, d'architecture ou d'évaluation (fichier `.md` dans `output/`, `work/` ou à la racine) est créé ou modifié :
1. **Exécuter impérativement** le script de réindexation :
   ```bash
   .venv/bin/python build_rapport_index.py
   ```
2. **Vérifier** que `_rapport_index.md` (à la racine) et `output/_rapport_index.md` ont bien été mis à jour avec le titre, la date, la taille et le résumé du nouveau rapport.
3. Ne jamais laisser un nouveau rapport non indexé dans l'index chronologique.
