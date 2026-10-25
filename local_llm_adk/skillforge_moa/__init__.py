"""SkillForge MoA — MoA 100 % local piloté par des skills sur disque (ADK, ToolForge, JTMS, CoT/GoT).

Le code de ce paquet est un interpréteur générique : le workflow, les prompts (skills), les rôles, les budgets, les
seuils et les modèles sont lus dans `moa_repo/` (voir `config.py`). Aucune connaissance d'une tâche particulière.

Ordre d'import : le registre des architectures (`local_llm_adk.architectures`) importe `engine`, qui importe
`base_architecture`. Charger le registre d'abord, quel que soit le sous-module demandé en premier, évite l'import
circulaire (`engine` partiellement initialisé quand le registre le référence).
"""
import local_llm_adk.architectures  # noqa: F401  (voir l'ordre d'import ci-dessus)


def __getattr__(name):
    if name == "SkillForgeMoA":
        from local_llm_adk.skillforge_moa.engine import SkillForgeMoA

        return SkillForgeMoA
    raise AttributeError(name)
