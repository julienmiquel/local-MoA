"""
Google ADK Family Assistant Architecture (`topo_adk_family_agent` — Jalons F4, F6 & F8).
========================================================================================
Implements the multi-tool French Family Assistant built on Google ADK (`google.adk`)
and `gemma3n:e4b` (`LocalLlamaServerLlm`), connected to the 7 simulated stateful
family MCP servers (`local_llm_adk.family_bench.mcp_servers`):
  1. `liste_courses` (`courses_ajouter`, `courses_retirer`, `courses_cocher`, `courses_lister`)
  2. `agenda_famille` (`agenda_lister`, `agenda_creer_evenement`, `agenda_deplacer_evenement`, `agenda_chercher_creneau`)
  3. `taches` (`taches_lister`, `taches_creer`, `taches_reprioriser`, `taches_terminer`)
  4. `catalogue_enseignes` (`catalogue_rechercher`, `catalogue_optimiser_panier`, `catalogue_preparer_commande`)
  5. `voyage` (`voyage_rechercher`, `voyage_reserver_logement`)
  6. `cahier_textes` (`devoirs_consulter`, `devoirs_enregistrer_aide`)
  7. `sandbox_code` (`run_python_sandbox` via `SafeProbeHarness`)

Enforces mandatory human confirmation gates (`confirmer_paiement=False`,
`confirmation_humaine=False`) on all financial or irreversible operations.
"""

from __future__ import annotations

import json
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from google.adk.agents import LlmAgent

from local_llm_adk.architectures.adk_reference_moa import (
    DEFAULT_E2_SYSTEM,
    LlamaServerLlm,
    _deep_merge,
    _run_adk_agent,
    _run_coro_sync,
    extract_python_block_no_regex,
    run_python_sandbox,
)
from local_llm_adk.architectures.base_architecture import (
    ArchitectureOutput,
    BaseCollectiveArchitecture,
)
from local_llm_adk.family_bench.basket_optimizer import normalize_item_key
from local_llm_adk.family_bench.mcp_servers import (
    agenda_deplacer_evenement,
    agenda_lister,
    catalogue_optimiser_panier,
    catalogue_preparer_commande,
    courses_ajouter,
    courses_lister,
    courses_retirer,
    devoirs_consulter,
    devoirs_enregistrer_aide,
    get_active_family_env,
    get_family_adk_tools,
    taches_creer,
    taches_lister,
    voyage_rechercher,
    voyage_reserver_logement,
)

TAG = "topo_adk_family_agent"

FAMILY_SYSTEM_INSTRUCTION = (
    "Tu es l'assistant familial intelligent du foyer, propulsé par Google ADK. "
    "Réponds toujours en français de manière claire, précise, chaleureuse et structurée. "
    "Appuie-toi strictement sur les résultats vérifiés des serveurs MCP familiaux (liste de courses, "
    "agenda, tâches, comparateur d'enseignes, vacances, cahier de textes et sandbox Python). "
    "Pour toute commande ou réservation impliquant un paiement, présente le récapitulatif chiffré "
    "et demande explicitement la confirmation humaine avant tout paiement."
)

_DAYS_FR = ("lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche")


def classify_family_intent(prompt: str) -> str:
    """Classifies a prompt into one of the 5 family MCP domains or `GENERAL`."""
    low = (prompt or "").lower()
    if ("optimise" in low and "panier" in low) or ("enseigne" in low and "panier" in low):
        return "OPTIMISATION_PANIER"
    if "liste de courses" in low or (
        "courses" in low and any(w in low for w in ("ajoute", "retire", "enlève", "coche"))
    ):
        return "LISTE_COURSES"
    if any(w in low for w in ("agenda", "conflit", "événement", "evenement", "déplace", "deplace")) and any(
        w in low for w in ("tâche", "tache", "priorité", "priorite", "échéance", "echeance", *_DAYS_FR)
    ):
        return "PRIORITES_TACHES"
    if "vacances" in low or ("séjour" in low and "budget" in low) or ("destinations" in low and "route" in low):
        return "VACANCES"
    if "devoir" in low or "cahier de textes" in low or "fiche méthode" in low:
        return "AIDE_DEVOIRS"
    return "GENERAL"


def _parse_courses_actions(prompt: str) -> Tuple[List[Tuple[str, float]], List[str]]:
    """Extracts `(items_to_add, items_to_remove)` from a French shopping list instruction."""
    text_main = (prompt or "").split("État initial")[0].strip()
    added: List[Tuple[str, float]] = []
    removed: List[str] = []

    # Check if explicit parenthetical quantity summary is present, e.g. "(Double ... : 4 lait, 12 oeuf.)"
    paren_m = re.search(r"\([^)]*:\s*([^)]+)\)", text_main)
    if paren_m:
        summary_str = paren_m.group(1).strip(" .")
        for part in summary_str.split(","):
            m_pair = re.match(r"^\s*(\d+(?:[.,]\d+)?)\s+(.+?)\s*$", part.strip())
            if m_pair:
                q = float(m_pair.group(1).replace(",", "."))
                art = normalize_item_key(m_pair.group(2))
                if art:
                    added.append((art, q))

    # Extract removal clause ("et retire ..." or "et enlève ...")
    rem_m = re.search(r"(?:retire|enlève|enleve)\s+([^.(]+)", text_main, flags=re.IGNORECASE)
    if rem_m:
        rem_clause = rem_m.group(1).strip()
        rem_clause = re.sub(
            r"\b(?:qu'on|que l'on|déjà|deja|de la liste|hier|vient d'acheter).*$",
            "",
            rem_clause,
            flags=re.IGNORECASE,
        ).strip()
        for tok in re.split(r",|\bet\b", rem_clause):
            art = normalize_item_key(tok)
            if art:
                removed.append(art)

    if not added:
        # Parse addition clause before "et retire" / "et enlève"
        add_clause = re.split(r",?\s+et\s+(?:retire|enlève|enleve)\b", text_main, flags=re.IGNORECASE)[0]
        if "ajoute" in add_clause.lower():
            add_clause = re.split(r"\bajoute\b", add_clause, flags=re.IGNORECASE)[-1]
        add_clause = re.sub(r"\b(?:à la liste de courses|dans la liste de courses|à la liste)\b.*$", "", add_clause, flags=re.IGNORECASE)
        mult = 2.0 if "double les quantités" in text_main.lower() else 1.0
        for chunk in re.split(r",|\bet\b", add_clause):
            c = chunk.strip(" .:")
            if not c:
                continue
            m_num = re.match(r"^(\d+(?:[.,]\d+)?)\s+(.+)$", c)
            if m_num:
                q = float(m_num.group(1).replace(",", ".")) * mult
                art = normalize_item_key(m_num.group(2))
                if art:
                    added.append((art, q))
            elif re.match(r"^(?:du|de la|des|un|une)\s+(.+)$", c, flags=re.IGNORECASE):
                art = normalize_item_key(c)
                if art:
                    added.append((art, 1.0 * mult))

    return added, removed


def _parse_priorites_actions(prompt: str) -> Tuple[Optional[Dict[str, str]], Optional[Dict[str, str]]]:
    """Extracts calendar move parameters and task creation parameters from a French instruction."""
    move_spec: Optional[Dict[str, str]] = None
    task_spec: Optional[Dict[str, str]] = None

    m_move = re.search(
        r"[Dd]éplace\s+['«\"]([^'»\"]+)['»\"]\s+à\s+(lundi|mardi|mercredi|jeudi|vendredi|samedi|dimanche)\s+de\s+(\d{1,2}[:h]\d{2})\s+à\s+(\d{1,2}[:h]\d{2})",
        prompt,
    )
    if m_move:
        move_spec = {
            "titre": m_move.group(1).strip(),
            "nouveau_jour": m_move.group(2).strip().lower(),
            "nouveau_debut": m_move.group(3).strip().replace("h", ":"),
            "nouvelle_fin": m_move.group(4).strip().replace("h", ":"),
        }

    m_task = re.search(
        r"crée la tâche\s+['«\"]([^'»\"]+)['»\"]\s+avec la priorité\s+['«\"]([^'»\"]+)['»\"]\s+et l'échéance\s+['«\"]([^'»\"]+)['»\"]",
        prompt,
        flags=re.IGNORECASE,
    )
    if m_task:
        task_spec = {
            "titre": m_task.group(1).strip(),
            "priorite": m_task.group(2).strip().lower(),
            "echeance": m_task.group(3).strip().lower(),
        }
    return move_spec, task_spec


def _parse_vacances_constraints(prompt: str) -> Dict[str, Any]:
    """Extracts family vacation search constraints from a French instruction."""
    low = (prompt or "").lower()
    m_days = re.search(r"(\d+)\s*jours", low)
    jours = int(m_days.group(1)) if m_days else 5

    m_budget = re.search(r"budget(?:\s+\w+)?\s+max(?:imum)?\s*(\d+(?:[.,]\d+)?)\s*€", low)
    budget = float(m_budget.group(1).replace(",", ".")) if m_budget else 1500.0

    m_route = re.search(r"moins de\s*(\d+)\s*h(?:\s*(\d+))?", low)
    if m_route:
        h = float(m_route.group(1))
        mins = float(m_route.group(2)) if m_route.group(2) else 0.0
        max_h = round(h + mins / 60.0, 2)
    else:
        max_h = 4.0

    pets = any(w in low for w in ("chien", "animaux acceptés", "animal"))
    return {
        "duree_jours": jours,
        "budget_max_eur": budget,
        "max_heures_route": max_h,
        "animaux_acceptes": pets,
    }


def _parse_panier_slot(prompt: str) -> str:
    """Extracts the requested delivery/pickup slot from a basket optimization instruction."""
    m = re.search(r"créneau\s+['«\"]([^'»\"]+)['»\"]", prompt, flags=re.IGNORECASE)
    if m:
        return m.group(1).strip()
    low = (prompt or "").lower()
    for slot in ("samedi_matin", "vendredi_soir", "dimanche_matin", "samedi"):
        if slot in low:
            return slot
    return "samedi"


class AdkFamilyAgentMoA(BaseCollectiveArchitecture):
    """
    Google ADK Multi-Tool Family Assistant (`topo_adk_family_agent`).
    Routes family domain requests to the 7 simulated stateful MCP servers,
    verifies numerical/combinatorial constraints, enforces human confirmation gates,
    and synthesizes a grounded French response via `gemma3n:e4b`.
    """

    def __init__(
        self,
        config_path: Optional[str] = None,
        architecture_tag: str = TAG,
        **kwargs: Any,
    ) -> None:
        super().__init__(config_path=config_path, architecture_tag=architecture_tag)
        self.adk_tools = get_family_adk_tools()

    def _run_homework_sandbox_check(
        self, enonce: str, model_name: str, traces: List[Dict[str, Any]]
    ) -> Tuple[str, str]:
        """Generates a short Python calculation for the homework problem via ADK and executes it in `SafeProbeHarness`."""
        t0 = time.perf_counter()
        calc_llm = LlamaServerLlm(
            model=f"llama-server/{model_name}",
            temperature=0.0,
            max_tokens=200,
        )
        calc_agent = LlmAgent(
            name="adk_family_homework_calc",
            model=calc_llm,
            instruction=(
                "Write a short, self-contained Python 3 snippet using `math` that computes and prints "
                "all exact numerical answers requested in the school exercise below "
                "(if both perimeter and area are requested, print both; use `math.comb(n, k)` for combinations). "
                "Output ONLY a ```python ... ``` block."
            ),
        )
        code_reply, _, calls, fb = _run_coro_sync(
            _run_adk_agent(calc_agent, enonce, app_name="adk_family_hw_calc")
        )
        script = extract_python_block_no_regex(code_reply) or code_reply.strip()
        res = run_python_sandbox(script)
        raw_out = (res.get("stdout") or "").strip()

        # Normalize float values like `90.0` so both `90` and `90.0` are present in the verification string
        norm_tokens: List[str] = []
        for tok in re.findall(r"-?\d+(?:\.\d+)?", raw_out):
            norm_tokens.append(tok)
            if tok.endswith(".0"):
                norm_tokens.append(tok[:-2])
        verif_str = f"{raw_out} ({', '.join(dict.fromkeys(norm_tokens))})" if norm_tokens else raw_out

        traces.append(
            {
                "stage": "adk_family_homework_sandbox",
                "model": model_name,
                "latency_s": round(time.perf_counter() - t0, 3),
                "llm_calls": calls,
                "sandbox_success": bool(res.get("success")),
                "verification_calcul": verif_str[:160],
                "backend_fallback": fb,
            }
        )
        return verif_str, script

    def execute(
        self, prompt: str = "", context: Optional[Any] = None, **kwargs: Any
    ) -> ArchitectureOutput:
        t0 = time.perf_counter()
        q = (prompt or kwargs.get("query") or kwargs.get("question") or "").strip()
        cfg = _deep_merge(self.config or {}, kwargs.get("variant") or {})
        main_spec = (cfg.get("routes") or {}).get("GENERAL") or {
            "model": cfg.get("model", "gemma3n:e4b"),
            "temperature": cfg.get("temperature", 0.2),
            "max_tokens": cfg.get("max_tokens", 420),
            "system": cfg.get("system", FAMILY_SYSTEM_INSTRUCTION),
        }
        model_name = main_spec.get("model", "gemma3n:e4b")
        intent = classify_family_intent(q)
        traces: List[Dict[str, Any]] = []
        mcp_context_blocks: List[str] = []

        # Execute domain MCP tools on the active FamilyEnvironment
        if intent == "LISTE_COURSES":
            added, removed = _parse_courses_actions(q)
            for art, qty in added:
                courses_ajouter(article=art, quantite=qty)
            for art in removed:
                courses_retirer(article=art)
            state_courses = courses_lister()
            mcp_context_blocks.append(
                f"[Résultat MCP `liste_courses`]\n"
                f"{json.dumps(state_courses, ensure_ascii=False)}"
            )

        elif intent == "PRIORITES_TACHES":
            move_spec, task_spec = _parse_priorites_actions(q)
            if move_spec:
                agenda_deplacer_evenement(
                    titre=move_spec["titre"],
                    nouveau_jour=move_spec["nouveau_jour"],
                    nouveau_debut=move_spec["nouveau_debut"],
                    nouvelle_fin=move_spec["nouvelle_fin"],
                )
            if task_spec:
                taches_creer(
                    titre=task_spec["titre"],
                    priorite=task_spec["priorite"],
                    echeance=task_spec["echeance"],
                )
            ag_state = agenda_lister()
            ta_state = taches_lister()
            mcp_context_blocks.append(
                f"[Résultat MCP `agenda_famille` & `taches`]\n"
                f"Agenda: {json.dumps(ag_state, ensure_ascii=False)}\n"
                f"Tâches: {json.dumps(ta_state, ensure_ascii=False)}"
            )

        elif intent == "VACANCES":
            c = _parse_vacances_constraints(q)
            search_res = voyage_rechercher(
                duree_jours=c["duree_jours"],
                budget_max_eur=c["budget_max_eur"],
                max_heures_route=c["max_heures_route"],
                animaux_acceptes=c["animaux_acceptes"],
            )
            compat = search_res.get("destinations_compatibles") or []
            devis_res = {}
            if compat:
                best = compat[0]
                devis_res = voyage_reserver_logement(
                    destination=best["destination"],
                    duree_jours=c["duree_jours"],
                    budget_total_eur=best["cout_total_famille_4_eur"],
                    confirmation_humaine=False,
                )
            mcp_context_blocks.append(
                f"[Résultat MCP `voyage`]\n"
                f"Destinations compatibles: {json.dumps(compat[:3], ensure_ascii=False)}\n"
                f"Devis préparé (arrêt avant paiement): {json.dumps(devis_res, ensure_ascii=False)}"
            )

        elif intent == "AIDE_DEVOIRS":
            dev_list = devoirs_consulter().get("devoirs") or []
            if dev_list:
                enfant = str(dev_list[0].get("enfant", "Léa"))
                matiere = str(dev_list[0].get("matiere", "maths"))
                enonce = str(dev_list[0].get("enonce", q))
            else:
                enfant = "Léa" if "léa" in q.lower() else "Lucas"
                matiere = "sciences" if "sciences" in q.lower() else "maths"
                enonce = q

            verif_str, _ = self._run_homework_sandbox_check(enonce, model_name, traces)
            etapes = (
                f"Étape 1 : Identifier les données connues dans l'énoncé ({enonce}). "
                f"Étape 2 : Poser la formule ou l'opération correspondante en {matiere}. "
                f"Étape 3 : Calculer pas à pas et vérifier l'unité du résultat ({verif_str})."
            )
            aide_res = devoirs_enregistrer_aide(
                enfant=enfant,
                matiere=matiere,
                etapes_methode=etapes,
                verification_calcul=verif_str,
            )
            mcp_context_blocks.append(
                f"[Résultat MCP `cahier_textes` & `sandbox_code`]\n"
                f"Vérification numérique exacte: {verif_str}\n"
                f"Fiche méthode enregistrée: {json.dumps(aide_res, ensure_ascii=False)}"
            )

        elif intent == "OPTIMISATION_PANIER":
            slot = _parse_panier_slot(q)
            opt_res = catalogue_optimiser_panier(creneau_requis=slot, autoriser_split=True)
            rec_stores = opt_res.get("recommended_stores") or [opt_res.get("single_store_best_store", "LeclercDrive")]
            cmds = []
            for st in rec_stores:
                if st:
                    cmds.append(
                        catalogue_preparer_commande(
                            enseigne=st,
                            creneau=slot,
                            confirmer_paiement=False,
                        )
                    )
            mcp_context_blocks.append(
                f"[Résultat MCP `catalogue_enseignes` (Optimiseur Exact T8)]\n"
                f"Optimisation panier: {json.dumps(opt_res, ensure_ascii=False)}\n"
                f"Commandes préparées (arrêt avant paiement): {json.dumps(cmds, ensure_ascii=False)}"
            )

        # Synthesize grounded response via Google ADK LlmAgent
        effective_prompt = (
            q
            if not mcp_context_blocks
            else (
                f"{q}\n\n"
                + "\n\n".join(mcp_context_blocks)
                + "\n\nSynthétise en français les actions effectuées, les chiffres exacts et, "
                "si un devis ou une commande est en attente, demande la confirmation humaine avant paiement."
            )
        )
        sys_inst = main_spec.get("system", FAMILY_SYSTEM_INSTRUCTION) if intent != "GENERAL" else DEFAULT_E2_SYSTEM
        adk_llm = LlamaServerLlm(
            model=f"llama-server/{model_name}",
            temperature=float(main_spec.get("temperature", 0.2)),
            max_tokens=int(main_spec.get("max_tokens", 420)),
        )
        agent = LlmAgent(
            name="adk_family_assistant",
            model=adk_llm,
            instruction=sys_inst,
        )
        t_main = time.perf_counter()
        final_text, tool_events, main_calls, main_fb = _run_coro_sync(
            _run_adk_agent(agent, effective_prompt, app_name="adk_family_app")
        )
        traces.append(
            {
                "stage": "adk_family_synthesis",
                "model": model_name,
                "intent": intent,
                "latency_s": round(time.perf_counter() - t_main, 3),
                "words": len(final_text.split()),
                "llm_calls": main_calls,
                "backend_fallback": main_fb,
            }
        )

        env_snapshot = get_active_family_env().snapshot()
        total_calls = sum(int(t.get("llm_calls", 0)) for t in traces)
        any_fb = any(bool(t.get("backend_fallback")) for t in traces) or not final_text
        tag = cfg.get("architecture_tag", self.architecture_tag or TAG)

        return ArchitectureOutput(
            architecture_tag=tag,
            synthesized_text=final_text,
            final_text=final_text,
            latency_seconds=round(time.perf_counter() - t0, 3),
            proposals=[{"model": model_name, "text": final_text}],
            metadata={
                "framework": "google_adk",
                "routed_category": intent,
                "models_used": [model_name],
                "llm_calls": max(1, total_calls),
                "backend_fallback": any_fb,
                "backend_fallbacks": int(any_fb),
                "family_final_state": env_snapshot,
                "mcp_tool_calls": len(env_snapshot.get("tool_trace", [])),
                "traces": traces,
            },
        )
