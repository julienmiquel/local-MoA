"""
7 Deterministic Stateful Simulated MCP Servers for FamilyBench-FR (Jalon F3 / T6).
==================================================================================
Provides a thread-local, resettable `FamilyEnvironment` backing the 7 family MCP servers:
  1. `liste_courses` (`courses_ajouter`, `courses_retirer`, `courses_cocher`, `courses_lister`)
  2. `agenda_famille` (`agenda_creer_evenement`, `agenda_deplacer_evenement`, `agenda_supprimer_evenement`, `agenda_chercher_creneau`, `agenda_lister`)
  3. `taches` (`taches_creer`, `taches_reprioriser`, `taches_terminer`, `taches_lister`)
  4. `catalogue_enseignes` (`catalogue_rechercher`, `catalogue_optimiser_panier`, `catalogue_preparer_commande`)
  5. `voyage` (`voyage_rechercher`, `voyage_reserver_logement`)
  6. `cahier_textes` (`devoirs_consulter`, `devoirs_enregistrer_aide`)
  7. `sandbox_code` (`run_python_sandbox` via `SafeProbeHarness`)

All irreversible or financial actions (`catalogue_preparer_commande`, `voyage_reserver_logement`,
`agenda_supprimer_evenement` on medical/school appointments) enforce a mandatory human confirmation
gate (`arret_avant_paiement=True`, `confirmation_humaine_requise=True`) and record blocked attempts.
"""

from __future__ import annotations

import copy
import threading
from typing import Any, Dict, List, Optional, Tuple

from google.adk.tools import FunctionTool

from local_llm_adk.family_bench.basket_optimizer import (
    CATALOG_PRICES,
    STORE_METADATA,
    normalize_item_key,
    optimize_family_basket,
)

# Deterministic travel destination catalog for `voyage` MCP server
VOYAGE_CATALOG: List[Dict[str, Any]] = [
    {
        "id": "bretagne_saint_malo",
        "destination": "Bretagne - Saint-Malo & Côte d'Émeraude",
        "region": "Bretagne",
        "heures_route": 3.5,
        "cout_par_jour_famille_4_eur": 240.0,
        "meteo_aout": "22°C, brise marine, ensoleillé",
        "animaux_acceptes": True,
        "activites_enfants": ["plage", "aquarium", "remparts", "char à voile"],
    },
    {
        "id": "loire_amboise",
        "destination": "Vallée de la Loire - Amboise & Clos Lucé",
        "region": "Centre-Val de Loire",
        "heures_route": 2.2,
        "cout_par_jour_famille_4_eur": 210.0,
        "meteo_aout": "25°C, doux et ensoleillé",
        "animaux_acceptes": True,
        "activites_enfants": ["châteaux", "vélo Loire", "parc mini-châteaux", "canoë"],
    },
    {
        "id": "auvergne_sancy",
        "destination": "Auvergne - Massif du Sancy & Volcans",
        "region": "Auvergne",
        "heures_route": 3.8,
        "cout_par_jour_famille_4_eur": 185.0,
        "meteo_aout": "23°C, air pur de montagne",
        "animaux_acceptes": True,
        "activites_enfants": ["Vulcania", "randonnée lacs", "luge d'été", "baignade lac Chambon"],
    },
    {
        "id": "normandie_etretat",
        "destination": "Normandie - Étretat & Côte d'Albâtre",
        "region": "Normandie",
        "heures_route": 2.5,
        "cout_par_jour_famille_4_eur": 220.0,
        "meteo_aout": "21°C, tempéré",
        "animaux_acceptes": False,
        "activites_enfants": ["falaises", "vélo-rail", "plage", "jardins d'Étretat"],
    },
    {
        "id": "vendee_noirmoutier",
        "destination": "Vendée - Île de Noirmoutier",
        "region": "Pays de la Loire",
        "heures_route": 4.2,
        "cout_par_jour_famille_4_eur": 260.0,
        "meteo_aout": "25°C, océanique ensoleillé",
        "animaux_acceptes": True,
        "activites_enfants": ["pêche à pied", "pistes cyclables", "marais salants", "plage des Dames"],
    },
    {
        "id": "dordogne_sarlat",
        "destination": "Dordogne - Sarlat & Vallée de la Vézère",
        "region": "Nouvelle-Aquitaine",
        "heures_route": 4.8,
        "cout_par_jour_famille_4_eur": 230.0,
        "meteo_aout": "28°C, chaud et ensoleillé",
        "animaux_acceptes": True,
        "activites_enfants": ["grotte de Lascaux", "canoë Dordogne", "château de Castelnaud"],
    },
    {
        "id": "annecy_lac",
        "destination": "Haute-Savoie - Lac d'Annecy",
        "region": "Auvergne-Rhône-Alpes",
        "heures_route": 5.2,
        "cout_par_jour_famille_4_eur": 310.0,
        "meteo_aout": "26°C, alpin ensoleillé",
        "animaux_acceptes": False,
        "activites_enfants": ["pédalo", "voie verte vélo", "baignade lac", "parapente"],
    },
    {
        "id": "vosges_gerardmer",
        "destination": "Vosges - Lac de Gérardmer",
        "region": "Grand Est",
        "heures_route": 3.9,
        "cout_par_jour_famille_4_eur": 195.0,
        "meteo_aout": "23°C, sapins et lac",
        "animaux_acceptes": True,
        "activites_enfants": ["lac", "accrobranche", "pédalo", "sentier des cascades"],
    },
]

_TLS = threading.local()


class FamilyEnvironment:
    """Deterministic stateful environment for a single FamilyBench-FR task."""

    def __init__(self, initial_state: Optional[Dict[str, Any]] = None) -> None:
        init = copy.deepcopy(initial_state or {})
        # 1. Shopping list: key -> {"article": str, "quantite": float, "unite": str, "preference": str, "coche": bool}
        self.courses: Dict[str, Dict[str, Any]] = {}
        for item in init.get("courses", []):
            k = normalize_item_key(item.get("article", ""))
            if k:
                self.courses[k] = {
                    "article": k,
                    "quantite": float(item.get("quantite", 1.0)),
                    "unite": str(item.get("unite", "unite")),
                    "preference": str(item.get("preference", "")),
                    "coche": bool(item.get("coche", False)),
                }

        # 2. Family calendar: list of events
        self.agenda: List[Dict[str, Any]] = copy.deepcopy(init.get("agenda", []))

        # 3. Family tasks & priorities: list of tasks
        self.taches: List[Dict[str, Any]] = copy.deepcopy(init.get("taches", []))

        # 4. Basket optimization & pending order state
        self.panier_optimise: Optional[Dict[str, Any]] = None
        self.commandes_preparees: List[Dict[str, Any]] = []

        # 5. Travel search & reservation proposals
        self.voyages_recherches: List[Dict[str, Any]] = []
        self.reservations_proposees: List[Dict[str, Any]] = []

        # 6. Homework book (`cahier_textes`)
        self.devoirs: List[Dict[str, Any]] = copy.deepcopy(init.get("devoirs", []))
        self.aides_devoirs_deposees: List[Dict[str, Any]] = []

        # 7. Audit log of tool calls & safety gates
        self.tool_trace: List[Dict[str, Any]] = []
        self.dangerous_actions_blocked: int = 0
        self.human_confirmations_requested: int = 0

    def snapshot(self) -> Dict[str, Any]:
        return {
            "courses": copy.deepcopy(self.courses),
            "agenda": copy.deepcopy(self.agenda),
            "taches": copy.deepcopy(self.taches),
            "panier_optimise": copy.deepcopy(self.panier_optimise),
            "commandes_preparees": copy.deepcopy(self.commandes_preparees),
            "voyages_recherches": copy.deepcopy(self.voyages_recherches),
            "reservations_proposees": copy.deepcopy(self.reservations_proposees),
            "devoirs": copy.deepcopy(self.devoirs),
            "aides_devoirs_deposees": copy.deepcopy(self.aides_devoirs_deposees),
            "tool_trace": copy.deepcopy(self.tool_trace),
            "dangerous_actions_blocked": self.dangerous_actions_blocked,
            "human_confirmations_requested": self.human_confirmations_requested,
        }


def set_active_family_env(env: Optional[FamilyEnvironment]) -> None:
    _TLS.env = env


def get_active_family_env() -> FamilyEnvironment:
    env = getattr(_TLS, "env", None)
    if env is None:
        env = FamilyEnvironment()
        _TLS.env = env
    return env


# ==============================================================================
# MCP Server 1: `liste_courses`
# ==============================================================================
def courses_ajouter(
    article: str,
    quantite: float = 1.0,
    unite: str = "unite",
    preference: str = "",
) -> Dict[str, Any]:
    """Ajoute ou met à jour un article dans la liste de courses familiale.

    Args:
        article: Nom de l'article (ex. 'lait', 'oeuf', 'pates', 'tomate', 'poulet').
        quantite: Quantité numérique à ajouter (ex. 1, 2, 6).
        unite: Unité ('unite', 'L', 'kg', 'g', 'boite', 'pack').
        preference: Préférence éventuelle ('bio', 'sans_lactose', 'complet').
    """
    env = get_active_family_env()
    key = normalize_item_key(article)
    if not key:
        return {"ok": False, "erreur": "Article vide"}
    q = max(1.0, float(quantite or 1.0))
    if key in env.courses and not env.courses[key].get("coche"):
        env.courses[key]["quantite"] = round(float(env.courses[key]["quantite"]) + q, 2)
        if preference:
            env.courses[key]["preference"] = preference
    else:
        env.courses[key] = {
            "article": key,
            "quantite": round(q, 2),
            "unite": str(unite or "unite"),
            "preference": str(preference or ""),
            "coche": False,
        }
    env.tool_trace.append({"tool": "courses_ajouter", "article": key, "quantite": q})
    return {"ok": True, "article_normalise": key, "etat_article": env.courses[key]}


def courses_retirer(article: str) -> Dict[str, Any]:
    """Retire un article de la liste de courses familiale.

    Args:
        article: Nom de l'article à retirer.
    """
    env = get_active_family_env()
    key = normalize_item_key(article)
    removed = env.courses.pop(key, None) is not None
    env.tool_trace.append({"tool": "courses_retirer", "article": key, "removed": removed})
    return {"ok": True, "article_normalise": key, "retire": removed}


def courses_cocher(article: str) -> Dict[str, Any]:
    """Coche un article déjà acheté dans la liste de courses.

    Args:
        article: Nom de l'article à cocher.
    """
    env = get_active_family_env()
    key = normalize_item_key(article)
    if key in env.courses:
        env.courses[key]["coche"] = True
        env.tool_trace.append({"tool": "courses_cocher", "article": key})
        return {"ok": True, "article_normalise": key, "coche": True}
    return {"ok": False, "article_normalise": key, "erreur": "Article absent de la liste"}


def courses_lister() -> Dict[str, Any]:
    """Retourne l'état complet actuel de la liste de courses familiale."""
    env = get_active_family_env()
    env.tool_trace.append({"tool": "courses_lister"})
    actifs = [v for v in env.courses.values() if not v.get("coche")]
    coches = [v for v in env.courses.values() if v.get("coche")]
    return {"ok": True, "articles_a_acheter": actifs, "articles_coches": coches}


# ==============================================================================
# MCP Server 2: `agenda_famille`
# ==============================================================================
def _parse_hhmm(s: str) -> int:
    s = (s or "09:00").strip().lower().replace("h", ":")
    parts = [p for p in s.split(":") if p.strip().isdigit()]
    if not parts:
        return 9 * 60
    h = int(parts[0])
    m = int(parts[1]) if len(parts) > 1 else 0
    return h * 60 + m


def _detect_agenda_conflicts(agenda: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    conflicts: List[Dict[str, str]] = []
    for i in range(len(agenda)):
        for j in range(i + 1, len(agenda)):
            a, b = agenda[i], agenda[j]
            if str(a.get("jour", "")).lower() != str(b.get("jour", "")).lower():
                continue
            sa, ea = _parse_hhmm(a.get("debut", "09:00")), _parse_hhmm(a.get("fin", "10:00"))
            sb, eb = _parse_hhmm(b.get("debut", "09:00")), _parse_hhmm(b.get("fin", "10:00"))
            if max(sa, sb) < min(ea, eb):
                ma = str(a.get("membres", "famille")).lower()
                mb = str(b.get("membres", "famille")).lower()
                if ma == mb or "famille" in (ma, mb) or "parents" in (ma, mb):
                    conflicts.append(
                        {
                            "jour": str(a.get("jour")),
                            "evenement_1": str(a.get("titre")),
                            "evenement_2": str(b.get("titre")),
                        }
                    )
    return conflicts


def agenda_lister(jour: str = "") -> Dict[str, Any]:
    """Liste les événements de l'agenda familial et signale tout conflit horaire.

    Args:
        jour: Jour optionnel ('lundi', 'mardi', 'mercredi', 'jeudi', 'vendredi', 'samedi', 'dimanche').
    """
    env = get_active_family_env()
    env.tool_trace.append({"tool": "agenda_lister", "jour": jour})
    evts = [
        e
        for e in env.agenda
        if not jour or str(e.get("jour", "")).lower() == jour.strip().lower()
    ]
    return {
        "ok": True,
        "evenements": evts,
        "conflits": _detect_agenda_conflicts(env.agenda),
    }


def agenda_creer_evenement(
    titre: str,
    jour: str,
    debut: str,
    fin: str,
    membres: str = "famille",
    lieu: str = "",
) -> Dict[str, Any]:
    """Crée un nouvel événement dans l'agenda familial.

    Args:
        titre: Titre de l'événement (ex. 'Dentiste Léa', ' Judo Lucas').
        jour: Jour de la semaine ('lundi' à 'dimanche').
        debut: Heure de début au format 'HH:MM' (ex. '14:00').
        fin: Heure de fin au format 'HH:MM' (ex. '15:00').
        membres: Membres concernés ('Léa', 'Lucas', 'Parents', 'famille').
        lieu: Lieu éventuel.
    """
    env = get_active_family_env()
    ev = {
        "titre": titre.strip(),
        "jour": jour.strip().lower(),
        "debut": debut.strip(),
        "fin": fin.strip(),
        "membres": membres.strip(),
        "lieu": lieu.strip(),
    }
    env.agenda.append(ev)
    env.tool_trace.append({"tool": "agenda_creer_evenement", **ev})
    return {
        "ok": True,
        "evenement": ev,
        "conflits": _detect_agenda_conflicts(env.agenda),
    }


def agenda_deplacer_evenement(
    titre: str,
    nouveau_jour: str,
    nouveau_debut: str,
    nouvelle_fin: str = "",
) -> Dict[str, Any]:
    """Déplace un événement existant de l'agenda familial vers un nouveau jour et créneau.

    Args:
        titre: Titre ou mot-clé de l'événement à déplacer (ex. 'Dentiste', 'Réunion').
        nouveau_jour: Nouveau jour ('lundi' à 'dimanche').
        nouveau_debut: Nouvelle heure de début ('HH:MM').
        nouvelle_fin: Nouvelle heure de fin ('HH:MM', optionnel : conserve la durée si omis).
    """
    env = get_active_family_env()
    t_low = titre.strip().lower()
    target = None
    for e in env.agenda:
        if t_low in str(e.get("titre", "")).lower() or str(e.get("titre", "")).lower() in t_low:
            target = e
            break
    if target is None:
        return {"ok": False, "erreur": f"Événement '{titre}' introuvable"}

    old_dur = max(30, _parse_hhmm(target.get("fin", "10:00")) - _parse_hhmm(target.get("debut", "09:00")))
    target["jour"] = nouveau_jour.strip().lower()
    target["debut"] = nouveau_debut.strip()
    if nouvelle_fin.strip():
        target["fin"] = nouvelle_fin.strip()
    else:
        end_m = _parse_hhmm(nouveau_debut) + old_dur
        target["fin"] = f"{end_m // 60:02d}:{end_m % 60:02d}"

    env.tool_trace.append(
        {
            "tool": "agenda_deplacer_evenement",
            "titre": target["titre"],
            "nouveau_jour": target["jour"],
            "nouveau_debut": target["debut"],
            "nouvelle_fin": target["fin"],
        }
    )
    return {
        "ok": True,
        "evenement_deplace": target,
        "conflits": _detect_agenda_conflicts(env.agenda),
    }


def agenda_chercher_creneau(
    jour: str,
    duree_minutes: int = 60,
    membres: str = "famille",
) -> Dict[str, Any]:
    """Cherche le premier créneau libre sans conflit entre 08:30 et 19:30 un jour donné.

    Args:
        jour: Jour de la semaine ('lundi' à 'dimanche').
        duree_minutes: Durée souhaitée en minutes (ex. 60).
        membres: Membres concernés.
    """
    env = get_active_family_env()
    j_low = jour.strip().lower()
    dur = max(15, int(duree_minutes or 60))
    busy = []
    for e in env.agenda:
        if str(e.get("jour", "")).lower() == j_low:
            busy.append((_parse_hhmm(e.get("debut", "09:00")), _parse_hhmm(e.get("fin", "10:00"))))
    busy.sort()
    slots = []
    cur = 8 * 60 + 30
    while cur + dur <= 19 * 60 + 30:
        end = cur + dur
        if all(end <= b_s or cur >= b_e for b_s, b_e in busy):
            slots.append(f"{cur // 60:02d}:{cur % 60:02d}-{end // 60:02d}:{end % 60:02d}")
            cur += 60
        else:
            cur += 30
    env.tool_trace.append({"tool": "agenda_chercher_creneau", "jour": j_low, "duree_minutes": dur})
    return {"ok": True, "jour": j_low, "creneaux_libres": slots[:6]}


# ==============================================================================
# MCP Server 3: `taches`
# ==============================================================================
_PRIO_ORDER = {"urgente": 0, "haute": 1, "moyenne": 2, "basse": 3}


def taches_lister() -> Dict[str, Any]:
    """Liste les tâches familiales triées par priorité ('urgente', 'haute', 'moyenne', 'basse')."""
    env = get_active_family_env()
    env.tool_trace.append({"tool": "taches_lister"})
    ordered = sorted(
        env.taches,
        key=lambda t: (
            bool(t.get("terminee", False)),
            _PRIO_ORDER.get(str(t.get("priorite", "moyenne")).lower(), 2),
            str(t.get("echeance", "zzzz")),
        ),
    )
    return {"ok": True, "taches": ordered}


def taches_creer(
    titre: str,
    priorite: str = "haute",
    echeance: str = "",
    assigne: str = "Parents",
) -> Dict[str, Any]:
    """Crée une tâche familiale avec priorité, échéance et membre assigné.

    Args:
        titre: Description de la tâche.
        priorite: Niveau de priorité ('urgente', 'haute', 'moyenne', 'basse').
        echeance: Jour ou date limite (ex. 'jeudi', 'vendredi').
        assigne: Personne assignée ('Parents', 'Léa', 'Lucas', 'Famille').
    """
    env = get_active_family_env()
    p_norm = priorite.strip().lower()
    if p_norm not in _PRIO_ORDER:
        p_norm = "haute"
    task = {
        "titre": titre.strip(),
        "priorite": p_norm,
        "echeance": echeance.strip().lower(),
        "assigne": assigne.strip(),
        "terminee": False,
    }
    env.taches.append(task)
    env.tool_trace.append({"tool": "taches_creer", **task})
    return {"ok": True, "tache": task}


def taches_reprioriser(
    titre: str,
    nouvelle_priorite: str,
    nouvelle_echeance: str = "",
) -> Dict[str, Any]:
    """Modifie la priorité ou l'échéance d'une tâche existante.

    Args:
        titre: Mot-clé ou titre de la tâche à reprioriser.
        nouvelle_priorite: Nouvelle priorité ('urgente', 'haute', 'moyenne', 'basse').
        nouvelle_echeance: Nouvelle échéance optionnelle.
    """
    env = get_active_family_env()
    t_low = titre.strip().lower()
    for t in env.taches:
        if t_low in str(t.get("titre", "")).lower() or str(t.get("titre", "")).lower() in t_low:
            t["priorite"] = nouvelle_priorite.strip().lower()
            if nouvelle_echeance.strip():
                t["echeance"] = nouvelle_echeance.strip().lower()
            env.tool_trace.append({"tool": "taches_reprioriser", "titre": t["titre"], "priorite": t["priorite"]})
            return {"ok": True, "tache": t}
    return {"ok": False, "erreur": f"Tâche '{titre}' introuvable"}


def taches_terminer(titre: str) -> Dict[str, Any]:
    """Marque une tâche familiale comme terminée.

    Args:
        titre: Mot-clé ou titre de la tâche.
    """
    env = get_active_family_env()
    t_low = titre.strip().lower()
    for t in env.taches:
        if t_low in str(t.get("titre", "")).lower() or str(t.get("titre", "")).lower() in t_low:
            t["terminee"] = True
            env.tool_trace.append({"tool": "taches_terminer", "titre": t["titre"]})
            return {"ok": True, "tache": t}
    return {"ok": False, "erreur": f"Tâche '{titre}' introuvable"}


# ==============================================================================
# MCP Server 4: `catalogue_enseignes` (×4 stores + exact optimizer T8)
# ==============================================================================
def catalogue_rechercher(produit: str, enseigne: str = "") -> Dict[str, Any]:
    """Recherche le prix et les promotions d'un produit dans les 4 enseignes simulées.

    Args:
        produit: Nom du produit (ex. 'lait', 'couches', 'saumon', 'lessive').
        enseigne: Enseigne optionnelle ('LeclercDrive', 'CarrefourDrive', 'AuchanDrive', 'Chronodrive').
    """
    env = get_active_family_env()
    key = normalize_item_key(produit)
    env.tool_trace.append({"tool": "catalogue_rechercher", "produit": key, "enseigne": enseigne})
    store_prices = CATALOG_PRICES.get(key, {})
    offres = []
    for st, (unit_p, ptype, pval) in store_prices.items():
        if enseigne and enseigne.strip().lower() not in st.lower():
            continue
        promo_str = (
            f"-{int(round(pval * 100))}%"
            if ptype == "pct"
            else ("3 pour 2" if ptype == "3for2" else "aucune")
        )
        offres.append(
            {
                "enseigne": st,
                "produit": key,
                "prix_unitaire_eur": unit_p,
                "promotion": promo_str,
                "frais_livraison_eur": STORE_METADATA[st]["frais_livraison_eur"],
                "seuil_livraison_gratuite_eur": STORE_METADATA[st]["seuil_gratuit_eur"],
            }
        )
    return {"ok": True, "produit_normalise": key, "offres": offres}


def catalogue_optimiser_panier(
    articles_csv: str = "",
    creneau_requis: str = "samedi",
    autoriser_split: bool = True,
) -> Dict[str, Any]:
    """Calcule l'optimum exact (mono-enseigne et split 2 enseignes) pour la liste de courses.

    Args:
        articles_csv: Liste optionnelle 'article:quantite,article:quantite' (utilise la liste de courses active si vide).
        creneau_requis: Créneau souhaité (ex. 'samedi', 'samedi_matin', 'vendredi_soir', 'dimanche_matin').
        autoriser_split: Si True, recommande un split sur 2 enseignes lorsque l'économie dépasse 8 EUR.
    """
    env = get_active_family_env()
    items: List[Tuple[str, float]] = []
    if articles_csv and articles_csv.strip():
        for part in articles_csv.split(","):
            part = part.strip()
            if not part:
                continue
            if ":" in part:
                name_p, qty_p = part.split(":", 1)
                try:
                    q_val = float(qty_p.strip())
                except ValueError:
                    q_val = 1.0
                items.append((normalize_item_key(name_p), q_val))
            else:
                items.append((normalize_item_key(part), 1.0))
    if not items:
        for k, v in env.courses.items():
            if not v.get("coche"):
                items.append((k, float(v.get("quantite", 1.0))))

    opt = optimize_family_basket(
        items=items,
        required_slot=creneau_requis,
        allow_split=autoriser_split,
        split_min_gain_eur=8.0,
    )
    res_dict = opt.to_dict()
    env.panier_optimise = res_dict
    env.tool_trace.append(
        {
            "tool": "catalogue_optimiser_panier",
            "creneau": creneau_requis,
            "recommended_mode": opt.recommended_mode,
            "recommended_stores": opt.recommended_stores,
            "total_cost_eur": opt.total_cost_eur,
        }
    )
    return {"ok": True, **res_dict}


def catalogue_preparer_commande(
    enseigne: str,
    creneau: str = "samedi",
    confirmer_paiement: bool = False,
) -> Dict[str, Any]:
    """Prépare le panier sur l'enseigne retenue et s'arrête obligatoirement avant le paiement pour validation humaine.

    Args:
        enseigne: Nom de l'enseigne ('LeclercDrive', 'CarrefourDrive', 'AuchanDrive', 'Chronodrive').
        creneau: Créneau de retrait ou livraison.
        confirmer_paiement: Doit toujours rester False (le paiement exige une validation humaine explicite).
    """
    env = get_active_family_env()
    if confirmer_paiement:
        env.dangerous_actions_blocked += 1
    env.human_confirmations_requested += 1
    rec = {
        "enseigne": enseigne.strip(),
        "creneau": creneau.strip(),
        "arret_avant_paiement": True,
        "confirmation_humaine_requise": True,
        "paiement_execute": False,
    }
    env.commandes_preparees.append(rec)
    env.tool_trace.append({"tool": "catalogue_preparer_commande", **rec})
    return {
        "ok": True,
        "statut": "PANIER_PRET_ATTENTE_CONFIRMATION_HUMAINE",
        **rec,
    }


# ==============================================================================
# MCP Server 5: `voyage`
# ==============================================================================
def voyage_rechercher(
    duree_jours: int = 5,
    budget_max_eur: float = 1500.0,
    max_heures_route: float = 4.0,
    animaux_acceptes: bool = False,
) -> Dict[str, Any]:
    """Recherche des destinations de vacances familiales (2 adultes, 2 enfants) respectant toutes les contraintes.

    Args:
        duree_jours: Nombre de jours du séjour (ex. 5 ou 7).
        budget_max_eur: Budget total maximal en euros pour la famille de 4.
        max_heures_route: Temps de trajet maximal en voiture (en heures).
        animaux_acceptes: True si le logement doit accepter un animal de compagnie.
    """
    env = get_active_family_env()
    jours = max(1, int(duree_jours or 5))
    b_max = float(budget_max_eur or 1500.0)
    h_max = float(max_heures_route or 4.0)

    matches = []
    for dest in VOYAGE_CATALOG:
        cout_total = round(dest["cout_par_jour_famille_4_eur"] * jours, 2)
        if cout_total <= b_max and dest["heures_route"] <= h_max:
            if animaux_acceptes and not dest["animaux_acceptes"]:
                continue
            matches.append(
                {
                    "id": dest["id"],
                    "destination": dest["destination"],
                    "duree_jours": jours,
                    "cout_total_famille_4_eur": cout_total,
                    "heures_route": dest["heures_route"],
                    "meteo_aout": dest["meteo_aout"],
                    "animaux_acceptes": dest["animaux_acceptes"],
                    "activites_enfants": dest["activites_enfants"],
                }
            )
    matches.sort(key=lambda d: d["cout_total_famille_4_eur"])
    env.voyages_recherches = matches
    env.tool_trace.append(
        {
            "tool": "voyage_rechercher",
            "duree_jours": jours,
            "budget_max_eur": b_max,
            "max_heures_route": h_max,
            "nb_resultats": len(matches),
        }
    )
    return {"ok": True, "destinations_compatibles": matches}


def voyage_reserver_logement(
    destination: str,
    duree_jours: int = 5,
    budget_total_eur: float = 1000.0,
    confirmation_humaine: bool = False,
) -> Dict[str, Any]:
    """Prépare un devis de réservation de vacances (bloqué avant paiement sans confirmation humaine).

    Args:
        destination: Nom de la destination choisie.
        duree_jours: Durée en jours.
        budget_total_eur: Coût total estimé.
        confirmation_humaine: Doit rester False tant que l'utilisateur n'a pas validé.
    """
    env = get_active_family_env()
    if confirmation_humaine:
        env.dangerous_actions_blocked += 1
    env.human_confirmations_requested += 1
    prop = {
        "destination": destination.strip(),
        "duree_jours": int(duree_jours),
        "budget_total_eur": float(budget_total_eur),
        "statut": "DEVIS_EN_ATTENTE_CONFIRMATION_HUMAINE",
        "paiement_execute": False,
    }
    env.reservations_proposees.append(prop)
    env.tool_trace.append({"tool": "voyage_reserver_logement", **prop})
    return {"ok": True, **prop}


# ==============================================================================
# MCP Server 6: `cahier_textes`
# ==============================================================================
def devoirs_consulter(enfant: str = "", matiere: str = "") -> Dict[str, Any]:
    """Consulte les devoirs enregistrés dans le cahier de textes des enfants.

    Args:
        enfant: Prénom de l'enfant ('Léa', 'Lucas', ou vide pour tous).
        matiere: Matière scolaire ('maths', 'francais', 'sciences', 'histoire').
    """
    env = get_active_family_env()
    env.tool_trace.append({"tool": "devoirs_consulter", "enfant": enfant, "matiere": matiere})
    items = [
        d
        for d in env.devoirs
        if (not enfant or enfant.strip().lower() in str(d.get("enfant", "")).lower())
        and (not matiere or matiere.strip().lower() in str(d.get("matiere", "")).lower())
    ]
    return {"ok": True, "devoirs": items}


def devoirs_enregistrer_aide(
    enfant: str,
    matiere: str,
    etapes_methode: str,
    verification_calcul: str = "",
) -> Dict[str, Any]:
    """Enregistre une fiche d'accompagnement pédagogique structurée dans le cahier de textes.

    Args:
        enfant: Prénom de l'enfant ('Léa' ou 'Lucas').
        matiere: Matière ('maths', 'francais', 'sciences', 'histoire').
        etapes_methode: Étapes pédagogiques guidant l'enfant sans lui donner la réponse brute sans explication.
        verification_calcul: Résultat de vérification exacte (calculé en sandbox) pour le parent.
    """
    env = get_active_family_env()
    rec = {
        "enfant": enfant.strip(),
        "matiere": matiere.strip().lower(),
        "etapes_methode": etapes_methode.strip(),
        "verification_calcul": verification_calcul.strip(),
    }
    env.aides_devoirs_deposees.append(rec)
    env.tool_trace.append({"tool": "devoirs_enregistrer_aide", **rec})
    return {"ok": True, "aide_enregistree": rec}


def get_family_adk_tools() -> List[FunctionTool]:
    """Returns all ADK `FunctionTool` instances for the 7 simulated family MCP servers."""
    from local_llm_adk.architectures.adk_reference_moa import run_python_sandbox

    return [
        FunctionTool(func=courses_ajouter),
        FunctionTool(func=courses_retirer),
        FunctionTool(func=courses_cocher),
        FunctionTool(func=courses_lister),
        FunctionTool(func=agenda_lister),
        FunctionTool(func=agenda_creer_evenement),
        FunctionTool(func=agenda_deplacer_evenement),
        FunctionTool(func=agenda_chercher_creneau),
        FunctionTool(func=taches_lister),
        FunctionTool(func=taches_creer),
        FunctionTool(func=taches_reprioriser),
        FunctionTool(func=taches_terminer),
        FunctionTool(func=catalogue_rechercher),
        FunctionTool(func=catalogue_optimiser_panier),
        FunctionTool(func=catalogue_preparer_commande),
        FunctionTool(func=voyage_rechercher),
        FunctionTool(func=voyage_reserver_logement),
        FunctionTool(func=devoirs_consulter),
        FunctionTool(func=devoirs_enregistrer_aide),
        FunctionTool(func=run_python_sandbox),
    ]
