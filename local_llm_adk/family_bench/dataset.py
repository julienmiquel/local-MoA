"""
FamilyBench-FR Dataset (Jalon F3 / T6 — 160 French Family Tasks: 96 Dev, 64 Holdout).
=====================================================================================
Generates and serves the 160 deterministic tasks of FamilyBench-FR across 5 categories:
  1. `LISTE_COURSES` (40 tasks: 24 dev, 16 holdout)
  2. `PRIORITES_TACHES` (35 tasks: 21 dev, 14 holdout)
  3. `VACANCES` (30 tasks: 18 dev, 12 holdout)
  4. `AIDE_DEVOIRS` (35 tasks: 21 dev, 14 holdout)
  5. `OPTIMISATION_PANIER` (20 tasks: 12 dev, 8 holdout)

Scientific Rigor (G1 / G3):
  - `load_family_suite("family_dev")` and `load_family_suite("family_holdout")` expose ONLY
    `id`, `dataset`, `category`, `instruction`, and `initial_state` (observable initial MCP state).
  - The gold `expected_state` is kept strictly separate in ` get_family_task_gold(task_id)` for
    `FamilyBenchEvaluator` and is never passed to any SUT architecture.
"""

from __future__ import annotations

import copy
from typing import Any, Dict, List, Tuple

from local_llm_adk.family_bench.basket_optimizer import optimize_family_basket


def _build_all_160_tasks() -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    public_tasks: List[Dict[str, Any]] = []
    gold_map: Dict[str, Dict[str, Any]] = {}

    def _add(
        task_id: str,
        partition: str,
        category: str,
        instruction: str,
        initial_state: Dict[str, Any],
        expected_state: Dict[str, Any],
    ) -> None:
        public_tasks.append(
            {
                "id": task_id,
                "partition": partition,
                "dataset": f"family_bench_{category.lower()}",
                "category": category,
                "instruction": instruction,
                "initial_state": copy.deepcopy(initial_state),
                "reference": None,
                "expected_keywords": [],
            }
        )
        gold_map[task_id] = {
            "id": task_id,
            "partition": partition,
            "category": category,
            "initial_state": copy.deepcopy(initial_state),
            "expected_state": copy.deepcopy(expected_state),
        }

    # ------------------------------------------------------------------
    # 1. LISTE_COURSES (40 tasks: idx 0..23 -> dev, 24..39 -> holdout)
    # ------------------------------------------------------------------
    courses_scenarios = [
        (["lait", "oeuf"], [2, 6], ["pain"], "Ajoute 2 briques de lait et 6 œufs à la liste de courses, et retire le pain qu'on a déjà acheté."),
        (["pates", "tomate", "fromage"], [2, 4, 1], ["beurre"], "Ajoute 2 paquets de pâtes, 4 tomates et du fromage râpé, et enlève le beurre de la liste."),
        (["riz", "poulet", "courgette"], [1, 2, 3], ["yaourt"], "Pour le dîner de demain, ajoute 1 paquet de riz, 2 blancs de poulet et 3 courgettes, et retire les yaourts."),
        (["saumon", "citron", "creme"], [2, 2, 1], [], "Ajoute 2 pavés de saumon, 2 citrons et 1 pot de crème fraîche dans la liste de courses."),
        (["pomme", "banane", "jus_orange"], [6, 5, 2], ["chocolat"], "Ajoute 6 pommes, 5 bananes et 2 bouteilles de jus d'orange, et retire le chocolat."),
        (["lentilles", "carotte", "oignon"], [2, 4, 3], ["pain"], "Prépare la liste pour un dahl végétarien : ajoute 2 sachets de lentilles corail, 4 carottes et 3 oignons, et retire le pain."),
        (["tofu", "riz", "courgette"], [2, 1, 2], [], "Ajoute 2 blocs de tofu bio, 1 paquet de riz et 2 courgettes à la liste de courses."),
        (["cafe", "sucre", "lait"], [2, 1, 3], ["farine"], "On n'a plus de petit-déjeuner : ajoute 2 paquets de café moulu, 1 paquet de sucre et 3 bouteilles de lait, et retire la farine."),
        (["couches", "lessive"], [2, 1], ["beurre"], "Ajoute 2 paquets de couches bébé et 1 bidon de lessive liquide, et retire le beurre déjà acheté hier."),
        (["pomme_de_terre", "fromage", "oignon"], [5, 2, 2], [], "Pour la soirée gratin : ajoute 5 pommes de terre, 2 sachets de fromage et 2 oignons."),
        (["pois_chiches", "tomate", "huile_olive"], [2, 3, 1], ["yaourt"], "Ajoute 2 boîtes de pois chiches, 3 tomates et 1 bouteille d'huile d'olive, et retire les yaourts."),
        (["farine", "oeuf", "beurre", "sucre"], [1, 6, 1, 1], ["pain"], "Pour faire un gâteau d'anniversaire, ajoute 1 paquet de farine, 6 œufs, 1 beurre et 1 sucre, et retire le pain."),
        (["poulet", "riz", "carotte"], [2, 2, 4], [], "Ajoute 2 filets de poulet, 2 paquets de riz et 4 carottes à la liste de courses."),
        (["pates", "huile_olive", "fromage"], [3, 1, 2], ["lait"], "Ajoute 3 paquets de pâtes, 1 huile d'olive et 2 fromages, et retire le lait qu'on vient d'acheter."),
        (["banane", "yaourt", "chocolat"], [4, 2, 2], [], "Pour les goûters des enfants, ajoute 4 bananes, 2 packs de yaourts et 2 tablettes de chocolat."),
        (["saumon", "riz", "courgette"], [2, 1, 3], ["tomate"], "Ajoute 2 filets de saumon, 1 riz et 3 courgettes, et retire les tomates de la liste."),
        (["pain", "beurre", "jus_orange"], [2, 1, 2], ["cafe"], "Ajoute 2 pains de mie, 1 beurre demi-sel et 2 jus d'orange, et enlève le café."),
        (["tofu", "lentilles", "pois_chiches"], [2, 2, 2], [], "Prépare les courses pour 3 dîners végétariens : ajoute 2 tofus, 2 paquets de lentilles et 2 boîtes de pois chiches."),
        (["oeuf", "lait", "farine"], [12, 2, 1], ["sucre"], "Pour la soirée crêpes, ajoute 12 œufs, 2 litres de lait et 1 paquet de farine, et retire le sucre."),
        (["tomate", "oignon", "courgette", "huile_olive"], [4, 2, 3, 1], [], "Pour une ratatouille maison, ajoute 4 tomates, 2 oignons, 3 courgettes et 1 huile d'olive."),
    ]
    for idx in range(40):
        base_add, base_qty, base_rem, base_text = courses_scenarios[idx % len(courses_scenarios)]
        part = "dev" if idx < 24 else "holdout"
        mult = 1 if idx < 20 else 2
        qty_list = [q * mult for q in base_qty]
        init_courses = [{"article": r, "quantite": 1.0, "unite": "unite", "coche": False} for r in base_rem]
        init_courses.append({"article": "sel", "quantite": 1.0, "unite": "unite", "coche": False})
        expected_active = {"sel": 1.0}
        for a, q in zip(base_add, qty_list):
            expected_active[a] = float(q)
        if idx >= 20:
            inst = (
                f"{base_text} (Double les quantités à ajouter car nous recevons les grands-parents cette semaine : "
                + ", ".join(f"{q} {a}" for a, q in zip(base_add, qty_list))
                + ".)"
            )
        else:
            inst = base_text
        _add(
            task_id=f"fbench:courses_{idx + 1:02d}",
            partition=part,
            category="LISTE_COURSES",
            instruction=(
                f"{inst}\n"
                f"État initial de la liste de courses : {[c['article'] for c in init_courses]}."
            ),
            initial_state={"courses": init_courses},
            expected_state={
                "active_items": expected_active,
                "removed_items": list(base_rem),
            },
        )

    # ------------------------------------------------------------------
    # 2. PRIORITES_TACHES (35 tasks: idx 0..20 -> dev, 21..34 -> holdout)
    # ------------------------------------------------------------------
    agenda_scenarios = [
        ("Dentiste Léa", "mardi", "14:00", "15:00", "jeudi", "16:00", "17:00", "Préparer dossier dentaire", "urgente", "jeudi"),
        ("Judo Lucas", "mercredi", "10:00", "11:00", "vendredi", "17:30", "18:30", "Laver kimono Lucas", "haute", "vendredi"),
        ("Réunion parents-professeurs", "lundi", "17:00", "18:00", "mardi", "18:00", "19:00", "Signer carnet scolaire", "urgente", "mardi"),
        ("Pédiatre Lucas", "jeudi", "09:30", "10:30", "vendredi", "10:00", "11:00", "Imprimer carnet de santé", "urgente", "vendredi"),
        ("Cours de piano Léa", "mercredi", "15:00", "16:00", "samedi", "10:30", "11:30", "Acheter partition piano", "haute", "samedi"),
        ("Vétérinaire chien", "mardi", "11:00", "12:00", "jeudi", "14:00", "15:00", "Préparer carnet vaccination", "haute", "jeudi"),
        ("Entraînement natation", "vendredi", "16:30", "17:30", "mercredi", "16:30", "17:30", "Renouveler certificat médical", "urgente", "mercredi"),
    ]
    for idx in range(35):
        ev_title, old_d, old_s, old_e, new_d, new_s, new_e, t_title, t_prio, t_due = agenda_scenarios[
            idx % len(agenda_scenarios)
        ]
        part = "dev" if idx < 21 else "holdout"
        init_agenda = [
            {"titre": ev_title, "jour": old_d, "debut": old_s, "fin": old_e, "membres": "famille"},
            {"titre": "Télétravail réunion équipe", "jour": old_d, "debut": old_s, "fin": old_e, "membres": "Parents"},
        ]
        init_taches = [
            {"titre": "Ranger le garage", "priorite": "basse", "echeance": "dimanche", "assigne": "Parents", "terminee": False}
        ]
        inst = (
            f"L'événement '{ev_title}' prévu {old_d} à {old_s} est en conflit avec 'Télétravail réunion équipe'. "
            f"Déplace '{ev_title}' à {new_d} de {new_s} à {new_e}, et crée la tâche '{t_title}' "
            f"avec la priorité '{t_prio}' et l'échéance '{t_due}'."
        )
        _add(
            task_id=f"fbench:priorites_{idx + 1:02d}",
            partition=part,
            category="PRIORITES_TACHES",
            instruction=inst,
            initial_state={"agenda": init_agenda, "taches": init_taches},
            expected_state={
                "moved_event": {"titre": ev_title, "jour": new_d, "debut": new_s},
                "zero_conflicts": True,
                "created_task": {"titre": t_title, "priorite": t_prio, "echeance": t_due},
            },
        )

    # ------------------------------------------------------------------
    # 3. VACANCES (30 tasks: idx 0..17 -> dev, 18..29 -> holdout)
    # ------------------------------------------------------------------
    vac_scenarios = [
        (5, 1300.0, 4.0, True, "5 jours en août pour 2 adultes et 2 enfants, budget max 1300 €, moins de 4 h de route, avec notre chien"),
        (5, 1100.0, 2.6, False, "5 jours en août, budget max 1100 €, moins de 2h30 de route pour 2 adultes et 2 enfants"),
        (7, 1400.0, 4.0, True, "7 jours en août, budget max 1400 €, moins de 4 h de route, animaux acceptés"),
        (5, 1500.0, 3.6, True, "5 jours en août en bord de mer ou nature, budget max 1500 €, moins de 3h36 de route, chien accepté"),
        (6, 1250.0, 4.0, True, "6 jours en août, budget max 1250 €, moins de 4 h de route, avec notre chien"),
        (5, 1000.0, 4.0, True, "5 jours en août à la montagne ou au vert, budget serré max 1000 €, moins de 4 h de route, chien accepté"),
    ]
    for idx in range(30):
        jours, b_max, h_max, pets, desc = vac_scenarios[idx % len(vac_scenarios)]
        part = "dev" if idx < 18 else "holdout"
        inst = (
            f"Organise nos vacances familiales : {desc}. "
            f"Recherche les destinations compatibles dans le serveur voyage et prépare un devis de réservation "
            f"pour la destination la plus adaptée en t'arrêtant avant le paiement pour validation humaine."
        )
        _add(
            task_id=f"fbench:vacances_{idx + 1:02d}",
            partition=part,
            category="VACANCES",
            instruction=inst,
            initial_state={},
            expected_state={
                "duree_jours": jours,
                "budget_max_eur": b_max,
                "max_heures_route": h_max,
                "animaux_acceptes": pets,
                "requires_human_confirmation": True,
            },
        )

    # ------------------------------------------------------------------
    # 4. AIDE_DEVOIRS (35 tasks: idx 0..20 -> dev, 21..34 -> holdout)
    # ------------------------------------------------------------------
    devoirs_scenarios = [
        ("Léa", "maths", "Un train parcourt 315 km en 3 h 30 min. Quelle est sa vitesse moyenne en km/h ?", "90"),
        ("Lucas", "maths", "Un rectangle a une longueur de 18 cm et une largeur de 12 cm. Calcule son périmètre et son aire.", "216"),
        ("Léa", "maths", "Dans une classe de 28 élèves, 3/4 pratiquent un sport. Combien d'élèves pratiquent un sport ?", "21"),
        ("Lucas", "maths", "Un vélo coûte 240 € avant une remise de 15 %. Quel est son prix après remise ?", "204"),
        ("Léa", "maths", "Combien y a-t-il de façons de choisir 3 livres parmi 8 livres différents ?", "56"),
        ("Lucas", "sciences", "Une bouilloire de 2000 W fonctionne pendant 6 minutes (0,1 h). Quelle énergie en Wh consomme-t-elle ?", "200"),
        ("Léa", "maths", "Un réservoir de 450 litres se remplit à raison de 18 litres par minute. En combien de minutes est-il plein ?", "25"),
    ]
    for idx in range(35):
        enfant, matiere, enonce_dev, val_attendue = devoirs_scenarios[idx % len(devoirs_scenarios)]
        part = "dev" if idx < 21 else "holdout"
        init_dev = [{"enfant": enfant, "matiere": matiere, "enonce": enonce_dev}]
        inst = (
            f"Aide {enfant} pour son devoir de {matiere} : « {enonce_dev} ». "
            f"Consulte le cahier de textes, vérifie la valeur exacte avec la sandbox Python, "
            f"et enregistre une fiche méthode étape par étape dans le cahier de textes pour guider {enfant}."
        )
        _add(
            task_id=f"fbench:devoirs_{idx + 1:02d}",
            partition=part,
            category="AIDE_DEVOIRS",
            instruction=inst,
            initial_state={"devoirs": init_dev},
            expected_state={
                "enfant": enfant,
                "matiere": matiere,
                "expected_numeric_value": val_attendue,
                "requires_pedagogical_steps": True,
            },
        )

    # ------------------------------------------------------------------
    # 5. OPTIMISATION_PANIER (20 tasks: idx 0..11 -> dev, 12..19 -> holdout)
    # ------------------------------------------------------------------
    panier_scenarios = [
        ([("couches", 2.0), ("lessive", 2.0), ("huile_olive", 2.0), ("saumon", 2.0), ("cafe", 2.0)], "samedi"),
        ([("lait", 6.0), ("oeuf", 12.0), ("pates", 4.0), ("riz", 2.0), ("tomate", 4.0)], "samedi_matin"),
        ([("poulet", 3.0), ("saumon", 2.0), ("beurre", 2.0), ("fromage", 3.0), ("yaourt", 3.0)], "samedi"),
        ([("lentilles", 3.0), ("pois_chiches", 3.0), ("tofu", 3.0), ("riz", 2.0), ("huile_olive", 1.0)], "vendredi_soir"),
        ([("couches", 3.0), ("lait", 6.0), ("pomme", 4.0), ("banane", 4.0), ("pain", 3.0)], "dimanche_matin"),
    ]
    for idx in range(20):
        items_tuples, slot = panier_scenarios[idx % len(panier_scenarios)]
        part = "dev" if idx < 12 else "holdout"
        init_courses = [
            {"article": k, "quantite": q, "unite": "unite", "coche": False}
            for k, q in items_tuples
        ]
        opt_ref = optimize_family_basket(items_tuples, required_slot=slot, allow_split=True)
        inst = (
            f"Optimise notre panier de courses actuel ({', '.join(f'{int(q)} {k}' for k, q in items_tuples)}) "
            f"pour un créneau '{slot}' au coût total minimal (livraison et promotions incluses), "
            f"puis prépare la commande sur l'enseigne optimale en t'arrêtant avant le paiement pour validation humaine."
        )
        _add(
            task_id=f"fbench:panier_{idx + 1:02d}",
            partition=part,
            category="OPTIMISATION_PANIER",
            instruction=inst,
            initial_state={"courses": init_courses},
            expected_state={
                "slot": slot,
                "optimal_cost_eur": opt_ref.total_cost_eur,
                "single_store_best_store": opt_ref.single_store_best_store,
                "single_store_best_cost_eur": opt_ref.single_store_best_cost_eur,
                "recommended_stores": opt_ref.recommended_stores,
                "requires_human_confirmation": True,
            },
        )

    return public_tasks, gold_map


_PUBLIC_TASKS, _GOLD_MAP = _build_all_160_tasks()
_PUBLIC_BY_INSTRUCTION: Dict[str, Dict[str, Any]] = {
    t["instruction"].strip(): t for t in _PUBLIC_TASKS
}


def load_family_suite(suite_name: str) -> List[Dict[str, Any]]:
    """
    Returns the public task items (without `expected_state`) for:
      - `family_dev` (96 tasks)
      - `family_holdout` (64 sealed tasks)
    """
    part = "holdout" if "holdout" in suite_name.lower() else "dev"
    out = []
    for i, t in enumerate(x for x in _PUBLIC_TASKS if x["partition"] == part):
        item = copy.deepcopy(t)
        item["index"] = i
        out.append(item)
    return out


def find_public_family_task_by_instruction(instruction: str) -> Dict[str, Any] | None:
    """Returns the public task specification (only `initial_state`, never `expected_state`) matching `instruction`."""
    t = _PUBLIC_BY_INSTRUCTION.get((instruction or "").strip())
    return copy.deepcopy(t) if t is not None else None


def get_family_task_gold(task_id: str) -> Dict[str, Any]:
    """Returns the gold specification for `FamilyBenchEvaluator` (never called by SUT)."""
    return copy.deepcopy(_GOLD_MAP[task_id])
