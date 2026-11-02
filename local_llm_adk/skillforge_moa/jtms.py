"""JTMS pour SkillForge : JTMS de Doyle (justifications IN/OUT) et adaptateur `DisjunctiveJTMS`, même interface.

Usage par le moteur (points 13 et 14) :
  - les résultats d'outils sont inscrits de façon déterministe (version de fichier = prémisse ; « syntaxe OK »,
    « tests passent », « projet s'exécute » = croyances justifiées par les versions de fichiers concernées) ; une
    nouvelle version d'un fichier retire la prémisse de l'ancienne, ce qui retire automatiquement tout ce qui en
    dépendait (JTMS de Doyle) ;
  - le skill d'analyse d'exécution ajoute des croyances interprétées (statut d'exigences, hypothèses avec liste OUT,
    conclusions CoT/GoT) et des observations de fiabilité des skills/outils ;
  - `context(terms)` fournit aux CoT, GoT, skills et outils les croyances IN pertinentes.

Le niveau persistant (fiabilité des skills/outils, jamais de contenu de tâche) utilise la même interface.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

IN, OUT = "IN", "OUT"


# --------------------------------------------------------------------------------------------------------------
# JTMS de Doyle
# --------------------------------------------------------------------------------------------------------------
@dataclass
class Justification:
    in_list: Tuple[str, ...] = ()
    out_list: Tuple[str, ...] = ()
    informant: str = ""
    premise: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {"in": list(self.in_list), "out": list(self.out_list), "informant": self.informant, "premise": self.premise}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Justification":
        return cls(tuple(d.get("in") or ()), tuple(d.get("out") or ()), str(d.get("informant") or ""), bool(d.get("premise")))


@dataclass
class Node:
    key: str
    datum: str = ""
    kind: str = "belief"
    meta: Dict[str, Any] = field(default_factory=dict)
    justifications: List[Justification] = field(default_factory=list)
    label: str = OUT
    contradiction: bool = False
    created: float = field(default_factory=time.time)
    updated: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return {"key": self.key, "datum": self.datum, "kind": self.kind, "meta": self.meta, "label": self.label,
                "contradiction": self.contradiction, "created": self.created, "updated": self.updated,
                "justifications": [j.to_dict() for j in self.justifications]}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Node":
        return cls(key=d["key"], datum=d.get("datum", ""), kind=d.get("kind", "belief"), meta=dict(d.get("meta") or {}),
                   justifications=[Justification.from_dict(j) for j in d.get("justifications") or []],
                   label=d.get("label", OUT), contradiction=bool(d.get("contradiction")),
                   created=float(d.get("created") or time.time()), updated=float(d.get("updated") or time.time()))


def _tokens(text: str) -> set:
    return {t for t in re.findall(r"[a-z0-9_./\-]{3,}", (text or "").lower())}


class DoyleJTMS:
    kind = "doyle"

    def __init__(self, max_relabel_iterations: int = 200) -> None:
        self.nodes: Dict[str, Node] = {}
        self.max_iter = max_relabel_iterations
        self.unstable: List[str] = []
        self.log: List[Dict[str, Any]] = []

    # ---- construction ------------------------------------------------------------------------------------------
    def _node(self, key: str, datum: str = "", kind: str = "belief", meta: Optional[Dict[str, Any]] = None) -> Node:
        n = self.nodes.get(key)
        if n is None:
            n = Node(key=key, datum=datum or key, kind=kind, meta=dict(meta or {}))
            self.nodes[key] = n
        else:
            if datum:
                n.datum = datum
            if kind and kind != "belief":
                n.kind = kind
            if meta:
                n.meta.update(meta)
            n.updated = time.time()
        return n

    def premise(self, key: str, datum: str = "", kind: str = "fact", meta: Optional[Dict[str, Any]] = None,
                informant: str = "premise") -> None:
        n = self._node(key, datum, kind, meta)
        if not any(j.premise for j in n.justifications):
            n.justifications.append(Justification((), (), informant, True))
        self._record("premise", key, informant)
        self.relabel()

    def justify(self, key: str, datum: str = "", in_list: Sequence[str] = (), out_list: Sequence[str] = (),
                informant: str = "", kind: str = "belief", meta: Optional[Dict[str, Any]] = None) -> None:
        n = self._node(key, datum, kind, meta)
        for k in list(in_list) + list(out_list):
            self._node(k)
        j = Justification(tuple(in_list), tuple(out_list), informant, False)
        if j not in n.justifications:
            n.justifications.append(j)
        self._record("justify", key, informant)
        self.relabel()

    def assume(self, key: str, datum: str = "", unless: Sequence[str] = (), informant: str = "",
               kind: str = "assumption", meta: Optional[Dict[str, Any]] = None) -> None:
        """Hypothèse non monotone : IN tant qu'aucun des nœuds `unless` n'est IN."""
        out = list(unless) or [f"nogood:{key}"]
        self.justify(key, datum, (), out, informant or "assumption", kind, meta)

    def retract(self, key: str, informant: str = "") -> None:
        n = self.nodes.get(key)
        if n is None:
            return
        n.justifications = [j for j in n.justifications if not j.premise]
        n.updated = time.time()
        self._record("retract", key, informant)
        self.relabel()

    def contradiction(self, key: str, in_list: Sequence[str], informant: str = "") -> List[str]:
        """Nœud de contradiction ; s'il est IN, retire l'hypothèse la plus récente de son support (backtracking)."""
        self.justify(key, f"contradiction: {key}", in_list, (), informant, "contradiction")
        self.nodes[key].contradiction = True
        defeated: List[str] = []
        for _ in range(8):
            if not self.is_in(key):
                break
            cands = [k for k in self.support_closure(key)
                     if self.nodes[k].label == IN and any(j.out_list for j in self.nodes[k].justifications)]
            if not cands:
                break
            victim = max(cands, key=lambda k: self.nodes[k].created)
            self.premise(f"nogood:{victim}", f"nogood for {victim}", "nogood", informant=f"contradiction:{key}")
            for j in self.nodes[victim].justifications:
                if j.out_list and f"nogood:{victim}" not in j.out_list:
                    j.out_list = tuple(j.out_list) + (f"nogood:{victim}",)
            self.relabel()
            defeated.append(victim)
        return defeated

    # ---- étiquetage --------------------------------------------------------------------------------------------
    def _valid(self, j: Justification, labels: Dict[str, str]) -> bool:
        return all(labels.get(k) == IN for k in j.in_list) and all(labels.get(k, OUT) == OUT for k in j.out_list)

    def relabel(self) -> None:
        labels = {k: OUT for k in self.nodes}
        history: List[frozenset] = []
        index: Dict[frozenset, int] = {}
        frozen: set = set()
        self.unstable = []

        def sweep() -> bool:
            changed = False
            for k, n in self.nodes.items():
                new = OUT if k in frozen else (IN if any(self._valid(j, labels) for j in n.justifications) else OUT)
                if labels[k] != new:
                    labels[k] = new
                    changed = True
            return changed

        for _ in range(self.max_iter):
            if not sweep():
                break
            state = frozenset(k for k, v in labels.items() if v == IN)
            if state in index:  # oscillation (boucle impaire via des listes OUT) : nœuds instables tenus OUT
                cycle = history[index[state]:] + [state]
                osc: set = set()
                for a, b in zip(cycle, cycle[1:]):
                    osc |= (a ^ b)
                frozen |= osc
                self.unstable = sorted(frozen)
                for _ in range(self.max_iter):
                    if not sweep():
                        break
                break
            index[state] = len(history)
            history.append(state)
        now = time.time()
        for k, n in self.nodes.items():
            if n.label != labels[k]:
                n.label = labels[k]
                n.updated = now

    # ---- consultation ------------------------------------------------------------------------------------------
    def has(self, key: str) -> bool:
        return key in self.nodes

    def is_in(self, key: str) -> bool:
        n = self.nodes.get(key)
        return bool(n and n.label == IN)

    def label(self, key: str) -> str:
        n = self.nodes.get(key)
        return n.label if n else OUT

    def support_closure(self, key: str) -> List[str]:
        """Nœuds du support courant (justification valide) de `key`, transitivement."""
        out: List[str] = []
        stack = [key]
        seen = set()
        labels = {k: n.label for k, n in self.nodes.items()}
        while stack:
            k = stack.pop()
            if k in seen or k not in self.nodes:
                continue
            seen.add(k)
            out.append(k)
            for j in self.nodes[k].justifications:
                if self._valid(j, labels):
                    stack.extend(j.in_list)
                    break
        return out

    def explain(self, key: str, depth: int = 3) -> str:
        def rec(k: str, d: int, indent: str) -> List[str]:
            n = self.nodes.get(k)
            if n is None:
                return [f"{indent}{k}: inconnu"]
            lines = [f"{indent}{k} [{n.label}] {n.datum[:120]}"]
            if d <= 0:
                return lines
            labels = {kk: nn.label for kk, nn in self.nodes.items()}
            for j in n.justifications:
                if self._valid(j, labels) or n.label == OUT:
                    tag = "prémisse" if j.premise else f"par {j.informant or '?'}"
                    lines.append(f"{indent}  ← {tag}" + (f", sauf {list(j.out_list)}" if j.out_list else ""))
                    for kk in j.in_list:
                        lines.extend(rec(kk, d - 1, indent + "    "))
                    if n.label == IN:
                        break
            return lines

        return "\n".join(rec(key, depth, ""))

    def query(self, kinds: Optional[Iterable[str]] = None, prefix: Optional[str] = None, text: Optional[str] = None,
              label: Optional[str] = IN, limit: int = 30) -> List[Dict[str, Any]]:
        ks = set(kinds or [])
        res = []
        for n in self.nodes.values():
            if label and n.label != label:
                continue
            if ks and n.kind not in ks:
                continue
            if prefix and not n.key.startswith(prefix):
                continue
            if text and text.lower() not in (n.key + " " + n.datum).lower():
                continue
            res.append(n)
        res.sort(key=lambda n: n.updated, reverse=True)
        return [{"key": n.key, "label": n.label, "kind": n.kind, "datum": n.datum, "meta": n.meta} for n in res[:limit]]

    def context(self, terms: Sequence[str] = (), limit: int = 25, kinds: Optional[Iterable[str]] = None) -> str:
        """Croyances IN les plus pertinentes pour `terms` (recouvrement lexical), puis les plus récentes."""
        want = _tokens(" ".join(terms))
        ks = set(kinds or [])
        cands = [n for n in self.nodes.values() if n.label == IN and n.kind not in ("nogood",) and (not ks or n.kind in ks)]
        scored = sorted(cands, key=lambda n: (len(want & _tokens(n.key + " " + n.datum)), n.updated), reverse=True)
        lines = [f"- [{n.kind}] {n.datum[:220]}" for n in scored[:limit]]
        out_fail = [n for n in self.nodes.values() if n.label == OUT and n.kind in ("requirement_status",) and n.justifications]
        if out_fail:
            lines.append("Retiré (n'est plus vrai) : " + "; ".join(n.datum[:80] for n in out_fail[:5]))
        return "\n".join(lines) if lines else "(aucune croyance)"

    def stats(self) -> Dict[str, Any]:
        n_in = sum(1 for n in self.nodes.values() if n.label == IN)
        return {"kind": self.kind, "nodes": len(self.nodes), "in": n_in, "out": len(self.nodes) - n_in,
                "contradictions_in": sum(1 for n in self.nodes.values() if n.contradiction and n.label == IN),
                "unstable": list(self.unstable)}

    # ---- persistance -------------------------------------------------------------------------------------------
    def _record(self, op: str, key: str, informant: str) -> None:
        self.log.append({"ts": round(time.time(), 3), "op": op, "key": key, "informant": informant})
        if len(self.log) > 5000:
            self.log = self.log[-5000:]

    def to_dict(self) -> Dict[str, Any]:
        return {"kind": self.kind, "nodes": [n.to_dict() for n in self.nodes.values()], "log": self.log[-500:]}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "DoyleJTMS":
        t = cls()
        for nd in d.get("nodes") or []:
            n = Node.from_dict(nd)
            t.nodes[n.key] = n
        t.log = list(d.get("log") or [])
        t.relabel()
        return t

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=1), encoding="utf-8")




# --------------------------------------------------------------------------------------------------------------
# Adaptateur DisjunctiveJTMS (local_llm_adk.epistemic.jtms) — même interface, sans justification non monotone
# --------------------------------------------------------------------------------------------------------------
class DisjunctiveAdapter:
    """Même interface que `DoyleJTMS` au-dessus de `DisjunctiveJTMS`.

    Différences assumées (c'est l'objet de la comparaison) : pas de liste OUT native. Une liste OUT est émulée par une
    réfutation quand un nœud « sauf » devient vérifié ; si ce nœud est ensuite retiré, la croyance réfutée n'est pas
    restaurée. Le retrait d'une prémisse est une réfutation en cascade.
    """

    kind = "disjunctive"

    def __init__(self) -> None:
        from local_llm_adk.epistemic.jtms import DisjunctiveJTMS

        self._t = DisjunctiveJTMS()
        self.reg: Dict[str, Dict[str, Any]] = {}
        self.out_watch: Dict[str, List[str]] = {}
        self.ops: List[Dict[str, Any]] = []
        self.unstable: List[str] = []

    def _enum(self):
        from local_llm_adk.epistemic.jtms import EpistemicStatus, GateType

        return EpistemicStatus, GateType

    def _reg(self, key: str, datum: str, kind: str, meta: Optional[Dict[str, Any]]) -> None:
        r = self.reg.setdefault(key, {"datum": datum or key, "kind": kind, "meta": {}, "created": time.time()})
        if datum:
            r["datum"] = datum
        if kind:
            r["kind"] = kind
        r["meta"].update(meta or {})
        r["updated"] = time.time()

    def _notify_verified(self, key: str) -> None:
        for watcher in self.out_watch.get(key, []):
            self._t.refute_node(watcher, reason=f"unless {key}")

    def premise(self, key: str, datum: str = "", kind: str = "fact", meta: Optional[Dict[str, Any]] = None,
                informant: str = "premise", _replay: bool = False) -> None:
        S, G = self._enum()
        self._reg(key, datum, kind, meta)
        if key in self._t.nodes:
            self._t.verify_node(key, evidence=informant)
        else:
            self._t.add_node(node_id=key, label=datum or key, gate_type=G.DIRECT, initial_status=S.VERIFIED)
            self._t.verify_node(key, evidence=informant)
        self._notify_verified(key)
        if not _replay:
            self.ops.append({"op": "premise", "key": key, "datum": datum, "kind": kind, "meta": meta or {}, "informant": informant})

    def justify(self, key: str, datum: str = "", in_list: Sequence[str] = (), out_list: Sequence[str] = (),
                informant: str = "", kind: str = "belief", meta: Optional[Dict[str, Any]] = None, _replay: bool = False) -> None:
        S, G = self._enum()
        self._reg(key, datum, kind, meta)
        for k in in_list:
            if k not in self._t.nodes:
                self._t.add_node(node_id=k, label=k, gate_type=G.DIRECT, initial_status=S.UNTESTED)
                self._reg(k, "", "belief", None)
        if in_list:
            self._t.add_node(node_id=key, label=datum or key, gate_type=G.AND, dependencies=list(in_list))
        else:
            self._t.add_node(node_id=key, label=datum or key, gate_type=G.DIRECT, initial_status=S.VERIFIED)
            self._t.verify_node(key, evidence=informant)
        for ok in out_list:
            self.out_watch.setdefault(ok, []).append(key)
            if ok in self._t.nodes and self._t.nodes[ok].status == S.VERIFIED:
                self._t.refute_node(key, reason=f"unless {ok}")
        if not _replay:
            self.ops.append({"op": "justify", "key": key, "datum": datum, "in": list(in_list), "out": list(out_list),
                             "informant": informant, "kind": kind, "meta": meta or {}})

    def assume(self, key: str, datum: str = "", unless: Sequence[str] = (), informant: str = "",
               kind: str = "assumption", meta: Optional[Dict[str, Any]] = None) -> None:
        self.justify(key, datum, (), list(unless) or [f"nogood:{key}"], informant or "assumption", kind, meta)

    def retract(self, key: str, informant: str = "", _replay: bool = False) -> None:
        if key in self._t.nodes:
            self._t.refute_node(key, reason=informant or "retract")
        if not _replay:
            self.ops.append({"op": "retract", "key": key, "informant": informant})

    def contradiction(self, key: str, in_list: Sequence[str], informant: str = "") -> List[str]:
        self.justify(key, f"contradiction: {key}", in_list, (), informant, "contradiction")
        if not self.is_in(key):
            return []
        cands = [k for k in in_list if self.reg.get(k, {}).get("kind") == "assumption" and self.is_in(k)]
        if not cands:
            cands = [k for k in in_list if self.is_in(k)]
        if not cands:
            return []
        victim = max(cands, key=lambda k: self.reg.get(k, {}).get("created", 0))
        self.retract(victim, informant=f"contradiction:{key}")
        return [victim]

    def has(self, key: str) -> bool:
        return key in self.reg

    def is_in(self, key: str) -> bool:
        S, _ = self._enum()
        if key not in self._t.nodes:
            return False
        return self._t.evaluate_node_truth(key) == S.VERIFIED

    def label(self, key: str) -> str:
        return IN if self.is_in(key) else OUT

    def explain(self, key: str, depth: int = 3) -> str:
        def rec(k: str, d: int, indent: str) -> List[str]:
            n = self._t.nodes.get(k)
            if n is None:
                return [f"{indent}{k}: inconnu"]
            lines = [f"{indent}{k} [{n.status.value}] {self.reg.get(k, {}).get('datum', '')[:120]}"]
            if d > 0:
                for dep in n.dependencies:
                    lines.extend(rec(dep, d - 1, indent + "    "))
            return lines

        return "\n".join(rec(key, depth, ""))

    def query(self, kinds: Optional[Iterable[str]] = None, prefix: Optional[str] = None, text: Optional[str] = None,
              label: Optional[str] = IN, limit: int = 30) -> List[Dict[str, Any]]:
        ks = set(kinds or [])
        res = []
        for k, r in self.reg.items():
            lab = self.label(k)
            if label and lab != label:
                continue
            if ks and r["kind"] not in ks:
                continue
            if prefix and not k.startswith(prefix):
                continue
            if text and text.lower() not in (k + " " + r["datum"]).lower():
                continue
            res.append((r.get("updated", 0), {"key": k, "label": lab, "kind": r["kind"], "datum": r["datum"], "meta": r["meta"]}))
        res.sort(key=lambda t: t[0], reverse=True)
        return [x for _, x in res[:limit]]

    def context(self, terms: Sequence[str] = (), limit: int = 25, kinds: Optional[Iterable[str]] = None) -> str:
        want = _tokens(" ".join(terms))
        ks = set(kinds or [])
        cands = [(k, r) for k, r in self.reg.items() if self.is_in(k) and r["kind"] != "nogood" and (not ks or r["kind"] in ks)]
        cands.sort(key=lambda kr: (len(want & _tokens(kr[0] + " " + kr[1]["datum"])), kr[1].get("updated", 0)), reverse=True)
        lines = [f"- [{r['kind']}] {r['datum'][:220]}" for _, r in cands[:limit]]
        return "\n".join(lines) if lines else "(aucune croyance)"

    def stats(self) -> Dict[str, Any]:
        n_in = sum(1 for k in self.reg if self.is_in(k))
        return {"kind": self.kind, "nodes": len(self.reg), "in": n_in, "out": len(self.reg) - n_in,
                "contradictions_in": sum(1 for k, r in self.reg.items() if r["kind"] == "contradiction" and self.is_in(k)),
                "unstable": []}

    def to_dict(self) -> Dict[str, Any]:
        nodes = [
            {"key": k, "label": self.label(k), "kind": r["kind"], "datum": r["datum"], "meta": r["meta"]}
            for k, r in self.reg.items()
        ]
        return {"kind": self.kind, "ops": self.ops, "nodes": nodes}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "DisjunctiveAdapter":
        t = cls()
        for op in d.get("ops") or []:
            if op["op"] == "premise":
                t.premise(op["key"], op.get("datum", ""), op.get("kind", "fact"), op.get("meta"), op.get("informant", ""))
            elif op["op"] == "justify":
                t.justify(op["key"], op.get("datum", ""), op.get("in") or (), op.get("out") or (), op.get("informant", ""),
                          op.get("kind", "belief"), op.get("meta"))
            elif op["op"] == "retract":
                t.retract(op["key"], op.get("informant", ""))
        return t

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=1), encoding="utf-8")


TMS_KINDS = {"doyle": DoyleJTMS, "disjunctive": DisjunctiveAdapter}


def make_tms(kind: str):
    if kind not in TMS_KINDS:
        raise ValueError(f"type de JTMS inconnu : {kind} (choix : {sorted(TMS_KINDS)})")
    return TMS_KINDS[kind]()


def load_tms(kind: str, path: Path):
    if not path.is_file():
        return make_tms(kind)
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("kind") != kind:
        raise ValueError(f"{path}: JTMS de type {data.get('kind')} (attendu {kind})")
    return TMS_KINDS[kind].from_dict(data)
