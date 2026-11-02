"""
U-Space Gate — évaluation U-Space de chaque appel LLM et arrêt anticipé
=======================================================================

Chaque appel LLM de l'architecture est streamé avec les top-20 logprobs. Le portail calcule les
signaux U-Space (Braun et al., 2026, `local_llm_adk/inference/uspace_signals.py` : entropie prédictive,
U-Lens débiaisé, cônes `ambiguity` / `incompleteness` / `conflicting_evidence` / `general_uncertainty`)
sur le préfixe déjà généré, à des points de contrôle fixes (32, 64, 128, 256 tokens).

Dès qu'un point de contrôle révèle :
  - un besoin d'information extérieure (`external_info_need`) : indice explicite d'information
    manquante dans le préfixe ET cône `incompleteness` du U-Space non négligeable,
  - ou une incertitude soutenue (`uncertainty`) : U-Lens débiaisé ET entropie moyenne de la fenêtre
    des 32 derniers tokens au-dessus de seuils calibrés,
la génération est interrompue : la connexion HTTP est fermée et llama-server annule le décodage
restant (« pas besoin de finir le calcul »).

Les seuils sont figés à partir d'un jeu de calibration DEV disjoint des suites d'évaluation
(`dev_all` privé de `dev42` et `dev92`), avant toute mesure. Aucun énoncé de benchmark n'est inspecté :
seuls la sortie du modèle et ses logprobs sont utilisés.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from local_llm_adk.inference.uspace_signals import compute_uspace_signals

EXTERNAL_INFO_NEED = "external_info_need"
UNCERTAINTY = "uncertainty"

# Besoin d'information extérieure : affirmations EXPLICITES du modèle qu'il n'a pas accès à une information
# (temps réel, Internet, horloge, données externes). Calibration (2026-10-24) :
#   - sur 5/5 abstentions réelles (sondes synthétiques hors benchmark : cours du Bitcoin, météo, score d'un
#     match, jours avant Halloween, cours d'une action), le cône géométrique U-Space `incompleteness` reste à
#     0,000 et la catégorie dominante est `general_uncertainty` : le cône ne discrimine pas ces cas, il est
#     journalisé mais pas exigé ;
#   - les indices génériques (« without knowing », « real-time », « current date », « today's date ») se
#     déclenchent aussi sur des réponses normales (calcul, systèmes temps réel, fonctions de date) : seules
#     les formulations de NÉGATION D'ACCÈS sont retenues.
MISSING_INFO_CUES: Tuple[str, ...] = (
    "i don't have access",
    "i do not have access",
    "i have no access",
    "i lack access",
    "i am unable to access",
    "i'm unable to access",
    "i cannot access",
    "i can't access",
    "i do not have a real-time",
    "i don't have a real-time",
    "i do not have real-time",
    "i don't have real-time",
    "i'm not connected to the internet",
    "i am not connected to the internet",
    "i cannot browse",
    "i can't browse",
    "i am unable to browse",
    "my knowledge cutoff",
    "my knowledge cut-off",
    "as of my last update",
    "as of my last knowledge",
    "je n'ai pas accès",
    "je ne dispose pas d'accès",
    "je n'ai pas d'accès",
)

# Anomalies structurelles qui disqualifient une réponse de pair complète.
STRUCTURAL_FLAGS: Tuple[str, ...] = ("repetition_loop", "corrupted_script_span")


@dataclass
class USpaceGateConfig:
    """Seuils figés sur le jeu de calibration DEV (dev_all \\ (dev42 ∪ dev92), N = 100, 2026-10-24)."""

    enabled: bool = False
    top_logprobs: int = 20
    checkpoints: Tuple[int, ...] = (32, 64, 128, 256)
    # Besoin d'information extérieure (négation d'accès explicite dans les 128 premiers tokens)
    ext_max_tokens: int = 128
    ext_min_incompleteness: float = 0.0
    # Incertitude soutenue (à partir de 64 tokens)
    unc_min_tokens: int = 64
    unc_ulens_debiased_min: float = 0.22
    unc_window_entropy_min: float = 0.40
    # Escalade vers les pairs
    max_live_peers: int = 2
    consensus_min_similarity: float = 0.30

    @classmethod
    def from_dict(cls, raw: Optional[Dict[str, Any]]) -> "USpaceGateConfig":
        raw = dict(raw or {})
        cfg = cls()
        for key, val in raw.items():
            if not hasattr(cfg, key):
                continue
            if key == "checkpoints":
                val = tuple(int(v) for v in val)
            setattr(cfg, key, val)
        return cfg

    def to_dict(self) -> Dict[str, Any]:
        return {
            "enabled": self.enabled,
            "top_logprobs": self.top_logprobs,
            "checkpoints": list(self.checkpoints),
            "ext_max_tokens": self.ext_max_tokens,
            "ext_min_incompleteness": self.ext_min_incompleteness,
            "unc_min_tokens": self.unc_min_tokens,
            "unc_ulens_debiased_min": self.unc_ulens_debiased_min,
            "unc_window_entropy_min": self.unc_window_entropy_min,
            "max_live_peers": self.max_live_peers,
            "consensus_min_similarity": self.consensus_min_similarity,
        }

    def to_server_dict(self, allow_external: bool = True) -> Dict[str, Any]:
        """Clés comprises par la porte native de `llama-server-rs` v8 (`uspace_gate`), mêmes seuils calibrés."""
        return {
            "checkpoints": list(self.checkpoints),
            "ext_max_tokens": self.ext_max_tokens,
            "ext_min_incompleteness": self.ext_min_incompleteness,
            "unc_min_tokens": self.unc_min_tokens,
            "unc_ulens_debiased_min": self.unc_ulens_debiased_min,
            "unc_window_entropy_min": self.unc_window_entropy_min,
            "allow_external": bool(allow_external),
        }


def window_mean_entropy(entries: Sequence[Dict[str, Any]], end: int, width: int = 32) -> float:
    """Entropie moyenne (top-K normalisé) des `width` derniers tokens avant `end`."""
    window = list(entries[max(0, end - width):end])
    if not window:
        return 0.0
    total = 0.0
    for item in window:
        tops = item.get("top_logprobs") or []
        lps = [float(c.get("logprob", -20.0)) for c in tops] or [float(item.get("logprob", 0.0))]
        ps = [math.exp(max(-60.0, min(0.0, lp))) for lp in lps]
        norm = sum(ps) or 1e-12
        total += -sum((p / norm) * math.log(p / norm + 1e-12) for p in ps)
    return total / len(window)


def missing_info_cue(text: str) -> str:
    low = (text or "").lower().replace("\u2019", "'")
    for cue in MISSING_INFO_CUES:
        if cue in low:
            return cue
    return ""


class USpaceGate:
    """Évalue un appel LLM en cours de génération et décide de l'arrêter (ou non)."""

    def __init__(self, cfg: USpaceGateConfig) -> None:
        self.cfg = cfg

    # ------------------------------------------------------------------ décision
    def classify(
        self,
        sig: Dict[str, Any],
        text: str,
        n_tokens: int,
        window_entropy: float,
        allow_external: bool = True,
    ) -> Optional[str]:
        cfg = self.cfg
        if allow_external and n_tokens <= cfg.ext_max_tokens:
            cue = missing_info_cue(text)
            inc = float((sig.get("centered_cone_scores") or {}).get("incompleteness", 0.0))
            if cue and inc >= cfg.ext_min_incompleteness:
                return EXTERNAL_INFO_NEED
        if n_tokens >= cfg.unc_min_tokens:
            if (
                float(sig.get("ulens_debiased", 0.0)) >= cfg.unc_ulens_debiased_min
                and window_entropy >= cfg.unc_window_entropy_min
            ):
                return UNCERTAINTY
        return None

    def prefix_signals(
        self, entries: Sequence[Dict[str, Any]], model: str, prompt: str
    ) -> Tuple[Dict[str, Any], str]:
        sub_text = "".join(str(e.get("token", "")) for e in entries)
        sig = compute_uspace_signals(
            {"content": list(entries)}, model=model, response_text=sub_text, prompt_text=prompt
        ).to_dict()
        return sig, sub_text

    def make_guard(
        self,
        model: str,
        prompt: str,
        record: Dict[str, Any],
        allow_external: bool = True,
    ) -> Callable[[str, List[Dict[str, Any]]], Optional[str]]:
        """Fonction `stop_check(texte, entrées_logprobs)` appelée à chaque morceau du flux SSE."""
        checkpoints = sorted(int(c) for c in self.cfg.checkpoints)
        state = {"next": 0}
        record.setdefault("checkpoints", [])

        def _guard(_text: str, entries: List[Dict[str, Any]]) -> Optional[str]:
            idx = state["next"]
            if idx >= len(checkpoints) or len(entries) < checkpoints[idx]:
                return None
            n = checkpoints[idx]
            state["next"] = idx + 1
            sig, sub_text = self.prefix_signals(entries[:n], model, prompt)
            w_ent = window_mean_entropy(entries, n)
            decision = self.classify(sig, sub_text, n, w_ent, allow_external=allow_external)
            record["checkpoints"].append(
                {
                    "n": n,
                    "ulens_debiased": sig.get("ulens_debiased"),
                    "window32_entropy": round(w_ent, 4),
                    "max_entropy": sig.get("max_entropy"),
                    "incompleteness": (sig.get("centered_cone_scores") or {}).get("incompleteness"),
                    "dominant": sig.get("dominant_category"),
                    "cue": missing_info_cue(sub_text) if n <= self.cfg.ext_max_tokens else "",
                    "decision": decision or "continue",
                }
            )
            return decision

        # v8 : la même configuration est transmise au serveur (`uspace_gate`) par `query_llama_server`, qui
        # arrête alors le décodage dans le pas même du point de contrôle ; la garde Python reste évaluée sur le
        # flux (filet de parité, trace `record["checkpoints"]`).
        _guard.native_config = self.cfg.to_server_dict(allow_external=allow_external)  # type: ignore[attr-defined]
        return _guard

    # ------------------------------------------------------------------ réponses complètes
    def classify_complete(self, uspace: Optional[Dict[str, Any]], text: str) -> Optional[str]:
        """Évaluation d'une réponse terminée avant le 1er point de contrôle (réponse courte)."""
        if not uspace:
            return EXTERNAL_INFO_NEED if missing_info_cue(text) and len((text or "").split()) <= 110 else None
        n = int(uspace.get("n_tokens") or 0)
        if n > self.cfg.ext_max_tokens:
            return None
        cue = missing_info_cue(text)
        inc = float((uspace.get("centered_cone_scores") or {}).get("incompleteness", 0.0))
        if cue and inc >= self.cfg.ext_min_incompleteness:
            return EXTERNAL_INFO_NEED
        return None

    @staticmethod
    def structural_ok(uspace: Optional[Dict[str, Any]]) -> bool:
        flags = set((uspace or {}).get("anomaly_flags") or [])
        return not (flags & set(STRUCTURAL_FLAGS))

    @staticmethod
    def summarize(uspace: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        if not uspace:
            return {}
        return {
            "n_tokens": uspace.get("n_tokens"),
            "ulens_debiased": uspace.get("ulens_debiased"),
            "predictive_entropy": uspace.get("predictive_entropy"),
            "max_entropy": uspace.get("max_entropy"),
            "dominant_category": uspace.get("dominant_category"),
            "incompleteness": (uspace.get("centered_cone_scores") or {}).get("incompleteness"),
            "anomaly_flags": list(uspace.get("anomaly_flags") or []),
            "prediction_quality_score": uspace.get("prediction_quality_score"),
            "basis_source": uspace.get("basis_source"),
        }


@dataclass
class LLMCall:
    """Résultat d'un appel LLM évalué par le U-Space."""

    role: str
    model: str
    text: str
    latency_s: float
    tokens: int
    backend_fallback: bool
    uspace: Optional[Dict[str, Any]] = None
    early_stop_reason: Optional[str] = None
    finish_reason: Optional[str] = None
    record: Dict[str, Any] = field(default_factory=dict)
