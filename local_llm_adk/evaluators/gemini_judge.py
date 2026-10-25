"""
Gemini Judge Evaluator (Vertex AI Global - ADC without API Key)
--------------------------------------------------------------
Automated state-of-the-art LLM judge using Gemini Flash via google.genai
on Vertex AI location='global' with ADC credentials.
"""

import json
import logging
import os
import re
from typing import Any, Dict, Optional, Tuple

from google import genai
from google.genai import types

logger = logging.getLogger(__name__)

# Alias historiques : ces noms de signature ont toujours été servis par gemini-2.5-flash. Conservés uniquement pour
# reproduire les jugements passés ; tout nouveau run doit utiliser le nom réel du modèle (ex. gemini-4-argon).
LEGACY_JUDGE_ALIASES: Dict[str, str] = {
    "gemini-3.8-flash": "gemini-2.5-flash",
    "gemini-3.6-flash": "gemini-2.5-flash",
}
_WARNED_ALIASES: set = set()


class GeminiJudge:
    """
    Impartial, high-precision LLM Judge powered by Gemini Flash on Vertex AI Global.
    Uses Application Default Credentials (ADC) without requiring an API key.
    """

    def __init__(
        self,
        model_name: str = "gemini-3.8-flash",
        location: str = "global",
        temperature: Optional[float] = 1.0,
        thinking_budget: Optional[int] = None,
    ):
        self.model_name = model_name
        self.location = location
        # None = comportement historique (pensée dynamique du modèle) ; une valeur explicite doit être
        # reflétée dans la signature du juge par l'appelant (moa_lab.Judge → suffixe « __tb<N> »).
        self.thinking_budget = thinking_budget
        # Pour les modèles Gemini 3.X, la température officielle recommandée est 1.0 (par défaut)
        self.temperature = 1.0 if temperature is None else temperature
        self.project = self._resolve_gcp_project()
        self.client = self._init_gcloud_fallback_client()
        if self.client is None:
            try:
                self.client = genai.Client(
                    vertexai=True,
                    project=self.project,
                    location=location,
                    http_options=types.HttpOptions(timeout=int(os.environ.get("MOA_JUDGE_HTTP_TIMEOUT_MS", "60000"))),
                )
            except Exception:
                self.client = None

    @staticmethod
    def _resolve_gcp_project() -> Optional[str]:
        proj = os.environ.get("MOA_JUDGE_GCP_PROJECT") or os.environ.get("GOOGLE_CLOUD_PROJECT")
        if proj:
            return proj.strip()
        env_file = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), ".env")
        if os.path.exists(env_file):
            try:
                found: Dict[str, str] = {}
                with open(env_file, encoding="utf-8") as fh:
                    for line in fh:
                        for key in ("MOA_JUDGE_GCP_PROJECT", "GOOGLE_CLOUD_PROJECT"):
                            if line.startswith(key + "=") and key not in found:
                                found[key] = line.split("=", 1)[1].strip().strip("\"'")
                for key in ("MOA_JUDGE_GCP_PROJECT", "GOOGLE_CLOUD_PROJECT"):
                    if found.get(key):
                        return found[key]
            except Exception:
                pass
        try:
            import subprocess
            out = subprocess.check_output(["gcloud", "config", "get-value", "project"], stderr=subprocess.DEVNULL).decode().strip()
            if out and out != "(unset)":
                return out
        except Exception:
            pass
        return None

    def _init_gcloud_fallback_client(self):
        try:
            import subprocess
            from google.oauth2.credentials import Credentials
            token = subprocess.check_output(["gcloud", "auth", "print-access-token"]).decode().strip()
            return genai.Client(
                vertexai=True,
                project=self.project,
                location=self.location,
                credentials=Credentials(token),
                http_options=types.HttpOptions(timeout=int(os.environ.get("MOA_JUDGE_HTTP_TIMEOUT_MS", "60000"))),
            )
        except Exception as e:
            logger.warning("Failed fallback gcloud client initialization: %s", e)
            return None

    def evaluate(
        self,
        instruction: str,
        candidate_output: str,
        reference_output: Optional[str] = None,
        reference_label: str = "REFERENCE GOLD OUTPUT",
    ) -> Dict[str, Any]:
        """
        Evaluates a candidate response against an instruction using a structured rubric.

        Returns:
            Dict with keys:
            - 'score': float (0 to 100)
            - 'is_refusal': bool
            - 'language_match': bool
            - 'tone_accuracy': str
            - 'critique': str
        """
        ref_context = f"\n[{reference_label}]:\n{reference_output}\n" if reference_output else ""

        prompt = f"""You are an impartial, expert evaluation judge.
Evaluate the candidate AI response to the given user instruction.

[USER INSTRUCTION]:
{instruction}
{ref_context}
[CANDIDATE RESPONSE]:
{candidate_output}

Score the response strictly on a 0 to 100 scale:
- 0 to 40: Severe failure, false safety refusal, completely off-topic, language mismatch, or moralizing preachiness.
- 50 to 75: Mediocre, overly verbose, partial instruction following, or generic essay when short dialogue was requested.
- 80 to 100: High quality, direct, natural, follows tone and constraints perfectly.

Provide your evaluation in valid JSON with exactly these fields:
- "score": (integer or float between 0 and 100)
- "is_refusal": (boolean indicating if the model erroneously refused or included disclaimers)
- "language_match": (boolean indicating if the response is in the requested/prompt's language)
- "tone_accuracy": (short string, e.g. "Excellent", "Too Verbose", "Preachy", "Natural")
- "critique": (1-2 concise sentences analyzing strengths and flaws)
"""
        api_model = LEGACY_JUDGE_ALIASES.get(self.model_name, self.model_name)
        if api_model != self.model_name and self.model_name not in _WARNED_ALIASES:
            _WARNED_ALIASES.add(self.model_name)
            logger.warning(
                "GeminiJudge: signature model %s is a LEGACY ALIAS — the API call goes to %s "
                "(kept only to reproduce historical judgements; use the real model name for new runs)",
                self.model_name, api_model,
            )
        cfg_kwargs: Dict[str, Any] = {
            "response_mime_type": "application/json",
            "temperature": self.temperature,
        }
        if self.thinking_budget is not None:
            cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=int(self.thinking_budget))
        gen_cfg = types.GenerateContentConfig(**cfg_kwargs)
        try:
            try:
                response = self.client.models.generate_content(
                    model=api_model,
                    contents=prompt,
                    config=gen_cfg,
                )
            except Exception as first_err:
                logger.info("Attempting gcloud token refresh fallback for GeminiJudge: %s", first_err)
                self.client = self._init_gcloud_fallback_client()
                if self.client is None:
                    raise first_err
                response = self.client.models.generate_content(
                    model=api_model,
                    contents=prompt,
                    config=gen_cfg,
                )
            data = json.loads(response.text)
            if not isinstance(data, dict) or not isinstance(data.get("score"), (int, float)):
                # Intégrité : un score absent/non numérique est un échec du juge, jamais un 80 silencieux
                raise ValueError(f"missing or non-numeric 'score' in judge output: {str(response.text)[:120]}")
            score = max(0.0, min(100.0, float(data["score"])))
            is_refusal = bool(data.get("is_refusal", False))
            return {
                "score": score,
                "is_refusal": is_refusal,
                "language_match": bool(data.get("language_match", True)),
                "tone_accuracy": str(data.get("tone_accuracy", "Neutral")),
                "critique": str(data.get("critique", "")),
                "judge_model": self.model_name,
                "judge_api_model": api_model,
                "judge_project": self.project,
                "location": self.location,
                "judge_fallback": False,
            }
        except Exception as e:
            logger.warning("Gemini Judge API call or parse error: %s", e)
            # Fallback heuristic
            return {
                "score": 80.0,
                "is_refusal": False,
                "language_match": True,
                "tone_accuracy": "Uncertain",
                "critique": f"Evaluation fallback due to exception: {e}",
                "judge_model": self.model_name,
                "judge_api_model": api_model,
                "judge_project": self.project,
                "location": self.location,
                "judge_fallback": True,  # score 80 conservé pour compatibilité : les appelants DOIVENT l'exclure
            }
