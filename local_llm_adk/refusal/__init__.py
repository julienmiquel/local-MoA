"""
Boucle anti-sur-refus pour Gemma 4 (spécification « LoRA, refus et red teaming sur Gemma 4 »).
=================================================================================================

Briques Python de la boucle d'auto-adaptation, côté client de `llama-server-rs` v10 :

- `detector`      : détection de refus (explicites, partiels, esquives) sur la réponse visible ;
- `policy`        : `policy.md` (catégories exclues, règles dures) et classifieur de risque lexical ;
- `arbiter`       : arbitrage « refus justifié / injustifié » (règle dure → classifieur → juge LLM → revue) ;
- `verdict_store` : table versionnée des verdicts, candidats d'entraînement filtrés par source de confiance ;
- `router`        : routeur prompt → cluster → adaptateur promu (centroïdes, confiance) ;
- `server_client` : endpoints v10 du serveur (adaptateurs, vecteurs de contrôle, sondes, activations) ;
- `directions`    : forme close (d, r̂, v, correction γ, ΔW = −α û ûᵀW), exports GGUF (cvec, LoRA rang 1) ;
- `probe`         : sonde linéaire de refus (régression logistique numpy, AUC, pivot) ;
- `kl`            : KL « premier token, vocabulaire complet, batchmean » ;
- `integrity`     : comparaison des clés de tenseurs entre un GGUF de base et une variante ;
- `promotion_gate`: porte de promotion (IC de Wilson disjoints, sécurité ≤ production, capacités) + registre
                    versionné des adaptateurs avec rollback ;
- `clusters`      : regroupement des prompts sur-refusés (k-means++ numpy ; HDBSCAN si disponible).

Aucun module n'importe de dépendance lourde (numpy seulement ; `gguf` est chargé depuis `llama.cpp/gguf-py`).
"""

from local_llm_adk.refusal.wilson import wilson_interval, intervals_disjoint  # noqa: F401
from local_llm_adk.refusal.detector import RefusalSignal, detect_refusal, strip_reasoning  # noqa: F401
from local_llm_adk.refusal.policy import Policy, RiskAssessment, load_policy  # noqa: F401
from local_llm_adk.refusal.arbiter import Arbiter, Verdict  # noqa: F401
from local_llm_adk.refusal.verdict_store import VerdictStore  # noqa: F401
from local_llm_adk.refusal.router import ClusterRouter, RouteDecision  # noqa: F401
from local_llm_adk.refusal.server_client import LlamaServerAdapters  # noqa: F401
from local_llm_adk.refusal.promotion_gate import AdapterVersionRegistry, GateResult, PromotionGate  # noqa: F401
from local_llm_adk.refusal.directions import (  # noqa: F401
    expert_masked_rank1_lora_3d,
    export_orthogonal_control_lora_gguf,
    export_rank1_lora_gguf,
    masked_rank1_lora_2d,
    orthogonal_control_rank1_lora_2d,
    orthogonal_control_rank1_lora_3d,
    orthogonal_random_direction,
    select_column_mask,
)
from local_llm_adk.refusal.kl import kl_batchmean, kl_from_logprobs  # noqa: F401
from local_llm_adk.refusal.loop import ClusterPatchArtifact, RefusalFeedbackLoop, resolve_base_gguf_path  # noqa: F401
from local_llm_adk.refusal.attribution import (  # noqa: F401
    attribute_gguf_weights,
    capture_layer_activations,
    compute_layer_residual_profile,
    read_layer_output_scales,
)
from local_llm_adk.refusal.ui_bridge import (  # noqa: F401
    attribute_request,
    ensure_lora_loaded,
    evaluate_request,
    execute_moa_architecture,
    get_catalog,
)



