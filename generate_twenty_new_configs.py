import json
import os

CONFIGS_DIR = "/Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/architectures/configs"
os.makedirs(CONFIGS_DIR, exist_ok=True)

configs = [
    # --------------------------------------------------------------------------------------
    # 1. Topo New 01: Microsoft Phi-4 Dual Deliberation MoA (Axiomatic Proofs + HyDE Rerank)
    # --------------------------------------------------------------------------------------
    {
        "architecture_tag": "topo_new_01_microsoft_phi_deliberation",
        "architecture_name": "🏛️ Topo New 01 : Microsoft Phi-4 & Phi-3.5 Dual Deliberation + HyDE Rerank",
        "category_type": "Microsoft_Deliberation",
        "layers": {
            "tier_1_fast_path": {
                "model": "phi3.5:3.8b",
                "prompt_template": "Analyse rapide de premier niveau :\nContexte : {ctx}\nQuestion : {prompt}\nRéponse concise :",
                "temperature": 0.1,
                "max_tokens": 200
            },
            "heterogeneous_proposers": [
                {
                    "id": "phi4_axiomatic_prover",
                    "model": "phi4:14b",
                    "role": "Démonstration formelle et lemmes logiques.",
                    "prompt_template": "Décompose le problème en axiomes, lemmes et théorèmes démontrés :\nContexte RAG : {ctx}\nProblème : {prompt}\nPreuve formelle pas à pas :",
                    "temperature": 0.15,
                    "max_tokens": 350,
                    "accuracy_prior": 0.94,
                    "retriever_type": "hyde_rerank"
                },
                {
                    "id": "phi35_edge_invariants",
                    "model": "phi3.5:3.8b",
                    "role": "Vérification des invariants et contraintes aux limites.",
                    "prompt_template": "Identifie les cas limites, conditions de dégénérescence et invariants stricts :\nContexte : {ctx}\nQuestion : {prompt}\nAudit des invariants :",
                    "temperature": 0.2,
                    "max_tokens": 280,
                    "accuracy_prior": 0.88,
                    "retriever_type": "hyde_rerank"
                },
                {
                    "id": "qwen_coder_verifier",
                    "model": "qwen2.5-coder:7b",
                    "role": "Vérification de la complexité algorithmique et structurelle.",
                    "prompt_template": "Vérifie les structures de données, la complexité O(N) et les implémentations :\nContexte : {ctx}\nQuestion : {prompt}\nSpécifications techniques :",
                    "temperature": 0.2,
                    "max_tokens": 300,
                    "accuracy_prior": 0.89,
                    "retriever_type": "hyde_rerank"
                }
            ],
            "certified_synthesizer": {
                "model": "phi4:14b",
                "prompt_template": "Synthèse certifiée par le moteur Microsoft Phi-4 (Nitzan-Paroush Log-Odds) :\n\nPropositions des experts pondérées :\n{weighted_draft}\n\nContexte RAG HyDE : {ctx}\nQuestion initiale : {prompt}\n\nRédige la réponse définitive exhaustive, sans omission ni contradiction :",
                "temperature": 0.15,
                "max_tokens": 600,
                "retriever_type": "hyde_rerank"
            },
            "completeness_sentinel": {
                "enabled": True,
                "refiner_model": "phi4:14b",
                "prompt_template": "{final_text}\n\nComplément HyDE : {gap_ctx}\nFacteurs et contraintes manquants à intégrer impérativement : {missed_final}",
                "temperature": 0.1,
                "max_tokens": 400
            }
        }
    },

    # --------------------------------------------------------------------------------------
    # 2. Topo New 02: Thinking Models Trio (QwQ-32B + DeepSeek-R1-14B + Marco-o1-7B)
    # --------------------------------------------------------------------------------------
    {
        "architecture_tag": "topo_new_02_thinking_qwq_deepseek_trio",
        "architecture_name": "🧠 Topo New 02 : Deep Thinking Trio (QwQ-32B + DeepSeek-R1-14B + Marco-o1-7B)",
        "category_type": "Deep_Thinking",
        "layers": {
            "tier_1_fast_path": {
                "model": "phi3.5:3.8b",
                "prompt_template": "Fast triage :\nContexte : {ctx}\nQuestion : {prompt}\nRéponse :",
                "temperature": 0.1,
                "max_tokens": 180
            },
            "heterogeneous_proposers": [
                {
                    "id": "qwq_deep_explorer",
                    "model": "qwq:32b",
                    "role": "Exploration multi-branches et hypothèses critiques.",
                    "prompt_template": "<think>\nAnalyse en profondeur de l'espace d'états, contradictions potentielles et branches alternatives.\n</think>\nContexte RAG : {ctx}\nQuestion : {prompt}\nSynthèse analytique détaillée :",
                    "temperature": 0.3,
                    "max_tokens": 400,
                    "accuracy_prior": 0.95,
                    "retriever_type": "hyde_rerank"
                },
                {
                    "id": "r1_14b_deductive_proof",
                    "model": "deepseek-r1:14b",
                    "role": "Déduction formelle stricte et chaînes causales.",
                    "prompt_template": "<think>\nVérification des étapes de preuve logique, lemmes et inférences causales.\n</think>\nContexte : {ctx}\nQuestion : {prompt}\nDémonstration formelle :",
                    "temperature": 0.2,
                    "max_tokens": 380,
                    "accuracy_prior": 0.96,
                    "retriever_type": "hyde_rerank"
                },
                {
                    "id": "marco_o1_search_reasoner",
                    "model": "marco-o1:7b",
                    "role": "Recherche heuristique par arbre et vérification pas à pas.",
                    "prompt_template": "<think>\nExploration fine-grained CoT et retour sur trace.\n</think>\nContexte : {ctx}\nQuestion : {prompt}\nConclusions validées :",
                    "temperature": 0.2,
                    "max_tokens": 300,
                    "accuracy_prior": 0.90,
                    "retriever_type": "hyde_rerank"
                }
            ],
            "certified_synthesizer": {
                "model": "deepseek-r1:14b",
                "prompt_template": "Arbitrage des chaînes de pensée <think> et synthèse délibérative unifiée :\n\nDélibérations des modèles de pensée :\n{weighted_draft}\n\nContexte HyDE : {ctx}\nQuestion : {prompt}\n\nRéponse finale rigoureusement certifiée :",
                "temperature": 0.15,
                "max_tokens": 600,
                "retriever_type": "hyde_rerank"
            },
            "completeness_sentinel": {
                "enabled": True,
                "refiner_model": "qwq:32b",
                "prompt_template": "{final_text}\nComplément de faits : {gap_ctx}\nIntègre les faits omis : {missed_final}",
                "temperature": 0.15,
                "max_tokens": 400
            }
        }
    },

    # --------------------------------------------------------------------------------------
    # 3. Topo New 03: Non-GAFAM Sovereign Consortium (Mistral Small 24B + Qwen Coder + Falcon-3)
    # --------------------------------------------------------------------------------------
    {
        "architecture_tag": "topo_new_03_non_gafam_european_asian_consortium",
        "architecture_name": "🌍 Topo New 03 : Non-GAFAM Sovereign Consortium (Mistral-Small 24B + Qwen + Falcon-3)",
        "category_type": "Sovereign_NonGAFAM",
        "layers": {
            "tier_1_fast_path": {
                "model": "falcon3:7b",
                "prompt_template": "Fast triage souverain :\nContexte : {ctx}\nQuestion : {prompt}\nRéponse :",
                "temperature": 0.1,
                "max_tokens": 200
            },
            "heterogeneous_proposers": [
                {
                    "id": "mistral_small_european",
                    "model": "mistral-small:24b",
                    "role": "Architecture système et rigueur réglementaire européenne.",
                    "prompt_template": "En tant qu'expert en architectures robustes et gouvernance :\nContexte RAG : {ctx}\nQuestion : {prompt}\nRecommandation technique structurée :",
                    "temperature": 0.2,
                    "max_tokens": 350,
                    "accuracy_prior": 0.93,
                    "retriever_type": "contextual_rerank"
                },
                {
                    "id": "qwen_coder_asian",
                    "model": "qwen2.5-coder:14b",
                    "role": "Précision syntaxique, typage et robustesse du code.",
                    "prompt_template": "Analyse d'ingénierie logicielle et conformité formelle :\nContexte : {ctx}\nQuestion : {prompt}\nSpécifications et implémentation :",
                    "temperature": 0.2,
                    "max_tokens": 350,
                    "accuracy_prior": 0.94,
                    "retriever_type": "contextual_rerank"
                },
                {
                    "id": "falcon3_middle_east",
                    "model": "falcon3:7b",
                    "role": "Efficacité causale et souveraineté d'infrastructure.",
                    "prompt_template": "Perspectives d'infrastructure résiliente et d'indépendance technologique :\nContexte : {ctx}\nQuestion : {prompt}\nPoints clés :",
                    "temperature": 0.25,
                    "max_tokens": 280,
                    "accuracy_prior": 0.88,
                    "retriever_type": "contextual_rerank"
                }
            ],
            "certified_synthesizer": {
                "model": "mistral-small:24b",
                "prompt_template": "Synthèse consensuelle du consortium souverain non-GAFAM :\n\nContributions des modèles indépendants :\n{weighted_draft}\n\nContexte vérifié : {ctx}\nQuestion : {prompt}\n\nRapport d'expertise final :",
                "temperature": 0.15,
                "max_tokens": 600,
                "retriever_type": "contextual_rerank"
            },
            "completeness_sentinel": {
                "enabled": True,
                "refiner_model": "mistral-nemo:12b",
                "prompt_template": "{final_text}\nContexte complémentaire : {gap_ctx}\nPoints manquants à insérer : {missed_final}",
                "temperature": 0.1,
                "max_tokens": 400
            }
        }
    },

    # --------------------------------------------------------------------------------------
    # 4. Topo New 04: Grok-1 Distill Dynamic Reasoning MoA (Contrarian & Edge Stress-Test)
    # --------------------------------------------------------------------------------------
    {
        "architecture_tag": "topo_new_04_grok_distill_fast_deliberator",
        "architecture_name": "⚡ Topo New 04 : Grok-1 Distill Dynamic Reasoning + DeepSeek-R1-7B",
        "category_type": "Grok_Dynamic",
        "layers": {
            "tier_1_fast_path": {
                "model": "grok-1-distill:8b",
                "prompt_template": "Direct Grok high-throughput response :\nContext: {ctx}\nPrompt: {prompt}\nOutput:",
                "temperature": 0.1,
                "max_tokens": 200
            },
            "heterogeneous_proposers": [
                {
                    "id": "grok_contrarian_agent",
                    "model": "grok-1-distill:8b",
                    "role": "Perspective contrariante et test de résistance conceptuel.",
                    "prompt_template": "Adopte une posture critique radicale, cherche les angles morts et les failles cachées :\nContexte RAG : {ctx}\nQuestion : {prompt}\nAnalyse contrariante et contre-exemples :",
                    "temperature": 0.35,
                    "max_tokens": 320,
                    "accuracy_prior": 0.91,
                    "retriever_type": "hyde_rerank"
                },
                {
                    "id": "r1_7b_formal_verifier",
                    "model": "deepseek-r1:7b",
                    "role": "Vérification formelle et filtrage des faux positifs.",
                    "prompt_template": "<think>\nContrôle rigoureux de la cohérence logique et des théorèmes invoqués.\n</think>\nContexte : {ctx}\nQuestion : {prompt}\nVérification méthodique :",
                    "temperature": 0.15,
                    "max_tokens": 350,
                    "accuracy_prior": 0.93,
                    "retriever_type": "hyde_rerank"
                },
                {
                    "id": "phi4_synthesis_anchor",
                    "model": "phi4:14b",
                    "role": "Ancrage déterministe et précision mathématique.",
                    "prompt_template": "Formule les règles déterministes et garanties mathématiques :\nContexte : {ctx}\nQuestion : {prompt}\nCadre formel :",
                    "temperature": 0.15,
                    "max_tokens": 300,
                    "accuracy_prior": 0.95,
                    "retriever_type": "hyde_rerank"
                }
            ],
            "certified_synthesizer": {
                "model": "grok-1-distill:8b",
                "prompt_template": "Arbitrage final Grok / Phi-4 / DeepSeek-R1 :\n\nPropositions croisées :\n{weighted_draft}\n\nContexte HyDE vérifié : {ctx}\nQuestion : {prompt}\n\nRéponse définitive sans concessions :",
                "temperature": 0.2,
                "max_tokens": 550,
                "retriever_type": "hyde_rerank"
            },
            "completeness_sentinel": {
                "enabled": True,
                "refiner_model": "mistral-nemo:12b",
                "prompt_template": "{final_text}\nFaits requis complémentaires : {gap_ctx}\nIntègre les données obligatoires : {missed_final}",
                "temperature": 0.1,
                "max_tokens": 400
            }
        }
    },

    # --------------------------------------------------------------------------------------
    # 5. Topo New 05: Discrete Diffusion + Autoregressive Hybrid MoA
    # --------------------------------------------------------------------------------------
    {
        "architecture_tag": "topo_new_05_diffusion_autoregressive_hybrid",
        "architecture_name": "🌌 Topo New 05 : Discrete Diffusion Gemma + Autoregressive Refinement MoA",
        "category_type": "Diffusion_Hybrid",
        "layers": {
            "tier_1_fast_path": {
                "model": "phi3.5:3.8b",
                "prompt_template": "Fast triage :\nContexte : {ctx}\nQuestion : {prompt}\nRéponse :",
                "temperature": 0.1,
                "max_tokens": 200
            },
            "heterogeneous_proposers": [
                {
                    "id": "diffusion_canvas_drafter",
                    "model": "diffusion_gemma",
                    "role": "Génération de canevas global par diffusion discrète en parallèle.",
                    "prompt_template": "Génère le canevas complet en blocs parallèles de diffusion :\nContexte : {ctx}\nQuestion : {prompt}\nCanevas non-autorégressif :",
                    "temperature": 0.25,
                    "max_tokens": 300,
                    "accuracy_prior": 0.89,
                    "retriever_type": "contextual_rerank"
                },
                {
                    "id": "phi4_logical_denoiser",
                    "model": "phi4:14b",
                    "role": "Débruitage logique et vérification des dépendances causales.",
                    "prompt_template": "Corrige les artefacts de diffusion, structure les chaînes de déduction et valide la cohérence :\nContexte : {ctx}\nQuestion : {prompt}\nCorrection et démonstration :",
                    "temperature": 0.15,
                    "max_tokens": 350,
                    "accuracy_prior": 0.95,
                    "retriever_type": "contextual_rerank"
                },
                {
                    "id": "qwen_coder_precision",
                    "model": "qwen2.5-coder:7b",
                    "role": "Ancrage syntaxique et précision des structures de données.",
                    "prompt_template": "Structure les éléments techniques avec rigueur et conformité syntaxique :\nContexte : {ctx}\nQuestion : {prompt}\nSpécifications techniques :",
                    "temperature": 0.2,
                    "max_tokens": 280,
                    "accuracy_prior": 0.90,
                    "retriever_type": "contextual_rerank"
                }
            ],
            "certified_synthesizer": {
                "model": "mistral-small:24b",
                "prompt_template": "Synthèse autorégressive certifiée du canevas diffusif et des corrections logiques :\n\nÉbauches et vérifications :\n{weighted_draft}\n\nContexte : {ctx}\nQuestion initiale : {prompt}\n\nTexte final de haute précision :",
                "temperature": 0.15,
                "max_tokens": 600,
                "retriever_type": "contextual_rerank"
            },
            "completeness_sentinel": {
                "enabled": True,
                "refiner_model": "phi4:14b",
                "prompt_template": "{final_text}\nInformations RAG : {gap_ctx}\nIntègre impérativement : {missed_final}",
                "temperature": 0.1,
                "max_tokens": 400
            }
        }
    },

    # --------------------------------------------------------------------------------------
    # 6. Topo New 06: Advanced HyDE + Contextual Compression RAG MoA
    # --------------------------------------------------------------------------------------
    {
        "architecture_tag": "topo_new_06_hyde_contextual_compression_moa",
        "architecture_name": "🔍 Topo New 06 : Advanced HyDE + Contextual Semantic Compression RAG MoA",
        "category_type": "Advanced_RAG",
        "layers": {
            "tier_1_fast_path": {
                "model": "phi3.5:3.8b",
                "prompt_template": "Fast triage HyDE :\nContexte : {ctx}\nQuestion : {prompt}\nRéponse :",
                "temperature": 0.1,
                "max_tokens": 200
            },
            "heterogeneous_proposers": [
                {
                    "id": "marco_o1_hypothetical_generator",
                    "model": "marco-o1:7b",
                    "role": "Génération de passages hypothétiques denses pour RAG.",
                    "prompt_template": "Formule l'hypothèse canonique idéale répondant à la question :\nContexte : {ctx}\nQuestion : {prompt}\nDocument hypothétique généré :",
                    "temperature": 0.25,
                    "max_tokens": 300,
                    "accuracy_prior": 0.90,
                    "retriever_type": "hyde_rerank"
                },
                {
                    "id": "mistral_nemo_compressor",
                    "model": "mistral-nemo:12b",
                    "role": "Compression sémantique et élimination du bruit de contexte.",
                    "prompt_template": "Extrais la quintessence factuelle et élimine tout distracteur :\nContexte RAG : {ctx}\nQuestion : {prompt}\nFaits saillants compressés :",
                    "temperature": 0.2,
                    "max_tokens": 300,
                    "accuracy_prior": 0.91,
                    "retriever_type": "contextual_rerank"
                },
                {
                    "id": "phi35_logical_structurer",
                    "model": "phi3.5:3.8b",
                    "role": "Structuration logique selon les invariants du domaine.",
                    "prompt_template": "Organise les faits sous forme de propositions logiques vérifiables :\nContexte : {ctx}\nQuestion : {prompt}\nPlan déductif :",
                    "temperature": 0.15,
                    "max_tokens": 280,
                    "accuracy_prior": 0.89,
                    "retriever_type": "hyde_rerank"
                }
            ],
            "certified_synthesizer": {
                "model": "phi4:14b",
                "prompt_template": "Synthèse certifiée basée sur le RAG HyDE compressé sémantiquement :\n\nPropositions filtrées :\n{weighted_draft}\n\nContexte HyDE compressé : {ctx}\nQuestion : {prompt}\n\nRéponse complète et vérifiée :",
                "temperature": 0.15,
                "max_tokens": 550,
                "retriever_type": "contextual_rerank"
            },
            "completeness_sentinel": {
                "enabled": True,
                "refiner_model": "phi4:14b",
                "prompt_template": "{final_text}\nComplément contextuel : {gap_ctx}\nFaits manquants requis : {missed_final}",
                "temperature": 0.1,
                "max_tokens": 400
            }
        }
    },

    # --------------------------------------------------------------------------------------
    # 7. Topo New 07: Mistral Codestral 22B Polyglot Speculative MoA
    # --------------------------------------------------------------------------------------
    {
        "architecture_tag": "topo_new_07_codestral_polyglot_speculative",
        "architecture_name": "💻 Topo New 07 : Mistral Codestral 22B Polyglot Speculative Synthesis MoA",
        "category_type": "Code_Specialized",
        "layers": {
            "tier_1_fast_path": {
                "model": "wizardlm2:7b",
                "prompt_template": "Fast code triage :\nContexte : {ctx}\nQuestion : {prompt}\nRéponse :",
                "temperature": 0.1,
                "max_tokens": 200
            },
            "heterogeneous_proposers": [
                {
                    "id": "codestral_architect",
                    "model": "codestral:22b",
                    "role": "Architecture logicielle polyglotte et design patterns.",
                    "prompt_template": "Conçois l'architecture logicielle, les contrats d'interface et les invariants de typage :\nContexte : {ctx}\nQuestion : {prompt}\nArchitecture et code :",
                    "temperature": 0.2,
                    "max_tokens": 400,
                    "accuracy_prior": 0.95,
                    "retriever_type": "contextual_rerank"
                },
                {
                    "id": "qwen_coder_14b_spec",
                    "model": "qwen2.5-coder:14b",
                    "role": "Optimisation des performances et complexité asymptotique.",
                    "prompt_template": "Analyse la complexité en temps/espace O(N) et optimise les structures de données :\nContexte : {ctx}\nQuestion : {prompt}\nOptimisations algorithmiques :",
                    "temperature": 0.2,
                    "max_tokens": 350,
                    "accuracy_prior": 0.93,
                    "retriever_type": "contextual_rerank"
                },
                {
                    "id": "wizardlm2_doc_guard",
                    "model": "wizardlm2:7b",
                    "role": "Documentation rigoureuse, cas d'usage et gestion des erreurs.",
                    "prompt_template": "Précise les préconditions, postconditions et scénarios d'erreurs :\nContexte : {ctx}\nQuestion : {prompt}\nSpécification complète :",
                    "temperature": 0.2,
                    "max_tokens": 280,
                    "accuracy_prior": 0.89,
                    "retriever_type": "contextual_rerank"
                }
            ],
            "certified_synthesizer": {
                "model": "codestral:22b",
                "prompt_template": "Synthèse de code et d'architecture certifiée par Codestral 22B :\n\nAnalyses croisées des experts logiciels :\n{weighted_draft}\n\nContexte : {ctx}\nQuestion : {prompt}\n\nCode et explications définitives :",
                "temperature": 0.15,
                "max_tokens": 600,
                "retriever_type": "contextual_rerank"
            },
            "completeness_sentinel": {
                "enabled": True,
                "refiner_model": "qwen2.5-coder:14b",
                "prompt_template": "{final_text}\nÉléments manquants : {gap_ctx}\nCorrige et complète : {missed_final}",
                "temperature": 0.1,
                "max_tokens": 400
            }
        }
    },

    # --------------------------------------------------------------------------------------
    # 8. Topo New 08: Marco-o1 Fine-Grained Tree Search & Reasoning MoA
    # --------------------------------------------------------------------------------------
    {
        "architecture_tag": "topo_new_08_marco_o1_finegrained_cot_moa",
        "architecture_name": "🌲 Topo New 08 : Marco-o1 Fine-Grained Search + QwQ-32B Reasoning MoA",
        "category_type": "Tree_Search_Reasoning",
        "layers": {
            "tier_1_fast_path": {
                "model": "marco-o1:7b",
                "prompt_template": "Fast search triage :\nContexte : {ctx}\nQuestion : {prompt}\nRéponse :",
                "temperature": 0.1,
                "max_tokens": 200
            },
            "heterogeneous_proposers": [
                {
                    "id": "marco_o1_tree_search",
                    "model": "marco-o1:7b",
                    "role": "Recherche arborescente avec élagage de sous-arbres infaisables.",
                    "prompt_template": "<think>\nExploration des branches A, B, C et rejet des solutions sous-optimales.\n</think>\nContexte : {ctx}\nQuestion : {prompt}\nMeilleur chemin de décision :",
                    "temperature": 0.25,
                    "max_tokens": 350,
                    "accuracy_prior": 0.91,
                    "retriever_type": "hyde_rerank"
                },
                {
                    "id": "r1_7b_logical_evaluator",
                    "model": "deepseek-r1:7b",
                    "role": "Évaluation formelle de la cohérence des branches.",
                    "prompt_template": "<think>\nVérification des lemmes intermédiaires et élimination des faux pas logiques.\n</think>\nContexte : {ctx}\nQuestion : {prompt}\nAudit de validité :",
                    "temperature": 0.15,
                    "max_tokens": 320,
                    "accuracy_prior": 0.93,
                    "retriever_type": "hyde_rerank"
                },
                {
                    "id": "phi4_theorem_prover",
                    "model": "phi4:14b",
                    "role": "Formalisation axiomatique finale des conclusions de recherche.",
                    "prompt_template": "Traduis la trajectoire de recherche en énoncés déterministes clairs :\nContexte : {ctx}\nQuestion : {prompt}\nThéorèmes et résultats :",
                    "temperature": 0.15,
                    "max_tokens": 300,
                    "accuracy_prior": 0.95,
                    "retriever_type": "hyde_rerank"
                }
            ],
            "certified_synthesizer": {
                "model": "qwq:32b",
                "prompt_template": "Synthèse d'arbitrage global par QwQ-32B (Tree-Search Consolidated) :\n\nArbre des propositions et preuves :\n{weighted_draft}\n\nContexte HyDE : {ctx}\nQuestion : {prompt}\n\nConclusion certifiée optimale :",
                "temperature": 0.2,
                "max_tokens": 600,
                "retriever_type": "hyde_rerank"
            },
            "completeness_sentinel": {
                "enabled": True,
                "refiner_model": "phi4:14b",
                "prompt_template": "{final_text}\nDonnées RAG manquantes : {gap_ctx}\nIntègre les faits omis : {missed_final}",
                "temperature": 0.1,
                "max_tokens": 400
            }
        }
    },

    # --------------------------------------------------------------------------------------
    # 9. Topo New 09: Asymmetric 32GB VRAM Staged Pipeline MoA
    # --------------------------------------------------------------------------------------
    {
        "architecture_tag": "topo_new_09_asymmetric_32gb_vram_budget_moa",
        "architecture_name": "💾 Topo New 09 : Asymmetric 32GB VRAM Staged Pipeline (Falcon-3 + Grok + Mistral)",
        "category_type": "Asymmetric_Budget",
        "layers": {
            "tier_1_fast_path": {
                "model": "phi3.5:3.8b",
                "prompt_template": "Fast edge triage :\nContexte : {ctx}\nQuestion : {prompt}\nRéponse :",
                "temperature": 0.1,
                "max_tokens": 180
            },
            "heterogeneous_proposers": [
                {
                    "id": "falcon3_rapid_proposer",
                    "model": "falcon3:7b",
                    "role": "Ébauche rapide et identification des entités clés.",
                    "prompt_template": "Identifie les composants principaux et relations causales :\nContexte : {ctx}\nQuestion : {prompt}\nÉbauche :",
                    "temperature": 0.2,
                    "max_tokens": 250,
                    "accuracy_prior": 0.88,
                    "retriever_type": "parent_hierarchical"
                },
                {
                    "id": "qwen_coder_7b_spec",
                    "model": "qwen2.5-coder:7b",
                    "role": "Vérification des algorithmes et flux de données.",
                    "prompt_template": "Vérifie les algorithmes et protocoles :\nContexte : {ctx}\nQuestion : {prompt}\nDétails techniques :",
                    "temperature": 0.2,
                    "max_tokens": 280,
                    "accuracy_prior": 0.90,
                    "retriever_type": "parent_hierarchical"
                },
                {
                    "id": "grok_fast_critic",
                    "model": "grok-1-distill:8b",
                    "role": "Critique contrariante et test d'invariance.",
                    "prompt_template": "Cherche les hypothèses non vérifiées et contre-exemples :\nContexte : {ctx}\nQuestion : {prompt}\nCritique ciblée :",
                    "temperature": 0.3,
                    "max_tokens": 260,
                    "accuracy_prior": 0.91,
                    "retriever_type": "parent_hierarchical"
                }
            ],
            "certified_synthesizer": {
                "model": "mistral-small:24b",
                "prompt_template": "Synthèse lourde étagée (optimisée budget mémoire 32 Go) :\n\nPropositions consolidées :\n{weighted_draft}\n\nContexte hiérarchique : {ctx}\nQuestion : {prompt}\n\nRéponse finale exhaustive :",
                "temperature": 0.15,
                "max_tokens": 600,
                "retriever_type": "parent_hierarchical"
            },
            "completeness_sentinel": {
                "enabled": True,
                "refiner_model": "mistral-nemo:12b",
                "prompt_template": "{final_text}\nComplément : {gap_ctx}\nFaits manquants : {missed_final}",
                "temperature": 0.1,
                "max_tokens": 400
            }
        }
    },

    # --------------------------------------------------------------------------------------
    # 10. Topo New 10: Cross-Lingual English Pivot Reasoning MoA
    # --------------------------------------------------------------------------------------
    {
        "architecture_tag": "topo_new_10_cross_lingual_english_pivot_moa",
        "architecture_name": "🌐 Topo New 10 : Cross-Lingual English Pivot Reasoning MoA (Phi-4 + R1-14B + Mistral)",
        "category_type": "Cross_Lingual_Pivot",
        "layers": {
            "tier_1_fast_path": {
                "model": "mistral-nemo:12b",
                "prompt_template": "Fast multilingual triage :\nContext : {ctx}\nQuestion : {prompt}\nResponse :",
                "temperature": 0.1,
                "max_tokens": 200
            },
            "heterogeneous_proposers": [
                {
                    "id": "phi4_english_deduction",
                    "model": "phi4:14b",
                    "role": "Axiomatic deduction in English for maximum reasoning depth.",
                    "prompt_template": "Translate intent to formal English reasoning, derive mathematical proofs and theorems step by step :\nContext: {ctx}\nQuery: {prompt}\nFormal English Proof:",
                    "temperature": 0.15,
                    "max_tokens": 350,
                    "accuracy_prior": 0.95,
                    "retriever_type": "hyde_rerank"
                },
                {
                    "id": "r1_14b_english_cot",
                    "model": "deepseek-r1:14b",
                    "role": "Deep Chain-of-Thought in English.",
                    "prompt_template": "<think>\nAnalyze logical causality, edge constraints and verify theorems in English.\n</think>\nContext: {ctx}\nQuery: {prompt}\nStructured English Solution:",
                    "temperature": 0.2,
                    "max_tokens": 350,
                    "accuracy_prior": 0.95,
                    "retriever_type": "hyde_rerank"
                },
                {
                    "id": "mistral_nemo_cross_validator",
                    "model": "mistral-nemo:12b",
                    "role": "Validation multilingue et alignement conceptuel.",
                    "prompt_template": "Alignement sémantique français/anglais et validation des termes techniques :\nContexte : {ctx}\nQuestion : {prompt}\nAlignement terminologique :",
                    "temperature": 0.2,
                    "max_tokens": 280,
                    "accuracy_prior": 0.91,
                    "retriever_type": "hyde_rerank"
                }
            ],
            "certified_synthesizer": {
                "model": "mistral-small:24b",
                "prompt_template": "Traduction, synthèse certifiée et rédaction finale en français impeccable :\n\nPreuves déduites par les experts anglophones :\n{weighted_draft}\n\nContexte RAG : {ctx}\nQuestion initiale : {prompt}\n\nRédige la réponse définitive en français avec une précision terminologique irréprochable :",
                "temperature": 0.15,
                "max_tokens": 600,
                "retriever_type": "hyde_rerank"
            },
            "completeness_sentinel": {
                "enabled": True,
                "refiner_model": "phi4:14b",
                "prompt_template": "{final_text}\nComplément contextuel : {gap_ctx}\nPoints obligatoires omis : {missed_final}",
                "temperature": 0.1,
                "max_tokens": 400
            }
        }
    },

    # --------------------------------------------------------------------------------------
    # 11. Topo New 11: Adversarial Skeptic & Falsification MoA (Karl Popper Swarm)
    # --------------------------------------------------------------------------------------
    {
        "architecture_tag": "topo_new_11_adversarial_skeptic_falsification_moa",
        "architecture_name": "⚔️ Topo New 11 : Karl Popper Adversarial Falsification MoA (Grok + Phi-4 + R1-7B)",
        "category_type": "Adversarial_Falsification",
        "layers": {
            "tier_1_fast_path": {
                "model": "phi3.5:3.8b",
                "prompt_template": "Fast triage :\nContexte : {ctx}\nQuestion : {prompt}\nRéponse :",
                "temperature": 0.1,
                "max_tokens": 180
            },
            "heterogeneous_proposers": [
                {
                    "id": "phi4_thesis_builder",
                    "model": "phi4:14b",
                    "role": "Thèse affirmative et construction de la démonstration positive.",
                    "prompt_template": "Construis la thèse formelle la plus solide et justifiée possible :\nContexte : {ctx}\nQuestion : {prompt}\nThèse positive et arguments :",
                    "temperature": 0.15,
                    "max_tokens": 320,
                    "accuracy_prior": 0.94,
                    "retriever_type": "contextual_rerank"
                },
                {
                    "id": "grok_adversarial_falsifier",
                    "model": "grok-1-distill:8b",
                    "role": "Antithèse, réfutation poppérienne et recherche de contre-exemples.",
                    "prompt_template": "Attaque vigoureusement la thèse, cherche les contre-exemples et conditions de réfutation :\nContexte : {ctx}\nQuestion : {prompt}\nContre-exemples et failles critiques :",
                    "temperature": 0.35,
                    "max_tokens": 320,
                    "accuracy_prior": 0.92,
                    "retriever_type": "contextual_rerank"
                },
                {
                    "id": "r1_7b_dialectical_judge",
                    "model": "deepseek-r1:7b",
                    "role": "Arbitre dialectique et réconciliation des paradoxes.",
                    "prompt_template": "<think>\nÉvalue la robustesse de la thèse face aux contre-exemples soulevés.\n</think>\nContexte : {ctx}\nQuestion : {prompt}\nRésolution dialectique :",
                    "temperature": 0.15,
                    "max_tokens": 320,
                    "accuracy_prior": 0.93,
                    "retriever_type": "contextual_rerank"
                }
            ],
            "certified_synthesizer": {
                "model": "mistral-small:24b",
                "prompt_template": "Synthèse dialectique supérieure (Thèse - Antithèse - Synthèse certifiée) :\n\nDébats contradictoires :\n{weighted_draft}\n\nContexte : {ctx}\nQuestion : {prompt}\n\nVerdict technique et réponse finale inébranlable :",
                "temperature": 0.15,
                "max_tokens": 600,
                "retriever_type": "contextual_rerank"
            },
            "completeness_sentinel": {
                "enabled": True,
                "refiner_model": "phi4:14b",
                "prompt_template": "{final_text}\nFaits manquants : {gap_ctx}\nIntègre impérativement : {missed_final}",
                "temperature": 0.1,
                "max_tokens": 400
            }
        }
    },

    # --------------------------------------------------------------------------------------
    # 12. Topo New 12: DeepSeek-Coder-V2 Poly-Expert Architecture (MoE + Phi-4)
    # --------------------------------------------------------------------------------------
    {
        "architecture_tag": "topo_new_12_deepseek_coder_v2_poly_expert",
        "architecture_name": "🛠️ Topo New 12 : DeepSeek-Coder-V2 MoE + Microsoft Phi-4 Poly-Expert MoA",
        "category_type": "Code_Specialized",
        "layers": {
            "tier_1_fast_path": {
                "model": "qwen2.5-coder:7b",
                "prompt_template": "Fast code triage :\nContexte : {ctx}\nQuestion : {prompt}\nRéponse :",
                "temperature": 0.1,
                "max_tokens": 200
            },
            "heterogeneous_proposers": [
                {
                    "id": "deepseek_coder_v2_moe",
                    "model": "deepseek-coder-v2:16b",
                    "role": "Spécialiste MoE code et systèmes distribués.",
                    "prompt_template": "Écris l'implémentation complète, gère les flux asynchrones et la concurrence :\nContexte : {ctx}\nQuestion : {prompt}\nCode et architecture :",
                    "temperature": 0.2,
                    "max_tokens": 400,
                    "accuracy_prior": 0.95,
                    "retriever_type": "hyde_rerank"
                },
                {
                    "id": "phi4_correctness_prover",
                    "model": "phi4:14b",
                    "role": "Preuve formelle d'exactitude et invariant de terminaison.",
                    "prompt_template": "Démontre la terminaison, l'absence de deadlock et la correction formelle :\nContexte : {ctx}\nQuestion : {prompt}\nPreuve formelle de correction :",
                    "temperature": 0.15,
                    "max_tokens": 350,
                    "accuracy_prior": 0.95,
                    "retriever_type": "hyde_rerank"
                },
                {
                    "id": "qwen_coder_7b_typing",
                    "model": "qwen2.5-coder:7b",
                    "role": "Contrôle statique de type et interfaces strictes.",
                    "prompt_template": "Spécifie les types statiques, schémas de validation et signatures :\nContexte : {ctx}\nQuestion : {prompt}\nTypage et contrats :",
                    "temperature": 0.15,
                    "max_tokens": 280,
                    "accuracy_prior": 0.91,
                    "retriever_type": "hyde_rerank"
                }
            ],
            "certified_synthesizer": {
                "model": "deepseek-coder-v2:16b",
                "prompt_template": "Synthèse et validation d'ingénierie par DeepSeek-Coder-V2 :\n\nAnalyses logicielles et formelles :\n{weighted_draft}\n\nContexte : {ctx}\nQuestion : {prompt}\n\nSolution technique complète certifiée :",
                "temperature": 0.15,
                "max_tokens": 600,
                "retriever_type": "hyde_rerank"
            },
            "completeness_sentinel": {
                "enabled": True,
                "refiner_model": "phi4:14b",
                "prompt_template": "{final_text}\nComplément factuel : {gap_ctx}\nPoints manquants à insérer : {missed_final}",
                "temperature": 0.1,
                "max_tokens": 400
            }
        }
    },

    # --------------------------------------------------------------------------------------
    # 13. Topo New 13: Microsoft WizardLM-2 + Mistral NeMo Evol-Instruct Consensus
    # --------------------------------------------------------------------------------------
    {
        "architecture_tag": "topo_new_13_wizardlm_evol_instruct_consensus",
        "architecture_name": "🧙 Topo New 13 : Microsoft WizardLM-2 + Mistral NeMo Evol-Instruct MoA",
        "category_type": "Instruction_Following",
        "layers": {
            "tier_1_fast_path": {
                "model": "wizardlm2:7b",
                "prompt_template": "Fast Evol-Instruct response :\nContexte : {ctx}\nQuestion : {prompt}\nRéponse :",
                "temperature": 0.1,
                "max_tokens": 200
            },
            "heterogeneous_proposers": [
                {
                    "id": "wizardlm2_depth_first",
                    "model": "wizardlm2:7b",
                    "role": "Approfondissement multi-contraintes et complexification contrôlée.",
                    "prompt_template": "Réponds en traitant chaque sous-contrainte implicite avec une exhaustivité maximale :\nContexte : {ctx}\nQuestion : {prompt}\nDéveloppement complet :",
                    "temperature": 0.2,
                    "max_tokens": 350,
                    "accuracy_prior": 0.92,
                    "retriever_type": "parent_hierarchical"
                },
                {
                    "id": "mistral_nemo_clarity",
                    "model": "mistral-nemo:12b",
                    "role": "Précision sémantique, clarté pédagogique et concision.",
                    "prompt_template": "Structure la réponse avec une clarté absolue, définitions précises et sans verbiage :\nContexte : {ctx}\nQuestion : {prompt}\nSynthèse claire :",
                    "temperature": 0.2,
                    "max_tokens": 320,
                    "accuracy_prior": 0.91,
                    "retriever_type": "parent_hierarchical"
                },
                {
                    "id": "falcon3_robustness",
                    "model": "falcon3:7b",
                    "role": "Validation de robustesse et couverture des cas concrets.",
                    "prompt_template": "Illustre par des cas d'usage réels et vérifie la faisabilité opérationnelle :\nContexte : {ctx}\nQuestion : {prompt}\nApplications pratiques :",
                    "temperature": 0.25,
                    "max_tokens": 280,
                    "accuracy_prior": 0.88,
                    "retriever_type": "parent_hierarchical"
                }
            ],
            "certified_synthesizer": {
                "model": "wizardlm2:7b",
                "prompt_template": "Synthèse certifiée par WizardLM-2 (Evol-Instruct Multi-Constraints) :\n\nAnalyses croisées des agents :\n{weighted_draft}\n\nContexte : {ctx}\nQuestion : {prompt}\n\nRéponse finale exhaustive et parfaitement structurée :",
                "temperature": 0.15,
                "max_tokens": 600,
                "retriever_type": "parent_hierarchical"
            },
            "completeness_sentinel": {
                "enabled": True,
                "refiner_model": "mistral-nemo:12b",
                "prompt_template": "{final_text}\nDonnées additionnelles : {gap_ctx}\nCompléments impératifs : {missed_final}",
                "temperature": 0.1,
                "max_tokens": 400
            }
        }
    },

    # --------------------------------------------------------------------------------------
    # 14. Topo New 14: QwQ-32B Sovereign Reasoner Anchor MoA
    # --------------------------------------------------------------------------------------
    {
        "architecture_tag": "topo_new_14_qwq_32b_sovereign_reasoner",
        "architecture_name": "🎯 Topo New 14 : QwQ-32B Deep Thinking Anchor + Mistral NeMo MoA",
        "category_type": "Deep_Thinking",
        "layers": {
            "tier_1_fast_path": {
                "model": "phi3.5:3.8b",
                "prompt_template": "Fast triage :\nContexte : {ctx}\nQuestion : {prompt}\nRéponse :",
                "temperature": 0.1,
                "max_tokens": 200
            },
            "heterogeneous_proposers": [
                {
                    "id": "qwq_sovereign_reasoner",
                    "model": "qwq:32b",
                    "role": "Raisonnement délibératif d'ancrage avec chaîne de pensée complète.",
                    "prompt_template": "<think>\nExploration méthodique des théorèmes fondamentaux et conséquences à long terme.\n</think>\nContexte : {ctx}\nQuestion : {prompt}\nRésolution approfondie :",
                    "temperature": 0.25,
                    "max_tokens": 450,
                    "accuracy_prior": 0.96,
                    "retriever_type": "contextual_rerank"
                },
                {
                    "id": "mistral_nemo_verifier",
                    "model": "mistral-nemo:12b",
                    "role": "Vérification des faits empiriques et conformité technique.",
                    "prompt_template": "Vérifie les faits empiriques, les normes et la conformité :\nContexte : {ctx}\nQuestion : {prompt}\nAudit factuel :",
                    "temperature": 0.2,
                    "max_tokens": 300,
                    "accuracy_prior": 0.91,
                    "retriever_type": "contextual_rerank"
                },
                {
                    "id": "phi35_edge_checker",
                    "model": "phi3.5:3.8b",
                    "role": "Contrôle des conditions limites et scénarios dégradés.",
                    "prompt_template": "Examine les cas limites et conditions de panne :\nContexte : {ctx}\nQuestion : {prompt}\nScénarios limites :",
                    "temperature": 0.2,
                    "max_tokens": 280,
                    "accuracy_prior": 0.88,
                    "retriever_type": "contextual_rerank"
                }
            ],
            "certified_synthesizer": {
                "model": "qwq:32b",
                "prompt_template": "Synthèse certifiée sous l'autorité de QwQ-32B :\n\nDélibérations des agents :\n{weighted_draft}\n\nContexte : {ctx}\nQuestion : {prompt}\n\nRéponse finale délibérée et irréfutable :",
                "temperature": 0.15,
                "max_tokens": 600,
                "retriever_type": "contextual_rerank"
            },
            "completeness_sentinel": {
                "enabled": True,
                "refiner_model": "mistral-nemo:12b",
                "prompt_template": "{final_text}\nComplément contextuel : {gap_ctx}\nFaits manquants : {missed_final}",
                "temperature": 0.1,
                "max_tokens": 400
            }
        }
    },

    # --------------------------------------------------------------------------------------
    # 15. Topo New 15: Falcon-3 Sovereign Hybrid MoA (TII UAE + Codestral + DeepSeek-R1-7B)
    # --------------------------------------------------------------------------------------
    {
        "architecture_tag": "topo_new_15_falcon_sovereign_hybrid_moa",
        "architecture_name": "🦅 Topo New 15 : Falcon-3 10B + Codestral 22B + DeepSeek-R1-7B Sovereign MoA",
        "category_type": "Sovereign_NonGAFAM",
        "layers": {
            "tier_1_fast_path": {
                "model": "falcon3:7b",
                "prompt_template": "Fast triage Falcon :\nContexte : {ctx}\nQuestion : {prompt}\nRéponse :",
                "temperature": 0.1,
                "max_tokens": 200
            },
            "heterogeneous_proposers": [
                {
                    "id": "falcon3_10b_core",
                    "model": "falcon3:10b",
                    "role": "Modélisation des architectures souveraines et calcul distribué.",
                    "prompt_template": "Détaille l'infrastructure, la topologie réseau et la résilience :\nContexte : {ctx}\nQuestion : {prompt}\nArchitecture système :",
                    "temperature": 0.2,
                    "max_tokens": 320,
                    "accuracy_prior": 0.90,
                    "retriever_type": "hyde_rerank"
                },
                {
                    "id": "codestral_22b_impl",
                    "model": "codestral:22b",
                    "role": "Implémentation algorithmique de haute performance.",
                    "prompt_template": "Fournis les algorithmes optimisés et les structures de bas niveau :\nContexte : {ctx}\nQuestion : {prompt}\nCode et algorithmes :",
                    "temperature": 0.2,
                    "max_tokens": 380,
                    "accuracy_prior": 0.95,
                    "retriever_type": "hyde_rerank"
                },
                {
                    "id": "r1_7b_theorem_verifier",
                    "model": "deepseek-r1:7b",
                    "role": "Vérification des preuves mathématiques et lemmes formels.",
                    "prompt_template": "<think>\nVérifie la solidité logique des théorèmes invoqués.\n</think>\nContexte : {ctx}\nQuestion : {prompt}\nPreuve formelle :",
                    "temperature": 0.15,
                    "max_tokens": 320,
                    "accuracy_prior": 0.93,
                    "retriever_type": "hyde_rerank"
                }
            ],
            "certified_synthesizer": {
                "model": "mistral-small:24b",
                "prompt_template": "Synthèse certifiée de l'alliance souveraine Falcon / Codestral / DeepSeek-R1 :\n\nAnalyses croisées :\n{weighted_draft}\n\nContexte : {ctx}\nQuestion : {prompt}\n\nRapport d'expertise définitif :",
                "temperature": 0.15,
                "max_tokens": 600,
                "retriever_type": "hyde_rerank"
            },
            "completeness_sentinel": {
                "enabled": True,
                "refiner_model": "codestral:22b",
                "prompt_template": "{final_text}\nComplément factuel : {gap_ctx}\nPoints manquants à insérer : {missed_final}",
                "temperature": 0.1,
                "max_tokens": 400
            }
        }
    },

    # --------------------------------------------------------------------------------------
    # 16. Topo New 16: Diffusion Speculative Cascaded Repair (Diffusion + Qwen Coder + Phi-4)
    # --------------------------------------------------------------------------------------
    {
        "architecture_tag": "topo_new_16_diffusion_speculative_cascaded_repair",
        "architecture_name": "🧬 Topo New 16 : Diffusion Speculation + Qwen-Coder-14B Cascaded Repair MoA",
        "category_type": "Diffusion_Hybrid",
        "layers": {
            "tier_1_fast_path": {
                "model": "phi3.5:3.8b",
                "prompt_template": "Fast triage :\nContexte : {ctx}\nQuestion : {prompt}\nRéponse :",
                "temperature": 0.1,
                "max_tokens": 180
            },
            "heterogeneous_proposers": [
                {
                    "id": "diffusion_gemma_canvas",
                    "model": "diffusion_gemma",
                    "role": "Ébauche de canevas textuel brut par diffusion discrète en parallèle.",
                    "prompt_template": "Produis un canevas global par diffusion parallèle non-autorégressive :\nContexte : {ctx}\nQuestion : {prompt}\nCanevas généré :",
                    "temperature": 0.25,
                    "max_tokens": 300,
                    "accuracy_prior": 0.88,
                    "retriever_type": "contextual_rerank"
                },
                {
                    "id": "qwen_coder_14b_ast_repair",
                    "model": "qwen2.5-coder:14b",
                    "role": "Réparation syntaxique chirurgicale de l'arbre syntaxique (AST).",
                    "prompt_template": "Répare et restructure le code ou le schéma textuel pour une exactitude parfaite :\nContexte : {ctx}\nQuestion : {prompt}\nCorrection et spécifications :",
                    "temperature": 0.15,
                    "max_tokens": 350,
                    "accuracy_prior": 0.94,
                    "retriever_type": "contextual_rerank"
                },
                {
                    "id": "phi4_semantic_verifier",
                    "model": "phi4:14b",
                    "role": "Vérification formelle de la cohérence globale.",
                    "prompt_template": "Vérifie les déductions logiques et l'absence de régression sémantique :\nContexte : {ctx}\nQuestion : {prompt}\nPreuve sémantique :",
                    "temperature": 0.15,
                    "max_tokens": 320,
                    "accuracy_prior": 0.95,
                    "retriever_type": "contextual_rerank"
                }
            ],
            "certified_synthesizer": {
                "model": "mistral-nemo:12b",
                "prompt_template": "Synthèse finale certifiée (Cascaded Diffusion Repair Pipeline) :\n\nCanevas réparé et validé formellement :\n{weighted_draft}\n\nContexte : {ctx}\nQuestion : {prompt}\n\nDocument final consolidé :",
                "temperature": 0.15,
                "max_tokens": 550,
                "retriever_type": "contextual_rerank"
            },
            "completeness_sentinel": {
                "enabled": True,
                "refiner_model": "phi4:14b",
                "prompt_template": "{final_text}\nCompléments manquants : {gap_ctx}\nIntègre impérativement : {missed_final}",
                "temperature": 0.1,
                "max_tokens": 400
            }
        }
    },

    # --------------------------------------------------------------------------------------
    # 17. Topo New 17: Hierarchical Parent Chunk RAG MoA (Marco-o1 + Grok + Phi-4)
    # --------------------------------------------------------------------------------------
    {
        "architecture_tag": "topo_new_17_hierarchical_parent_chunk_moa",
        "architecture_name": "📚 Topo New 17 : Hierarchical Parent-Child RAG + DeepSeek-R1-14B MoA",
        "category_type": "Advanced_RAG",
        "layers": {
            "tier_1_fast_path": {
                "model": "phi3.5:3.8b",
                "prompt_template": "Fast hierarchical triage :\nContexte : {ctx}\nQuestion : {prompt}\nRéponse :",
                "temperature": 0.1,
                "max_tokens": 200
            },
            "heterogeneous_proposers": [
                {
                    "id": "marco_o1_parent_explorer",
                    "model": "marco-o1:7b",
                    "role": "Exploration du contexte parent large et extraction des liens.",
                    "prompt_template": "<think>\nExploration du document parent pour contextualiser les entités clés.\n</think>\nContexte parent : {ctx}\nQuestion : {prompt}\nAnalyse globale :",
                    "temperature": 0.25,
                    "max_tokens": 320,
                    "accuracy_prior": 0.91,
                    "retriever_type": "parent_hierarchical"
                },
                {
                    "id": "grok_fine_grained_critic",
                    "model": "grok-1-distill:8b",
                    "role": "Examen précis des sous-phrases child et détection des contradictions.",
                    "prompt_template": "Analyse les micro-détails factuels et élimine les approximations :\nContexte : {ctx}\nQuestion : {prompt}\nAnalyse critique :",
                    "temperature": 0.3,
                    "max_tokens": 300,
                    "accuracy_prior": 0.91,
                    "retriever_type": "parent_hierarchical"
                },
                {
                    "id": "phi4_theorem_binder",
                    "model": "phi4:14b",
                    "role": "Liaison formelle entre contexte parent et conclusions.",
                    "prompt_template": "Relie les faits généraux du parent aux théorèmes spécifiques démontrés :\nContexte : {ctx}\nQuestion : {prompt}\nPreuve d'alignement :",
                    "temperature": 0.15,
                    "max_tokens": 320,
                    "accuracy_prior": 0.95,
                    "retriever_type": "parent_hierarchical"
                }
            ],
            "certified_synthesizer": {
                "model": "deepseek-r1:14b",
                "prompt_template": "Synthèse certifiée par DeepSeek-R1-14B sur RAG hiérarchique Parent-Child :\n\nAnalyses croisées multi-niveaux :\n{weighted_draft}\n\nContexte parent intégral : {ctx}\nQuestion : {prompt}\n\nRéponse finale unifiée :",
                "temperature": 0.15,
                "max_tokens": 600,
                "retriever_type": "parent_hierarchical"
            },
            "completeness_sentinel": {
                "enabled": True,
                "refiner_model": "phi4:14b",
                "prompt_template": "{final_text}\nComplément contextuel : {gap_ctx}\nFaits manquants requis : {missed_final}",
                "temperature": 0.1,
                "max_tokens": 400
            }
        }
    },

    # --------------------------------------------------------------------------------------
    # 18. Topo New 18: Chain-of-Verification (CoVe) Multi-Agent MoA
    # --------------------------------------------------------------------------------------
    {
        "architecture_tag": "topo_new_18_chain_of_verification_cove_moa",
        "architecture_name": "🔬 Topo New 18 : Chain-of-Verification (CoVe) Multi-Agent MoA (Phi-4 + R1-7B)",
        "category_type": "Verification_CoVe",
        "layers": {
            "tier_1_fast_path": {
                "model": "phi3.5:3.8b",
                "prompt_template": "Fast CoVe triage :\nContexte : {ctx}\nQuestion : {prompt}\nRéponse :",
                "temperature": 0.1,
                "max_tokens": 180
            },
            "heterogeneous_proposers": [
                {
                    "id": "nemo_baseline_drafter",
                    "model": "mistral-nemo:12b",
                    "role": "Ébauche de réponse de base (Base Draft).",
                    "prompt_template": "Génère une première ébauche de réponse détaillée :\nContexte RAG : {ctx}\nQuestion : {prompt}\nÉbauche initiale :",
                    "temperature": 0.2,
                    "max_tokens": 320,
                    "accuracy_prior": 0.90,
                    "retriever_type": "hyde_rerank"
                },
                {
                    "id": "phi35_question_extractor",
                    "model": "phi3.5:3.8b",
                    "role": "Génération de questions de vérification indépendantes (CoVe Questions).",
                    "prompt_template": "Extrais 3 questions factuelles précises pour vérifier chaque affirmation de l'ébauche :\nContexte : {ctx}\nQuestion : {prompt}\nQuestions de vérification formulées :",
                    "temperature": 0.2,
                    "max_tokens": 250,
                    "accuracy_prior": 0.90,
                    "retriever_type": "hyde_rerank"
                },
                {
                    "id": "r1_7b_fact_answerer",
                    "model": "deepseek-r1:7b",
                    "role": "Réponse indépendante aux questions de vérification (CoVe Execution).",
                    "prompt_template": "<think>\nRépondre aux questions de contrôle de manière factuelle et isolée.\n</think>\nContexte : {ctx}\nQuestion : {prompt}\nRéponses de vérification certifiées :",
                    "temperature": 0.15,
                    "max_tokens": 320,
                    "accuracy_prior": 0.93,
                    "retriever_type": "hyde_rerank"
                }
            ],
            "certified_synthesizer": {
                "model": "phi4:14b",
                "prompt_template": "Synthèse certifiée par Chain-of-Verification (CoVe Final Refinement) :\n\nÉbauche et vérifications indépendantes :\n{weighted_draft}\n\nContexte HyDE : {ctx}\nQuestion initiale : {prompt}\n\nRédige la version finale corrigée de toutes les erreurs détectées :",
                "temperature": 0.15,
                "max_tokens": 600,
                "retriever_type": "hyde_rerank"
            },
            "completeness_sentinel": {
                "enabled": True,
                "refiner_model": "phi4:14b",
                "prompt_template": "{final_text}\nComplément factuel : {gap_ctx}\nFaits manquants à intégrer : {missed_final}",
                "temperature": 0.1,
                "max_tokens": 400
            }
        }
    },

    # --------------------------------------------------------------------------------------
    # 19. Topo New 19: Triple Grok-Phi-Mistral Cross-Corroboration MoA
    # --------------------------------------------------------------------------------------
    {
        "architecture_tag": "topo_new_19_triple_grok_phi_mistral_arbitrage",
        "architecture_name": "⚖️ Topo New 19 : Grok-1 Distill + Phi-4 + Mistral-Small Cross-Corroboration MoA",
        "category_type": "Cross_Corroboration",
        "layers": {
            "tier_1_fast_path": {
                "model": "phi3.5:3.8b",
                "prompt_template": "Fast triage :\nContexte : {ctx}\nQuestion : {prompt}\nRéponse :",
                "temperature": 0.1,
                "max_tokens": 200
            },
            "heterogeneous_proposers": [
                {
                    "id": "grok_perspective",
                    "model": "grok-1-distill:8b",
                    "role": "Perspective dynamique, critique des dogmes et cas limites.",
                    "prompt_template": "Analyse dynamique, identification des pièges et cas atypiques :\nContexte : {ctx}\nQuestion : {prompt}\nAnalyse Grok :",
                    "temperature": 0.3,
                    "max_tokens": 320,
                    "accuracy_prior": 0.92,
                    "retriever_type": "contextual_rerank"
                },
                {
                    "id": "phi4_perspective",
                    "model": "phi4:14b",
                    "role": "Démonstration axiomatique formelle et cohérence logique.",
                    "prompt_template": "Démontre rigoureusement les lemmes et théorèmes applicables :\nContexte : {ctx}\nQuestion : {prompt}\nDémonstration Phi-4 :",
                    "temperature": 0.15,
                    "max_tokens": 350,
                    "accuracy_prior": 0.95,
                    "retriever_type": "contextual_rerank"
                },
                {
                    "id": "mistral_small_perspective",
                    "model": "mistral-small:24b",
                    "role": "Architecture globale, clarté et exhaustivité factuelle.",
                    "prompt_template": "Structure l'architecture technique avec rigueur et complétude :\nContexte : {ctx}\nQuestion : {prompt}\nAnalyse Mistral :",
                    "temperature": 0.2,
                    "max_tokens": 350,
                    "accuracy_prior": 0.94,
                    "retriever_type": "contextual_rerank"
                }
            ],
            "certified_synthesizer": {
                "model": "mistral-small:24b",
                "prompt_template": "Arbitrage Nitzan-Paroush à triple corroboration (Grok / Microsoft / Mistral) :\n\nPropositions des 3 piliers :\n{weighted_draft}\n\nContexte : {ctx}\nQuestion : {prompt}\n\nSynthèse consensuelle certifiée :",
                "temperature": 0.15,
                "max_tokens": 600,
                "retriever_type": "contextual_rerank"
            },
            "completeness_sentinel": {
                "enabled": True,
                "refiner_model": "phi4:14b",
                "prompt_template": "{final_text}\nCompléments : {gap_ctx}\nFaits manquants : {missed_final}",
                "temperature": 0.1,
                "max_tokens": 400
            }
        }
    },

    # --------------------------------------------------------------------------------------
    # 20. Topo New 20: Ultimate Next-Gen Heterogeneous Swarm MoA
    # --------------------------------------------------------------------------------------
    {
        "architecture_tag": "topo_new_20_ultimate_nextgen_heterogeneous_swarm",
        "architecture_name": "👑 Topo New 20 : Ultimate Next-Gen Swarm (Diffusion + QwQ-32B + Phi-4 + Codestral + Grok)",
        "category_type": "Ultimate_Swarm",
        "layers": {
            "tier_1_fast_path": {
                "model": "phi3.5:3.8b",
                "prompt_template": "Fast universal triage :\nContexte : {ctx}\nQuestion : {prompt}\nRéponse :",
                "temperature": 0.1,
                "max_tokens": 200
            },
            "heterogeneous_proposers": [
                {
                    "id": "diffusion_gemma_drafter",
                    "model": "diffusion_gemma",
                    "role": "Canevas non-autorégressif par diffusion parallèle (26B MoE).",
                    "prompt_template": "Génère le canevas de diffusion parallèle :\nContexte : {ctx}\nQuestion : {prompt}\nCanevas :",
                    "temperature": 0.25,
                    "max_tokens": 300,
                    "accuracy_prior": 0.89,
                    "retriever_type": "hyde_rerank"
                },
                {
                    "id": "qwq_32b_thinker",
                    "model": "qwq:32b",
                    "role": "Raisonnement délibératif profond et résolution d'incertitudes.",
                    "prompt_template": "<think>\nExploration délibérative des hypothèses, contradictions et théorèmes sous-jacents.\n</think>\nContexte : {ctx}\nQuestion : {prompt}\nPreuve délibérative :",
                    "temperature": 0.25,
                    "max_tokens": 400,
                    "accuracy_prior": 0.96,
                    "retriever_type": "hyde_rerank"
                },
                {
                    "id": "codestral_22b_coder",
                    "model": "codestral:22b",
                    "role": "Conception d'ingénierie logicielle et algorithmique de pointe.",
                    "prompt_template": "Implémentation de référence, typage strict et algorithmes optimaux :\nContexte : {ctx}\nQuestion : {prompt}\nArchitecture technique :",
                    "temperature": 0.2,
                    "max_tokens": 350,
                    "accuracy_prior": 0.94,
                    "retriever_type": "hyde_rerank"
                },
                {
                    "id": "grok_1_critic",
                    "model": "grok-1-distill:8b",
                    "role": "Stress-test contrariant et audit d'invariants critiques.",
                    "prompt_template": "Critique contrariante, recherche des failles et conditions limites :\nContexte : {ctx}\nQuestion : {prompt}\nAudit de robustesse :",
                    "temperature": 0.3,
                    "max_tokens": 300,
                    "accuracy_prior": 0.92,
                    "retriever_type": "hyde_rerank"
                },
                {
                    "id": "phi4_axiomatic_judge",
                    "model": "phi4:14b",
                    "role": "Validation axiomatique finale et ancrage mathématique.",
                    "prompt_template": "Vérifie l'exactitude des lemmes et des propriétés formelles :\nContexte : {ctx}\nQuestion : {prompt}\nPreuve formelle :",
                    "temperature": 0.15,
                    "max_tokens": 350,
                    "accuracy_prior": 0.95,
                    "retriever_type": "hyde_rerank"
                }
            ],
            "certified_synthesizer": {
                "model": "phi4:14b",
                "prompt_template": "Synthèse universelle certifiée (Ultimate Heterogeneous MoA Consensus) :\n\nContributions des 5 piliers technologiques :\n{weighted_draft}\n\nContexte HyDE RAG vérifié : {ctx}\nQuestion initiale : {prompt}\n\nRéponse définitive d'excellence :",
                "temperature": 0.15,
                "max_tokens": 600,
                "retriever_type": "hyde_rerank"
            },
            "completeness_sentinel": {
                "enabled": True,
                "refiner_model": "mistral-small:24b",
                "prompt_template": "{final_text}\nComplément factuel : {gap_ctx}\nFaits manquants à intégrer impérativement : {missed_final}",
                "temperature": 0.1,
                "max_tokens": 400
            }
        }
    }
]

for cfg in configs:
    tag = cfg["architecture_tag"]
    filepath = os.path.join(CONFIGS_DIR, f"{tag}.json")
    with open(filepath, "w", encoding="utf-8") as fp:
        json.dump(cfg, fp, indent=2, ensure_ascii=False)
    print(f"Created config: {filepath}")

print(f"\nSuccessfully generated {len(configs)} new JSON configurations in {CONFIGS_DIR}!")
