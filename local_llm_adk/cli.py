"""
Command-Line Interface for Google ADK Local LLM Multi-Node Orchestration.
-------------------------------------------------------------------------
"""

from __future__ import annotations

import argparse
import os
import sys
import time

# Auto re-exec inside local .venv if not already active
venv_python = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".venv", "bin", "python")
if os.path.exists(venv_python) and os.path.abspath(sys.executable) != os.path.abspath(venv_python):
    os.execv(venv_python, [venv_python] + sys.argv)

from local_llm_adk.nodes.node_config import create_default_roster
from local_llm_adk.pipeline.workflow import AdkMultiNodePipeline, PipelineConfig


def print_banner():
    cyan = "\033[96m"
    bold = "\033[1m"
    yellow = "\033[93m"
    reset = "\033[0m"
    print(f"{bold}{cyan}=" * 84)
    print(f"🤖  GOOGLE ADK (AGENT DEVELOPMENT KIT) — LOCAL LLM PARALLEL ORCHESTRATOR")
    print(f"    Architecture multi-agents : 2 à N nœuds locaux | Tracing OpenTelemetry intégral")
    print(f"=" * 84 + f"{reset}\n")


def format_section(title: str, content: str, color_code: str = "\033[94m"):
    reset = "\033[0m"
    bold = "\033[1m"
    print(f"\n{bold}{color_code}┌" + "─" * 80 + "┐")
    print(f"│  {title:<76}  │")
    print(f"└" + "─" * 80 + f"┘{reset}\n")
    print(content)
    print()


def main():
    parser = argparse.ArgumentParser(
        description="Google ADK Multi-Node Local LLM Parallel Orchestrator with OpenTelemetry"
    )
    parser.add_argument(
        "--query", "-q",
        type=str,
        default="Comment concevoir une architecture distribuée résiliente et hautement disponible ?",
        help="Requête d'entrée à traiter par les N nœuds locaux",
    )
    parser.add_argument(
        "--nodes", "-n",
        type=int,
        default=3,
        help="Nombre de nœuds locaux à exécuter en parallèle (2 à N, défaut: 3)",
    )
    parser.add_argument(
        "--backend", "-b",
        choices=["hybrid", "ollama", "gguf", "hf", "emulated"],
        default="hybrid",
        help="Type de backend pour les LLM locaux (défaut: hybrid)",
    )
    parser.add_argument(
        "--save-report", "-s",
        type=str,
        default="work/adk_pipeline_report.md",
        help="Chemin de sauvegarde du rapport Markdown complet",
    )
    parser.add_argument(
        "--no-otel-live",
        action="store_true",
        help="Désactiver l'affichage temps réel des spans OpenTelemetry dans la console",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Lancer la suite de vérification automatique multi-nœuds (2, 3, 5 nœuds)",
    )
    parser.add_argument(
        "--moa",
        type=str,
        default=None,
        help="ID de l'architecture MoA (ex: topo_1_elastic_moa_base, topo_adv_01_...) ou chemin d'un fichier de config JSON à instancier avec Ollama",
    )
    parser.add_argument(
        "--list-moa",
        action="store_true",
        help="Lister toutes les architectures MoA disponibles dans le repo",
    )
    parser.add_argument(
        "--collective-agents", "--treatise", "-m",
        action="store_true",
        help="Générer le Traité académique complet sur l'Intelligence Collective des LLMs",
    )

    args = parser.parse_args()

    if args.list_moa:
        from local_llm_adk.models.ollama import OllamaMixtureOfAgents
        print_banner()
        print(f"📋 \033[1;96mARCHITECTURES MIXTURE-OF-AGENTS (MoA) DISPONIBLES DANS LE REPO\033[0m\n")
        details = OllamaMixtureOfAgents.list_moa_details()
        print(f"{'ID / TAG':<55} | {'CATÉGORIE':<20} | {'STATUT CLASSE'}")
        print("-" * 95)
        for item in details:
            mapped_str = "Dédiée" if item.get("is_class_mapped") else "Déclarative"
            print(f"• \033[92m{item['architecture_tag']:<53}\033[0m | {item.get('category_type', 'MoA'):<20} | {mapped_str}")
        print(f"\nTotal : \033[1;93m{len(details)}\033[0m architectures prêtes à l'emploi.")
        print(f"Exécution directe : \033[94mpython -m local_llm_adk.cli --moa <ID_OU_FICHIER_JSON> --query \"Votre question\"\033[0m\n")
        sys.exit(0)

    if args.verify:
        from tests.verify_adk import run_all_verifications
        sys.exit(run_all_verifications())

    if args.collective_agents:
        from local_llm_adk.collective_agents.treatise_engine import TreatiseEngine
        output_path = args.save_report if args.save_report != "work/adk_pipeline_report.md" else "output/traite_intelligence_collective_multi_agents.md"
        print_banner()
        print(f"🏛️  \033[1;96mGÉNÉRATION DU TRAITÉ SCIENTIFIQUE COLLECTIVE AGENTS\033[0m")
        print(f"👥 Nœuds : {args.nodes} | Backend : {args.backend} | Sortie : {output_path}\n")
        engine = TreatiseEngine(backend=args.backend, num_nodes=args.nodes, output_path=output_path)
        engine.generate_full_treatise()
        print(f"✅ Traité sauvegardé avec succès dans : \033[94m{output_path}\033[0m\n")
        sys.exit(0)

    if args.moa:
        from local_llm_adk.models.ollama import OllamaMixtureOfAgents
        print_banner()
        print(f"⚡ \033[1;96mEXÉCUTION MIXTURE-OF-AGENTS VIA OLLAMA\033[0m")
        print(f"🧬 Architecture : \033[93m{args.moa}\033[0m")
        print(f"📌 Requête : « {args.query} »\n")

        moa_model = OllamaMixtureOfAgents.from_moa(args.moa)
        print(f"✅ Architecture MoA instanciée : \033[92m{moa_model.architecture.architecture_name}\033[0m")
        print(f"🏷️  Tag : \033[94m{moa_model.moa_id}\033[0m | Type : {getattr(moa_model.architecture, 'category_type', 'MoA')}\n")

        print("\033[96m🚀 Exécution du pipeline multi-agents...\033[0m\n")
        t0 = time.perf_counter()
        out = moa_model.execute_moa(prompt=args.query)
        elapsed = time.perf_counter() - t0

        if hasattr(out, "proposals") and out.proposals:
            p_text = ""
            for idx, p in enumerate(out.proposals, 1):
                p_text += f"🔹 [Proposition {idx}]\n{p}\n\n"
            format_section(f"🌐 PROPOSITIONS INTERMÉDIAIRES ({len(out.proposals)} flux)", p_text.strip(), "\033[94m")

        resp_text = getattr(out, "synthesized_text", str(out))
        format_section("🌟 SYNTHÈSE FINALE AGRÉGÉE", resp_text, "\033[92m")

        print(f"⏱️  Temps total : \033[93m{elapsed:.2f}s\033[0m | Proposers : {getattr(out, 'proposers_count', 1)} | Itérations : {getattr(out, 'iterations_count', 1)}")
        if getattr(out, "citations", None):
            print(f"📚 Citations RAG : {', '.join(out.citations)}")
        print()
        sys.exit(0)

    print_banner()

    print(f"📌 \033[1mRequête utilisateur :\033[0m « {args.query} »")
    print(f"⚙️  \033[1mConfiguration :\033[0m {args.nodes} nœuds | Backend: {args.backend} | OTel Live: {not args.no_otel_live}\n")

    # Display configured roster
    roster = create_default_roster(num_nodes=args.nodes, backend_preference=args.backend)
    print("📋 \033[1mRoster des Nœuds Locaux :\033[0m")
    for n in roster:
        print(f"   • \033[92m{n.name}\033[0m [{n.role}] ➜ Modèle: \033[93m{n.model_spec}\033[0m")
    print()

    config = PipelineConfig(
        num_nodes=args.nodes,
        nodes=roster,
        backend=args.backend,
        enable_live_telemetry=not args.no_otel_live,
    )

    pipeline = AdkMultiNodePipeline(config)

    print("\033[96m🚀 Lancement du Pipeline Google ADK (4 Phases)...\033[0m\n")
    t0 = time.perf_counter()
    result = pipeline.execute(args.query)
    total_time = time.perf_counter() - t0

    # Display Phase 1 Results
    p1_text = ""
    for nid, out in result.phase1_outputs.items():
        node_meta = next((x for x in roster if x.node_id == nid), None)
        header = f"🔹 [{nid}] {node_meta.name if node_meta else nid}"
        p1_text += f"{header}\n" + "-" * len(header) + f"\n{out}\n\n"
    format_section("🌐 PHASE 1 : ANALYSES PARALLÈLES INITIALES (2 à N Nœuds)", p1_text.strip(), "\033[94m")

    # Display Phase 2 Results
    format_section("📝 PHASE 2 : SYNTHÈSE & RÉSUMÉ DES POINTS DE VUE", result.phase2_synthesis, "\033[93m")

    # Display Phase 3 Results
    p3_text = ""
    for nid, rev in result.phase3_reviews.items():
        node_meta = next((x for x in roster if x.node_id == nid), None)
        header = f"🔍 [{nid}] {node_meta.name if node_meta else nid}"
        p3_text += f"{header}\n" + "-" * len(header) + f"\n{rev}\n\n"
    format_section("🔍 PHASE 3 : REVUE CRITIQUE PARALLÈLE & AMÉLIORATIONS PROPOSÉES", p3_text.strip(), "\033[95m")

    # Display Phase 4 Results
    format_section("🌟 PHASE 4 : RÉSULTAT FINAL AGRÉGÉ & RESTITUTION UTILISATEUR", result.phase4_final_result, "\033[92m")

    # Display OpenTelemetry Report
    format_section("📊 RAPPORT OPENTELEMETRY TRACES & MÉTRIQUES", result.otel_report, "\033[96m")

    print(f"✨ \033[1;92mPipeline terminé avec succès en {total_time:.2f}s !\033[0m")
    print(f"🆔 Trace ID OTel : \033[93m{result.otel_trace_id}\033[0m")

    if args.save_report:
        result.save_markdown_report(args.save_report)
        print(f"💾 Rapport complet sauvegardé dans : \033[94m{args.save_report}\033[0m\n")


if __name__ == "__main__":
    main()
