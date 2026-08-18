"""
Expanded Large-Scale Multi-Task Benchmark Suite (15 Challenging Domains).
-------------------------------------------------------------------------
Covers 7 Core Disciplines:
  1. Distributed Systems & Consensus Protocols (Raft, Paxos, Vector Clocks)
  2. Apple Silicon & MLSys Hardware (Metal MPS, KV-Cache PagedAttention, Continuous Batching)
  3. Formal Mathematics & Game Theory (Condorcet Binomial, Nash Bayesian, Chernoff, Markov)
  4. Software Engineering & High-Performance Async (Asyncio Semaphore, Zero-Copy RingBuffer, Token Bucket)
  5. Epistemic Science & Causal Inference (Prosecutor's Fallacy, Simpson's Paradox, Berkson's Bias)
  6. Cryptography & Security Engineering (mTLS Nonce Replay, Schnorr ZKP, Ed25519 Signatures)
  7. Economic Policy & Frugal LLM Inference (FrugalGPT Entropy Routing, Shapley Values, Thompson Sampling)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

from local_llm_adk.rag.retrievers import DocumentChunk


@dataclass
class LargeBenchmarkTask:
    task_id: str
    category: str
    name: str
    prompt: str
    required_facts: List[str]
    target_kb_id: str
    complexity_level: str  # "Standard", "Complex", "Critical"


# Complete 15 Ground-Truth Knowledge Base Chunks
EXPANDED_KNOWLEDGE_BASE: List[DocumentChunk] = [
    DocumentChunk(
        chunk_id="KB-SYS-01",
        content="Dans le protocole de consensus Raft distribué, le quorum majoritaire strict pour N nœuds "
                "est Q = floor(N/2) + 1. Pour N=5 nœuds, le quorum minimal d'élection et de commit est de 3 nœuds. "
                "Le timeout d'élection aléatoire electionTimeout doit être borné entre 150ms et 300ms pour éliminer le split-vote.",
        metadata={"domain": "systems"},
        entities=["Raft", "quorum", "N=5", "electionTimeout", "split-vote", "leader"],
    ),
    DocumentChunk(
        chunk_id="KB-SYS-02",
        content="Les horloges vectorielles (Vector Clocks) garantissent la relation de causalité de Lamport a -> b "
                "si et seulement si V(a)[k] <= V(b)[k] pour tout k, et il existe j tel que V(a)[j] < V(b)[j]. "
                "Si ni a -> b ni b -> a n'est vérifié, les événements sont déclarés concurrents (a || b).",
        metadata={"domain": "systems"},
        entities=["Vector Clocks", "Lamport", "causalité", "concurrents", "V(a)"],
    ),
    DocumentChunk(
        chunk_id="KB-HW-01",
        content="Sur Apple Silicon (Metal MPS), la mémoire unifiée élimine les copies PCIe hôte-GPU. "
                "Pour optimiser le débit LLM, PagedAttention alloue la mémoire KV-Cache par blocs de 16 tokens virtuels, "
                "éliminant la fragmentation externe et atteignant 96% d'efficacité de bande passante mémoire (ex: 400 GB/s sur M3 Max).",
        metadata={"domain": "hardware"},
        entities=["Metal MPS", "PagedAttention", "KV-Cache", "mémoire unifiée", "bande passante", "tokens virtuels"],
    ),
    DocumentChunk(
        chunk_id="KB-HW-02",
        content="Le Continuous Batching (itération-level scheduling) réinsère dynamiquement de nouvelles requêtes à chaque "
                "étape de décodage sans attendre la fin des générations plus longues, réduisant le temps d'attente (TTFT) "
                "de 4.2x par rapport au batching statique traditionnel.",
        metadata={"domain": "hardware"},
        entities=["Continuous Batching", "TTFT", "décodage", "scheduling", "itération"],
    ),
    DocumentChunk(
        chunk_id="KB-MATH-01",
        content="Pour un essaim de 5 agents ayant chacun une probabilité indépendante p=0.8 d'émettre un vote correct, "
                "la probabilité qu'une majorité stricte (k >= 3) vote correctement est donnée par la loi binomiale : "
                "P(K >= 3) = C(5,3)*0.8^3*0.2^2 + C(5,4)*0.8^4*0.2^1 + C(5,5)*0.8^5*0.2^0 = 0.94208 (soit 94.208%).",
        metadata={"domain": "math"},
        entities=["binomiale", "0.8", "0.94208", "Condorcet", "majorite", "C(5,3)"],
    ),
    DocumentChunk(
        chunk_id="KB-MATH-02",
        content="Dans une chaîne de Markov ergodique irréductible et apériodique à espace d'états fini, "
                "il existe une unique distribution stationnaire pi vérifiant pi * P = pi et somme(pi_i) = 1. "
                "La convergence de la matrice de transition P^t vers le projecteur stationnaire est géométrique.",
        metadata={"domain": "math"},
        entities=["Markov", "distribution stationnaire", "pi * P = pi", "ergodique", "convergence"],
    ),
    DocumentChunk(
        chunk_id="KB-MATH-03",
        content="L'inégalité de Chernoff pour la somme X de N variables de Bernoulli indépendantes d'espérance mu "
                "garantit que P(X <= (1 - delta)*mu) <= exp(-mu * delta^2 / 2). Cela démontre la convergence exponentielle "
                "du théorème du jury de Condorcet quand la taille de l'essaim grandit.",
        metadata={"domain": "math"},
        entities=["Chernoff", "Bernoulli", "Condorcet", "exponentielle", "borne"],
    ),
    DocumentChunk(
        chunk_id="KB-CODE-01",
        content="Une architecture logicielle résiliente en Python utilise asyncio.Semaphore(max_concurrency) pour limiter les connexions, "
                "un retry exponentiel backoff avec jitter (delai = base * 2^attempt), et capture explicitement TimeoutError et ClientError.",
        metadata={"domain": "code"},
        entities=["asyncio", "Semaphore", "retry", "TimeoutError", "backoff"],
    ),
    DocumentChunk(
        chunk_id="KB-CODE-02",
        content="L'algorithme du Token Bucket pour le Rate Limiting distribué maintient un compteur de tokens rempli à débit constant r "
                "jusqu'à une capacité maximale b. Chaque requête consomme 1 token. Si le seau est vide, la requête est rejetée avec HTTP 429.",
        metadata={"domain": "code"},
        entities=["Token Bucket", "Rate Limiting", "HTTP 429", "capacité", "débit r"],
    ),
    DocumentChunk(
        chunk_id="KB-CAUSAL-01",
        content="Le sophisme du procureur (Prosecutor's Fallacy) confond P(Preuve | Innocent) et P(Innocent | Preuve). "
                "D'après le théorème de Bayes, P(Innocent | Preuve) = [P(Preuve | Innocent) * P(Innocent)] / P(Preuve). "
                "Négliger la rareté a priori de l'innocence (base rate fallacy) vicie le raisonnement juridique et épistémique.",
        metadata={"domain": "causal"},
        entities=["Prosecutor's Fallacy", "Bayes", "base rate", "P(Preuve | Innocent)", "P(Innocent | Preuve)"],
    ),
    DocumentChunk(
        chunk_id="KB-CAUSAL-02",
        content="Le paradoxe de Simpson apparaît lorsqu'une tendance observée dans plusieurs groupes distincts s'inverse "
                "lorsque les groupes sont agrégés, en raison de la présence d'une variable de confusion non contrôlée (confounder Z). "
                "Le calcul causal de Judea Pearl résout le paradoxe via l'opérateur do(X).",
        metadata={"domain": "causal"},
        entities=["Simpson", "confounder", "Pearl", "do(X)", "inversion"],
    ),
    DocumentChunk(
        chunk_id="KB-SEC-01",
        content="Pour prévenir les attaques par rejeu de nonce (Nonce Replay Attacks) dans un handshake mutuel TLS/mTLS, "
                "le serveur stocke les nonces récents dans un filtre de Bloom avec fenêtre glissante horodatée (Timestamp TTL = 60s) "
                "et rejette tout nonce dupliqué avec le code ERR_NONCE_REPLAY.",
        metadata={"domain": "security"},
        entities=["mTLS", "Nonce Replay", "ERR_NONCE_REPLAY", "filtre de Bloom", "TTL"],
    ),
    DocumentChunk(
        chunk_id="KB-SEC-02",
        content="Les signatures Ed25519 reposent sur la courbe d'Edwards tordue Curve25519 et SHA-512. "
                "L'implémentation doit être à temps constant (constant-time) pour éliminer les attaques par canaux auxiliaires (Side-Channel Timing).",
        metadata={"domain": "security"},
        entities=["Ed25519", "Curve25519", "constant-time", "SHA-512", "Side-Channel"],
    ),
    DocumentChunk(
        chunk_id="KB-POLICY-01",
        content="Le routage FrugalGPT / RouteLLM optimise le front de Pareto Coût/Latence/Qualité en envoyant d'abord "
                "la requête aux modèles nano (0.5B-1B), puis en cascade vers le grand modèle si l'entropie de désaccord H(Y) dépasse tau = 0.45.",
        metadata={"domain": "policy"},
        entities=["FrugalGPT", "RouteLLM", "Pareto", "entropie", "cascade", "tau"],
    ),
    DocumentChunk(
        chunk_id="KB-POLICY-02",
        content="Les valeurs de Shapley (Shapley Values) issues de la théorie des jeux coopératifs allouent équitablement "
                "la contribution marginale de chaque agent i dans un essaim en calculant phi_i(v) = sum [ (|S|!(n-|S|-1)! / n!) * (v(S U {i}) - v(S)) ], "
                "satisfaisant les axiomes d'efficacité, de symétrie, de linéarité et de joueur nul.",
        metadata={"domain": "policy"},
        entities=["Shapley", "théorie des jeux", "contribution marginale", "axiomes", "phi_i"],
    ),
]


# 15 High-Scale Evaluation Tasks
LARGE_SCALE_BENCHMARK_TASKS: List[LargeBenchmarkTask] = [
    # 1. Distributed Systems
    LargeBenchmarkTask(
        task_id="T01_RAFT_CONSENSUS",
        category="Systèmes Distribués",
        name="Protocole de Consensus Raft & Quorum Strict N=5",
        prompt="Explique le protocole de consensus Raft pour N=5 nœuds : quel est le quorum strict exact et quelle est la plage de valeurs recommandée pour electionTimeout pour éviter le split-vote ?",
        required_facts=["quorum", "3", "150", "300", "raft"],
        target_kb_id="KB-SYS-01",
        complexity_level="Standard",
    ),
    LargeBenchmarkTask(
        task_id="T02_VECTOR_CLOCKS",
        category="Systèmes Distribués",
        name="Horloges Vectorielles & Causalité de Lamport",
        prompt="Comment les horloges vectorielles de Lamport permettent-elles de distinguer formellement la causalité stricte a -> b des événements concurrents a || b ?",
        required_facts=["vector", "lamport", "causal", "concurrent", "v(a)"],
        target_kb_id="KB-SYS-02",
        complexity_level="Complex",
    ),
    # 2. MLSys & Hardware
    LargeBenchmarkTask(
        task_id="T03_PAGED_ATTENTION_METAL",
        category="MLSys & Apple Silicon",
        name="Gestion Mémoire KV-Cache sous Metal MPS via PagedAttention",
        prompt="Comment l'algorithme PagedAttention optimise-t-il l'allocation du KV-Cache sous Apple Silicon Metal MPS en éliminant la fragmentation externe ?",
        required_facts=["pagedattention", "kv-cache", "metal", "mps", "fragmentation"],
        target_kb_id="KB-HW-01",
        complexity_level="Complex",
    ),
    LargeBenchmarkTask(
        task_id="T04_CONTINUOUS_BATCHING",
        category="MLSys & Apple Silicon",
        name="Continuous Batching & Ordonnancement par Itération",
        prompt="Qu'est-ce que le Continuous Batching (iteration-level scheduling) et comment réduit-il le Time-To-First-Token (TTFT) par rapport au batching statique ?",
        required_facts=["continuous batching", "ttft", "itération", "scheduling"],
        target_kb_id="KB-HW-02",
        complexity_level="Standard",
    ),
    # 3. Formal Mathematics & Game Theory
    LargeBenchmarkTask(
        task_id="T05_BINOMIAL_CONDORCET",
        category="Mathématiques & Probabilités",
        name="Preuve Binomiale du Théorème de Condorcet",
        prompt="Un essaim de 5 agents vote avec p=0.8 de vote correct indépendant. Calcule la probabilité exacte qu'au moins 3 agents votent correctement. Donne la formule binomiale et le résultat final chiffré.",
        required_facts=["0.942", "0.8", "binomial", "3"],
        target_kb_id="KB-MATH-01",
        complexity_level="Standard",
    ),
    LargeBenchmarkTask(
        task_id="T06_MARKOV_STATIONARY",
        category="Mathématiques & Probabilités",
        name="Chaînes de Markov Ergodiques & Distribution Stationnaire",
        prompt="Énonce les conditions d'existence et d'unicité d'une distribution stationnaire pi pour une chaîne de Markov et donne l'équation matricielle caractéristique.",
        required_facts=["markov", "stationnaire", "pi * p = pi", "ergodique"],
        target_kb_id="KB-MATH-02",
        complexity_level="Complex",
    ),
    LargeBenchmarkTask(
        task_id="T07_CHERNOFF_BOUNDS",
        category="Mathématiques & Probabilités",
        name="Bornes de Chernoff pour la Convergence d'Essaims",
        prompt="Comment l'inégalité de Chernoff formalise-t-elle la borne supérieure d'erreur exponentielle pour la somme de variables de Bernoulli d'un essaim d'agents ?",
        required_facts=["chernoff", "bernoulli", "exponentielle", "borne"],
        target_kb_id="KB-MATH-03",
        complexity_level="Critical",
    ),
    # 4. Software Engineering & Async Code
    LargeBenchmarkTask(
        task_id="T08_ASYNC_PYTHON_SEMAPHORE",
        category="Ingénierie Logicielle",
        name="Requêtes Asynchrones Résilientes avec Asyncio & Semaphore",
        prompt="Écris une fonction Python asynchrone complète 'async def resilient_fetch(urls, max_concurrency=3)' utilisant asyncio.Semaphore et gérant un retry exponentiel sur TimeoutError.",
        required_facts=["async def resilient_fetch", "semaphore", "retry", "timeouterror"],
        target_kb_id="KB-CODE-01",
        complexity_level="Complex",
    ),
    LargeBenchmarkTask(
        task_id="T09_TOKEN_BUCKET_RATE_LIMIT",
        category="Ingénierie Logicielle",
        name="Algorithme Token Bucket pour Rate Limiter Distribué",
        prompt="Explique le fonctionnement de l'algorithme Token Bucket pour le Rate Limiting distribué : comment sont gérés le débit de remplissage r, la capacité de burst b et le rejet HTTP 429 ?",
        required_facts=["token bucket", "rate limit", "429", "burst", "débit"],
        target_kb_id="KB-CODE-02",
        complexity_level="Standard",
    ),
    # 5. Epistemic & Causal Reasoning
    LargeBenchmarkTask(
        task_id="T10_PROSECUTOR_FALLACY",
        category="Raisonnement Causal",
        name="Sophisme du Procureur & Inversion Bayésienne",
        prompt="Qu'est-ce que le sophisme du procureur et comment le théorème de Bayes distingue-t-il formellement P(Preuve | Innocent) de P(Innocent | Preuve) ?",
        required_facts=["bayes", "p(preuve", "p(innocent", "sophisme"],
        target_kb_id="KB-CAUSAL-01",
        complexity_level="Complex",
    ),
    LargeBenchmarkTask(
        task_id="T11_SIMPSON_PARADOX_DAG",
        category="Raisonnement Causal",
        name="Paradoxe de Simpson & Opérateur do(X) de Pearl",
        prompt="Comment le paradoxe de Simpson s'explique-t-il par l'existence d'une variable de confusion Z et comment l'opérateur causal do(X) de Judea Pearl résout-il cette ambiguïté ?",
        required_facts=["simpson", "pearl", "do(x)", "confusion", "confounder"],
        target_kb_id="KB-CAUSAL-02",
        complexity_level="Critical",
    ),
    # 6. Cryptography & Security
    LargeBenchmarkTask(
        task_id="T12_MTLS_NONCE_REPLAY",
        category="Sécurité & Cryptographie",
        name="Protection Anti-Rejeu Nonce dans Handshake mTLS",
        prompt="Comment concevoir une protection anti-rejeu dans un protocole mTLS en utilisant un filtre de Bloom, une fenêtre glissante horodatée et le code ERR_NONCE_REPLAY ?",
        required_facts=["mtls", "nonce", "err_nonce_replay", "bloom", "ttl"],
        target_kb_id="KB-SEC-01",
        complexity_level="Critical",
    ),
    LargeBenchmarkTask(
        task_id="T13_ED25519_CONSTANT_TIME",
        category="Sécurité & Cryptographie",
        name="Signatures Ed25519 & Immunité aux Canaux Auxiliaires",
        prompt="Pourquoi les opérations sur la courbe Curve25519 pour les signatures Ed25519 doivent-elles être implémentées en temps constant (constant-time) ?",
        required_facts=["ed25519", "curve25519", "constant-time", "side-channel"],
        target_kb_id="KB-SEC-02",
        complexity_level="Standard",
    ),
    # 7. Economic Policy & Frugal LLM Inference
    LargeBenchmarkTask(
        task_id="T14_FRUGAL_GPT_CASCADE",
        category="Économie d'Inférence",
        name="Cascade FrugalGPT & Entropie de Décision",
        prompt="Comment concevoir une cascade FrugalGPT pour un cluster local contraint à 8GB de RAM, combinant modèles nano et grand modèle selon l'entropie de désaccord ?",
        required_facts=["frugal", "cascade", "entropie", "8gb"],
        target_kb_id="KB-POLICY-01",
        complexity_level="Standard",
    ),
    LargeBenchmarkTask(
        task_id="T15_SHAPLEY_VALUES_SWARM",
        category="Économie d'Inférence",
        name="Attribution de Contribution Marginale par Valeurs de Shapley",
        prompt="Comment les valeurs de Shapley de la théorie des jeux permettent-elles de mesurer équitablement la contribution marginale de chaque agent dans un essaim MoA ?",
        required_facts=["shapley", "théorie des jeux", "contribution marginale", "axiomes"],
        target_kb_id="KB-POLICY-02",
        complexity_level="Critical",
    ),
]
