"""
AlpacaEval 2.0 & High-Scale Multi-Domain Academic Benchmark Suite (35 Tasks).
-----------------------------------------------------------------------------
7 Core Disciplines (5 tasks per category = 35 tasks total):
  1. Distributed Systems & MLSys Consensus (Raft, Paxos, Vector Clocks, Chandy-Lamport, CRDTs)
  2. Apple Silicon & MLSys Hardware (PagedAttention, Continuous Batching, Metal MPS, Unified Memory, Speculative Decoding)
  3. Formal Mathematics & Game Theory (Condorcet, Markov Chains, Chernoff Bounds, Nash Bayesian, Dirichlet Distributions)
  4. Software Engineering & High-Performance Async (Asyncio Semaphore, Token Bucket, Zero-Copy RingBuffer, Cython Memoryviews, Distributed Tracing)
  5. Epistemic Science & Causal Inference (Prosecutor's Fallacy, Simpson's Paradox, Berkson's Bias, DAG Backdoor, Judea Pearl Counterfactuals)
  6. Cryptography & Security Engineering (mTLS Nonce Replay, Ed25519 Side-Channel, Schnorr ZKP, Post-Quantum Kyber, Constant-Time MAC)
  7. Economic Policy & Frugal LLM Inference (FrugalGPT Entropy Routing, Shapley Values, Thompson Sampling, Amdahl Parallelism, Pareto Frontier Allocation)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from local_llm_adk.rag.retrievers import DocumentChunk


@dataclass
class AlpacaTask:
    task_id: str
    category: str
    name: str
    prompt: str
    required_facts: List[str]
    target_kb_id: str
    complexity_level: str  # "Standard", "Complex", "Critical"


# 35 Ground-Truth Knowledge Base Chunks
EXPANDED_35_KNOWLEDGE_BASE: List[DocumentChunk] = [
    # 1. Distributed Systems (5 Chunks)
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
        chunk_id="KB-SYS-03",
        content="L'algorithme de snapshot distribué de Chandy-Lamport enregistre un état global cohérent sans bloquer l'exécution "
                "grâce à l'envoi de messages 'Marker'. Chaque nœud enregistre son état local à la réception du premier marker "
                "puis enregistre les messages transitant sur les canaux jusqu'à recevoir le marker sur chaque canal entrant.",
        metadata={"domain": "systems"},
        entities=["Chandy-Lamport", "Marker", "snapshot", "état global", "canal entrant"],
    ),
    DocumentChunk(
        chunk_id="KB-SYS-04",
        content="Dans Paxos (Synod), le consensus sur une valeur v nécessite deux phases : Phase 1 (Prepare/Promise avec numéro de proposition n) "
                "et Phase 2 (Accept/Accepted). Un quorom majoritaire de promesses et d'acceptations garantit la sûreté (Safety) "
                "sans possibilité de commit divergent.",
        metadata={"domain": "systems"},
        entities=["Paxos", "Synod", "Prepare", "Promise", "Accept", "Safety", "quorum"],
    ),
    DocumentChunk(
        chunk_id="KB-SYS-05",
        content="Les CRDTs (Conflict-free Replicated Data Types) sans coordination garantissent la convergence forte éventuelle (SEC) "
                "grâce à des structures de demi-treillis semi-lattices où l'opération de fusion (merge) est commutative, associative et idempotente.",
        metadata={"domain": "systems"},
        entities=["CRDT", "semi-lattice", "idempotente", "merge", "SEC", "convergence"],
    ),

    # 2. MLSys & Apple Silicon Hardware (5 Chunks)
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
        chunk_id="KB-HW-03",
        content="Le décodage spéculatif (Speculative Decoding) utilise un modèle brouillon nano (ex: Qwen 0.5B) pour générer k=4 tokens candidats "
                "en un temps négligeable, validés en une seule passe parallèle par le modèle cible (ex: Gemma 3n 7B), atteignant un speedup de 2.4x à 3.1x.",
        metadata={"domain": "hardware"},
        entities=["Speculative Decoding", "modèle brouillon", "speedup", "k=4", "Gemma 3n"],
    ),
    DocumentChunk(
        chunk_id="KB-HW-04",
        content="L'allocation de mémoire unifiée sous macOS avec Metal Performance Shaders (MPS) requiert d'éviter les synchronisations "
                "implicites GPU-CPU. L'utilisation de tenseurs épinglés (pinned/shared storage mode MTLStorageModeShared) assure un transfert zéro-copie.",
        metadata={"domain": "hardware"},
        entities=["MTLStorageModeShared", "Metal", "zéro-copie", "MPS", "synchronisation"],
    ),
    DocumentChunk(
        chunk_id="KB-HW-05",
        content="La quantification FlashAttention-Metal exploite les instructions SIMD groupées du GPU Apple Silicon pour fusionner "
                "le calcul de l'attention softmax(Q*K^T/sqrt(d))*V en tuiles SRAM sans allouer la matrice NxN en RAM unifiée, réduisant la complexité mémoire de O(N^2) à O(N).",
        metadata={"domain": "hardware"},
        entities=["FlashAttention", "SIMD", "SRAM", "softmax", "O(N)", "Metal"],
    ),

    # 3. Formal Mathematics & Game Theory (5 Chunks)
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
        chunk_id="KB-MATH-04",
        content="Un équilibre de Nash Bayésien (Bayesian Nash Equilibrium) dans un jeu à information incomplète est un profil de stratégies s* "
                "tel que pour chaque joueur i et chaque type theta_i, l'action s_i*(theta_i) maximise l'espérance d'utilité conditionnelle aux croyances p(theta_-i | theta_i).",
        metadata={"domain": "math"},
        entities=["Nash Bayésien", "information incomplète", "type theta", "croyances", "utilité"],
    ),
    DocumentChunk(
        chunk_id="KB-MATH-05",
        content="La distribution de Dirichlet de paramètres alpha=(alpha_1, ..., alpha_K) est le prieur conjugué de la loi multinomiale. "
                "Sa densité est proportionnelle à produit(x_i^(alpha_i - 1)). Dans les modèles de topic LDA et d'agrégation bayésienne, elle modélise l'incertitude sur les poids des agents.",
        metadata={"domain": "math"},
        entities=["Dirichlet", "multinomiale", "conjugué", "alpha", "LDA"],
    ),

    # 4. Software Engineering & Async Resilient Code (5 Chunks)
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
        chunk_id="KB-CODE-03",
        content="Un RingBuffer circulaire Lock-Free (Disruptor pattern) utilise des pointeurs de séquence atomiques en arithmétique modulo 2^N (masque binaire sequence & (capacity - 1)) "
                "et des barrières mémoire (Memory Barriers) pour éviter les contentions de verrous (mutex lock contention) entre producteurs et consommateurs.",
        metadata={"domain": "code"},
        entities=["RingBuffer", "Lock-Free", "Disruptor", "masque binaire", "modulo 2^N"],
    ),
    DocumentChunk(
        chunk_id="KB-CODE-04",
        content="En Cython et CPython C-API, l'utilisation de memoryviews typées (ex: double[:, ::1]) avec directives @cython.boundscheck(False) "
                "et @cython.wraparound(False) combinée avec 'with nogil:' permet d'exécuter des calculs matriciels multithreadés sans verrou GIL.",
        metadata={"domain": "code"},
        entities=["Cython", "memoryviews", "nogil", "boundscheck", "GIL"],
    ),
    DocumentChunk(
        chunk_id="KB-CODE-05",
        content="Le Traçage Distribué OpenTelemetry propage le contexte d'exécution via les en-têtes W3C TraceContext (traceparent et tracestate). "
                "Le traceparent encode le version(00), trace_id(128-bit hex), parent_id(64-bit hex) et trace_flags(01 pour sampled).",
        metadata={"domain": "code"},
        entities=["OpenTelemetry", "TraceContext", "traceparent", "trace_id", "W3C"],
    ),

    # 5. Epistemic & Causal Science (5 Chunks)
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
        chunk_id="KB-CAUSAL-03",
        content="Le biais de Berkson (Berkson's Fallacy) est un biais de sélection créé par le conditionnement sur une variable de collision (Collider C dans X -> C <- Y). "
                "Conditionner sur le collider induit une corrélation statistique fallacieuse négative entre deux causes indépendantes X et Y.",
        metadata={"domain": "causal"},
        entities=["Berkson", "Collider", "conditionnement", "sélection", "corrélation fallacieuse"],
    ),
    DocumentChunk(
        chunk_id="KB-CAUSAL-04",
        content="Le critère de la porte dérobée (Backdoor Criterion) de Pearl stipule qu'un ensemble de variables Z bloque tous les chemins arrières "
                "entre X et Y si aucun nœud de Z n'est un descendant de X et si Z bloque tout chemin contenant une flèche vers X, permettant d'identifier P(Y | do(X)).",
        metadata={"domain": "causal"},
        entities=["Backdoor", "Pearl", "do(X)", "chemin arrière", "ajustement"],
    ),
    DocumentChunk(
        chunk_id="KB-CAUSAL-05",
        content="Les contrefactuels (Counterfactuals) au niveau 3 de l'échelle causale de Pearl (Layer 3: Imagining) répondent à la question : "
                "'Que se serait-il passé pour l'individu u si X avait été x', sachant qu'on a observé X=x' et Y=y'. Cela nécessite un modèle structurel causal (SCM).",
        metadata={"domain": "causal"},
        entities=["Counterfactuals", "Pearl", "SCM", "Layer 3", "contrefactuel"],
    ),

    # 6. Cryptography & Security Engineering (5 Chunks)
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
        chunk_id="KB-SEC-03",
        content="Le protocole de Schnorr Zero-Knowledge Proof (ZKP) prouve la connaissance d'une clé privée x pour une clé publique Y = g^x "
                "en trois étapes : Engagement r (R = g^r), Défi c = H(R || Y || m) via Fiat-Shamir, et Réponse s = r + c*x mod q sans jamais révéler x.",
        metadata={"domain": "security"},
        entities=["Schnorr", "ZKP", "Fiat-Shamir", "g^x", "Engagement", "Défi"],
    ),
    DocumentChunk(
        chunk_id="KB-SEC-04",
        content="L'algorithme de chiffrement post-quantique ML-KEM (Kyber) standardisé par le NIST repose sur la difficulté du problème Module-LWE (Learning With Errors). "
                "Il offre une sécurité IND-CCA2 contre les calculateurs quantiques via la transformée de Fujisaki-Okamoto.",
        metadata={"domain": "security"},
        entities=["Kyber", "ML-KEM", "Module-LWE", "Post-Quantique", "NIST", "IND-CCA2"],
    ),
    DocumentChunk(
        chunk_id="KB-SEC-05",
        content="La vérification d'un code d'authentification de message HMAC en Python doit impérativement utiliser 'hmac.compare_digest(a, b)' "
                "plutôt que l'opérateur '==' standard pour éviter les fuites d'information par timing attack (Time-to-Reject différentiel).",
        metadata={"domain": "security"},
        entities=["HMAC", "compare_digest", "Timing Attack", "temps constant", "sécurité"],
    ),

    # 7. Economic Policy & Frugal LLM Inference (5 Chunks)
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
    DocumentChunk(
        chunk_id="KB-POLICY-03",
        content="L'échantillonnage de Thompson (Thompson Sampling) pour les bandits manchots contextuels (Multi-Armed Bandits) "
                "maintient une distribution Beta(alpha_k, beta_k) pour chaque modèle k et sélectionne le modèle selon un tirage aléatoire sur le postérieur, équilibrant exploration et exploitation.",
        metadata={"domain": "policy"},
        entities=["Thompson Sampling", "MAB", "Beta", "exploration", "exploitation"],
    ),
    DocumentChunk(
        chunk_id="KB-POLICY-04",
        content="La loi d'Amdahl pour l'inférence parallèle multi-agents stipule que le speedup maximal S(N) est borné par 1 / (s + p/N) "
                "où s est la fraction séquentielle (synthèse finale) et p la fraction parallélisable (proposers de Phase 1). Même avec N->infini, S est plafonné à 1/s.",
        metadata={"domain": "policy"},
        entities=["Amdahl", "speedup", "fraction séquentielle", "parallélisme", "S(N)"],
    ),
    DocumentChunk(
        chunk_id="KB-POLICY-05",
        content="Le front de Pareto multi-objectifs (Qualité Q, Latence L, VRAM M) identifie l'ensemble des configurations non-dominées "
                "où aucune configuration ne peut améliorer une métrique sans dégrader une autre. La distance à l'utopie mesure l'optimalité globale.",
        metadata={"domain": "policy"},
        entities=["Pareto", "non-dominé", "multi-objectifs", "utopie", "optimalité"],
    ),
    DocumentChunk(
        chunk_id="KB-POLICY-06",
        content="La construction d'une architecture Mixture-of-Agents (MoA) optimale locale repose sur 4 piliers : "
                "1) L'hétérogénéité des proposers nano (Qwen, Llama, SmolLM) à 260 TPS pour minimiser la co-défaillance rho. "
                "2) La pondération de Nitzan-Paroush w_i = ln(p_i/(1-p_i)) pour valoriser l'expertise. "
                "3) Le décodage spéculatif où le modèle 7B édite une ébauche pré-construite au lieu de générer de zéro. "
                "4) La boucle de complétude de Phase 5 avec vérification par rapport aux contraintes pour éliminer les hallucinations.",
        metadata={"domain": "policy"},
        entities=["Mixture-of-Agents", "MoA", "hétérogénéité", "Nitzan-Paroush", "décodage spéculatif", "complétude", "co-défaillance"],
    ),
]


# Complete 35 Tasks Dataset (AlpacaEval 2.0 Academic Standards)
ALPACA_EVAL_35_TASKS: List[AlpacaTask] = [
    # 1. Distributed Systems (5 Tasks)
    AlpacaTask(
        task_id="T01_RAFT_CONSENSUS",
        category="Systèmes Distribués",
        name="Protocole de Consensus Raft & Quorum Strict N=5",
        prompt="Explique le protocole de consensus Raft pour N=5 nœuds : quel est le quorum strict exact et quelle est la plage de valeurs recommandée pour electionTimeout pour éviter le split-vote ?",
        required_facts=["quorum", "3", "150", "300", "raft"],
        target_kb_id="KB-SYS-01",
        complexity_level="Standard",
    ),
    AlpacaTask(
        task_id="T02_VECTOR_CLOCKS",
        category="Systèmes Distribués",
        name="Horloges Vectorielles & Causalité de Lamport",
        prompt="Comment les horloges vectorielles de Lamport permettent-elles de distinguer formellement la causalité stricte a -> b des événements concurrents a || b ?",
        required_facts=["vector", "lamport", "causal", "concurrent", "v(a)"],
        target_kb_id="KB-SYS-02",
        complexity_level="Complex",
    ),
    AlpacaTask(
        task_id="T03_CHANDY_LAMPORT_SNAPSHOT",
        category="Systèmes Distribués",
        name="Snapshot Global Asynchrone de Chandy-Lamport",
        prompt="Comment l'algorithme de Chandy-Lamport utilise-t-il les messages Marker pour enregistrer un état global cohérent sans arrêter le système ?",
        required_facts=["chandy-lamport", "marker", "snapshot", "état global"],
        target_kb_id="KB-SYS-03",
        complexity_level="Complex",
    ),
    AlpacaTask(
        task_id="T04_PAXOS_SYNOD_SAFETY",
        category="Systèmes Distribués",
        name="Sûreté et Deux Phases du Consensus Paxos",
        prompt="Explique les deux phases de Paxos (Prepare/Promise et Accept/Accepted) et comment la règle du quorum majoritaire garantit l'invariant de sûreté.",
        required_facts=["paxos", "prepare", "promise", "accept", "quorum"],
        target_kb_id="KB-SYS-04",
        complexity_level="Critical",
    ),
    AlpacaTask(
        task_id="T05_CRDT_STRONG_EVENTUAL",
        category="Systèmes Distribués",
        name="CRDTs et Convergence Forte par Semi-Treillis",
        prompt="Pourquoi les CRDTs basés sur des semi-treillis avec opération de fusion commutative, associative et idempotente garantissent-ils la convergence forte éventuelle ?",
        required_facts=["crdt", "semi-lattice", "idempotente", "merge", "convergence"],
        target_kb_id="KB-SYS-05",
        complexity_level="Standard",
    ),

    # 2. MLSys & Apple Silicon Hardware (5 Tasks)
    AlpacaTask(
        task_id="T06_PAGED_ATTENTION_METAL",
        category="MLSys & Apple Silicon",
        name="Gestion Mémoire KV-Cache sous Metal MPS via PagedAttention",
        prompt="Comment l'algorithme PagedAttention optimise-t-il l'allocation du KV-Cache sous Apple Silicon Metal MPS en éliminant la fragmentation externe ?",
        required_facts=["pagedattention", "kv-cache", "metal", "mps", "fragmentation"],
        target_kb_id="KB-HW-01",
        complexity_level="Complex",
    ),
    AlpacaTask(
        task_id="T07_CONTINUOUS_BATCHING",
        category="MLSys & Apple Silicon",
        name="Continuous Batching & Ordonnancement par Itération",
        prompt="Qu'est-ce que le Continuous Batching (iteration-level scheduling) et comment réduit-il le Time-To-First-Token (TTFT) par rapport au batching statique ?",
        required_facts=["continuous batching", "ttft", "itération", "scheduling"],
        target_kb_id="KB-HW-02",
        complexity_level="Standard",
    ),
    AlpacaTask(
        task_id="T08_SPECULATIVE_DECODING_SPEEDUP",
        category="MLSys & Apple Silicon",
        name="Décodage Spéculatif Brouillon-Cible (Nano vers 7B)",
        prompt="Comment le décodage spéculatif avec un petit modèle nano (0.5B) accélère-t-il l'inférence d'un modèle 7B sans modifier la distribution de probabilité ?",
        required_facts=["spéculatif", "brouillon", "speedup", "gemma"],
        target_kb_id="KB-HW-03",
        complexity_level="Complex",
    ),
    AlpacaTask(
        task_id="T09_UNIFIED_MEMORY_STORAGE_MODE",
        category="MLSys & Apple Silicon",
        name="Zéro-Copie MTLStorageModeShared sur Mémoire Unifiée",
        prompt="Pourquoi le mode MTLStorageModeShared sous Metal MPS permet-il un transfert zéro-copie entre CPU et GPU sur l'architecture de mémoire unifiée Apple Silicon ?",
        required_facts=["mtlstoragemodeshared", "metal", "zéro-copie", "mémoire unifiée"],
        target_kb_id="KB-HW-04",
        complexity_level="Standard",
    ),
    AlpacaTask(
        task_id="T10_FLASH_ATTENTION_SIMD_TILING",
        category="MLSys & Apple Silicon",
        name="FlashAttention et Réduction de Complexité Mémoire O(N)",
        prompt="Comment FlashAttention sous Metal fusionne-t-il le softmax en tuiles SRAM via les registres SIMD pour passer d'une complexité mémoire O(N^2) à O(N) ?",
        required_facts=["flashattention", "simd", "sram", "o(n)"],
        target_kb_id="KB-HW-05",
        complexity_level="Critical",
    ),

    # 3. Formal Mathematics & Game Theory (5 Tasks)
    AlpacaTask(
        task_id="T11_BINOMIAL_CONDORCET",
        category="Mathématiques & Probabilités",
        name="Preuve Binomiale du Théorème de Condorcet",
        prompt="Un essaim de 5 agents vote avec p=0.8 de vote correct indépendant. Calcule la probabilité exacte qu'au moins 3 agents votent correctement. Donne la formule binomiale et le résultat final chiffré.",
        required_facts=["0.942", "0.8", "binomial", "3"],
        target_kb_id="KB-MATH-01",
        complexity_level="Standard",
    ),
    AlpacaTask(
        task_id="T12_MARKOV_STATIONARY",
        category="Mathématiques & Probabilités",
        name="Chaînes de Markov Ergodiques & Distribution Stationnaire",
        prompt="Énonce les conditions d'existence et d'unicité d'une distribution stationnaire pi pour une chaîne de Markov et donne l'équation matricielle caractéristique.",
        required_facts=["markov", "stationnaire", "pi * p = pi", "ergodique"],
        target_kb_id="KB-MATH-02",
        complexity_level="Complex",
    ),
    AlpacaTask(
        task_id="T13_CHERNOFF_BOUNDS",
        category="Mathématiques & Probabilités",
        name="Bornes de Chernoff pour la Convergence d'Essaims",
        prompt="Comment l'inégalité de Chernoff formalise-t-elle la borne supérieure d'erreur exponentielle pour la somme de variables de Bernoulli d'un essaim d'agents ?",
        required_facts=["chernoff", "bernoulli", "exponentielle", "borne"],
        target_kb_id="KB-MATH-03",
        complexity_level="Critical",
    ),
    AlpacaTask(
        task_id="T14_BAYESIAN_NASH_EQUILIBRIUM",
        category="Mathématiques & Probabilités",
        name="Équilibre de Nash Bayésien à Information Incomplète",
        prompt="Définis formellement l'équilibre de Nash Bayésien dans un jeu à information incomplète avec types de joueurs theta_i et croyances conditionnelles.",
        required_facts=["nash bayésien", "information incomplète", "type theta", "utilité"],
        target_kb_id="KB-MATH-04",
        complexity_level="Critical",
    ),
    AlpacaTask(
        task_id="T15_DIRICHLET_MULTINOMIAL_PRIOR",
        category="Mathématiques & Probabilités",
        name="Distribution de Dirichlet comme Prieur Conjugué",
        prompt="Pourquoi la distribution de Dirichlet est-elle le prieur conjugué naturel de la loi multinomiale pour modéliser les poids d'experts dans un essaim ?",
        required_facts=["dirichlet", "multinomiale", "conjugué", "alpha"],
        target_kb_id="KB-MATH-05",
        complexity_level="Standard",
    ),

    # 4. Software Engineering & Async Code (5 Tasks)
    AlpacaTask(
        task_id="T16_ASYNC_PYTHON_SEMAPHORE",
        category="Ingénierie Logicielle",
        name="Requêtes Asynchrones Résilientes avec Asyncio & Semaphore",
        prompt="Écris une fonction Python asynchrone complète 'async def resilient_fetch(urls, max_concurrency=3)' utilisant asyncio.Semaphore et gérant un retry exponentiel sur TimeoutError.",
        required_facts=["async def resilient_fetch", "semaphore", "retry", "timeouterror"],
        target_kb_id="KB-CODE-01",
        complexity_level="Complex",
    ),
    AlpacaTask(
        task_id="T17_TOKEN_BUCKET_RATE_LIMIT",
        category="Ingénierie Logicielle",
        name="Algorithme Token Bucket pour Rate Limiter Distribué",
        prompt="Explique le fonctionnement de l'algorithme Token Bucket pour le Rate Limiting distribué : comment sont gérés le débit de remplissage r, la capacité de burst b et le rejet HTTP 429 ?",
        required_facts=["token bucket", "rate limit", "429", "burst", "débit"],
        target_kb_id="KB-CODE-02",
        complexity_level="Standard",
    ),
    AlpacaTask(
        task_id="T18_RING_BUFFER_LOCK_FREE",
        category="Ingénierie Logicielle",
        name="RingBuffer Lock-Free & Pattern Disruptor Modulo 2^N",
        prompt="Comment implémenter un RingBuffer circulaire Lock-Free en utilisant des pointeurs atomiques et un masque binaire sequence & (capacity - 1) pour éliminer les verrous mutex ?",
        required_facts=["ringbuffer", "lock-free", "disruptor", "masque"],
        target_kb_id="KB-CODE-03",
        complexity_level="Critical",
    ),
    AlpacaTask(
        task_id="T19_CYTHON_MEMORYVIEWS_NOGIL",
        category="Ingénierie Logicielle",
        name="Cython Memoryviews et Libération du GIL (with nogil)",
        prompt="Comment utiliser les memoryviews typées en Cython avec 'with nogil:' pour paralléliser des calculs matriciels en C natif sans blocage du GIL Python ?",
        required_facts=["cython", "memoryviews", "nogil", "gil"],
        target_kb_id="KB-CODE-04",
        complexity_level="Complex",
    ),
    AlpacaTask(
        task_id="T20_OPENTELEMETRY_TRACEPARENT",
        category="Ingénierie Logicielle",
        name="Propagation de Contexte OpenTelemetry TraceContext W3C",
        prompt="Comment les en-têtes W3C traceparent (version-trace_id-parent_id-flags) permettent-ils de corréler les spans asynchrones dans une architecture microservices ?",
        required_facts=["opentelemetry", "traceparent", "trace_id", "w3c"],
        target_kb_id="KB-CODE-05",
        complexity_level="Standard",
    ),

    # 5. Epistemic & Causal Science (5 Tasks)
    AlpacaTask(
        task_id="T21_PROSECUTOR_FALLACY",
        category="Raisonnement Causal",
        name="Sophisme du Procureur & Inversion Bayésienne",
        prompt="Qu'est-ce que le sophisme du procureur et comment le théorème de Bayes distingue-t-il formellement P(Preuve | Innocent) de P(Innocent | Preuve) ?",
        required_facts=["bayes", "p(preuve", "p(innocent", "sophisme"],
        target_kb_id="KB-CAUSAL-01",
        complexity_level="Complex",
    ),
    AlpacaTask(
        task_id="T22_SIMPSON_PARADOX_DAG",
        category="Raisonnement Causal",
        name="Paradoxe de Simpson & Opérateur do(X) de Pearl",
        prompt="Comment le paradoxe de Simpson s'explique-t-il par l'existence d'une variable de confusion Z et comment l'opérateur causal do(X) de Judea Pearl résout-il cette ambiguïté ?",
        required_facts=["simpson", "pearl", "do(x)", "confusion", "confounder"],
        target_kb_id="KB-CAUSAL-02",
        complexity_level="Critical",
    ),
    AlpacaTask(
        task_id="T23_BERKSON_FALLACY_COLLIDER",
        category="Raisonnement Causal",
        name="Biais de Berkson et Conditionnement sur un Collider",
        prompt="Explique le biais de Berkson dans un DAG causal : pourquoi conditionner sur un nœud collisionneur (collider C dans X -> C <- Y) crée-t-il une fausse dépendance entre X et Y ?",
        required_facts=["berkson", "collider", "conditionnement", "dépendance"],
        target_kb_id="KB-CAUSAL-03",
        complexity_level="Critical",
    ),
    AlpacaTask(
        task_id="T24_BACKDOOR_CRITERION_PEARL",
        category="Raisonnement Causal",
        name="Critère de la Porte Dérobée (Backdoor Criterion)",
        prompt="Énonce les deux conditions formelles du critère de la porte dérobée (Backdoor Criterion) de Pearl pour identifier l'effet causal de X sur Y sans biais de confusion.",
        required_facts=["backdoor", "pearl", "do(x)", "chemin", "descendant"],
        target_kb_id="KB-CAUSAL-04",
        complexity_level="Complex",
    ),
    AlpacaTask(
        task_id="T25_PEARL_COUNTERFACTUALS_LAYER3",
        category="Raisonnement Causal",
        name="Raisonnement Contrefactuel et Modèles Structurels SCM",
        prompt="Qu'est-ce que le niveau 3 de l'échelle causale de Pearl (Counterfactuals) et comment un modèle structurel causal (SCM) permet-il d'évaluer 'Y_x(u)' ?",
        required_facts=["counterfactuals", "pearl", "scm", "layer 3"],
        target_kb_id="KB-CAUSAL-05",
        complexity_level="Standard",
    ),

    # 6. Cryptography & Security (5 Tasks)
    AlpacaTask(
        task_id="T26_MTLS_NONCE_REPLAY",
        category="Sécurité & Cryptographie",
        name="Protection Anti-Rejeu Nonce dans Handshake mTLS",
        prompt="Comment concevoir une protection anti-rejeu dans un protocole mTLS en utilisant un filtre de Bloom, une fenêtre glissante horodatée et le code ERR_NONCE_REPLAY ?",
        required_facts=["mtls", "nonce", "err_nonce_replay", "bloom", "ttl"],
        target_kb_id="KB-SEC-01",
        complexity_level="Critical",
    ),
    AlpacaTask(
        task_id="T27_ED25519_CONSTANT_TIME",
        category="Sécurité & Cryptographie",
        name="Signatures Ed25519 & Immunité aux Canaux Auxiliaires",
        prompt="Pourquoi les opérations sur la courbe Curve25519 pour les signatures Ed25519 doivent-elles être implémentées en temps constant (constant-time) ?",
        required_facts=["ed25519", "curve25519", "constant-time", "side-channel"],
        target_kb_id="KB-SEC-02",
        complexity_level="Standard",
    ),
    AlpacaTask(
        task_id="T28_SCHNORR_ZKP_FIAT_SHAMIR",
        category="Sécurité & Cryptographie",
        name="Preuve à Divulgation Nulle de Schnorr & Fiat-Shamir",
        prompt="Détaille les 3 étapes du protocole ZKP de Schnorr (Engagement, Défi Fiat-Shamir, Réponse) pour prouver la possession d'une clé privée sans la divulguer.",
        required_facts=["schnorr", "zkp", "fiat-shamir", "engagement", "défi"],
        target_kb_id="KB-SEC-03",
        complexity_level="Critical",
    ),
    AlpacaTask(
        task_id="T29_POST_QUANTUM_KYBER_MLKEM",
        category="Sécurité & Cryptographie",
        name="Chiffrement Post-Quantique ML-KEM Kyber sur Module-LWE",
        prompt="Sur quel problème mathématique repose l'algorithme post-quantique ML-KEM (Kyber) et comment assure-t-il la sécurité IND-CCA2 contre les attaques quantiques ?",
        required_facts=["kyber", "ml-kem", "module-lwe", "post-quantique", "nist"],
        target_kb_id="KB-SEC-04",
        complexity_level="Complex",
    ),
    AlpacaTask(
        task_id="T30_HMAC_COMPARE_DIGEST_TIMING",
        category="Sécurité & Cryptographie",
        name="Vérification HMAC à Temps Constant via compare_digest",
        prompt="Pourquoi la vérification d'un HMAC avec '==' en Python est-elle vulnérable aux Timing Attacks et comment 'hmac.compare_digest' prévient-il cette fuite ?",
        required_facts=["hmac", "compare_digest", "timing", "temps constant"],
        target_kb_id="KB-SEC-05",
        complexity_level="Standard",
    ),

    # 7. Economic Policy & Frugal LLM Inference (5 Tasks)
    AlpacaTask(
        task_id="T31_FRUGAL_GPT_CASCADE",
        category="Économie d'Inférence",
        name="Cascade FrugalGPT & Entropie de Décision",
        prompt="Comment concevoir une cascade FrugalGPT pour un cluster local contraint à 8GB de RAM, combinant modèles nano et grand modèle selon l'entropie de désaccord ?",
        required_facts=["frugal", "cascade", "entropie", "8gb"],
        target_kb_id="KB-POLICY-01",
        complexity_level="Standard",
    ),
    AlpacaTask(
        task_id="T32_SHAPLEY_VALUES_SWARM",
        category="Économie d'Inférence",
        name="Attribution de Contribution Marginale par Valeurs de Shapley",
        prompt="Comment les valeurs de Shapley de la théorie des jeux permettent-elles de mesurer équitablement la contribution marginale de chaque agent dans un essaim MoA ?",
        required_facts=["shapley", "théorie des jeux", "contribution marginale", "axiomes"],
        target_kb_id="KB-POLICY-02",
        complexity_level="Critical",
    ),
    AlpacaTask(
        task_id="T33_THOMPSON_SAMPLING_ROUTING",
        category="Économie d'Inférence",
        name="Routage de Modèles par Bandit Contextuel Thompson Sampling",
        prompt="Comment l'échantillonnage de Thompson (Thompson Sampling) avec distribution Beta permet-il d'arbitrer dynamiquement entre exploration et exploitation dans le routage d'agents LLM ?",
        required_facts=["thompson sampling", "beta", "exploration", "exploitation"],
        target_kb_id="KB-POLICY-03",
        complexity_level="Complex",
    ),
    AlpacaTask(
        task_id="T34_AMDAHL_PARALLELISM_BOUND",
        category="Économie d'Inférence",
        name="Loi d'Amdahl et Borne Supérieure du Parallélisme MoA",
        prompt="Comment la loi d'Amdahl S(N) = 1 / (s + p/N) démontre-t-elle que le speedup d'une architecture Mixture-of-Agents est fondamentalement plafonné par la durée de sa synthèse séquentielle finale ?",
        required_facts=["amdahl", "speedup", "séquentielle", "parallélisme"],
        target_kb_id="KB-POLICY-04",
        complexity_level="Standard",
    ),
    AlpacaTask(
        task_id="T35_PARETO_FRONTIER_ALLOCATION",
        category="Économie d'Inférence",
        name="Front de Pareto Multi-Objectifs (Qualité, Latence, VRAM)",
        prompt="Comment modéliser le front de Pareto tridimensionnel (Qualité Q, Latence L, Mémoire M) pour un cluster local et identifier la distance minimale au point d'utopie ?",
        required_facts=["pareto", "non-dominé", "multi-objectifs", "utopie"],
        target_kb_id="KB-POLICY-05",
        complexity_level="Complex",
    ),
    AlpacaTask(
        task_id="T36_MOA_ARCHITECTURE_DESIGN",
        category="Ingénierie des Systèmes MoA",
        name="Conception d'une Architecture Mixture-of-Agents Optimale",
        prompt="Comment concevoir et construire une architecture Mixture-of-Agents (MoA) locale hétérogène de nouvelle génération qui surpasse les architectures existantes en combinant consensus pondéré par crédibilité, décodage spéculatif et boucle de complétude ?",
        required_facts=["hétérogénéité", "nitzan-paroush", "décodage spéculatif", "complétude", "co-défaillance"],
        target_kb_id="KB-POLICY-06",
        complexity_level="Critical",
    ),
]
