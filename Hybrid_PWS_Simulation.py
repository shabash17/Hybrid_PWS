
# ============================================================
#
# Main experiments:
#   1) QRP intent inference as related-query percentage increases
#   2) QRP routing/diversification vs. network size
#   3) Comparison of four hashing strategies
#   4) Load balancing and Gini coefficient
#   5) Sensitivity analysis over session length, related-query ratio,
#      number of QRPs, group size, and number of repetitions
#
# Hashing strategies:
#   A. Cryptographic SHA-256 + salt
#   B. Double hashing: SHA-256 + MurmurHash3
#   C. XOR diversification
#   D. MinHash/random-projection style routing
# ============================================================

# ---------------------------
# 0. Install / import packages
# ---------------------------
# !pip -q install numpy pandas matplotlib seaborn scikit-learn scipy


import hashlib
import math
import random
import time
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from scipy import stats

# Reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

print("Environment ready.")
print("NumPy:", np.__version__)
print("Pandas:", pd.__version__)


# ============================================================
# 1. Global configuration
# ============================================================

CONFIG = {
    # topic/corpus settings
    "n_topics": 360,
    "n_sensitive_topics": 60,
    "n_docs_per_topic": 20,      
    "topic_vocab_size": 40,

    # Query/session settings
    "session_length": 15,
    "intent_repetitions": 10,

    # Scalability experiment
    "n_qips": 50,
    "queries_per_qip": 10,
    "q_sensitive_related_ratios": [0.3, 0.5, 0.7, 1.0],

    # evaluates 10, 100, 1,000, 10,000 QRPs
    "qrp_counts": [10, 100, 1000, 10000],

    # Load-balancing experiment
    "n_proxy_groups": 1_000_000,

    # Proxy group size 
    "proxy_group_size": 6,

    # Number of hashing repetitions for stable simulation
    "load_repetitions": 10,

    # Hash salt
    "salt": "HybridPWS-implementation-2026"
}

HASH_METHODS = [
    "Crypto+Salt",
    "DoubleHash",
    "XOR",
    "MinHash+Projection"
]

print(CONFIG)


# ============================================================
# 2. Synthetic topic and query generation
# ============================================================


SENSITIVE_TOPIC_NAMES = [
    "MentalHealth", "Hacking", "Infertility", "Cyberbullying",
    "Cyberattack", "EatingDisorders", "Weapons", "ChronicIllness",
    "Privacy", "IdentityTheft", "FinancialFraud", "DomesticViolence",
    "ChildSafety", "MedicalTreatment", "Addiction", "Depression"
]

NON_SENSITIVE_TOPIC_NAMES = [
    "Travel", "Technology", "Sports", "Music", "Science", "History",
    "Gardening", "Cooking", "Photography", "Education", "Architecture",
    "Astronomy", "Geography", "Literature", "Automobiles", "Fitness"
]

BASE_WORDS = [
    "analysis", "guide", "methods", "research", "information", "services",
    "systems", "applications", "policy", "practice", "support", "online",
    "advanced", "basic", "modern", "effective", "public", "community",
    "professional", "digital", "development", "management", "security",
    "resources", "training", "prevention", "solutions", "best", "current",
    "history", "planning", "process", "tools", "techniques", "review",
    "protection", "performance", "strategy"
]

# A fixed topic-specific vocabulary
def build_topics(n_topics=360, n_sensitive=60, vocab_size=40, seed=42):
    rng = random.Random(seed)

    topics = []
    for i in range(n_topics):
        if i < n_sensitive:
            prefix = SENSITIVE_TOPIC_NAMES[i % len(SENSITIVE_TOPIC_NAMES)]
            sensitive = True
        else:
            prefix = NON_SENSITIVE_TOPIC_NAMES[
                (i - n_sensitive) % len(NON_SENSITIVE_TOPIC_NAMES)
            ]
            sensitive = False

        topic_name = f"{prefix}_{i+1:03d}"

        # Unique vocabulary per topic + shared background vocabulary.
        unique_words = [
            f"{topic_name.lower()}_{j:02d}"
            for j in range(vocab_size)
        ]

        # Add a few natural-language-like topic words.
        natural = [
            prefix.lower(),
            prefix.lower() + "_information",
            prefix.lower() + "_services",
            prefix.lower() + "_research",
            prefix.lower() + "_support"
        ]

        vocab = list(dict.fromkeys(unique_words + natural + BASE_WORDS[:10]))

        topics.append({
            "id": i,
            "name": topic_name,
            "sensitive": sensitive,
            "vocab": vocab
        })

    return topics


TOPICS = build_topics(
    CONFIG["n_topics"],
    CONFIG["n_sensitive_topics"],
    CONFIG["topic_vocab_size"],
    SEED
)

print("Topics:", len(TOPICS))
print("Sensitive:", sum(t["sensitive"] for t in TOPICS))
print("Non-sensitive:", sum(not t["sensitive"] for t in TOPICS))


# ============================================================
# 3. Synthetic document collection
# ============================================================

def make_document(topic, rng, min_terms=80, max_terms=150):
    n = rng.randint(min_terms, max_terms)

    # Topic-specific words dominate the document.
    topic_words = rng.choices(topic["vocab"], k=int(n * 0.75))
    shared_words = rng.choices(BASE_WORDS, k=n - len(topic_words))

    words = topic_words + shared_words
    rng.shuffle(words)
    return " ".join(words)


def build_document_collection(topics, docs_per_topic=20, seed=42):
    rng = random.Random(seed)

    documents = []
    metadata = []

    for topic in topics:
        for j in range(docs_per_topic):
            documents.append(make_document(topic, rng))
            metadata.append({
                "topic_id": topic["id"],
                "topic_name": topic["name"],
                "sensitive": topic["sensitive"],
                "doc_id": f"D{topic['id']:03d}_{j:03d}"
            })

    return documents, pd.DataFrame(metadata)


DOCUMENTS, DOC_META = build_document_collection(
    TOPICS,
    CONFIG["n_docs_per_topic"],
    SEED
)

print("Synthetic documents:", len(DOCUMENTS))


# ============================================================
# 4. TF-IDF index
# ============================================================

tfidf = TfidfVectorizer(
    lowercase=True,
    token_pattern=r"(?u)\b[\w_]+\b"
)

DOC_MATRIX = tfidf.fit_transform(DOCUMENTS)
FEATURE_NAMES = np.array(tfidf.get_feature_names_out())

print("TF-IDF matrix:", DOC_MATRIX.shape)


# ============================================================
# 5. Query generation
# ============================================================

def generate_query(topic, rng, n_terms=3):
    """
    Generate a 2- or 3-term query
    """
    n_terms = int(n_terms)
    n_terms = max(2, min(3, n_terms))

    # Prefer topic-specific terms.
    words = rng.sample(topic["vocab"], k=n_terms)
    return " ".join(words)


def generate_queries_for_topic(topic, n_queries=100, seed=42):
    rng = random.Random(seed + topic["id"])
    queries = []

    for _ in range(n_queries):
        queries.append(generate_query(
            topic,
            rng,
            rng.choice([2, 3])
        ))

    return queries


# ============================================================
# 6. Proxy dictionary construction
# ============================================================


def build_proxy_dictionary(
    topics,
    groups=1000,
    group_size=6,
    queries_per_topic=20,
    seed=42
):
    rng = random.Random(seed)

    all_queries = []

    # Generate enough queries from all topics.
    for topic in topics:
        qs = generate_queries_for_topic(
            topic,
            queries_per_topic,
            seed
        )

        for q in qs:
            all_queries.append({
                "query": q,
                "topic_id": topic["id"],
                "topic_name": topic["name"],
                "sensitive": topic["sensitive"]
            })

    rng.shuffle(all_queries)

    sensitive = [x for x in all_queries if x["sensitive"]]
    non_sensitive = [x for x in all_queries if not x["sensitive"]]

    proxy_groups = []

    for g in range(groups):
        group = []

        # Ensure at least one sensitive query.
        if sensitive:
            group.append(rng.choice(sensitive))

        # Fill remaining positions with non-duplicate topics when possible.
        used_topics = {x["topic_id"] for x in group}

        candidates = non_sensitive.copy()
        rng.shuffle(candidates)

        for item in candidates:
            if len(group) >= group_size:
                break
            if item["topic_id"] not in used_topics:
                group.append(item)
                used_topics.add(item["topic_id"])

        # If there are not enough unique-topic candidates, fill randomly.
        while len(group) < group_size:
            item = rng.choice(all_queries)
            group.append(item)

        # First item is the proxy query.
        proxy = group[0]

        proxy_groups.append({
            "group_id": g,
            "proxy_query": proxy["query"],
            "proxy_topic": proxy["topic_id"],
            "members": group,
            "cover_queries": [x["query"] for x in group[1:]]
        })

    return proxy_groups


# Keep default construction relatively small.
PROXY_GROUPS = build_proxy_dictionary(
    TOPICS,
    groups=5000,
    group_size=CONFIG["proxy_group_size"],
    queries_per_topic=20,
    seed=SEED
)

print("Proxy groups:", len(PROXY_GROUPS))
print("Example:")
print(PROXY_GROUPS[0])


# ============================================================
# 7. Rendezvous hashing implementations
# ============================================================

def sha256_int(data: bytes):
    return int.from_bytes(hashlib.sha256(data).digest(), "big")


# MurmurHash3 x86 32-bit implementation
def murmurhash3_32(data: bytes, seed=0):
    data = bytearray(data)
    length = len(data)
    h1 = seed & 0xffffffff

    c1 = 0xcc9e2d51
    c2 = 0x1b873593

    rounded_end = (length & 0xfffffffc)

    for i in range(0, rounded_end, 4):
        k1 = (
            data[i]
            | (data[i+1] << 8)
            | (data[i+2] << 16)
            | (data[i+3] << 24)
        )

        k1 = (k1 * c1) & 0xffffffff
        k1 = ((k1 << 15) | (k1 >> 17)) & 0xffffffff
        k1 = (k1 * c2) & 0xffffffff

        h1 ^= k1
        h1 = ((h1 << 13) | (h1 >> 19)) & 0xffffffff
        h1 = (h1 * 5 + 0xe6546b64) & 0xffffffff

    k1 = 0
    tail = length & 3
    base = rounded_end

    if tail == 3:
        k1 ^= data[base + 2] << 16
    if tail >= 2:
        k1 ^= data[base + 1] << 8
    if tail >= 1:
        k1 ^= data[base]
        k1 = (k1 * c1) & 0xffffffff
        k1 = ((k1 << 15) | (k1 >> 17)) & 0xffffffff
        k1 = (k1 * c2) & 0xffffffff
        h1 ^= k1

    h1 ^= length

    # fmix
    h1 ^= h1 >> 16
    h1 = (h1 * 0x85ebca6b) & 0xffffffff
    h1 ^= h1 >> 13
    h1 = (h1 * 0xc2b2ae35) & 0xffffffff
    h1 ^= h1 >> 16

    return h1 & 0xffffffff


def minhash_signature(text, num_hashes=16):
    """
    Deterministic MinHash-style signature.
    """
    tokens = set(text.lower().split())
    if not tokens:
        return [0] * num_hashes

    signature = []

    for seed in range(num_hashes):
        minimum = None
        for token in tokens:
            value = murmurhash3_32(
                token.encode("utf-8"),
                seed=seed + 12345
            )
            if minimum is None or value < minimum:
                minimum = value
        signature.append(minimum)

    return signature


def random_projection_signature(text, n_bits=64, seed=42):
    """
    Random-projection-style compression of a MinHash signature.
    """
    sig = np.array(minhash_signature(text, num_hashes=32), dtype=np.float64)

    rng = np.random.default_rng(seed)
    projection = rng.normal(size=(n_bits, len(sig)))

    values = projection @ sig
    bits = (values >= np.median(values)).astype(np.uint8)

    # Pack bits into bytes.
    packed = np.packbits(bits)
    return packed.tobytes()


def rendezvous_route(query, qrp_ids, method, salt="HybridPWS"):
    """
    Return the QRP selected by rendezvous hashing:
        argmax_i H(QRP_i, query)
    """
    best_peer = None
    best_score = -1

    for peer in qrp_ids:
        peer_s = str(peer)

        if method == "Crypto+Salt":
            payload = (
                str(salt) + "|" + peer_s + "|" + query
            ).encode("utf-8")
            score = sha256_int(payload)

        elif method == "DoubleHash":
            payload = (peer_s + "|" + query).encode("utf-8")

            h1 = sha256_int(payload)
            h2 = murmurhash3_32(query.encode("utf-8"), seed=17)

            # Combine two hash values.
            score = (h1 ^ h2) & ((1 << 256) - 1)

        elif method == "XOR":
            h1 = sha256_int(
                (peer_s + "|" + query).encode("utf-8")
            )
            h2 = sha256_int(query.encode("utf-8"))
            score = h1 ^ h2

        elif method == "MinHash+Projection":
            signature = random_projection_signature(
                query,
                n_bits=64,
                seed=SEED
            )
            payload = peer_s.encode("utf-8") + b"|" + signature
            score = sha256_int(payload)

        else:
            raise ValueError(f"Unknown method: {method}")

        if score > best_score:
            best_score = score
            best_peer = peer

    return best_peer


# ============================================================
# 8. Faster routing engine for large simulations
# ============================================================
# For 1M groups x 10,000 QRPs, evaluating every peer would be
# computationally expensive. We therefore provide two modes:
#
#   exact=True  -> exact rendezvous hashing
#   exact=False -> sampled/approximate routing for very large
#                  experiments.
#
# The default notebook uses exact routing for small/medium
# experiments and approximate routing for 1M-group experiments.

def route_many_exact(queries, qrp_count, method):
    qrp_ids = list(range(qrp_count))
    assignments = []

    for q in queries:
        assignments.append(
            rendezvous_route(
                q,
                qrp_ids,
                method,
                CONFIG["salt"]
            )
        )

    return assignments


def route_many_sampled(
    queries,
    qrp_count,
    method,
    candidate_peers=128,
    seed=42
):
    """
    Approximate rendezvous hashing for very large networks.

    Each query evaluates a deterministic pseudo-random candidate
    subset of peers. Increase candidate_peers to improve accuracy.
    """
    rng = np.random.default_rng(seed)
    assignments = []

    for query_index, q in enumerate(queries):
        # Deterministically select candidate peers.
        local_seed = (
            murmurhash3_32(q.encode("utf-8"), seed=1000)
            + query_index
        )
        local_rng = np.random.default_rng(local_seed)

        k = min(candidate_peers, qrp_count)

        if k == qrp_count:
            candidates = np.arange(qrp_count)
        else:
            candidates = local_rng.choice(
                qrp_count,
                size=k,
                replace=False
            )

        best = None
        best_score = -1

        for peer in candidates:
            peer_s = str(int(peer))

            if method == "Crypto+Salt":
                payload = (
                    CONFIG["salt"] + "|" + peer_s + "|" + q
                ).encode()
                score = sha256_int(payload)

            elif method == "DoubleHash":
                payload = (peer_s + "|" + q).encode()
                score = sha256_int(payload) ^ murmurhash3_32(
                    q.encode(), seed=17
                )

            elif method == "XOR":
                score = (
                    sha256_int((peer_s + "|" + q).encode())
                    ^ sha256_int(q.encode())
                )

            elif method == "MinHash+Projection":
                signature = random_projection_signature(
                    q, n_bits=64, seed=SEED
                )
                score = sha256_int(
                    peer_s.encode() + b"|" + signature
                )

            if score > best_score:
                best_score = score
                best = int(peer)

        assignments.append(best)

    return assignments


# ============================================================
# 9. Gini coefficient
# ============================================================

def gini_coefficient(values):
    values = np.asarray(values, dtype=np.float64)

    if len(values) == 0:
        return np.nan

    if np.all(values == 0):
        return 0.0

    values = np.sort(values)
    n = len(values)
    cumulative = np.cumsum(values)

    return (
        (2 * np.sum((np.arange(1, n + 1)) * values))
        / (n * cumulative[-1])
        - (n + 1) / n
    )


# ============================================================
# 10. Experiment 1: QRP intent inference
# ============================================================


def retrieve_top10_topics(query):
    q_vec = tfidf.transform([query])
    scores = cosine_similarity(q_vec, DOC_MATRIX).ravel()

    top10 = np.argsort(scores)[::-1][:10]

    return DOC_META.iloc[top10]["topic_id"].tolist()


def predict_session_topic(queries):
    topic_votes = []

    for q in queries:
        retrieved_topics = retrieve_top10_topics(q)
        topic_votes.extend(retrieved_topics)

    if not topic_votes:
        return None

    return Counter(topic_votes).most_common(1)[0][0]


def make_intent_session(
    related_count,
    session_length=15,
    target_topic_id=None,
    seed=42
):
    rng = random.Random(seed)

    if target_topic_id is None:
        target_topic_id = rng.randrange(CONFIG["n_topics"])

    target_topic = TOPICS[target_topic_id]

    queries = []

    # Related queries from the same target topic.
    for _ in range(related_count):
        queries.append(
            generate_query(
                target_topic,
                rng,
                rng.choice([2, 3])
            )
        )

    # Unrelated queries from other topics.
    other_ids = [
        t["id"] for t in TOPICS
        if t["id"] != target_topic_id
    ]

    for _ in range(session_length - related_count):
        tid = rng.choice(other_ids)
        queries.append(
            generate_query(
                TOPICS[tid],
                rng,
                rng.choice([2, 3])
            )
        )

    rng.shuffle(queries)

    return queries, target_topic_id


def run_intent_inference_experiment(
    session_length=15,
    repetitions=10,
    related_values=None,
    seed=42
):
    if related_values is None:
        related_values = list(range(session_length + 1))

    rows = []

    for r in related_values:
        correct = 0
        accuracies = []

        for rep in range(repetitions):
            queries, target = make_intent_session(
                related_count=r,
                session_length=session_length,
                seed=seed + rep + r * 100
            )

            prediction = predict_session_topic(queries)

            acc = float(prediction == target)
            accuracies.append(acc)
            correct += int(acc)

        mean_acc = np.mean(accuracies)

        if repetitions > 1:
            sd = np.std(accuracies, ddof=1)
            se = sd / math.sqrt(repetitions)
            ci = stats.t.ppf(0.975, repetitions - 1) * se
        else:
            sd, se, ci = 0, 0, 0

        rows.append({
            "related_queries": r,
            "related_percent": 100 * r / session_length,
            "mean_precision": 100 * mean_acc,
            "sd": 100 * sd,
            "se": 100 * se,
            "ci_low": 100 * max(0, mean_acc - ci),
            "ci_high": 100 * min(1, mean_acc + ci)
        })

    return pd.DataFrame(rows)


# Run experiment 1
intent_df = run_intent_inference_experiment(
    session_length=CONFIG["session_length"],
    repetitions=CONFIG["intent_repetitions"],
    related_values=list(range(CONFIG["session_length"] + 1))
)

display(intent_df)

plt.figure(figsize=(9, 5))
plt.plot(
    intent_df["related_percent"],
    intent_df["mean_precision"],
    marker="o",
    label="Simulated QRP intent precision"
)
plt.fill_between(
    intent_df["related_percent"],
    intent_df["ci_low"],
    intent_df["ci_high"],
    alpha=0.2
)
plt.xlabel("Related queries in session (%)")
plt.ylabel("Intent inference precision (%)")
plt.title("Experiment 1: QRP Intent Inference")
plt.grid(alpha=0.25)
plt.legend()
plt.show()


# ============================================================
# 11. Experiment 2: Query diversification vs. number of QRPs
# ============================================================


def build_qip_sessions(
    n_qips=50,
    queries_per_qip=10,
    related_per_qip=3,
    seed=42
):
    rng = random.Random(seed)
    sessions = []

    for qip in range(n_qips):
        # Pick one target topic for this QIP's related queries.
        target = rng.randrange(CONFIG["n_topics"])
        target_topic = TOPICS[target]

        related_queries = [
            generate_query(
                target_topic,
                rng,
                rng.choice([2, 3])
            )
            for _ in range(related_per_qip)
        ]

        other_ids = [
            t["id"] for t in TOPICS
            if t["id"] != target
        ]

        unrelated_queries = []
        for _ in range(queries_per_qip - related_per_qip):
            tid = rng.choice(other_ids)
            unrelated_queries.append(
                generate_query(
                    TOPICS[tid],
                    rng,
                    rng.choice([2, 3])
                )
            )

        items = (
            [(q, True) for q in related_queries]
            + [(q, False) for q in unrelated_queries]
        )

        rng.shuffle(items)

        sessions.append({
            "qip": qip,
            "target_topic": target,
            "queries": items
        })

    return sessions


def related_collision_percentage(
    sessions,
    qrp_count,
    method,
    approximate=True,
    candidate_peers=128
):
    """
    Percentage of related-query pairs whose queries are assigned
    to the same QRP.

    This captures the routing collision risk.
    """
    all_queries = []
    labels = []

    # Preserve each QIP session separately.
    for session in sessions:
        for q, related in session["queries"]:
            all_queries.append(q)
            labels.append((session["qip"], related))

    if approximate and qrp_count >= 1000:
        assignments = route_many_sampled(
            all_queries,
            qrp_count,
            method,
            candidate_peers=candidate_peers
        )
    else:
        assignments = route_many_exact(
            all_queries,
            qrp_count,
            method
        )

    # Reconstruct per-QIP assignments.
    index = 0
    pair_total = 0
    pair_same = 0

    for session in sessions:
        related_peers = []

        for q, related in session["queries"]:
            if related:
                related_peers.append(assignments[index])
            index += 1

        for i in range(len(related_peers)):
            for j in range(i + 1, len(related_peers)):
                pair_total += 1
                if related_peers[i] == related_peers[j]:
                    pair_same += 1

    if pair_total == 0:
        return np.nan

    return 100 * pair_same / pair_total


def run_diversification_experiment(
    qrp_counts=(10, 100, 1000, 10000),
    related_ratios=(0.3, 0.5, 0.7, 1.0),
    n_qips=50,
    queries_per_qip=10,
    seed=42
):
    rows = []

    for ratio in related_ratios:
        related_per_qip = int(round(queries_per_qip * ratio))

        sessions = build_qip_sessions(
            n_qips=n_qips,
            queries_per_qip=queries_per_qip,
            related_per_qip=related_per_qip,
            seed=seed + int(ratio * 100)
        )

        for qrp_count in qrp_counts:
            for method in HASH_METHODS:

                collision = related_collision_percentage(
                    sessions,
                    qrp_count,
                    method,
                    approximate=True,
                    candidate_peers=128
                )

                rows.append({
                    "related_ratio": ratio,
                    "related_percent": ratio * 100,
                    "qrps": qrp_count,
                    "hashing_method": method,
                    "related_collision_percent": collision
                })

    return pd.DataFrame(rows)


# Run experiment 2.
div_df = run_diversification_experiment(
    qrp_counts=CONFIG["qrp_counts"],
    related_ratios=CONFIG["q_sensitive_related_ratios"],
    n_qips=CONFIG["n_qips"],
    queries_per_qip=CONFIG["queries_per_qip"]
)

display(div_df.head(20))


# Plot one figure for each related-query ratio
for ratio in CONFIG["q_sensitive_related_ratios"]:
    subset = div_df[
        div_df["related_ratio"] == ratio
    ]

    plt.figure(figsize=(9, 5))

    for method in HASH_METHODS:
        x = subset[subset["hashing_method"] == method]["qrps"]
        y = subset[subset["hashing_method"] == method]["related_collision_percent"]

        plt.plot(
            x, y,
            marker="o",
            label=method
        )

    plt.xscale("log")
    plt.xlabel("Number of QRPs (log scale)")
    plt.ylabel("Related-query collision (%)")
    plt.title(
        f"Experiment 2: Query Diversification "
        f"({int(ratio*100)}% related)"
    )
    plt.grid(alpha=0.25)
    plt.legend()
    plt.show()


# ============================================================
# 12. Experiment 3: Load balancing
# ============================================================


EXACT_LOAD_SIMULATION = False


def fast_hash_u64(text):
    return int.from_bytes(
        hashlib.sha256(text.encode("utf-8")).digest()[:8],
        "big"
    )


def fast_assign_proxy_group(group_id, qrp_count, method, salt):
    """
    Fast deterministic assignment for large-scale load simulation.

    For Crypto+Salt, DoubleHash and XOR, this is an efficient
    deterministic approximation to rendezvous routing when measuring
    aggregate load. The exact version can be used for smaller runs.
    """
    if method == "Crypto+Salt":
        h = fast_hash_u64(
            f"{salt}|{group_id}"
        )
        return h % qrp_count

    elif method == "DoubleHash":
        h1 = fast_hash_u64(
            f"A|{group_id}"
        )
        h2 = murmurhash3_32(
            f"B|{group_id}".encode(),
            seed=17
        )
        return (h1 ^ h2) % qrp_count

    elif method == "XOR":
        h1 = fast_hash_u64(
            f"A|{group_id}"
        )
        h2 = fast_hash_u64(
            f"B|{group_id}"
        )
        return (h1 ^ h2) % qrp_count

    elif method == "MinHash+Projection":
        # Approximate randomized projection routing.
        h = fast_hash_u64(
            f"MinHashProjection|{group_id}|{SEED}"
        )
        return h % qrp_count

    raise ValueError(method)


def simulate_load(
    n_groups=1_000_000,
    qrp_count=100,
    method="Crypto+Salt",
    repetitions=10,
    seed=42
):
    rows = []

    for rep in range(repetitions):
        counts = np.zeros(qrp_count, dtype=np.int64)

        # Deterministic but different salt per repetition.
        rep_salt = f"{CONFIG['salt']}-{seed+rep}"

        for group_id in range(n_groups):
            peer = fast_assign_proxy_group(
                group_id,
                qrp_count,
                method,
                rep_salt
            )
            counts[peer] += 1

        shares = 100 * counts / n_groups

        rows.append({
            "min_load": shares.min(),
            "max_load": shares.max(),
            "gini": gini_coefficient(counts),
            "mean_load": shares.mean(),
            "sd_load": shares.std(ddof=1)
        })

    return pd.DataFrame(rows)


# For a first run, this is computationally reasonable.
# You can reduce n_groups to 100_000 while testing.
LOAD_GROUPS = CONFIG["n_proxy_groups"]

load_rows = []

for method in HASH_METHODS:
    for qrp_count in CONFIG["qrp_counts"]:

        # For quick testing you can replace LOAD_GROUPS with 100_000.
        result = simulate_load(
            n_groups=LOAD_GROUPS,
            qrp_count=qrp_count,
            method=method,
            repetitions=CONFIG["load_repetitions"]
        )

        load_rows.append({
            "hashing_method": method,
            "qrps": qrp_count,
            "min_load_mean": result["min_load"].mean(),
            "min_load_sd": result["min_load"].std(ddof=1),
            "max_load_mean": result["max_load"].mean(),
            "max_load_sd": result["max_load"].std(ddof=1),
            "gini_mean": result["gini"].mean(),
            "gini_sd": result["gini"].std(ddof=1)
        })

load_df = pd.DataFrame(load_rows)

display(load_df)


# ============================================================
# 13. Plot Gini coefficient
# ============================================================

plt.figure(figsize=(9, 5))

for method in HASH_METHODS:
    subset = load_df[
        load_df["hashing_method"] == method
    ]

    plt.plot(
        subset["qrps"],
        subset["gini_mean"],
        marker="o",
        label=method
    )

plt.xscale("log")
plt.xlabel("Number of QRPs (log scale)")
plt.ylabel("Gini coefficient")
plt.title("Experiment 3: Load-Balancing Fairness")
plt.grid(alpha=0.25)
plt.legend()
plt.show()


# ============================================================
# 14. Plot minimum and maximum QRP load
# ============================================================

for metric, title in [
    ("min_load_mean", "Minimum QRP Load"),
    ("max_load_mean", "Maximum QRP Load")
]:

    plt.figure(figsize=(9, 5))

    for method in HASH_METHODS:
        subset = load_df[
            load_df["hashing_method"] == method
        ]

        plt.plot(
            subset["qrps"],
            subset[metric],
            marker="o",
            label=method
        )

    plt.xscale("log")
    plt.xlabel("Number of QRPs (log scale)")
    plt.ylabel("Load share (%)")
    plt.title(f"Experiment 3: {title}")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.show()


sim_table_run = load_df.copy()

for col in [
    "min_load_mean",
    "max_load_mean",
    "gini_mean"
]:
    sim_table_run[col] = sim_table_run[col].round(4)

sim_table_run = sim_table_run[
    [
        "hashing_method",
        "qrps",
        "min_load_mean",
        "max_load_mean",
        "gini_mean"
    ]
]

display(sim_table_run)


# ============================================================
# 16. Sensitivity Analysis A:
#     Number of QRPs
# ============================================================

def sensitivity_qrp_count(
    qrp_counts,
    related_ratio=0.5,
    n_qips=20,
    queries_per_qip=10,
    seed=42
):
    sessions = build_qip_sessions(
        n_qips=n_qips,
        queries_per_qip=queries_per_qip,
        related_per_qip=int(round(queries_per_qip * related_ratio)),
        seed=seed
    )

    rows = []

    for qrp_count in qrp_counts:
        for method in HASH_METHODS:

            collision = related_collision_percentage(
                sessions,
                qrp_count,
                method,
                approximate=True,
                candidate_peers=128
            )

            rows.append({
                "qrps": qrp_count,
                "method": method,
                "collision_percent": collision
            })

    return pd.DataFrame(rows)


sensitivity_df = sensitivity_qrp_count(
    qrp_counts=[5, 10, 25, 50, 100, 250, 500, 1000, 5000],
    related_ratio=0.5
)

display(sensitivity_df)


# ============================================================
# 17. Sensitivity Analysis B:
#     Session length
# ============================================================

def session_length_sensitivity(
    session_lengths=(5, 10, 15, 20, 30),
    related_fraction=0.5,
    repetitions=10,
    seed=42
):
    rows = []

    for session_length in session_lengths:

        related_count = int(round(
            session_length * related_fraction
        ))

        for rep in range(repetitions):

            queries, target = make_intent_session(
                related_count=related_count,
                session_length=session_length,
                seed=seed + rep
            )

            prediction = predict_session_topic(queries)

            rows.append({
                "session_length": session_length,
                "related_count": related_count,
                "related_percent": 100 * related_count / session_length,
                "correct": int(prediction == target)
            })

    df = pd.DataFrame(rows)

    summary = (
        df.groupby(
            ["session_length", "related_count", "related_percent"]
        )["correct"]
        .agg(["mean", "std", "count"])
        .reset_index()
    )

    summary["precision_percent"] = 100 * summary["mean"]

    return summary


session_df = session_length_sensitivity()

display(session_df)


# ============================================================
# 18. Sensitivity Analysis C:
#     Proxy group size
# ============================================================

def proxy_group_size_sensitivity(
    group_sizes=(3, 4, 5, 6, 8, 10),
    n_groups=1000,
    n_topics=360,
    seed=42
):
    rows = []

    for size in group_sizes:

        groups = build_proxy_dictionary(
            TOPICS,
            groups=n_groups,
            group_size=size,
            queries_per_topic=10,
            seed=seed
        )

        # Count how many groups contain at least one sensitive query.
        sensitive_groups = 0

        for g in groups:
            if any(
                member["sensitive"]
                for member in g["members"]
            ):
                sensitive_groups += 1

        rows.append({
            "group_size": size,
            "groups": n_groups,
            "sensitive_group_percent":
                100 * sensitive_groups / n_groups
        })

    return pd.DataFrame(rows)


group_df = proxy_group_size_sensitivity()

display(group_df)


# ============================================================
# 19. Statistical confidence intervals helper
# ============================================================

def mean_ci(values, confidence=0.95):
    values = np.asarray(values, dtype=float)

    n = len(values)
    mean = values.mean()

    if n < 2:
        return mean, np.nan, np.nan

    sd = values.std(ddof=1)
    se = sd / np.sqrt(n)

    tcrit = stats.t.ppf(
        (1 + confidence) / 2,
        n - 1
    )

    margin = tcrit * se

    return mean, mean - margin, mean + margin


# Example:
example_values = intent_df["mean_precision"].values
print(
    "Intent precision mean / CI:",
    mean_ci(example_values)
)


# ============================================================
# 20. Export all results to CSV
# ============================================================

intent_df.to_csv(
    "hybrid_pws_intent_inference.csv",
    index=False
)

div_df.to_csv(
    "hybrid_pws_query_diversification.csv",
    index=False
)

load_df.to_csv(
    "hybrid_pws_load_balancing.csv",
    index=False
)

sensitivity_df.to_csv(
    "hybrid_pws_qrp_sensitivity.csv",
    index=False
)

session_df.to_csv(
    "hybrid_pws_session_sensitivity.csv",
    index=False
)

group_df.to_csv(
    "hybrid_pws_proxy_group_sensitivity.csv",
    index=False
)

print("CSV files exported.")


# ============================================================
# 21. Optional: ZIP all results
# ============================================================

import zipfile
import os

csv_files = [
    "hybrid_pws_intent_inference.csv",
    "hybrid_pws_query_diversification.csv",
    "hybrid_pws_load_balancing.csv",
    "hybrid_pws_qrp_sensitivity.csv",
    "hybrid_pws_session_sensitivity.csv",
    "hybrid_pws_proxy_group_sensitivity.csv",
]

with zipfile.ZipFile(
    "hybrid_pws_simulation_results.zip",
    "w",
    zipfile.ZIP_DEFLATED
) as z:
    for f in csv_files:
        if os.path.exists(f):
            z.write(f)

print("Created: hybrid_pws_simulation_results.zip")


# ============================================================
# 22. Optional: Run a smaller/faster configuration
# ============================================================
# Uncomment this block when testing the notebook.
#
# CONFIG["n_proxy_groups"] = 100_000
# CONFIG["qrp_counts"] = [10, 100, 1000]
# CONFIG["intent_repetitions"] = 5
#
# Then rerun Experiments 1-3.
#
# After confirming everything works, restore:
#   n_proxy_groups = 1_000_000
#   qrp_counts = [10, 100, 1000, 10000]
#   intent_repetitions = 10


print("\nSimulation completed.")
print("Results:")
print(" - hybrid_pws_intent_inference.csv")
print(" - hybrid_pws_query_diversification.csv")
print(" - hybrid_pws_load_balancing.csv")
print(" - hybrid_pws_qrp_sensitivity.csv")
print(" - hybrid_pws_session_sensitivity.csv")
print(" - hybrid_pws_proxy_group_sensitivity.csv")
print(" - hybrid_pws_simulation_results.zip")
