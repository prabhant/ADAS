"""How similar are two ADAS designs, and does similarity tell us anything?

Seven views of the same design, from cheapest to richest:

* ``structural``  rule-based: the project's 12 canonical-AST features
                  (experiments/analysis/extract_features.py) plus the dataflow-diagram
                  traits, log-scaled counts, pooled z-scores and the project's weights.
* ``tree``        tree-based: pq-gram profiles (p=2, q=3) of the canonical AST, a fast
                  approximation of tree edit distance (Augsten et al., 2005).
* ``graph``       graph-based: Weisfeiler-Lehman subtree features of the static dataflow
                  diagram (design_graph.py): which kinds of agents feed which.
* ``tokens``      lexical: TF-IDF over identifiers and words in the raw code, prompts included.
* ``prompts``     neural: the prompts and roles embedded with all-MiniLM-L6-v2, the
                  project's held-out prompt-semantics model.
* ``code``        neural: the whole forward() embedded with gte-modernbert-base (8k context).
* ``rationale``   neural: the designer's stated rationale, embedded like the prompts.
* ``behaviour``   outcome-based: which questions a design gets wrong (error-set Jaccard,
                  soft for DROP's F1), comparable only within one experiment.

Neural vectors are computed separately by embed_neural.py and cached; the other layers
are computed here. Designs are parsed, never executed. Everything is deterministic.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.sparse import csr_matrix
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfTransformer, TfidfVectorizer
from sklearn.manifold import TSNE
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.metrics.pairwise import cosine_distances, manhattan_distances

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CACHE = HERE / "cache"
for path in (str(HERE), str(ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

import design_graph  # noqa: E402
from experiments.analysis.distances import DEFAULT_FEATURE_WEIGHTS  # noqa: E402
from experiments.analysis.extract_features import FEATURE_NAMES, canonicalize, extract_features  # noqa: E402
from experiments.analysis.prompt_semantics import extract_prompts  # noqa: E402
from experiments.analysis.tree_distance import _label, tree_edit_distance  # noqa: E402

VERSION = 8
LAYERS = [
    {"id": "structural", "label": "Rule-based features", "family": "Rule-based",
     "description": "12 canonical-AST features from the project's analysis layer plus 8 diagram traits; log-scaled counts, pooled z-scores, project weights; Euclidean."},
    {"id": "tree", "label": "AST pq-grams", "family": "Tree",
     "description": "pq-gram profiles (p=2, q=3) of the canonicalised syntax tree (names alpha-renamed, strings blanked): an approximation of tree edit distance."},
    {"id": "graph", "label": "Dataflow graph (WL)", "family": "Graph",
     "description": "Weisfeiler–Lehman subtree features (3 rounds) of the static dataflow diagram: agent kinds by output fields and copies, Python ops, data and control edges, self-loops."},
    {"id": "tokens", "label": "Code tokens (TF-IDF)", "family": "Lexical",
     "description": "TF-IDF over identifiers and words in the raw code, prompts included; cosine."},
    {"id": "prompts", "label": "Prompt semantics", "family": "Neural",
     "description": "Each instruction and role string embedded with all-MiniLM-L6-v2 (the project's held-out model); a design is the normalised mean; cosine."},
    {"id": "code", "label": "Neural code embedding", "family": "Neural",
     "description": "The whole forward() source embedded with gte-modernbert-base (ModernBERT, 8,192-token context); cosine."},
    {"id": "rationale", "label": "Designer's rationale", "family": "Neural",
     "description": "The designer's written rationale (thought) embedded with all-MiniLM-L6-v2: what the designer says, not what the code does."},
    {"id": "behaviour", "label": "Behaviour (errors)", "family": "Outcome",
     "description": "Which test questions a design gets wrong (Copilot: validation): error-set Jaccard, soft for F1. Comparable only within one experiment."},
]
STATIC = ["structural", "tree", "graph", "tokens", "prompts", "code", "rationale"]
SCOPES = [
    {"id": "all", "label": "All experiments", "experiments": None},
    {"id": "mmlu", "label": "MMLU · Mistral-7B", "experiments": ["mmlu"]},
    {"id": "mgsm", "label": "MGSM · Qwen3-30B-A3B", "experiments": ["mgsm"]},
    {"id": "drop", "label": "DROP · Mistral-7B", "experiments": ["drop"]},
    {"id": "arc", "label": "ARC · Phi-4", "experiments": ["arc"]},
    {"id": "copilot-haiku", "label": "Copilot DROP · Haiku", "experiments": ["copilot-haiku"]},
    {"id": "copilot-luna", "label": "Copilot DROP · GPT-6 Luna", "experiments": ["copilot-luna"]},
    {"id": "xover-drop", "label": "Crossover DROP-hard · Luna and Sonnet workers", "experiments": ["xover-drop-luna", "xover-drop-sonnet"]},
    {"id": "xover-arc", "label": "Crossover ARC-hard v2 · Luna worker", "experiments": ["xover-arc-luna"]},
    {"id": "gpt35", "label": "Original ADAS · GPT-3.5", "experiments": ["gpt35-mmlu", "gpt35-mgsm", "gpt35-drop", "gpt35-gpqa", "gpt35-arc"]},
]
COUNT_FEATURES = {"n_agent_sites", "n_agents_static", "n_call_sites", "n_branches", "n_distinct_roles",
                  "n_output_fields", "n_temperatures", "n_statements", "max_loop_depth"}
TRAITS = ["parallel", "iterative", "routing", "vote", "exec", "directTask", "answerFirst"]
REASONING = design_graph.REASONING


# --------------------------------------------------------------------------------------
# Texts for the neural layers
# --------------------------------------------------------------------------------------

def design_texts(atlas: dict, code: dict) -> dict:
    names = {}
    for design in atlas["designs"]:
        names.setdefault(design["hash"], design["name"])
    texts = {}
    for digest, entry in code.items():
        try:
            prompts = extract_prompts(entry["code"])
            strings = prompts["instructions"] + prompts["roles"]
        except SyntaxError:
            strings = []
        texts[digest] = {"code": entry["code"], "prompts": [s[:2000] for s in strings],
                         "thought": entry.get("thought") or "", "name": names.get(digest, "")}
    return texts


def export_texts(atlas: dict, code: dict) -> Path:
    CACHE.mkdir(exist_ok=True)
    path = CACHE / "design_texts.json"
    payload = json.dumps(design_texts(atlas, code), sort_keys=True)
    if not path.exists() or path.read_text() != payload:
        path.write_text(payload)
    return path


def load_neural(hashes: list) -> dict:
    path = CACHE / "neural_embeddings.npz"
    if not path.exists():
        return {}
    data = np.load(path, allow_pickle=False)
    index = {h: i for i, h in enumerate(data["hashes"].tolist())}
    if any(h not in index for h in hashes):
        return {}
    rows = [index[h] for h in hashes]
    return {"code": data["code"][rows], "prompts": data["prompts"][rows], "rationale": data["thought"][rows],
            "models": data["models"].tolist()}


# --------------------------------------------------------------------------------------
# Static representations
# --------------------------------------------------------------------------------------

def structural_matrix(codes: list, graphs: list) -> np.ndarray:
    rows = []
    for code_text, graph in zip(codes, graphs):
        try:
            features = extract_features(code_text)["features"]
        except SyntaxError:
            features = {name: 0 for name in FEATURE_NAMES}
        flags = graph.get("flags", {})
        row = [np.log1p(features[name]) if name in COUNT_FEATURES else float(features[name]) for name in FEATURE_NAMES]
        row += [float(bool(flags.get(trait))) for trait in TRAITS]
        row.append(np.log1p(flags.get("roles") or 0))
        rows.append(row)
    matrix = np.asarray(rows, dtype=float)
    mean, std = matrix.mean(axis=0), matrix.std(axis=0)
    std[std < 1e-9] = 1.0
    weights = np.asarray([DEFAULT_FEATURE_WEIGHTS.get(name, 1.0) for name in FEATURE_NAMES] + [1.0] * (len(TRAITS) + 1))
    return (matrix - mean) / std * weights


def pq_grams(code_text: str, p: int = 2, q: int = 3) -> Counter:
    grams = Counter()
    try:
        tree = canonicalize(code_text)
    except SyntaxError:
        return grams

    def visit(node, stem):
        stem = (stem + (_label(node),))[-p:]
        padded = ("*",) * (p - len(stem)) + stem
        children = list(ast.iter_child_nodes(node))
        if not children:
            grams["\x1f".join(padded + ("*",) * q)] += 1
            return
        base = ("*",) * (q - 1) + tuple(_label(c) for c in children) + ("*",) * (q - 1)
        for i in range(len(base) - q + 1):
            grams["\x1f".join(padded + base[i:i + q])] += 1
        for child in children:
            visit(child, stem)

    sys.setrecursionlimit(max(sys.getrecursionlimit(), 10000))
    visit(tree, ())
    return grams


def counts_to_sparse(counters: list) -> csr_matrix:
    vocabulary = {}
    data, rows, cols = [], [], []
    for row, counter in enumerate(counters):
        for key, value in counter.items():
            col = vocabulary.setdefault(key, len(vocabulary))
            rows.append(row)
            cols.append(col)
            data.append(value)
    return csr_matrix((data, (rows, cols)), shape=(len(counters), max(1, len(vocabulary))), dtype=float)


def field_signature(fields: list) -> str:
    out = []
    for field in fields:
        name = str(field).lower()
        if name in REASONING:
            out.append("R")
        elif name == "answer":
            out.append("A")
        elif "code" in name:
            out.append("C")
        elif any(k in name for k in ("feedback", "critique", "review", "error", "diagnos")):
            out.append("F")
        elif any(k in name for k in ("score", "confidence", "correct", "verdict", "valid", "rating")):
            out.append("S")
        else:
            out.append("O")
    return "".join(out) or "-"


def wl_features(graph: dict, rounds: int = 3) -> Counter:
    nodes, edges = graph.get("nodes", []), graph.get("edges", [])
    label = {}
    for node in nodes:
        if node["type"] == "agent":
            instances = node.get("instances")
            bucket = "n" if instances is None else "1" if instances <= 1 else "2-3" if instances <= 3 else "4-7" if instances <= 7 else "8+"
            marks = "".join(m for m, on in (("L", node.get("inLoop")), ("C", node.get("conditional")), ("R", node.get("routed"))) if on)
            label[node["id"]] = f"agent:{field_signature(node.get('fields', []))}:{bucket}:{marks}"
        else:
            label[node["id"]] = node["type"] if node["type"] != "op" else node["id"]
    succ, pred, loops = defaultdict(list), defaultdict(list), set()
    for edge in edges:
        if edge["source"] == edge["target"]:
            loops.add(edge["source"])
            continue
        succ[edge["source"]].append((edge["target"], edge["kind"]))
        pred[edge["target"]].append((edge["source"], edge["kind"]))
    features = Counter(f"0:{v}" for v in label.values())
    for round_ in range(1, rounds + 1):
        new = {}
        for node_id, current in label.items():
            out = ",".join(sorted(f"{label[t]}>{k}" for t, k in succ[node_id]))
            inc = ",".join(sorted(f"{label[s]}>{k}" for s, k in pred[node_id]))
            signature = f"{current}|o[{out}]|i[{inc}]|{'self' if node_id in loops else ''}"
            new[node_id] = hashlib.sha1(signature.encode()).hexdigest()[:12]
        label = new
        features.update(f"{round_}:{v}" for v in label.values())
    return features


TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_]{1,}")


def static_distances(codes: list, graphs: list, neural: dict) -> dict:
    """Square distance matrices over unique designs, one per available static layer."""
    out = {}
    structural = structural_matrix(codes, graphs)
    diff = structural[:, None, :] - structural[None, :, :]
    out["structural"] = np.sqrt((diff ** 2).sum(axis=2))
    grams = counts_to_sparse([pq_grams(c) for c in codes])
    sizes = np.asarray(grams.sum(axis=1)).ravel()
    out["tree"] = manhattan_distances(grams) / np.maximum(1.0, sizes[:, None] + sizes[None, :])
    wl = counts_to_sparse([wl_features(g) for g in graphs])
    wl = TfidfTransformer(sublinear_tf=True).fit_transform(wl)
    out["graph"] = cosine_distances(wl)
    tokens = TfidfVectorizer(token_pattern=TOKEN.pattern, lowercase=True, sublinear_tf=True, min_df=2).fit_transform(codes)
    out["tokens"] = cosine_distances(tokens)
    for layer in ("prompts", "code", "rationale"):
        if layer in neural:
            vectors = neural[layer]
            out[layer] = np.clip(1.0 - vectors @ vectors.T, 0.0, 2.0)
    for matrix in out.values():
        np.fill_diagonal(matrix, 0.0)
        np.maximum(matrix, matrix.T, out=matrix)
    return out


# --------------------------------------------------------------------------------------
# Behaviour
# --------------------------------------------------------------------------------------

def behaviour_vectors(results: Path, copilot: Path, atlas: dict) -> dict:
    """design id -> per-question score vector (vLLM: test, Copilot: validation)."""
    vectors = {}
    cells = {d["cell"] for d in atlas["designs"]}
    for cell in cells:
        if cell.startswith(("pan_", "pmg_", "pdr_", "par_")):
            root, use_test = results / cell, True
        elif cell.startswith(("cp2_", "cp3_", "cpl_", "cpx_")):
            root, use_test = copilot / cell, False
        else:
            continue
        archive = json.loads((root / f"{cell}_run_archive.json").read_text())
        evaluated_path = root / f"{cell}_run_archive_evaluate.json"
        evaluated = json.loads(evaluated_path.read_text()) if evaluated_path.exists() else []
        for index, entry in enumerate(archive):
            design_id = entry.get("design_id") or f"{cell}/{index}"
            if use_test:
                test = evaluated[index] if index < len(evaluated) else {}
                vector = test.get("test_per_question") if test and not test.get("test_error") else None
            else:
                vector = entry.get("valid_per_question")
            if vector:
                vectors[design_id] = np.asarray(vector, dtype=float)
    return vectors


def behaviour_distance(matrix: np.ndarray) -> np.ndarray:
    """Soft error-set Jaccard: equals the project's error-set Jaccard for 0/1 scores."""
    errors = 1.0 - np.clip(matrix, 0.0, 1.0)
    n = len(errors)
    inter, union = np.zeros((n, n)), np.zeros((n, n))
    for i in range(n):
        inter[i] = np.minimum(errors[i], errors).sum(axis=1)
        union[i] = np.maximum(errors[i], errors).sum(axis=1)
    out = 1.0 - np.divide(inter, union, out=np.ones_like(inter), where=union > 0)
    np.fill_diagonal(out, 0.0)
    return out


# --------------------------------------------------------------------------------------
# Analyses
# --------------------------------------------------------------------------------------

def embed_2d(distance: np.ndarray) -> np.ndarray:
    n = len(distance)
    if n < 5:
        return np.zeros((n, 2))
    perplexity = float(min(30, max(5, (n - 1) // 4)))
    coords = TSNE(n_components=2, metric="precomputed", init="random", random_state=0,
                  perplexity=perplexity, max_iter=1000).fit_transform(np.ascontiguousarray(distance))
    coords -= coords.mean(axis=0)
    scale = np.abs(coords).max() or 1.0
    return coords / scale


def mds(distance: np.ndarray, dims: int = 20) -> np.ndarray:
    """Classical multidimensional scaling: Euclidean coordinates that reproduce the distances."""
    n = len(distance)
    centering = np.eye(n) - np.ones((n, n)) / n
    gram = -0.5 * centering @ (distance ** 2) @ centering
    values, vectors = np.linalg.eigh(gram)
    order = np.argsort(values)[::-1][:dims]
    values = np.clip(values[order], 0, None)
    return vectors[:, order] * np.sqrt(values)


def ward_partition(coords: np.ndarray, k_max: int = 12):
    """Ward partition with the best silhouette, skipping partitions that only split off a
    handful of outliers (every cluster must hold at least 3% of the designs)."""
    n = len(coords)
    if n < 12:
        return None, None, 1
    tree = linkage(coords, method="ward")
    min_size = max(3, int(np.ceil(0.03 * n)))
    best = (None, None, 1)
    for k in range(2, min(k_max, n - 1) + 1):
        labels = fcluster(tree, k, criterion="maxclust")
        if len(set(labels)) < 2 or min(Counter(labels).values()) < min_size:
            continue
        score = silhouette_score(coords, labels)
        if best[1] is None or score > best[1] + 1e-9:
            best = (labels - 1, float(score), len(set(labels)))
    return best


def best_clusters(distance: np.ndarray):
    """Cluster in classical-MDS space; report silhouettes there and on the original distances."""
    n = len(distance)
    coords = mds(distance)
    labels, score, k = ward_partition(coords)
    if labels is None:
        return np.zeros(n, dtype=int), None, 1, None, coords
    original = float(silhouette_score(distance, labels, metric="precomputed"))
    return labels, original, k, score, coords


def null_tendency(coords: np.ndarray, repeats: int = 5) -> float | None:
    """The same procedure on structureless data with the designs' spread: a Gaussian with
    the MDS covariance. The gap to the observed silhouette is clustering beyond the shape."""
    rng = np.random.default_rng(0)
    covariance = np.cov(coords, rowvar=False)
    scores = []
    for _ in range(repeats):
        sample = rng.multivariate_normal(np.zeros(coords.shape[1]), covariance, size=len(coords))
        _, score, _ = ward_partition(sample)
        if score is not None:
            scores.append(score)
    return float(np.mean(scores)) if scores else None


def repeated(labels: list, runs: list) -> bool:
    """True when some label occurs in at least two runs and there are at least two labels."""
    runs_per_label = defaultdict(set)
    for label, run in zip(labels, runs):
        runs_per_label[label].add(run)
    return len(runs_per_label) > 1 and max(len(v) for v in runs_per_label.values()) > 1


def cross_run_accuracy(distance: np.ndarray, labels: list, runs: list, permutations: int = 30) -> tuple:
    """Identify a design's label from its nearest designs in *other* runs, against a null
    that reassigns labels to whole runs (so lineage inside a run cannot help)."""
    observed = knn_accuracy(distance, labels, exclude_same=runs)
    if observed is None:
        return None, None
    run_label = {}
    for run, label in zip(runs, labels):
        run_label.setdefault(run, label)
    names = sorted(run_label)
    rng = np.random.default_rng(0)
    null = []
    for _ in range(permutations):
        shuffled = dict(zip(names, rng.permutation([run_label[r] for r in names])))
        value = knn_accuracy(distance, [shuffled[r] for r in runs], exclude_same=runs)
        if value is not None:
            null.append(value)
    return observed, (float(np.mean(null)) if null else None)


def knn_accuracy(distance: np.ndarray, labels: list, k: int = 5, exclude_same: list | None = None) -> float | None:
    """Leave-one-out k-nearest-neighbour vote; optionally ignore neighbours sharing a group."""
    n = len(labels)
    if n < k + 2 or len(set(labels)) < 2:
        return None
    hits = 0
    for i in range(n):
        order = np.argsort(distance[i], kind="stable")
        votes = []
        for j in order:
            if j == i or (exclude_same is not None and exclude_same[j] == exclude_same[i]):
                continue
            votes.append(labels[j])
            if len(votes) == k:
                break
        if votes and Counter(votes).most_common(1)[0][0] == labels[i]:
            hits += 1
    return hits / n


def cluster_summary(labels, keys: list, members: list, key: str = "hash") -> list:
    """Who is in each cluster and how it scores (validation; test where every member has one)."""
    groups = defaultdict(list)
    for label, value in zip(labels, keys):
        groups[int(label)].append(value)
    index = defaultdict(list)
    for d in members:
        index[d[key]].append(d)
    out = []
    for label, values in sorted(groups.items()):
        rows = [d for v in values for d in index[v]]
        generated = [d for d in rows if not d["seed"]]
        scores = [d["validation"] for d in generated if d["validation"] is not None]
        traits = {t: round(float(np.mean([bool(d["flags"].get(t)) for d in generated])), 2) for t in TRAITS} if generated else {}
        out.append({"cluster": label, "size": len(values), "designs": len(rows), "seeds": sorted({d["name"] for d in rows if d["seed"]}),
                    "designers": Counter(d["designer"] for d in generated).most_common(4),
                    "meanValidation": None if not scores else round(float(np.mean(scores)), 1),
                    "selected": sum(1 for d in generated if d["selected"]), "traits": traits})
    return out


def mantel(a: np.ndarray, b: np.ndarray) -> float | None:
    x, y = squareform(a, checks=False), squareform(b, checks=False)
    if len(x) < 10 or np.std(x) == 0 or np.std(y) == 0:
        return None
    return float(spearmanr(x, y).statistic)


def round_list(values, digits=3):
    return [None if v is None or (isinstance(v, float) and np.isnan(v)) else round(float(v), digits) for v in values]


# --------------------------------------------------------------------------------------
# Main computation
# --------------------------------------------------------------------------------------

def fingerprint(atlas: dict) -> str:
    neural = CACHE / "neural_embeddings.npz"
    stamp = hashlib.sha1(neural.read_bytes()).hexdigest() if neural.exists() else "none"
    keys = sorted(f"{d['id']}|{d['hash']}|{d.get('validation')}|{d.get('test')}" for d in atlas["designs"])
    return hashlib.sha1(("\n".join(keys) + f"|{VERSION}|{stamp}").encode()).hexdigest()


def load_or_compute(atlas: dict, code: dict, results: Path, copilot: Path) -> dict:
    export_texts(atlas, code)
    key = fingerprint(atlas)
    path = CACHE / "design_space.json"
    if path.exists():
        cached = json.loads(path.read_text())
        if cached.get("fingerprint") == key:
            return cached
    space = compute(atlas, code, results, copilot)
    space["fingerprint"] = key
    path.write_text(json.dumps(space, separators=(",", ":")))
    return space


def compute(atlas: dict, code: dict, results: Path, copilot: Path) -> dict:
    designs = atlas["designs"]
    hashes = sorted({d["hash"] for d in designs})
    hindex = {h: i for i, h in enumerate(hashes)}
    codes = [code[h]["code"] for h in hashes]
    graphs = [atlas["graphs"][h] for h in hashes]
    neural = load_neural(hashes)
    if not neural:
        print("design_space: neural embeddings missing or stale; run embed_neural.py to add the "
              "prompt, code and rationale layers (see its docstring)", file=sys.stderr)
    static = static_distances(codes, graphs, neural)
    layers = [dict(layer, available=(layer["id"] in static or layer["id"] == "behaviour")) for layer in LAYERS]
    vectors = behaviour_vectors(results, copilot, atlas)
    by_id = {d["id"]: d for d in designs}

    space = {"version": VERSION, "layers": layers, "scopes": [], "models": neural.get("models", []),
             "maps": {}, "clusters": {}, "fingerprints": {}, "mantel": {}, "neighbours": {}}

    for scope in SCOPES:
        members = [d for d in designs if scope["experiments"] is None or d["experiment"] in scope["experiments"]]
        if not members:
            continue
        space["scopes"].append({"id": scope["id"], "label": scope["label"], "experiments": scope["experiments"]})
        unique = sorted({d["hash"] for d in members})
        uidx = [hindex[h] for h in unique]
        upos = {h: i for i, h in enumerate(unique)}
        scope_maps, scope_clusters, scope_fp = {}, {}, {}
        generated = [d for d in members if not d["seed"]]
        gen_hash = sorted({d["hash"] for d in generated})
        gen_pos = [upos[h] for h in gen_hash]
        hash_designer = {}
        hash_experiment = {}
        hash_cell = {}
        for d in generated:
            hash_designer.setdefault(d["hash"], d["designer"])
            hash_experiment.setdefault(d["hash"], d["experiment"])
            hash_cell.setdefault(d["hash"], d["cell"])
        for layer in STATIC:
            if layer not in static:
                continue
            distance = static[layer][np.ix_(uidx, uidx)]
            coords = embed_2d(distance)
            labels, silhouette, k, mds_score, coords_mds = best_clusters(distance)
            sub = distance[np.ix_(gen_pos, gen_pos)]
            designers = [hash_designer[h] for h in gen_hash]
            cells = [hash_cell[h] for h in gen_hash]
            experiments = [hash_experiment[h] for h in gen_hash]
            gen_labels = [int(labels[upos[h]]) for h in gen_hash]
            scope_maps[layer] = {"hashes": unique, "x": round_list(coords[:, 0]), "y": round_list(coords[:, 1]),
                                 "cluster": [int(c) for c in labels]}
            tendency, null = mds_score, (null_tendency(coords_mds) if mds_score is not None else None)
            scope_clusters[layer] = {
                "k": int(k), "silhouette": None if silhouette is None else round(float(silhouette), 3),
                "mdsSilhouette": None if tendency is None else round(float(tendency), 3),
                "nullSilhouette": None if null is None else round(float(null), 3),
                "nmiDesigner": round(float(normalized_mutual_info_score(designers, gen_labels)), 3) if len(set(designers)) > 1 else None,
                "nmiExperiment": round(float(normalized_mutual_info_score(experiments, gen_labels)), 3) if len(set(experiments)) > 1 else None,
                "nmiRun": round(float(normalized_mutual_info_score(cells, gen_labels)), 3) if len(set(cells)) > 1 else None,
            }
            designer_cross, designer_null = cross_run_accuracy(sub, designers, cells) if repeated(designers, cells) else (None, None)
            designer_cross_bench, designer_bench_null = (
                cross_run_accuracy(sub, designers, experiments)
                if repeated(designers, experiments) else (None, None)
            )
            experiment_cross, experiment_null = cross_run_accuracy(sub, experiments, cells) if repeated(experiments, cells) else (None, None)
            scope_fp[layer] = {
                "designer": knn_accuracy(sub, designers),
                "designerChance": max(Counter(designers).values()) / len(designers) if designers else None,
                "designerCross": designer_cross, "designerCrossNull": designer_null,
                "designerCrossBenchmark": designer_cross_bench, "designerCrossBenchmarkNull": designer_bench_null,
                "experimentCross": experiment_cross, "experimentCrossNull": experiment_null,
                "run": knn_accuracy(sub, cells) if len(set(cells)) > len(set(designers)) else None,
                "runChance": max(Counter(cells).values()) / len(cells) if cells else None,
            }
            scope_maps[layer]["summary"] = cluster_summary(labels, unique, members)
        # Behaviour layer and design-level alignment (experiment scopes only).
        ids = [d["id"] for d in members if d["id"] in vectors]
        lengths = Counter(len(vectors[i]) for i in ids)
        if ids and scope["id"] != "all" and len(lengths) == 1:
            matrix = np.vstack([vectors[i] for i in ids])
            behaviour = behaviour_distance(matrix)
            coords = embed_2d(behaviour)
            labels, silhouette, k, mds_score, coords_mds = best_clusters(behaviour)
            gen_ids = [i for i in ids if not by_id[i]["seed"]]
            gpos = [ids.index(i) for i in gen_ids]
            sub = behaviour[np.ix_(gpos, gpos)]
            designers = [by_id[i]["designer"] for i in gen_ids]
            cells = [by_id[i]["cell"] for i in gen_ids]
            gen_labels = [int(labels[p]) for p in gpos]
            scope_maps["behaviour"] = {"ids": ids, "x": round_list(coords[:, 0]), "y": round_list(coords[:, 1]),
                                       "cluster": [int(c) for c in labels]}
            tendency, null = mds_score, (null_tendency(coords_mds) if mds_score is not None else None)
            scope_clusters["behaviour"] = {
                "k": int(k), "silhouette": None if silhouette is None else round(float(silhouette), 3),
                "mdsSilhouette": None if tendency is None else round(float(tendency), 3),
                "nullSilhouette": None if null is None else round(float(null), 3),
                "nmiDesigner": round(float(normalized_mutual_info_score(designers, gen_labels)), 3) if len(set(designers)) > 1 else None,
                "nmiExperiment": None,
                "nmiRun": round(float(normalized_mutual_info_score(cells, gen_labels)), 3) if len(set(cells)) > 1 else None,
            }
            designer_cross, designer_null = cross_run_accuracy(sub, designers, cells) if repeated(designers, cells) else (None, None)
            scope_fp["behaviour"] = {"designer": knn_accuracy(sub, designers),
                                     "designerChance": max(Counter(designers).values()) / len(designers) if designers else None,
                                     "designerCross": designer_cross, "designerCrossNull": designer_null,
                                     "experimentCross": None, "experimentCrossNull": None, "run": None, "runChance": None}
            scope_maps["behaviour"]["summary"] = cluster_summary(labels, ids, members, key="id")
            # Agreement between every pair of layers on the same designs (generated and seeds).
            matrices = {"behaviour": behaviour}
            for layer in STATIC:
                if layer in static:
                    rows = [hindex[by_id[i]["hash"]] for i in ids]
                    matrices[layer] = static[layer][np.ix_(rows, rows)]
            gen_mask = np.asarray([not by_id[i]["seed"] for i in ids])
            names = [l for l in STATIC + ["behaviour"] if l in matrices]
            space["mantel"][scope["id"]] = {
                "layers": names,
                "rho": [[None if a == b else round(mantel(matrices[a][np.ix_(gen_mask, gen_mask)], matrices[b][np.ix_(gen_mask, gen_mask)]) or 0, 3)
                         for b in names] for a in names],
            }
            # Nearest neighbours per design, every layer, within the experiment.
            neighbours = {}
            for layer, distance in matrices.items():
                rows = {}
                for p, design_id in enumerate(ids):
                    own = by_id[design_id]["hash"]
                    # Static layers: skip copies of the same code (seeds repeat in every cell).
                    order = [q for q in np.argsort(distance[p], kind="stable")
                             if q != p and (layer == "behaviour" or by_id[ids[q]]["hash"] != own)][:6]
                    rows[design_id] = [[ids[q], round(float(distance[p, q]), 3)] for q in order]
                neighbours[layer] = rows
            space["neighbours"][scope["id"]] = neighbours
        elif scope["id"] in ("all", "gpt35"):
            names = [l for l in STATIC if l in static]
            gen_rows = [hindex[h] for h in gen_hash]
            space["mantel"][scope["id"]] = {
                "layers": names,
                "rho": [[None if a == b else round(mantel(static[a][np.ix_(gen_rows, gen_rows)], static[b][np.ix_(gen_rows, gen_rows)]) or 0, 3)
                         for b in names] for a in names],
            }
        for layer, values in scope_fp.items():
            scope_fp[layer] = {k: None if v is None else round(float(v), 3) for k, v in values.items()}
        space["maps"][scope["id"]] = scope_maps
        space["clusters"][scope["id"]] = scope_clusters
        space["fingerprints"][scope["id"]] = scope_fp

    space.update(search_dynamics(designs, static, hindex, vectors))
    space["designerWorker"] = designer_vs_worker(designs, static, vectors, hindex)
    space["teds"] = ted_validation(codes, static["tree"])
    return space


N_VALID = {"arc": 100, "xover-arc-luna": 60}
XOVER_WORKER = {"xover-drop-luna": "luna", "xover-drop-sonnet": "sonnet"}


def designer_vs_worker(designs: list, static: dict, vectors: dict, hindex: dict) -> dict:
    """DROP-hard 2 x 2 (Haiku and Sonnet, each designing for Luna and for Sonnet).

    For every generated design, its five nearest designs from other runs are sorted into: the
    same designer and worker (the other replicate, 15 designs), the same designer for the
    other worker (30), the other designer for the same worker (30), and neither (30). Shares
    above 1/7, 2/7, 2/7, 2/7 mean that relation pulls designs together. Mean distances to
    each group are reported relative to "neither".
    """
    members = [d for d in designs if d["experiment"] in XOVER_WORKER and not d["seed"]
               and d["designer"] in ("haiku", "sonnet")]
    if len(members) < 40:
        return {}
    group_of = lambda a, b: ("both" if a["designer"] == b["designer"] and XOVER_WORKER[a["experiment"]] == XOVER_WORKER[b["experiment"]]  # noqa: E731
                             else "designer" if a["designer"] == b["designer"]
                             else "worker" if XOVER_WORKER[a["experiment"]] == XOVER_WORKER[b["experiment"]] else "neither")
    matrices = {name: m[np.ix_([hindex[d["hash"]] for d in members], [hindex[d["hash"]] for d in members])]
                for name, m in static.items()}
    if all(d["id"] in vectors for d in members) and len({len(vectors[d["id"]]) for d in members}) == 1:
        matrices["behaviour"] = behaviour_distance(np.vstack([vectors[d["id"]] for d in members]))
    keys = ("both", "designer", "worker", "neither")
    out = {"n": len(members), "runs": len({d["cell"] for d in members}),
           "expected": {k: v for k, v in zip(keys, (1 / 7, 2 / 7, 2 / 7, 2 / 7))}, "layers": {}}
    for name, matrix in matrices.items():
        shares, dist = Counter(), defaultdict(list)
        for i, a in enumerate(members):
            others = [j for j, b in enumerate(members) if b["cell"] != a["cell"]]
            row = matrix[i, others]
            for j, b in enumerate(members):
                if b["cell"] != a["cell"]:
                    dist[group_of(a, b)].append(matrix[i, j])
            for k in np.argsort(row, kind="stable")[:5]:
                shares[group_of(a, members[others[k]])] += 1
        total = sum(shares.values())
        base = float(np.mean(dist["neither"]))
        out["layers"][name] = {"shares": {k: round(shares[k] / total, 3) for k in keys},
                               "relative": {k: round(float(np.mean(dist[k])) / base, 3) for k in keys}}
    return out


def search_dynamics(designs: list, static: dict, hindex: dict, vectors: dict) -> dict:
    """Novelty, near-duplicates, a similarity surrogate and its screening value, per run.

    Duplicate kinds, against every earlier design in the same run (seeds included):
    * near-identical: AST pq-gram distance <= 0.10 and code-token distance <= 0.10;
    * prompt-only edit: same AST structure (pq-gram <= 0.10) but the text changed more.
    """
    layer = "code" if "code" in static else "tree"
    tree, tokens = static["tree"], static["tokens"]
    by_cell = defaultdict(list)
    for d in designs:
        if not d["experiment"].startswith("gpt35"):
            by_cell[d["cell"]].append(d)
    per_design = {}
    predictions = defaultdict(lambda: defaultdict(list))
    for cell, items in by_cell.items():
        seeds = [d for d in items if d["seed"]]
        generated = sorted([d for d in items if not d["seed"] and d["validation"] is not None],
                           key=lambda d: (d["generation"], d.get("attempt") or 0))
        history = list(seeds)
        for d in generated:
            row = hindex[d["hash"]]
            previous = [hindex[h["hash"]] for h in history]
            dist_tree, dist_tokens = tree[row, previous], tokens[row, previous]
            nearest = int(np.argmin(dist_tree))
            identical = bool(np.any((dist_tree <= 0.10) & (dist_tokens <= 0.10)))
            per_design[d["id"]] = {
                "novelty": round(float(np.min(static[layer][row, previous])), 4),
                "noveltyTree": round(float(dist_tree[nearest]), 4),
                "parent": history[nearest]["id"], "parentSeed": bool(history[nearest]["seed"]),
                "duplicate": identical, "promptOnly": (not identical) and bool(dist_tree[nearest] <= 0.10),
            }
            scored = [h for h in history if h["validation"] is not None]
            if len(scored) >= 3:
                threshold = float(np.median([h["validation"] for h in scored]))
                for name, matrix in static.items():
                    dist = np.asarray([matrix[row, hindex[h["hash"]]] for h in scored])
                    order = np.argsort(dist, kind="stable")[:5]
                    weights = 1.0 / (dist[order] + 1e-3)
                    prediction = float(np.dot(weights, [scored[i]["validation"] for i in order]) / weights.sum())
                    predictions[d["experiment"]][name].append((cell, d["id"], prediction, d["validation"], threshold))
                predictions[d["experiment"]]["running mean"].append(
                    (cell, d["id"], float(np.mean([h["validation"] for h in scored])), d["validation"], threshold))
            history.append(d)

    lookup = {d["id"]: d for d in designs}
    top = {}
    for cell, items in by_cell.items():
        values = [d["validation"] for d in items if not d["seed"] and d["validation"] is not None]
        if values:
            top[cell] = float(np.percentile(values, 75))

    surrogate = {}
    for experiment, layers in predictions.items():
        surrogate[experiment] = {}
        for name, rows in layers.items():
            per_run = defaultdict(list)
            for cell, design_id, prediction, actual, threshold in rows:
                per_run[cell].append((prediction, actual))
            rhos, weights = [], []
            for values in per_run.values():
                if len(values) >= 6 and np.std([v[0] for v in values]) > 0 and np.std([v[1] for v in values]) > 0:
                    rhos.append(spearmanr([v[0] for v in values], [v[1] for v in values]).statistic)
                    weights.append(len(values))
            rejected = [(cell, design_id, actual) for cell, design_id, prediction, actual, threshold in rows if prediction < threshold]
            top_rows = [r for r in rows if r[3] >= top.get(r[0], np.inf)]
            top_lost = [r for r in top_rows if r[2] < r[4]]
            selected_lost = [r for r in rejected if lookup[r[1]]["selected"]]
            surrogate[experiment][name] = {
                "rho": None if not rhos else round(float(np.average(rhos, weights=weights)), 3),
                "rejectRate": round(len(rejected) / len(rows), 3) if rows else None,
                "topLoss": round(len(top_lost) / len(top_rows), 3) if top_rows else None,
                "selectedLost": len(selected_lost), "runs": len(per_run), "n": len(rows),
            }

    designers = []
    cost = defaultdict(lambda: {"total": 0.0, "duplicate": 0.0, "promptOnly": 0.0})
    groups = defaultdict(list)
    for design_id, info in per_design.items():
        groups[(lookup[design_id]["experiment"], lookup[design_id]["designer"])].append((design_id, info))
    for (experiment, designer), rows in groups.items():
        dup_delta = []
        for design_id, info in rows:
            d = lookup[design_id]
            calls = (d.get("calls") or 0) * N_VALID.get(experiment, 128)
            if designer == "random":
                continue
            cost[experiment]["total"] += calls
            if info["duplicate"]:
                cost[experiment]["duplicate"] += calls
                parent = lookup[info["parent"]]
                if parent["validation"] is not None:
                    dup_delta.append(abs(d["validation"] - parent["validation"]))
            elif info["promptOnly"]:
                cost[experiment]["promptOnly"] += calls
        designers.append({"experiment": experiment, "designer": designer, "n": len(rows),
                          "duplicates": sum(i["duplicate"] for _, i in rows),
                          "promptOnly": sum(i["promptOnly"] for _, i in rows),
                          "parentSeed": sum(i["parentSeed"] for _, i in rows),
                          "medianNovelty": round(float(np.median([i["novelty"] for _, i in rows])), 3),
                          "dupDelta": None if not dup_delta else round(float(np.median(dup_delta)), 2)})
    cost_out = {e: {k: round(v) for k, v in c.items()} for e, c in cost.items()}

    # How rugged is the landscape? Score gaps between a design and its near-identical
    # parent, against gaps between random pairs of designs from the same run.
    rugged = defaultdict(lambda: {"near": [], "random": []})
    rng = np.random.default_rng(0)
    for design_id, info in per_design.items():
        d, parent = lookup[design_id], lookup[info["parent"]]
        if lookup[design_id]["designer"] == "random" or parent["validation"] is None:
            continue
        if info["duplicate"] or info["promptOnly"]:
            rugged[d["experiment"]]["near"].append(abs(d["validation"] - parent["validation"]))
        peers = [x for x in by_cell[d["cell"]] if not x["seed"] and x["id"] != design_id and x["validation"] is not None]
        if peers:
            other = peers[int(rng.integers(len(peers)))]
            rugged[d["experiment"]]["random"].append(abs(d["validation"] - other["validation"]))
    rugged_out = {e: {"near": None if not v["near"] else round(float(np.median(v["near"])), 1),
                      "nearOver10": None if not v["near"] else round(float(np.mean(np.asarray(v["near"]) > 10)), 3),
                      "nNear": len(v["near"]),
                      "random": None if not v["random"] else round(float(np.median(v["random"])), 1)}
                  for e, v in rugged.items()}

    novelty_score = defaultdict(list)
    for cell, items in by_cell.items():
        pairs = [(per_design[d["id"]]["novelty"], d["validation"]) for d in items if d["id"] in per_design]
        if len(pairs) >= 8 and np.std([p[0] for p in pairs]) > 0 and np.std([p[1] for p in pairs]) > 0:
            novelty_score[items[0]["experiment"]].append((spearmanr([p[0] for p in pairs], [p[1] for p in pairs]).statistic, len(pairs)))
    novelty_out = {e: round(float(np.average([r for r, _ in v], weights=[n for _, n in v])), 3) for e, v in novelty_score.items()}

    behaviour_gap = defaultdict(lambda: {"duplicate": [], "promptOnly": [], "other": []})
    for design_id, info in per_design.items():
        parent = info["parent"]
        if design_id in vectors and parent in vectors and len(vectors[design_id]) == len(vectors[parent]):
            dist = behaviour_distance(np.vstack([vectors[design_id], vectors[parent]]))[0, 1]
            kind = "duplicate" if info["duplicate"] else "promptOnly" if info["promptOnly"] else "other"
            behaviour_gap[lookup[design_id]["experiment"]][kind].append(dist)
    behaviour_out = {e: {k: {"n": len(v), "median": None if not v else round(float(np.median(v)), 3)} for k, v in rows.items()}
                     for e, rows in behaviour_gap.items()}
    return {"designs": per_design, "dynamics": {"layer": layer, "designers": designers, "surrogate": surrogate,
                                                "noveltyVsScore": novelty_out, "parentBehaviour": behaviour_out,
                                                "cost": cost_out, "rugged": rugged_out, "duplicateThreshold": 0.10}}


def ted_validation(codes: list, pq: np.ndarray, pairs: int = 120) -> dict:
    """Check pq-grams against exact tree edit distance on a random sample of small designs."""
    rng = np.random.default_rng(0)
    sizes = np.asarray([len(c) for c in codes])
    small = np.where(sizes < np.percentile(sizes, 40))[0]
    sample = set()
    while len(sample) < pairs and len(small) > 2:
        a, b = rng.choice(small, 2, replace=False)
        sample.add((int(min(a, b)), int(max(a, b))))
    exact, approx = [], []
    for a, b in sorted(sample):
        try:
            exact.append(tree_edit_distance(codes[a], codes[b]))
            approx.append(float(pq[a, b]))
        except Exception:
            continue
    rho = spearmanr(exact, approx).statistic if len(exact) > 10 else None
    return {"pairs": len(exact), "rho": None if rho is None else round(float(rho), 3)}


if __name__ == "__main__":
    # Export the design texts for embed_neural.py (run that with the embedding environment).
    import build_site

    _, atlas_data, code_blob = build_site.build_data()
    print(f"wrote {export_texts(atlas_data, code_blob)} ({len(code_blob)} unique designs)")
