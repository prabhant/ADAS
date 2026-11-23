"""Inspect, lay out, and render ADAS agent designs across static and runtime graphs.

Supports:
- Static AST dataflow graphs (via :mod:`visualization.design_graph`, never executing code)
- Aggregated runtime dataflow graphs reconstructed from ``*_call_log.jsonl``
- Canonical AST 4-gram lineage, structural features, and motif tagging
- Pure-Python Sugiyama layered DAG layout and standalone SVG, Mermaid, and DOT export
- Universal lookup across all discovered agents in the repository or custom files
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
import html
import json
from pathlib import Path
import re
import sys
from typing import Any, Iterable, Literal

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import design_graph  # noqa: E402
from experiments.analysis.extract_features import (  # noqa: E402
    FEATURE_NAMES,
    canonical_source,
    extract_features,
)
from experiments.analysis.lineage import MOTIFS, detect_motifs  # noqa: E402
import panel_stats  # noqa: E402


TOKEN_RE = re.compile(r"[A-Za-z_]\w*|\d+(?:\.\d+)?|==|!=|<=|>=|\S")
SCORE_RE = re.compile(
    r"95% Bootstrap Confidence Interval: \(([\d.]+)%, ([\d.]+)%\), Median: ([\d.]+)%"
)


# --------------------------------------------------------------------------------------
# Canonical code similarity, structural features, motifs, and lineage
# --------------------------------------------------------------------------------------

def normalize_thought(value: Any) -> str:
    """Convert string, dict, or list ``thought`` fields into readable markdown text."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return "\n\n".join(f"**{k}:** {v}" for k, v in value.items())
    if isinstance(value, list):
        return "\n".join(str(x) for x in value)
    return str(value)


def canonical_ngrams(code: str, n: int = 4) -> frozenset[tuple[str, ...]]:
    """Canonical AST token n-grams invariant to comments, docstrings, and variable names."""
    if not code:
        return frozenset()
    try:
        canon = canonical_source(code)
    except Exception:
        canon = code
    tokens = TOKEN_RE.findall(canon)
    if not tokens:
        return frozenset()
    if len(tokens) < n:
        return frozenset([tuple(tokens)])
    return frozenset(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def jaccard_similarity(
    grams_a: frozenset[tuple[str, ...]],
    grams_b: frozenset[tuple[str, ...]],
) -> float:
    if not grams_a and not grams_b:
        return 1.0
    if not grams_a or not grams_b:
        return 0.0
    union = len(grams_a | grams_b)
    return len(grams_a & grams_b) / union if union else 0.0


def analyze_code_traits(code: str) -> tuple[dict[str, int | float], list[str]]:
    """Extract the 12 structural features and active building-block motifs for ``code``."""
    if not code:
        return {name: 0 for name in FEATURE_NAMES}, []
    try:
        feat_record = extract_features(code)
        features = {name: feat_record["features"].get(name, 0) for name in FEATURE_NAMES}
    except Exception:
        features = {name: 0 for name in FEATURE_NAMES}
    try:
        motif_map = detect_motifs(code)
        motifs = [name for name in MOTIFS if motif_map.get(name)]
    except Exception:
        motifs = []
    return features, motifs


def annotate_cell_lineage(designs: list[dict[str, Any]], code_lookup: dict[str, str] | None = None) -> None:
    """In-place lineage annotation within one search run's ordered designs.

    Links each generated design to:
    - ``parent``: closest earlier design in the archive by canonical 4-gram Jaccard
    - ``parentSim``: Jaccard similarity in [0, 1]
    - ``parentExplicit``: earlier design explicitly named in the designer's ``thought``
    """
    grams: list[frozenset[tuple[str, ...]]] = []
    for item in designs:
        raw_code = item.get("code")
        if raw_code is None and code_lookup and item.get("hash") in code_lookup:
            raw_code = code_lookup[item["hash"]]
        grams.append(canonical_ngrams(raw_code or ""))

    for idx, item in enumerate(designs):
        if item.get("seed"):
            item["parent"] = None
            item["parentSim"] = None
            item["parentExplicit"] = None
            continue
        best_idx: int | None = None
        best_sim = -1.0
        for prev_idx in range(idx):
            sim = jaccard_similarity(grams[prev_idx], grams[idx])
            if sim > best_sim:
                best_sim = sim
                best_idx = prev_idx
        item["parent"] = designs[best_idx]["id"] if best_idx is not None else None
        item["parentSim"] = round(best_sim, 3) if best_idx is not None else None

        thought = item.get("thought")
        if thought is None and code_lookup and isinstance(code_lookup.get(item.get("hash", "")), dict):
            thought = code_lookup[item["hash"]].get("thought", "")
        thought_lower = normalize_thought(thought).lower()
        explicit_id: str | None = None
        if thought_lower:
            candidates = [
                (len(designs[p]["name"]), p)
                for p in range(idx)
                if designs[p].get("name")
                and len(designs[p]["name"]) >= 4
                and designs[p]["name"].lower() in thought_lower
            ]
            if candidates:
                # Prefer the most specific (longest) named predecessor, latest on ties.
                candidates.sort(key=lambda pair: (pair[0], pair[1]), reverse=True)
                explicit_id = designs[candidates[0][1]]["id"]
        item["parentExplicit"] = explicit_id


# --------------------------------------------------------------------------------------
# Runtime call-log graph reconstruction
# --------------------------------------------------------------------------------------

def read_runtime_graph(
    source: Path | str | Iterable[dict[str, Any]],
    *,
    generation: int | str | None = None,
    attempt: int | None = None,
    phase: str | None = "search",
) -> dict[str, Any]:
    """Reconstruct an aggregated runtime architecture graph from ``*_call_log.jsonl``."""
    if isinstance(source, (str, Path)):
        log_path = Path(source)
        if not log_path.exists():
            return {"error": f"call log not found: {log_path}"}
        records = []
        gen_needle = f'"generation": {json.dumps(generation)}' if generation is not None else None
        gen_needle_compact = f'"generation":{json.dumps(generation)}' if generation is not None else None
        with log_path.open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                if gen_needle and gen_needle not in line and gen_needle_compact not in line:
                    continue
                records.append(json.loads(line))
    else:
        records = list(source)

    filtered = [
        r for r in records
        if (generation is None or r.get("generation") == generation)
        and (phase is None or r.get("phase") == phase)
    ]
    if not filtered:
        return {"error": "no matching runtime call records"}

    if attempt is None:
        attempts = [r.get("attempt") for r in filtered if isinstance(r.get("attempt"), int)]
        if attempts:
            target_attempt = max(attempts)
            filtered = [r for r in filtered if r.get("attempt") == target_attempt]
    else:
        filtered = [r for r in filtered if r.get("attempt") == attempt]

    if not filtered:
        return {"error": "no runtime call records for selected attempt"}

    # Group by question when question_idx is logged; otherwise segment by monotonically ordered calls.
    has_q = any(r.get("question_idx") is not None for r in filtered)
    by_q: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    if has_q:
        for rec in filtered:
            by_q[rec.get("question_idx")].append(rec)
    else:
        by_q[0] = filtered

    n_questions = max(len(by_q), 1)
    role_key_of: dict[str, str] = {}
    role_meta: dict[str, dict[str, Any]] = {}
    edge_counts: Counter[tuple[str, str]] = Counter()
    call_counts: Counter[str] = Counter()
    instance_ids: dict[str, set[str]] = defaultdict(set)

    for q_records in by_q.values():
        ordered = sorted(q_records, key=lambda r: r.get("t", 0))
        produced_by: dict[str, str] = {}
        called_in_q: list[str] = []
        fed_downstream: set[str] = set()
        for rec in ordered:
            agent_name = (rec.get("agent_name") or "Agent").strip()
            fields = list(rec.get("output_fields") or [])
            node_id = f"agent:{agent_name}|{','.join(fields or ['?'])}"
            agent_repr = f"{agent_name} {rec.get('agent_id')}"
            produced_by[agent_repr] = node_id
            role_key_of[agent_repr] = node_id
            call_counts[node_id] += 1
            if rec.get("agent_id"):
                instance_ids[node_id].add(str(rec["agent_id"]))
            meta = role_meta.setdefault(
                node_id,
                {
                    "label": agent_name,
                    "fields": fields[:8],
                    "roles": set(),
                    "temps": set(),
                    "iters": set(),
                },
            )
            if rec.get("role"):
                meta["roles"].add(str(rec["role"]))
            if isinstance(rec.get("temperature"), (int, float)):
                meta["temps"].add(float(rec["temperature"]))
            if isinstance(rec.get("iteration_idx"), int) and rec["iteration_idx"] >= 0:
                meta["iters"].add(rec["iteration_idx"])

            authors = rec.get("input_authors") or []
            if not authors:
                edge_counts[("task", node_id)] += 1
            for author in authors:
                if author in ("User", "user"):
                    edge_counts[("task", node_id)] += 1
                elif author in produced_by:
                    src = produced_by[author]
                    edge_counts[(src, node_id)] += 1
                    if src != node_id:
                        fed_downstream.add(src)
            called_in_q.append(node_id)

        if called_in_q:
            sinks = [nid for nid in dict.fromkeys(reversed(called_in_q)) if nid not in fed_downstream]
            for sink in (sinks[:1] or [called_in_q[-1]]):
                edge_counts[(sink, "output")] += 1

    nodes: list[dict[str, Any]] = [{"id": "task", "type": "task", "label": "Task"}]
    for node_id, meta in role_meta.items():
        fields = meta["fields"]
        ans_idx = fields.index("answer") if "answer" in fields else None
        temps = sorted(meta["temps"])
        roles = meta["roles"]
        avg_instances = max(1, round(len(instance_ids[node_id]) / n_questions)) if has_q else None
        nodes.append(
            {
                "id": node_id,
                "type": "agent",
                "label": meta["label"],
                "members": 1,
                "fields": fields,
                "role": None if not roles else ("varies" if len(roles) > 1 else next(iter(roles))[:140]),
                "temperature": temps[0] if len(temps) == 1 else (temps or None),
                "instances": avg_instances,
                "callSites": round(call_counts[node_id] / n_questions, 2),
                "callsPerQ": round(call_counts[node_id] / n_questions, 2),
                "inLoop": len(meta["iters"]) > 1 or (node_id, node_id) in edge_counts,
                "conditional": False,
                "routed": False,
                "answerFirst": (
                    None
                    if ans_idx is None
                    else not any(f in design_graph.REASONING for f in fields[:ans_idx])
                ),
            }
        )
    nodes.append({"id": "output", "type": "output", "label": "Answer"})

    edges = [
        {
            "source": src,
            "target": dst,
            "kind": "data",
            "weight": round(cnt / n_questions, 2),
        }
        for (src, dst), cnt in edge_counts.items()
    ]
    agents = [n for n in nodes if n["type"] == "agent"]
    self_loops = {e["source"] for e in edges if e["source"] == e["target"]}
    return {
        "nodes": nodes,
        "edges": edges,
        "runtime": True,
        "nQuestions": n_questions if has_q else None,
        "flags": {
            "roles": len(agents),
            "instances": sum(n["instances"] for n in agents) if all(n["instances"] for n in agents) else None,
            "parallel": any((n["instances"] or 0) >= 2 for n in agents),
            "iterative": bool(self_loops),
            "routing": False,
            "vote": False,
            "exec": False,
            "answerFirst": (
                None
                if not any(n["answerFirst"] is not None for n in agents)
                else not any(n["answerFirst"] is False for n in agents)
            ),
            "directTask": False,
            "statements": None,
        },
    }


# --------------------------------------------------------------------------------------
# Pure-Python Sugiyama layered DAG layout + SVG / Mermaid / DOT export
# --------------------------------------------------------------------------------------

def layout_graph(
    graph: dict[str, Any],
    *,
    direction: Literal["LR", "TB"] = "LR",
) -> dict[str, Any]:
    """Compute layered node coordinates and Bezier edge routes for ``graph``."""
    raw_nodes = [dict(n) for n in graph.get("nodes", [])]
    if not raw_nodes:
        return {"nodes": [], "edges": [], "width": 320, "height": 140, "direction": direction}

    index = {n["id"]: n for n in raw_nodes}
    raw_edges = [
        dict(e)
        for e in graph.get("edges", [])
        if e.get("source") in index and e.get("target") in index
    ]

    non_self = [e for e in raw_edges if e["source"] != e["target"]]
    outgoing: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for edge in non_self:
        outgoing[edge["source"]].append(edge)

    # 1. Cycle breaking rooted at 'task' so feedback edges become clean back-arcs.
    state: dict[str, int] = {}
    back_keys: set[tuple[str, str]] = set()
    ordered_roots = sorted(
        raw_nodes,
        key=lambda n: (0 if n["id"] == "task" else 2 if n["id"] == "output" else 1),
    )

    def dfs(nid: str) -> None:
        state[nid] = 1
        for edge in outgoing.get(nid, ()):
            tgt = edge["target"]
            if tgt == "task" or state.get(tgt) == 1:
                back_keys.add((nid, tgt))
            elif not state.get(tgt):
                dfs(tgt)
        state[nid] = 2

    for node in ordered_roots:
        if not state.get(node["id"]):
            dfs(node["id"])

    dag_edges = [
        e for e in non_self if (e["source"], e["target"]) not in back_keys and e["source"] != "output"
    ]
    indeg: dict[str, int] = {n["id"]: 0 for n in raw_nodes}
    dag_out: dict[str, list[str]] = defaultdict(list)
    dag_in: dict[str, list[str]] = defaultdict(list)
    for edge in dag_edges:
        s, t = edge["source"], edge["target"]
        indeg[t] += 1
        dag_out[s].append(t)
        dag_in[t].append(s)

    # 2. Longest-path layer assignment.
    rank: dict[str, int] = {n["id"]: (0 if n["id"] == "task" else 1) for n in raw_nodes}
    queue = [n["id"] for n in raw_nodes if indeg[n["id"]] == 0]
    while queue:
        cur = queue.pop(0)
        for nxt in dag_out.get(cur, ()):
            rank[nxt] = max(rank[nxt], rank[cur] + 1)
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                queue.append(nxt)

    if "task" in rank:
        rank["task"] = 0
    non_output_ranks = [r for nid, r in rank.items() if nid != "output"]
    if "output" in rank:
        rank["output"] = (max(non_output_ranks) if non_output_ranks else 0) + 1

    # Compress any empty rank gaps.
    unique_ranks = sorted(set(rank.values()))
    remap = {old: idx for idx, old in enumerate(unique_ranks)}
    for nid in rank:
        rank[nid] = remap[rank[nid]]
        index[nid]["rank"] = rank[nid]

    # 3. Barycentric ordering within layers to reduce crossings.
    layers_map: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for node in raw_nodes:
        layers_map[node["rank"]].append(node)
    layers = [layers_map[r] for r in sorted(layers_map)]
    for layer in layers:
        for pos, node in enumerate(layer):
            node["pos"] = float(pos)

    for sweep in range(6):
        downward = sweep % 2 == 0
        seq = layers[1:] if downward else list(reversed(layers[:-1]))
        for layer in seq:
            for node in layer:
                neighbours = dag_in.get(node["id"], []) if downward else dag_out.get(node["id"], [])
                if neighbours:
                    node["bary"] = sum(index[nb]["pos"] for nb in neighbours) / len(neighbours)
                else:
                    node["bary"] = node["pos"]
            layer.sort(key=lambda n: n["bary"])
            for pos, node in enumerate(layer):
                node["pos"] = float(pos)

    # 4. Node dimensions and coordinates.
    for node in raw_nodes:
        ntype = node.get("type", "agent")
        if ntype in ("task", "output"):
            node["w"] = 104
            node["h"] = 44
        elif ntype == "op":
            node["w"] = 176
            node["h"] = 50
        else:
            node["w"] = 204
            node["h"] = 68

    pad_x, pad_y = 36, 46
    col_gap = 64 if direction == "LR" else 48
    row_gap = 24 if direction == "LR" else 34

    if direction == "LR":
        layer_widths = [max(n["w"] for n in layer) for layer in layers]
        layer_heights = [sum(n["h"] for n in layer) + row_gap * max(0, len(layer) - 1) for layer in layers]
        inner_h = max(layer_heights, default=80)
        cursor_x = pad_x
        for li, layer in enumerate(layers):
            lw = layer_widths[li]
            lh = layer_heights[li]
            cursor_y = pad_y + (inner_h - lh) / 2
            for node in layer:
                node["x"] = round(cursor_x + (lw - node["w"]) / 2, 1)
                node["y"] = round(cursor_y, 1)
                cursor_y += node["h"] + row_gap
            cursor_x += lw + col_gap
        total_w = round(cursor_x - col_gap + pad_x, 1)
        total_h = round(inner_h + 2 * pad_y + 28, 1)
    else:
        layer_heights = [max(n["h"] for n in layer) for layer in layers]
        layer_widths = [sum(n["w"] for n in layer) + row_gap * max(0, len(layer) - 1) for layer in layers]
        inner_w = max(layer_widths, default=220)
        cursor_y = pad_y
        for li, layer in enumerate(layers):
            lh = layer_heights[li]
            lw = layer_widths[li]
            cursor_x = pad_x + (inner_w - lw) / 2
            for node in layer:
                node["x"] = round(cursor_x, 1)
                node["y"] = round(cursor_y + (lh - node["h"]) / 2, 1)
                cursor_x += node["w"] + row_gap
            cursor_y += lh + col_gap
        total_w = round(inner_w + 2 * pad_x + 28, 1)
        total_h = round(cursor_y - col_gap + pad_y, 1)

    laid_edges: list[dict[str, Any]] = []
    for edge in raw_edges:
        s = index[edge["source"]]
        t = index[edge["target"]]
        self_loop = s["id"] == t["id"]
        is_back = self_loop or (s["id"], t["id"]) in back_keys or t["rank"] <= s["rank"]
        if self_loop:
            cx = s["x"] + s["w"] / 2
            top = s["y"]
            path = f"M{cx - 22:.1f},{top:.1f} C{cx - 38:.1f},{top - 36:.1f} {cx + 38:.1f},{top - 36:.1f} {cx + 22:.1f},{top:.1f}"
        elif direction == "LR":
            if is_back:
                x1, y1 = s["x"] + s["w"] / 2, s["y"] + s["h"]
                x2, y2 = t["x"] + t["w"] / 2, t["y"] + t["h"]
                dip = max(y1, y2) + 34 + abs(x1 - x2) * 0.1
                path = f"M{x1:.1f},{y1:.1f} C{x1:.1f},{dip:.1f} {x2:.1f},{dip:.1f} {x2:.1f},{y2:.1f}"
            else:
                sx, sy = s["x"] + s["w"], s["y"] + s["h"] / 2
                tx, ty = t["x"], t["y"] + t["h"] / 2
                mx = (sx + tx) / 2
                path = f"M{sx:.1f},{sy:.1f} C{mx:.1f},{sy:.1f} {mx:.1f},{ty:.1f} {tx:.1f},{ty:.1f}"
        else:
            if is_back:
                x1, y1 = s["x"] + s["w"], s["y"] + s["h"] / 2
                x2, y2 = t["x"] + t["w"], t["y"] + t["h"] / 2
                arc_x = max(x1, x2) + 38 + abs(y1 - y2) * 0.1
                path = f"M{x1:.1f},{y1:.1f} C{arc_x:.1f},{y1:.1f} {arc_x:.1f},{y2:.1f} {x2:.1f},{y2:.1f}"
            else:
                sx, sy = s["x"] + s["w"] / 2, s["y"] + s["h"]
                tx, ty = t["x"] + t["w"] / 2, t["y"]
                my = (sy + ty) / 2
                path = f"M{sx:.1f},{sy:.1f} C{sx:.1f},{my:.1f} {tx:.1f},{my:.1f} {tx:.1f},{ty:.1f}"

        laid_edges.append(
            {
                **edge,
                "selfLoop": self_loop,
                "back": is_back,
                "path": path,
            }
        )

    return {
        "nodes": raw_nodes,
        "edges": laid_edges,
        "width": total_w,
        "height": total_h,
        "direction": direction,
    }


def _extract_graph(design_or_graph: Any) -> dict[str, Any]:
    if isinstance(design_or_graph, DesignReport):
        return design_or_graph.graph
    if isinstance(design_or_graph, str):
        return design_graph.read(design_or_graph)
    if isinstance(design_or_graph, dict):
        if "nodes" in design_or_graph and "edges" in design_or_graph:
            return design_or_graph
        if "graph" in design_or_graph and isinstance(design_or_graph["graph"], dict):
            return design_or_graph["graph"]
        if "code" in design_or_graph:
            return design_graph.read(design_or_graph["code"])
    raise TypeError("Expected a DesignReport, graph dict, design dict, or Python code string.")


def _trunc(text: str, limit: int = 28) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


def render_svg(
    design_or_graph: Any,
    *,
    title: str | None = None,
    subtitle: str | None = None,
    direction: Literal["LR", "TB"] = "LR",
    theme: Literal["light", "dark"] = "light",
) -> str:
    """Render an ADAS architecture diagram as a standalone SVG string."""
    if isinstance(design_or_graph, DesignReport) and title is None:
        title = design_or_graph.name
        if subtitle is None:
            parts = [p for p in (design_or_graph.experiment, design_or_graph.designer) if p]
            if design_or_graph.generation is not None:
                parts.append(f"gen {design_or_graph.generation}")
            if design_or_graph.test is not None:
                parts.append(f"test {design_or_graph.test:.1f}%")
            elif design_or_graph.validation is not None:
                parts.append(f"val {design_or_graph.validation:.1f}%")
            subtitle = " · ".join(parts)

    graph = _extract_graph(design_or_graph)
    if "error" in graph:
        msg = html.escape(str(graph["error"]))
        return (
            '<svg xmlns="http://www.w3.org/2000/svg" width="480" height="80" viewBox="0 0 480 80">'
            f'<rect width="480" height="80" rx="8" fill="#fef2f2" stroke="#fca5a5"/>'
            f'<text x="20" y="45" font-family="system-ui,sans-serif" font-size="13" fill="#b91c1c">{msg}</text>'
            "</svg>"
        )

    laid = layout_graph(graph, direction=direction)
    header_h = 52 if (title or subtitle) else 0
    width = max(laid["width"], 420)
    height = laid["height"] + header_h

    palette = (
        {
            "bg": "#ffffff",
            "border": "#e2e8f0",
            "ink": "#0f172a",
            "muted": "#64748b",
            "task_bg": "#f1f5f9",
            "task_stroke": "#64748b",
            "out_bg": "#ecfdf5",
            "out_stroke": "#059669",
            "agent_bg": "#eff6ff",
            "agent_stroke": "#2563eb",
            "agent_warn_bg": "#fffbeb",
            "agent_warn_stroke": "#d97706",
            "op_bg": "#f5f3ff",
            "op_stroke": "#7c3aed",
            "edge_data": "#64748b",
            "edge_ctl": "#7c3aed",
            "edge_back": "#d97706",
            "pill_bg": "#dbeafe",
            "pill_ink": "#1d4ed8",
        }
        if theme == "light"
        else {
            "bg": "#0f172a",
            "border": "#1e293b",
            "ink": "#f8fafc",
            "muted": "#94a3b8",
            "task_bg": "#1e293b",
            "task_stroke": "#94a3b8",
            "out_bg": "#064e3b",
            "out_stroke": "#34d399",
            "agent_bg": "#172554",
            "agent_stroke": "#60a5fa",
            "agent_warn_bg": "#451a03",
            "agent_warn_stroke": "#fbbf24",
            "op_bg": "#2e1065",
            "op_stroke": "#a78bfa",
            "edge_data": "#94a3b8",
            "edge_ctl": "#a78bfa",
            "edge_back": "#fbbf24",
            "pill_bg": "#1e3a8a",
            "pill_ink": "#93c5fd",
        }
    )

    out: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width:.0f}" height="{height:.0f}" '
        f'viewBox="0 0 {width:.0f} {height:.0f}" role="img" '
        f'aria-label="{html.escape(title or "ADAS agent architecture diagram")}">',
        "<defs>",
        f'  <marker id="arr-data" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" orient="auto">'
        f'<path d="M0,1 L10,5 L0,9 z" fill="{palette["edge_data"]}"/></marker>',
        f'  <marker id="arr-ctl" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" orient="auto">'
        f'<path d="M0,1 L10,5 L0,9 z" fill="{palette["edge_ctl"]}"/></marker>',
        f'  <marker id="arr-back" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" orient="auto">'
        f'<path d="M0,1 L10,5 L0,9 z" fill="{palette["edge_back"]}"/></marker>',
        "</defs>",
        f'<rect width="{width:.0f}" height="{height:.0f}" rx="12" fill="{palette["bg"]}" stroke="{palette["border"]}"/>',
    ]

    if header_h:
        if title:
            out.append(
                f'<text x="20" y="25" font-family="-apple-system,BlinkMacSystemFont,Segoe UI,sans-serif" '
                f'font-size="14" font-weight="600" fill="{palette["ink"]}">{html.escape(_trunc(title, 64))}</text>'
            )
        if subtitle:
            out.append(
                f'<text x="20" y="43" font-family="-apple-system,BlinkMacSystemFont,Segoe UI,sans-serif" '
                f'font-size="11.5" fill="{palette["muted"]}">{html.escape(_trunc(subtitle, 90))}</text>'
            )
        out.append(
            f'<line x1="0" y1="{header_h}" x2="{width:.0f}" y2="{header_h}" stroke="{palette["border"]}"/>'
        )

    out.append(f'<g transform="translate(0,{header_h})">')
    for edge in laid["edges"]:
        if edge.get("kind") == "control":
            stroke, dash, marker = palette["edge_ctl"], ' stroke-dasharray="4 3"', "arr-ctl"
        elif edge.get("back"):
            stroke, dash, marker = palette["edge_back"], ' stroke-dasharray="5 3"', "arr-back"
        else:
            stroke, dash, marker = palette["edge_data"], "", "arr-data"
        out.append(
            f'  <path d="{edge["path"]}" fill="none" stroke="{stroke}" stroke-width="1.7"{dash} '
            f'marker-end="url(#{marker})" opacity="0.88"/>'
        )

    for node in laid["nodes"]:
        x, y, w, h = node["x"], node["y"], node["w"], node["h"]
        ntype = node.get("type", "agent")
        label = html.escape(_trunc(node.get("label", node["id"]), 26))
        if ntype == "task":
            out.append(
                f'  <g transform="translate({x},{y})">'
                f'<rect width="{w}" height="{h}" rx="22" fill="{palette["task_bg"]}" stroke="{palette["task_stroke"]}" stroke-width="1.6"/>'
                f'<text x="{w / 2}" y="{h / 2 + 4}" text-anchor="middle" font-family="system-ui,sans-serif" '
                f'font-size="12" font-weight="600" fill="{palette["ink"]}">{label}</text></g>'
            )
        elif ntype == "output":
            out.append(
                f'  <g transform="translate({x},{y})">'
                f'<rect width="{w}" height="{h}" rx="22" fill="{palette["out_bg"]}" stroke="{palette["out_stroke"]}" stroke-width="1.6"/>'
                f'<text x="{w / 2}" y="{h / 2 + 4}" text-anchor="middle" font-family="system-ui,sans-serif" '
                f'font-size="12" font-weight="600" fill="{palette["ink"]}">{label}</text></g>'
            )
        elif ntype == "op":
            out.append(
                f'  <g transform="translate({x},{y})">'
                f'<rect width="{w}" height="{h}" rx="8" fill="{palette["op_bg"]}" stroke="{palette["op_stroke"]}" stroke-width="1.5" stroke-dasharray="4 2"/>'
                f'<text x="{w / 2}" y="{h / 2 + 4}" text-anchor="middle" font-family="system-ui,sans-serif" '
                f'font-size="11.5" font-weight="600" fill="{palette["ink"]}">{label}</text></g>'
            )
        else:
            warn = node.get("answerFirst") is True
            bg = palette["agent_warn_bg"] if warn else palette["agent_bg"]
            stroke = palette["agent_warn_stroke"] if warn else palette["agent_stroke"]
            inst = node.get("instances")
            mult = f"×{inst}" if isinstance(inst, int) and inst > 1 else ("×N" if inst is None and node.get("inLoop") else "")
            fields = " → ".join(node.get("fields") or ["?"])
            tags: list[str] = []
            if mult:
                tags.append(mult)
            temp = node.get("temperature")
            if isinstance(temp, (int, float)):
                tags.append(f"T={temp:g}")
            if node.get("inLoop"):
                tags.append("loop")
            if node.get("routed"):
                tags.append("routed")
            elif node.get("conditional"):
                tags.append("cond")
            if warn:
                tags.append("ans-first!")
            meta_line = html.escape(_trunc(" · ".join(tags) if tags else "LLMAgentBase", 32))
            field_line = html.escape(_trunc(fields, 30))
            out.append(
                f'  <g transform="translate({x},{y})">'
                f'<rect width="{w}" height="{h}" rx="9" fill="{bg}" stroke="{stroke}" stroke-width="1.6"/>'
                f'<text x="11" y="21" font-family="system-ui,sans-serif" font-size="12" font-weight="600" fill="{palette["ink"]}">{label}</text>'
                f'<text x="11" y="39" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="10.5" fill="{palette["muted"]}">[{field_line}]</text>'
                f'<text x="11" y="56" font-family="system-ui,sans-serif" font-size="10" fill="{palette["pill_ink"]}">{meta_line}</text>'
                f"</g>"
            )

    out.append("</g></svg>")
    return "\n".join(out)


def to_mermaid(design_or_graph: Any, *, direction: Literal["LR", "TD"] = "LR") -> str:
    """Export an ADAS design graph as a Mermaid flowchart."""
    graph = _extract_graph(design_or_graph)
    if "error" in graph:
        return f"flowchart {direction}\n  err[{json.dumps(graph['error'])}]"

    lines = [f"flowchart {direction}"]
    ids: dict[str, str] = {}
    for idx, node in enumerate(graph.get("nodes", [])):
        mid = f"N{idx}"
        ids[node["id"]] = mid
        ntype = node.get("type", "agent")
        label = str(node.get("label", node["id"])).replace('"', "'")
        if ntype in ("task", "output"):
            lines.append(f'  {mid}(["{label}"])')
        elif ntype == "op":
            lines.append(f'  {mid}{{{{"{label}"}}}}')
        else:
            inst = node.get("instances")
            mult = f" ×{inst}" if isinstance(inst, int) and inst > 1 else ""
            fields = " → ".join(node.get("fields") or [])
            detail = f"<br/>[{fields}]" if fields else ""
            lines.append(f'  {mid}["{label}{mult}{detail}"]')

    for edge in graph.get("edges", []):
        s, t = ids.get(edge["source"]), ids.get(edge["target"])
        if not s or not t:
            continue
        arrow = "-. control .->" if edge.get("kind") == "control" else "-->"
        lines.append(f"  {s} {arrow} {t}")
    return "\n".join(lines)


def to_dot(design_or_graph: Any) -> str:
    """Export an ADAS design graph in Graphviz DOT format."""
    graph = _extract_graph(design_or_graph)
    if "error" in graph:
        return f'digraph ADASDesign {{\n  err [label={json.dumps(graph["error"])}];\n}}'

    lines = [
        "digraph ADASDesign {",
        '  rankdir="LR";',
        '  node [fontname="Helvetica", fontsize=11];',
    ]
    ids: dict[str, str] = {}
    for idx, node in enumerate(graph.get("nodes", [])):
        did = f"n{idx}"
        ids[node["id"]] = did
        ntype = node.get("type", "agent")
        label = str(node.get("label", node["id"]))
        if ntype == "task":
            lines.append(f'  {did} [label={json.dumps(label)}, shape=oval, style=filled, fillcolor="#f1f5f9"];')
        elif ntype == "output":
            lines.append(f'  {did} [label={json.dumps(label)}, shape=oval, style=filled, fillcolor="#ecfdf5"];')
        elif ntype == "op":
            lines.append(f'  {did} [label={json.dumps(label)}, shape=box, style="rounded,dashed,filled", fillcolor="#f5f3ff"];')
        else:
            inst = node.get("instances")
            mult = f" (x{inst})" if isinstance(inst, int) and inst > 1 else ""
            fields = " -> ".join(node.get("fields") or [])
            full = f"{label}{mult}\\n[{fields}]" if fields else f"{label}{mult}"
            lines.append(f'  {did} [label={json.dumps(full)}, shape=box, style="rounded,filled", fillcolor="#eff6ff"];')

    for edge in graph.get("edges", []):
        s, t = ids.get(edge["source"]), ids.get(edge["target"])
        if not s or not t:
            continue
        style = ' [style="dashed", color="#7c3aed"]' if edge.get("kind") == "control" else ""
        lines.append(f"  {s} -> {t}{style};")
    lines.append("}")
    return "\n".join(lines)


# --------------------------------------------------------------------------------------
# DesignReport + Universal Archive & Repository Loader
# --------------------------------------------------------------------------------------

@dataclass
class DesignReport:
    """Self-contained inspection & visualization bundle for one ADAS agent design."""

    id: str
    name: str
    code: str
    thought: str = ""
    experiment: str | None = None
    cell: str | None = None
    designer: str | None = None
    generation: int | str | None = None
    seed: bool = False
    selected: bool = False
    validation: float | None = None
    test: float | None = None
    calls: float | None = None
    tokens: int | None = None
    credits: float | None = None
    graph: dict[str, Any] = field(default_factory=dict)
    runtime_graph: dict[str, Any] | None = None
    features: dict[str, int | float] = field(default_factory=dict)
    motifs: list[str] = field(default_factory=list)
    lineage: dict[str, Any] = field(default_factory=dict)

    def to_svg(
        self,
        *,
        use_runtime: bool = False,
        direction: Literal["LR", "TB"] = "LR",
        theme: Literal["light", "dark"] = "light",
    ) -> str:
        target = self.runtime_graph if (use_runtime and self.runtime_graph and "nodes" in self.runtime_graph) else self.graph
        return render_svg(target, title=self.name, direction=direction, theme=theme)

    def _repr_svg_(self) -> str:
        return self.to_svg()

    def to_mermaid(self, *, use_runtime: bool = False, direction: Literal["LR", "TD"] = "LR") -> str:
        target = self.runtime_graph if (use_runtime and self.runtime_graph and "nodes" in self.runtime_graph) else self.graph
        return to_mermaid(target, direction=direction)

    def to_dot(self, *, use_runtime: bool = False) -> str:
        target = self.runtime_graph if (use_runtime and self.runtime_graph and "nodes" in self.runtime_graph) else self.graph
        return to_dot(target)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "experiment": self.experiment,
            "cell": self.cell,
            "designer": self.designer,
            "generation": self.generation,
            "seed": self.seed,
            "selected": self.selected,
            "validation": self.validation,
            "test": self.test,
            "calls": self.calls,
            "tokens": self.tokens,
            "credits": self.credits,
            "graph": self.graph,
            "runtimeGraph": self.runtime_graph,
            "features": self.features,
            "motifs": self.motifs,
            "lineage": self.lineage,
            "thought": self.thought,
            "code": self.code,
        }

    def summary(self) -> str:
        flags = self.graph.get("flags", {})
        agents = [n for n in self.graph.get("nodes", []) if n.get("type") == "agent"]
        header = f"{self.name} ({self.id})"
        meta_bits = [
            b
            for b in (
                f"experiment={self.experiment}" if self.experiment else None,
                f"designer={self.designer}" if self.designer else None,
                f"gen={self.generation}" if self.generation is not None else None,
                "SELECTED" if self.selected else ("SEED" if self.seed else None),
            )
            if b
        ]
        score_bits = [
            b
            for b in (
                f"val={self.validation:.2f}%" if self.validation is not None else None,
                f"test={self.test:.2f}%" if self.test is not None else None,
                f"calls/q={self.calls:.2f}" if self.calls is not None else None,
                f"tokens/q={self.tokens:,}" if self.tokens is not None else None,
            )
            if b
        ]
        lines = [
            header,
            "=" * len(header),
        ]
        if meta_bits:
            lines.append("Meta:   " + " · ".join(meta_bits))
        if score_bits:
            lines.append("Scores: " + " · ".join(score_bits))
        active_flags = [
            k for k in ("parallel", "iterative", "routing", "vote", "exec", "answerFirst", "directTask")
            if flags.get(k)
        ]
        lines.append(
            f"Graph:  {len(agents)} agent role(s), {len(self.graph.get('edges', []))} edge(s), "
            f"{flags.get('statements', 0)} statement(s)"
            + (f" · flags=[{', '.join(active_flags)}]" if active_flags else "")
        )
        if self.motifs:
            lines.append("Motifs: " + ", ".join(self.motifs))
        lines.append("Nodes:")
        for node in self.graph.get("nodes", []):
            ntype = node.get("type")
            if ntype == "agent":
                inst = node.get("instances")
                mult = f" ×{inst}" if isinstance(inst, int) and inst > 1 else ""
                fields = ", ".join(node.get("fields") or [])
                lines.append(f"  - [agent] {node['label']}{mult} -> [{fields}] (calls={node.get('callSites')})")
            else:
                lines.append(f"  - [{ntype}] {node['label']}")
        if self.runtime_graph and "nodes" in self.runtime_graph:
            rt_agents = [n for n in self.runtime_graph["nodes"] if n.get("type") == "agent"]
            lines.append(
                f"Runtime call log: {len(rt_agents)} active agent role(s) across "
                f"{self.runtime_graph.get('nQuestions') or '?'} logged question(s)"
            )
        return "\n".join(lines)

    def save_svg(self, path: str | Path, **kwargs: Any) -> Path:
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(self.to_svg(**kwargs), encoding="utf-8")
        return dest

    def to_html(self) -> str:
        """Build a standalone single-design interactive D3.js HTML page."""
        return render_design_html(self)

    def save_html(self, path: str | Path) -> Path:
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(self.to_html(), encoding="utf-8")
        return dest


def render_design_html(report: DesignReport) -> str:
    """Render a compact standalone interactive D3.js viewer for a single DesignReport."""
    d3_lic = (HERE / "vendor" / "LICENSE").read_text(encoding="utf-8")
    d3_src = (HERE / "vendor" / "d3.v7.min.js").read_text(encoding="utf-8")
    payload = json.dumps(report.to_dict(), ensure_ascii=True).replace("<", "\\u003c")
    laid = json.dumps(layout_graph(report.graph, direction="LR"), ensure_ascii=True).replace("<", "\\u003c")
    rt_laid = (
        json.dumps(layout_graph(report.runtime_graph, direction="LR"), ensure_ascii=True).replace("<", "\\u003c")
        if report.runtime_graph and "nodes" in report.runtime_graph
        else "null"
    )
    title_esc = html.escape(report.name)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title_esc} — ADAS Design Visualizer</title>
<style>
  :root {{ --bg:#f8fafc; --panel:#ffffff; --ink:#0f172a; --muted:#64748b; --line:#e2e8f0; --accent:#2563eb; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font:13.5px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--ink); }}
  header {{ padding:16px 24px; background:var(--panel); border-bottom:1px solid var(--line); display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px; }}
  h1 {{ font-size:18px; margin:0; }}
  .sub {{ color:var(--muted); font-size:12.5px; margin-top:2px; }}
  main {{ max-width:1360px; margin:0 auto; padding:20px 24px 48px; display:grid; grid-template-columns:1.35fr 1fr; gap:18px; }}
  @media (max-width:980px) {{ main {{ grid-template-columns:1fr; }} }}
  .card {{ background:var(--panel); border:1px solid var(--line); border-radius:12px; padding:16px; }}
  .card h2 {{ font-size:13px; text-transform:uppercase; letter-spacing:.05em; color:var(--muted); margin:0 0 10px; }}
  .canvas-wrap {{ border:1px solid var(--line); border-radius:10px; background:#fcfdff; overflow:hidden; position:relative; min-height:360px; }}
  .hint {{ position:absolute; right:10px; top:8px; font-size:11px; color:var(--muted); pointer-events:none; }}
  .pills {{ display:flex; flex-wrap:wrap; gap:6px; margin-top:10px; }}
  .pill {{ padding:2px 9px; border-radius:999px; font-size:11.5px; background:#eff6ff; color:#1d4ed8; border:1px solid #bfdbfe; }}
  .stats {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(120px,1fr)); gap:8px; margin-bottom:14px; }}
  .stat {{ background:#f8fafc; border:1px solid var(--line); border-radius:8px; padding:8px 10px; }}
  .stat .v {{ font-size:16px; font-weight:600; }}
  .stat .l {{ font-size:11px; color:var(--muted); }}
  pre {{ margin:0; padding:12px; background:#0f172a; color:#e2e8f0; border-radius:8px; overflow:auto; max-height:520px; font:12px/1.5 ui-monospace,SFMono-Regular,Menlo,monospace; }}
  .ln {{ color:#64748b; user-select:none; display:inline-block; width:32px; }}
  .hl {{ background:rgba(56,189,248,0.22); display:block; margin:0 -12px; padding:0 12px; }}
  .inspector {{ margin-top:12px; padding:10px 12px; border-radius:8px; background:#f8fafc; border:1px solid var(--line); font-size:12.5px; }}
  button {{ border:1px solid var(--line); background:#fff; padding:5px 11px; border-radius:7px; cursor:pointer; font:inherit; }}
  button.on {{ background:var(--accent); color:#fff; border-color:var(--accent); }}
</style>
</head>
<body>
<header>
  <div>
    <h1 id="title"></h1>
    <div class="sub" id="subtitle"></div>
  </div>
  <div style="display:flex;gap:8px" id="mode-btns"></div>
</header>
<main>
  <div>
    <div class="card">
      <h2>Agent Dataflow Architecture (D3.js)</h2>
      <div class="canvas-wrap" id="graph-box"><div class="hint">scroll to zoom · drag to pan · click node to highlight code</div></div>
      <div class="inspector" id="node-info">Click any node in the architecture graph to inspect its role, prompt instructions, and source lines.</div>
      <div class="pills" id="motifs"></div>
    </div>
    <div class="card" style="margin-top:16px">
      <h2>Designer Rationale</h2>
      <div id="thought" style="white-space:pre-wrap;font-size:12.5px;max-height:240px;overflow:auto"></div>
    </div>
  </div>
  <div>
    <div class="card">
      <h2>Metrics &amp; Structural Profile</h2>
      <div class="stats" id="stats"></div>
      <h2>Python <code>forward(self, taskInfo)</code></h2>
      <pre id="code"></pre>
    </div>
  </div>
</main>
<script>/*
{d3_lic}
*/
{d3_src}
</script>
<script>
const REPORT = {payload};
const STATIC_LAID = {laid};
const RUNTIME_LAID = {rt_laid};
let useRuntime = false;

document.getElementById("title").textContent = REPORT.name;
document.getElementById("subtitle").textContent = [REPORT.experiment, REPORT.designer, REPORT.generation != null ? "gen " + REPORT.generation : null, REPORT.id].filter(Boolean).join(" · ");
document.getElementById("thought").textContent = REPORT.thought || "No designer rationale recorded.";

const statsData = [
  ["Validation", REPORT.validation != null ? REPORT.validation.toFixed(1) + "%" : "–"],
  ["Test", REPORT.test != null ? REPORT.test.toFixed(1) + "%" : "–"],
  ["Calls / Q", REPORT.calls != null ? REPORT.calls : "–"],
  ["Tokens / Q", REPORT.tokens != null ? REPORT.tokens.toLocaleString() : "–"],
  ["Agent Roles", (REPORT.graph.flags && REPORT.graph.flags.roles) ?? "–"],
  ["Statements", (REPORT.graph.flags && REPORT.graph.flags.statements) ?? "–"],
];
d3.select("#stats").selectAll(".stat").data(statsData).join("div").attr("class","stat")
  .html(d => `<div class="l">${{d[0]}}</div><div class="v">${{d[1]}}</div>`);
d3.select("#motifs").selectAll(".pill").data(REPORT.motifs || []).join("span").attr("class","pill").text(d => d.replace(/_/g," "));

function renderCode(hlLines = []) {{
  const set = new Set(hlLines);
  const lines = (REPORT.code || "").split("\\n");
  const esc = s => s.replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
  document.getElementById("code").innerHTML = lines.map((line, i) => {{
    const n = i + 1;
    const cls = set.has(n) ? ' class="hl" id="ln-' + n + '"' : "";
    return `<span${{cls}}><span class="ln">${{n}}</span>${{esc(line)}}</span>`;
  }}).join("\\n");
  if (hlLines.length) {{
    const el = document.getElementById("ln-" + hlLines[0]);
    if (el) el.scrollIntoView({{ block: "center", behavior: "smooth" }});
  }}
}}
renderCode();

if (RUNTIME_LAID) {{
  const btns = d3.select("#mode-btns");
  btns.append("button").text("Static AST").classed("on", true).on("click", function() {{ useRuntime = false; btns.selectAll("button").classed("on", false); d3.select(this).classed("on", true); draw(); }});
  btns.append("button").text("Runtime Call Log").on("click", function() {{ useRuntime = true; btns.selectAll("button").classed("on", false); d3.select(this).classed("on", true); draw(); }});
}}

function draw() {{
  const L = useRuntime && RUNTIME_LAID ? RUNTIME_LAID : STATIC_LAID;
  const box = document.getElementById("graph-box");
  d3.select(box).selectAll("svg").remove();
  const W = box.clientWidth || 720, H = Math.max(360, Math.min(560, L.height + 40));
  const svg = d3.select(box).append("svg").attr("width", W).attr("height", H);
  const defs = svg.append("defs");
  [["data","#64748b"],["ctl","#7c3aed"],["back","#d97706"]].forEach(([k,c]) => {{
    defs.append("marker").attr("id","m-"+k).attr("viewBox","0 0 10 10").attr("refX",9).attr("refY",5)
      .attr("markerWidth",8).attr("markerHeight",8).attr("orient","auto")
      .append("path").attr("d","M0,1L10,5L0,9z").attr("fill",c);
  }});
  const root = svg.append("g");
  const zoom = d3.zoom().scaleExtent([0.3, 3]).on("zoom", e => root.attr("transform", e.transform));
  svg.call(zoom);
  const scale = Math.min(1, (W - 32) / Math.max(L.width, 1), (H - 32) / Math.max(L.height, 1));
  svg.call(zoom.transform, d3.zoomIdentity.translate((W - L.width * scale) / 2, (H - L.height * scale) / 2).scale(scale));

  root.append("g").selectAll("path").data(L.edges).join("path")
    .attr("d", e => e.path).attr("fill","none")
    .attr("stroke", e => e.kind === "control" ? "#7c3aed" : e.back ? "#d97706" : "#64748b")
    .attr("stroke-width", 1.8)
    .attr("stroke-dasharray", e => e.kind === "control" ? "4 3" : e.back ? "5 3" : null)
    .attr("marker-end", e => `url(#m-${{e.kind === "control" ? "ctl" : e.back ? "back" : "data"}})`);

  const ng = root.append("g").selectAll("g").data(L.nodes).join("g")
    .attr("transform", n => `translate(${{n.x}},${{n.y}})`).style("cursor","pointer")
    .on("click", (ev, n) => {{
      const lines = [...(n.lines || []), ...(n.callLines || [])];
      renderCode(lines);
      const parts = [`<b>${{n.label}}</b> (${{n.type}})`];
      if (n.fields && n.fields.length) parts.push(`Fields: <code>${{n.fields.join(" → ")}}</code>`);
      if (n.role) parts.push(`Role: ${{n.role}}`);
      if (n.instructions && n.instructions.length) parts.push(`Prompt: <i>${{n.instructions[0]}}</i>`);
      document.getElementById("node-info").innerHTML = parts.join("<br>");
    }});

  ng.append("rect").attr("width", n => n.w).attr("height", n => n.h)
    .attr("rx", n => (n.type === "task" || n.type === "output") ? 22 : 9)
    .attr("fill", n => n.type === "task" ? "#f1f5f9" : n.type === "output" ? "#ecfdf5" : n.type === "op" ? "#f5f3ff" : n.answerFirst ? "#fffbeb" : "#eff6ff")
    .attr("stroke", n => n.type === "task" ? "#64748b" : n.type === "output" ? "#059669" : n.type === "op" ? "#7c3aed" : n.answerFirst ? "#d97706" : "#2563eb")
    .attr("stroke-width", 1.6);

  ng.each(function(n) {{
    const g = d3.select(this);
    const trunc = (s, k) => s.length <= k ? s : s.slice(0, k - 1) + "…";
    if (n.type !== "agent") {{
      g.append("text").attr("x", n.w / 2).attr("y", n.h / 2 + 4).attr("text-anchor","middle").attr("font-weight",600).attr("font-size",12).text(trunc(n.label, 24));
    }} else {{
      g.append("text").attr("x", 10).attr("y", 21).attr("font-weight",600).attr("font-size",12).text(trunc(n.label, 25));
      g.append("text").attr("x", 10).attr("y", 39).attr("font-size",10.5).attr("fill","#64748b").text("[" + trunc((n.fields || []).join(" → "), 28) + "]");
      const tags = [];
      if (n.instances > 1) tags.push("×" + n.instances);
      if (typeof n.temperature === "number") tags.push("T=" + n.temperature);
      if (n.inLoop) tags.push("loop");
      if (n.routed) tags.push("routed");
      g.append("text").attr("x", 10).attr("y", 56).attr("font-size",10).attr("fill","#1d4ed8").text(tags.join(" · ") || "LLMAgentBase");
    }}
  }});
}}
draw();
</script>
</body>
</html>
"""


def build_explorer_html(
    output: str | Path | None = None,
    *,
    extra_archives: Iterable[str | Path] = (),
) -> Path:
    """Build the full standalone D3.js ADAS Design Explorer HTML file."""
    from experiments.visualizer.builder import build_explorer_html as _build

    return _build(output=output, extra_archives=extra_archives)


def _parse_fitness_score(value: Any) -> float | None:
    if isinstance(value, (int, float)):
        val = float(value)
        return round(val * 100, 2) if val <= 1.0 else round(val, 2)
    if isinstance(value, str):
        match = SCORE_RE.fullmatch(value.strip())
        if match:
            return float(match.group(3))
    return None


def load_archive_file(
    path: str | Path,
    *,
    evaluate_path: str | Path | None = None,
    experiment: str | None = None,
    designer: str | None = None,
) -> list[dict[str, Any]]:
    """Load any ADAS archive JSON or ``.py`` file into normalized design records."""
    src = Path(path)
    if src.suffix == ".py":
        code = src.read_text(encoding="utf-8")
        graph = design_graph.read(code)
        features, motifs = analyze_code_traits(code)
        return [
            {
                "id": src.stem,
                "cell": src.stem,
                "experiment": experiment or "custom",
                "designer": designer or "custom",
                "name": src.stem,
                "generation": 1,
                "attempt": 1,
                "seed": False,
                "selected": True,
                "validation": None,
                "test": None,
                "calls": None,
                "tokens": None,
                "credits": None,
                "code": code,
                "thought": f"Loaded from {src.name}",
                "graph": graph,
                "flags": graph.get("flags", {}),
                "features": features,
                "motifs": motifs,
                "parent": None,
                "parentSim": None,
                "parentExplicit": None,
            }
        ]

    payload = json.loads(src.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        entries = payload.get("designs") or [payload]
    elif isinstance(payload, list):
        entries = payload
    else:
        raise ValueError(f"Unsupported JSON payload in {src}")

    if evaluate_path is None:
        candidate = src.with_name(src.stem + "_evaluate.json")
        if candidate.exists():
            evaluate_path = candidate
    evaluated = json.loads(Path(evaluate_path).read_text(encoding="utf-8")) if evaluate_path else []

    stem = re.sub(r"_run_archive$", "", src.stem)
    records: list[dict[str, Any]] = []
    for idx, entry in enumerate(entries):
        code = entry.get("code", "")
        test_entry = evaluated[idx] if idx < len(evaluated) and isinstance(evaluated[idx], dict) else {}
        valid_vec = entry.get("valid_per_question")
        test_vec = (
            test_entry.get("test_per_question")
            if test_entry and not test_entry.get("test_error") and not test_entry.get("test_skipped")
            else None
        )
        val_score = (
            round(100 * float(np.mean(valid_vec)), 2)
            if valid_vec
            else _parse_fitness_score(entry.get("validation") or entry.get("fitness"))
        )
        test_score = (
            round(100 * float(np.mean(test_vec)), 2)
            if test_vec
            else _parse_fitness_score(entry.get("test") or entry.get("test_fitness"))
        )
        resource = entry.get("resource") or {}
        gen = entry.get("generation")
        is_seed = gen == "initial" or bool(entry.get("seed"))
        graph = design_graph.read(code) if code else {"error": "empty code"}
        features, motifs = analyze_code_traits(code)
        records.append(
            {
                "id": entry.get("design_id") or entry.get("id") or f"{stem}/{idx}",
                "cell": entry.get("cell") or entry.get("run_id") or stem,
                "experiment": entry.get("experiment") or experiment or stem,
                "designer": entry.get("designer") or designer or entry.get("meta_model") or ("seed" if is_seed else "custom"),
                "name": entry.get("name") or f"Design {idx}",
                "generation": gen,
                "attempt": entry.get("attempt"),
                "seed": is_seed,
                "selected": False,
                "validation": val_score,
                "test": test_score,
                "calls": round(resource["calls_per_question"], 2) if resource.get("calls_per_question") is not None else entry.get("calls"),
                "tokens": round(resource["tokens_per_question"]) if resource.get("tokens_per_question") is not None else entry.get("tokens"),
                "credits": round(resource["credits_per_question"], 4) if resource.get("credits_per_question") is not None else entry.get("credits"),
                "code": code,
                "thought": normalize_thought(entry.get("thought")),
                "graph": graph,
                "flags": graph.get("flags", {}),
                "features": features,
                "motifs": motifs,
            }
        )

    generated = [r for r in records if not r["seed"] and r["validation"] is not None]
    if generated:
        best_val = max(r["validation"] for r in generated)
        winners = [r for r in generated if abs(r["validation"] - best_val) < 1e-9]
        winners.sort(key=lambda r: (r["generation"] if isinstance(r["generation"], int) else 9999, r.get("attempt") or 0))
        winners[0]["selected"] = True

    annotate_cell_lineage(records)
    return records


def _find_call_log(cell_dir: Path, cell_name: str) -> Path | None:
    direct = cell_dir / cell_name / f"{cell_name}_call_log.jsonl"
    if direct.exists():
        return direct
    for candidate in cell_dir.rglob("*call_log.jsonl"):
        return candidate
    return None


def load_discovered_agents(
    *,
    root: Path = ROOT,
    include_original: bool = True,
    extra_archives: Iterable[str | Path] = (),
) -> list[dict[str, Any]]:
    """Load every seed and discovered agent across vLLM, Copilot, GPT-3.5, and extra files."""
    import build_site  # local import so build_site can also import render helpers cleanly

    results_dir = root / "experiments" / "results"
    all_records: list[dict[str, Any]] = []

    for domain in ("mmlu", "mgsm", "drop", "arc"):
        panel_data = panel_stats.panel(results_dir, domain)
        by_cell: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for item in panel_data["designs"]:
            graph = design_graph.read(item["code"])
            features, motifs = analyze_code_traits(item["code"])
            rec = {
                **item,
                "credits": None,
                "graph": graph,
                "flags": graph.get("flags", {}),
                "features": features,
                "motifs": motifs,
            }
            by_cell[rec["cell"]].append(rec)
        for cell_items in by_cell.values():
            annotate_cell_lineage(cell_items)
            all_records.extend(cell_items)

    copilot_rows, _ = build_site.copilot_designs()
    by_cp_cell: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in copilot_rows:
        graph = design_graph.read(item["code"])
        features, motifs = analyze_code_traits(item["code"])
        rec = {
            **item,
            "graph": graph,
            "flags": graph.get("flags", {}),
            "features": features,
            "motifs": motifs,
        }
        by_cp_cell[rec["cell"]].append(rec)
    for cell_items in by_cp_cell.values():
        annotate_cell_lineage(cell_items)
        all_records.extend(cell_items)

    if include_original:
        orig_map, _ = build_site.original()
        for domain, entries in orig_map.items():
            cell_name = f"gpt35_{domain}"
            cell_items = []
            generated = [e for e in entries if not e["seed"] and e["validation"] is not None]
            best_val = max((e["validation"]["estimate"] for e in generated), default=None)
            winner_set = False
            for entry in entries:
                code = entry["code"]
                graph = entry["graph"]
                features, motifs = analyze_code_traits(code)
                val_est = entry["validation"]["estimate"] if entry["validation"] else None
                test_est = entry["test"]["estimate"] if entry["test"] else None
                is_winner = (
                    not winner_set
                    and not entry["seed"]
                    and best_val is not None
                    and val_est is not None
                    and abs(val_est - best_val) < 1e-9
                )
                if is_winner:
                    winner_set = True
                cell_items.append(
                    {
                        "id": entry["id"],
                        "cell": cell_name,
                        "experiment": f"gpt35-{domain}",
                        "designer": "seed" if entry["seed"] else "gpt35",
                        "name": entry["name"],
                        "generation": entry["generation"],
                        "attempt": 1,
                        "seed": entry["seed"],
                        "selected": is_winner,
                        "validation": val_est,
                        "test": test_est,
                        "calls": None,
                        "tokens": None,
                        "credits": None,
                        "code": code,
                        "thought": normalize_thought(entry["thought"]),
                        "graph": graph,
                        "flags": graph.get("flags", {}),
                        "features": features,
                        "motifs": motifs,
                    }
                )
            annotate_cell_lineage(cell_items)
            all_records.extend(cell_items)

    for extra in extra_archives:
        all_records.extend(load_archive_file(extra))

    return all_records


def inspect_design(
    target: str | Path | dict[str, Any],
    *,
    generation: int | str | None = None,
    index: int | None = None,
    root: Path = ROOT,
    include_runtime: bool = True,
) -> DesignReport:
    """Inspect any ADAS design from code, a ``.py``/``.json`` file, or repository ID/name."""
    if isinstance(target, dict) and "code" in target:
        rec = target
        graph = rec.get("graph") or design_graph.read(rec["code"])
        features, motifs = (
            (rec["features"], rec["motifs"])
            if "features" in rec and "motifs" in rec
            else analyze_code_traits(rec["code"])
        )
        return DesignReport(
            id=str(rec.get("id") or rec.get("name") or "custom"),
            name=str(rec.get("name") or "Custom Design"),
            code=rec["code"],
            thought=normalize_thought(rec.get("thought")),
            experiment=rec.get("experiment"),
            cell=rec.get("cell"),
            designer=rec.get("designer"),
            generation=rec.get("generation"),
            seed=bool(rec.get("seed")),
            selected=bool(rec.get("selected")),
            validation=rec.get("validation"),
            test=rec.get("test"),
            calls=rec.get("calls"),
            tokens=rec.get("tokens"),
            credits=rec.get("credits"),
            graph=graph,
            features=features,
            motifs=motifs,
            lineage={
                "parent": rec.get("parent"),
                "parentSim": rec.get("parentSim"),
                "parentExplicit": rec.get("parentExplicit"),
            },
        )

    if isinstance(target, str) and "def forward" in target:
        graph = design_graph.read(target)
        features, motifs = analyze_code_traits(target)
        return DesignReport(
            id="inline",
            name="Inline Custom Design",
            code=target,
            graph=graph,
            features=features,
            motifs=motifs,
        )

    candidate_path = Path(target)
    if candidate_path.exists() and candidate_path.is_file():
        records = load_archive_file(candidate_path)
        chosen = _select_record(records, generation=generation, index=index)
        report = inspect_design(chosen, include_runtime=False)
        if include_runtime and candidate_path.suffix == ".json":
            call_log = _find_call_log(candidate_path.parent, str(chosen.get("cell") or candidate_path.stem))
            if call_log and isinstance(report.generation, int):
                rt = read_runtime_graph(call_log, generation=report.generation, attempt=chosen.get("attempt"))
                if "nodes" in rt:
                    report.runtime_graph = rt
        return report

    query = str(target).strip()
    if ":" in query and generation is None:
        prefix, suffix = query.rsplit(":", 1)
        if suffix.isdigit():
            query, generation = prefix, int(suffix)
        elif suffix == "initial":
            query, generation = prefix, "initial"

    # Fast path: resolve cell or design_id directly from its single archive file (~5ms).
    cell_guess = query.split("/", 1)[0]
    for base in (root / "experiments" / "results", root / "experiments" / "results_copilot"):
        archive_file = base / cell_guess / f"{cell_guess}_run_archive.json"
        if archive_file.is_file():
            records = load_archive_file(archive_file)
            exact = [r for r in records if r["id"] == query]
            chosen = exact[0] if exact else _select_record(records, generation=generation, index=index)
            report = inspect_design(chosen, include_runtime=False)
            if include_runtime and isinstance(report.generation, int):
                call_log = _find_call_log(base / cell_guess, cell_guess)
                if call_log:
                    rt = read_runtime_graph(call_log, generation=report.generation, attempt=chosen.get("attempt"))
                    if "nodes" in rt:
                        report.runtime_graph = rt
            return report

    gpt35_match = re.fullmatch(r"(?:gpt35[_-])?(arc|drop|gpqa|mgsm|mmlu)(?:-(\d+))?", query)
    if gpt35_match:
        domain, idx_str = gpt35_match.groups()
        orig_path = root / "results" / f"{domain}_gpt3.5_results.json"
        if orig_path.is_file():
            records = load_archive_file(orig_path, experiment=f"gpt35-{domain}", designer="gpt35")
            chosen = _select_record(
                records,
                generation=generation,
                index=int(idx_str) if idx_str is not None else index,
            )
            return inspect_design(chosen, include_runtime=False)

    catalog = load_discovered_agents(root=root, include_original=True)
    match = _match_catalog(catalog, query, generation=generation, index=index)
    report = inspect_design(match, include_runtime=False)
    if include_runtime and report.cell and isinstance(report.generation, int):
        for base in (root / "experiments" / "results_copilot", root / "experiments" / "results"):
            cell_dir = base / report.cell
            if cell_dir.is_dir():
                call_log = _find_call_log(cell_dir, report.cell)
                if call_log:
                    rt = read_runtime_graph(call_log, generation=report.generation, attempt=match.get("attempt"))
                    if "nodes" in rt:
                        report.runtime_graph = rt
                break
    return report


def _select_record(
    records: list[dict[str, Any]],
    *,
    generation: int | str | None = None,
    index: int | None = None,
) -> dict[str, Any]:
    if not records:
        raise ValueError("Archive contains no designs.")
    if index is not None:
        if 0 <= index < len(records):
            return records[index]
        raise ValueError(f"Design index {index} out of range (0..{len(records) - 1}).")
    if generation is not None:
        matches = [r for r in records if r.get("generation") == generation or str(r.get("generation")) == str(generation)]
        if matches:
            return matches[0]
        raise ValueError(f"No design found for generation={generation!r}.")
    selected = next((r for r in records if r.get("selected")), None)
    return selected or records[-1]


def _match_catalog(
    catalog: list[dict[str, Any]],
    query: str,
    *,
    generation: int | str | None = None,
    index: int | None = None,
) -> dict[str, Any]:
    exact_id = [r for r in catalog if r["id"] == query]
    if exact_id:
        return exact_id[0]

    by_cell = [r for r in catalog if r.get("cell") == query]
    if by_cell:
        return _select_record(by_cell, generation=generation, index=index)

    q_lower = query.lower()
    exact_name = [
        r for r in catalog
        if (r.get("name") or "").lower() == q_lower
        and (generation is None or str(r.get("generation")) == str(generation))
    ]
    if exact_name:
        return next((r for r in exact_name if r.get("selected")), exact_name[0])

    sub_matches = [
        r for r in catalog
        if (q_lower in (r.get("name") or "").lower() or q_lower in r["id"].lower() or q_lower in (r.get("cell") or "").lower())
        and (generation is None or str(r.get("generation")) == str(generation))
    ]
    if sub_matches:
        return next((r for r in sub_matches if r.get("selected")), sub_matches[0])

    raise LookupError(f"No discovered agent matched {query!r}.")
