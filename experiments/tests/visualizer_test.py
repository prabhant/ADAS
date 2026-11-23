#!/usr/bin/env python3
"""Offline unit and integration tests for experiments.visualizer (no API credits)."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.visualizer import (  # noqa: E402
    build_dataset,
    build_explorer_html,
    inspect_design,
    layout_graph,
    read_design_graph,
    render_svg,
    to_dot,
    to_mermaid,
)


SAMPLE_CODE = """def forward(self, taskInfo):
    route_prompt = "Classify this question into numeric or span."
    router = LLMAgentBase(['thinking', 'qtype'], 'Question Router', temperature=0.0)
    _, qtype = router([taskInfo], route_prompt)

    solve_prompt = "Solve carefully step by step."
    solvers = [LLMAgentBase(['thinking', 'answer'], 'Ensemble Solver', temperature=0.8) for _ in range(3)]
    answers = []
    for s in solvers:
        if 'num' in str(qtype.content).lower():
            _, ans = s([taskInfo, qtype], solve_prompt)
        else:
            _, ans = s([taskInfo], solve_prompt)
        answers.append(ans)

    counts = Counter(str(a.content).strip() for a in answers)
    best = counts.most_common(1)[0][0]
    return next(a for a in answers if str(a.content).strip() == best)
"""


def test_static_ast_graph() -> None:
    graph = read_design_graph(SAMPLE_CODE)
    assert "error" not in graph, graph
    flags = graph["flags"]
    assert flags["roles"] == 2
    assert flags["instances"] == 4
    assert flags["parallel"] is True
    assert flags["routing"] is True
    assert flags["vote"] is True
    assert flags["answerFirst"] is False

    router_node = next(n for n in graph["nodes"] if n["label"] == "Question Router")
    assert router_node["lines"] == [3]
    assert router_node["callLines"] == [4]
    assert router_node["instructions"] == ["Classify this question into numeric or span."]

    laid = layout_graph(graph, direction="LR")
    assert laid["width"] > 200 and laid["height"] > 100
    assert all("path" in e for e in laid["edges"])


def test_exporters_and_inspect() -> None:
    inline_rep = inspect_design(SAMPLE_CODE)
    svg = inline_rep.to_svg()
    assert svg.startswith("<svg") and "Question Router" in svg and "Ensemble Solver" in svg
    mermaid = inline_rep.to_mermaid()
    assert "flowchart LR" in mermaid and "Python: rank / vote" in mermaid
    dot = inline_rep.to_dot()
    assert "digraph ADASDesign" in dot
    html_doc = inline_rep.to_html()
    assert "<!DOCTYPE html>" in html_doc and "d3.zoom" in html_doc

    drop_win = inspect_design("pdr_qwen3.5-27b_a:28")
    assert drop_win.name == "Adaptive Type-Aware Debate"
    assert drop_win.selected is True
    assert round(drop_win.test or 0, 1) == 46.1

    cp_win = inspect_design("cp2_claude-haiku-5.5_drop_claude-haiku-5.5_a:7", include_runtime=True)
    assert cp_win.runtime_graph is not None and "nodes" in cp_win.runtime_graph

    gpt35_arc = inspect_design("gpt35-arc")
    assert gpt35_arc.experiment == "gpt35-arc" and gpt35_arc.selected is True


def test_dataset_and_cli() -> None:
    dataset, code_store = build_dataset(root=ROOT)
    assert dataset["meta"]["nDesigns"] == 1397
    assert len(dataset["experiments"]) == 11
    errors = [h for h, g in dataset["graphs"].items() if "error" in g]
    assert not errors, f"Unexpected parse errors: {errors}"
    assert len(code_store) == len(dataset["graphs"])

    with tempfile.TemporaryDirectory() as tmp:
        py_file = Path(tmp) / "custom_agent.py"
        py_file.write_text(SAMPLE_CODE, encoding="utf-8")
        out_html = Path(tmp) / "explorer.html"
        built = build_explorer_html(out_html, extra_archives=[py_file])
        assert built.is_file() and built.stat().st_size > 300_000

        res = subprocess.run(
            [sys.executable, "-m", "experiments.visualizer", "inspect", str(py_file), "--format", "summary"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        assert "custom_agent" in res.stdout and "Ensemble Solver" in res.stdout


def main() -> int:
    test_static_ast_graph()
    test_exporters_and_inspect()
    test_dataset_and_cli()
    print("visualizer_test: ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
