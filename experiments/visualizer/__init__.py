"""ADAS Discovered Agent Visualization Module (:mod:`experiments.visualizer`).

Provides programmatic and CLI tools to inspect, compare, and render ADAS agent
architectures (static AST dataflow + runtime call logs) and to build the
standalone offline D3.js Design Explorer (``adas-design-explorer.html``).
"""

from __future__ import annotations

from .ast_graph import read as read_design_graph
from .builder import (
    build_dataset,
    build_explorer_html,
    inspect_design,
    load_discovered_agents,
)
from .render import (
    DesignReport,
    analyze_code_traits,
    annotate_cell_lineage,
    canonical_ngrams,
    jaccard_similarity,
    layout_graph,
    load_archive_file,
    read_runtime_graph,
    render_design_html,
    render_svg,
    to_dot,
    to_mermaid,
)

__all__ = [
    "DesignReport",
    "analyze_code_traits",
    "annotate_cell_lineage",
    "build_dataset",
    "build_explorer_html",
    "canonical_ngrams",
    "inspect_design",
    "jaccard_similarity",
    "layout_graph",
    "load_archive_file",
    "load_discovered_agents",
    "read_design_graph",
    "read_runtime_graph",
    "render_design_html",
    "render_svg",
    "to_dot",
    "to_mermaid",
]
