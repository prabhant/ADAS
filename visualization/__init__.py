"""ADAS Discovered Agent Visualization Package.

Public API for inspecting, comparing, and rendering ADAS agent architectures:
- :func:`read_design_graph`: Static AST reader for ``forward(self, taskInfo)`` (never executes code)
- :func:`read_runtime_graph`: Runtime dataflow graph reconstruction from ``*_call_log.jsonl``
- :func:`inspect_design`: Inspect any discovered or custom agent (returns a :class:`DesignReport`)
- :func:`load_discovered_agents`: Load all discovered & seed agents across the workspace
- :func:`load_archive_file`: Load any ADAS archive ``.json`` or ``.py`` file
- :func:`layout_graph`, :func:`render_svg`, :func:`to_mermaid`, :func:`to_dot`: Diagram exporters
- :func:`build_explorer_html`: Build the standalone offline D3.js Design Explorer HTML page
"""

from __future__ import annotations

from .design_graph import read as read_design_graph
from .render import (
    DesignReport,
    analyze_code_traits,
    annotate_cell_lineage,
    build_explorer_html,
    canonical_ngrams,
    inspect_design,
    jaccard_similarity,
    layout_graph,
    load_archive_file,
    load_discovered_agents,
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
