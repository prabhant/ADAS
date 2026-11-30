#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0
"""Compose the ICLR Blogposts Track article and standalone Distill HTML blogpost.

Usage:
    .venv/bin/python visualization/build_blogpost.py

Builds:
  1. Standalone self-contained HTML blogpost at ./adas-after-a-year-blogpost.html
  2. ICLR 2026 Blogposts Track submission files inside ./2026/:
     - 2026/_posts/2026-04-27-adas-after-a-year.md
     - 2026/assets/bibliography/2026-04-27-adas-after-a-year.bib
     - 2026/assets/img/2026-04-27-adas-after-a-year/*.svg
     - 2026/assets/html/2026-04-27-adas-after-a-year/*.html
"""

from __future__ import annotations

import argparse
import html
import json
import logging
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import build_site  # noqa: E402
import render as viz_render  # noqa: E402

EXIT_SUCCESS = 0
EXIT_FAILURE = 1

SLUG = "2026-04-27-adas-after-a-year"
POST_TITLE = "ADAS after a year, findings and analysis"
POST_DESCRIPTION = (
    "A year after Automated Design of Agentic Systems, we evaluate 1,243 archived designs "
    "(1,133 designer-generated plus 110 random-recombination controls) across 52 designer "
    "searches and 4 random controls spanning open-weight vLLM panels and hosted GitHub "
    "Copilot campaigns on MMLU, MGSM, DROP, GPQA, ARC, and new unsaturated DROP-hard and "
    "ARC-hard v2 splits. Against Self-Consistency 31 of 52 searches appear to win, yet "
    "against the strongest single-call or seed baseline (pooling both Format-CoT runs) "
    "only 6 of 52 win, and a 2x2 designer-by-worker crossover shows a +8.2 vs +3.3 F1 "
    "worker-over-designer advantage (subject to Amendment 2 family and split-selection caveats)."
)

logger = logging.getLogger(__name__)

DESIGNER_SHORT = {
    "qwen30": "Qwen3-30B-A3B",
    "qwen35": "Qwen3.5-35B-A3B",
    "nano": "Nemotron-3-Nano",
    "oss20": "gpt-oss-20b",
    "oss120": "gpt-oss-120b",
    "super": "Nemotron-3-Super",
    "qwen14": "Qwen3-14B",
    "qwen27": "Qwen3.5-27B",
    "haiku": "Claude Haiku 5.5",
    "luna": "GPT-6 Luna",
    "sonnet": "Claude Sonnet 5.5",
    "random": "Random Recomb.",
    "gpt35": "GPT-3.5 (Original)",
    "seed": "Seed",
}

DESIGNER_ORDER = ["qwen30", "qwen35", "nano", "oss20", "oss120", "super", "qwen14", "qwen27"]

SHORT_REF = {
    "Self-Consistency with Chain-of-Thought": "Self-Consistency",
    "LLM Debate": "LLM Debate",
    "Quality-Diversity": "Quality-Diversity",
    "Chain-of-Thought": "Chain-of-Thought",
    "Self-Refine (Reflexion)": "Self-Refine",
    "Step-back Abstraction": "Step-Back",
    "Dynamic Assignment of Roles": "Dynamic Roles",
}

CITATIONS: list[dict[str, str]] = [
    {
        "key": "hu2024adas",
        "num": "1",
        "short": "Hu et al., 2025",
        "authors": "Hu, Shengran and Lu, Cong and Clune, Jeff",
        "title": "Automated Design of Agentic Systems",
        "venue": "International Conference on Learning Representations (ICLR)",
        "year": "2025",
        "url": "https://arxiv.org/abs/2408.08435",
    },
    {
        "key": "zhang2024aflow",
        "num": "2",
        "short": "Zhang et al., 2025",
        "authors": "Zhang, Jiayi and Xiang, Jinyu and Yu, Zhaoyang and Teng, Fengwei and Chen, Xionghui and Chen, Jiaqi and Zhuge, Mingchen and Cheng, Xin and Hong, Sirui and Wang, Jinlin and others",
        "title": "AFlow: Automating Agentic Workflow Generation",
        "venue": "International Conference on Learning Representations (ICLR)",
        "year": "2025",
        "url": "https://arxiv.org/abs/2410.10762",
    },
    {
        "key": "wei2022chain",
        "num": "3",
        "short": "Wei et al., 2022",
        "authors": "Wei, Jason and Wang, Xuezhi and Schuurmans, Dale and Bosma, Maarten and Ichter, Brian and Xia, Fei and Chi, Ed and Le, Quoc V and Zhou, Denny",
        "title": "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models",
        "venue": "Advances in Neural Information Processing Systems (NeurIPS)",
        "year": "2022",
        "url": "https://arxiv.org/abs/2201.11903",
    },
    {
        "key": "wang2023selfconsistency",
        "num": "4",
        "short": "Wang et al., 2023",
        "authors": "Wang, Xuezhi and Wei, Jason and Schuurmans, Dale and Le, Quoc and Chi, Ed and Narang, Sharan and Chowdhery, Aakanksha and Zhou, Denny",
        "title": "Self-Consistency Improves Chain of Thought Reasoning in Language Models",
        "venue": "International Conference on Learning Representations (ICLR)",
        "year": "2023",
        "url": "https://arxiv.org/abs/2203.11171",
    },
    {
        "key": "du2023improving",
        "num": "5",
        "short": "Du et al., 2024",
        "authors": "Du, Yilun and Li, Shuang and Torralba, Antonio and Tenenbaum, Joshua B and Mordatch, Igor",
        "title": "Improving Factuality and Reasoning in Language Models through Multiagent Debate",
        "venue": "International Conference on Machine Learning (ICML)",
        "year": "2024",
        "url": "https://arxiv.org/abs/2305.14325",
    },
    {
        "key": "madaan2023selfrefine",
        "num": "6",
        "short": "Madaan et al., 2023",
        "authors": "Madaan, Aman and Tandon, Niket and Gupta, Prakhar and Hallinan, Skyler and Gao, Luyu and Wiegreffe, Sarah and Alon, Uri and Dziri, Nouha and Prabhumoye, Shrimai and Yang, Yiming and others",
        "title": "Self-Refine: Iterative Refinement with Self-Feedback",
        "venue": "Advances in Neural Information Processing Systems (NeurIPS)",
        "year": "2023",
        "url": "https://arxiv.org/abs/2303.17651",
    },
    {
        "key": "shinn2023reflexion",
        "num": "7",
        "short": "Shinn et al., 2023",
        "authors": "Shinn, Noah and Cassano, Federico and Gopinath, Ashwin and Narasimhan, Karthik and Yao, Shunyu",
        "title": "Reflexion: Language Agents with Verbal Reinforcement Learning",
        "venue": "Advances in Neural Information Processing Systems (NeurIPS)",
        "year": "2023",
        "url": "https://arxiv.org/abs/2303.11366",
    },
    {
        "key": "zheng2023take",
        "num": "8",
        "short": "Zheng et al., 2024",
        "authors": "Zheng, Huaixiu Steven and Mishra, Swaroop and Chen, Xinyun and Cheng, Heng-Tze and Chi, Ed H and Le, Quoc V and Zhou, Denny",
        "title": "Take a Step Back: Evoking Reasoning via Abstraction in Large Language Models",
        "venue": "International Conference on Learning Representations (ICLR)",
        "year": "2024",
        "url": "https://arxiv.org/abs/2310.06117",
    },
    {
        "key": "pugh2016quality",
        "num": "9",
        "short": "Pugh et al., 2016",
        "authors": "Pugh, Justin K and Soros, Lisa B and Stanley, Kenneth O",
        "title": "Quality Diversity: A New Frontier for Evolutionary Computation",
        "venue": "Frontiers in Robotics and AI",
        "year": "2016",
        "url": "https://doi.org/10.3389/frobt.2016.00040",
    },
    {
        "key": "hendrycks2021measuring",
        "num": "10",
        "short": "Hendrycks et al., 2021",
        "authors": "Hendrycks, Dan and Burns, Collin and Basart, Steven and Zou, Andy and Mazeika, Mantas and Song, Dawn and Steinhardt, Jacob",
        "title": "Measuring Massive Multitask Language Understanding",
        "venue": "International Conference on Learning Representations (ICLR)",
        "year": "2021",
        "url": "https://arxiv.org/abs/2009.03300",
    },
    {
        "key": "shi2023language",
        "num": "11",
        "short": "Shi et al., 2023",
        "authors": "Shi, Freda and Suzgun, Mirac and Freitag, Markus and Wang, Xuezhi and Srivats, Suraj and Vosoughi, Soroush and Chung, Hyung Won and Tay, Yi and Ruder, Sebastian and Zhou, Denny and others",
        "title": "Language Models are Multilingual Chain-of-Thought Reasoners",
        "venue": "International Conference on Learning Representations (ICLR)",
        "year": "2023",
        "url": "https://arxiv.org/abs/2210.03057",
    },
    {
        "key": "dua2019drop",
        "num": "12",
        "short": "Dua et al., 2019",
        "authors": "Dua, Dheeru and Wang, Yizhong and Dasigi, Pradeep and Stanovsky, Gabriel and Singh, Sameer and Gardner, Matt",
        "title": "DROP: A Reading Comprehension Benchmark Requiring Discrete Reasoning Over Paragraphs",
        "venue": "Conference of the North American Chapter of the Association for Computational Linguistics (NAACL)",
        "year": "2019",
        "url": "https://arxiv.org/abs/1903.00161",
    },
    {
        "key": "rein2024gpqa",
        "num": "13",
        "short": "Rein et al., 2024",
        "authors": "Rein, David and Hou, Betty Li and Stickland, Asa Cooper and Petty, Jackson and Pang, Richard Yuanzhe and Dirani, Julien and Michael, Julian and Bowman, Samuel R",
        "title": "GPQA: A Graduate-Level Google-Proof Q&A Benchmark",
        "venue": "Conference on Language Modeling (COLM)",
        "year": "2024",
        "url": "https://arxiv.org/abs/2311.12022",
    },
    {
        "key": "chollet2019measure",
        "num": "14",
        "short": "Chollet, 2019",
        "authors": "Chollet, Francois",
        "title": "On the Measure of Intelligence",
        "venue": "arXiv preprint arXiv:1911.01547",
        "year": "2019",
        "url": "https://arxiv.org/abs/1911.01547",
    },
    {
        "key": "augsten2005approximate",
        "num": "15",
        "short": "Augsten et al., 2005",
        "authors": "Augsten, Nikolaus and Bohlen, Michael and Gamper, Johann",
        "title": "Approximate Joins for Data-Centric XML",
        "venue": "IEEE International Conference on Data Engineering (ICDE)",
        "year": "2005",
        "url": "https://doi.org/10.1109/ICDE.2005.22",
    },
    {
        "key": "shervashidze2011weisfeiler",
        "num": "16",
        "short": "Shervashidze et al., 2011",
        "authors": "Shervashidze, Nino and Schweitzer, Pascal and Van Leeuwen, Erik Jan and Mehlhorn, Kurt and Borgwardt, Karsten M",
        "title": "Weisfeiler-Lehman Graph Kernels",
        "venue": "Journal of Machine Learning Research (JMLR)",
        "year": "2011",
        "url": "https://www.jmlr.org/papers/v12/shervashidze11a.html",
    },
    {
        "key": "warner2024modernbert",
        "num": "17",
        "short": "Warner et al., 2024",
        "authors": "Warner, Benjamin and Chaffin, Antoine and Clavie, Benjamin and Weller, Orion and Hallstrom, Oskar and Taghadouini, Said and Gallagher, Alexis and Biswas, Raja and Ladhak, Faisal and Aarsen, Tom and others",
        "title": "Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder for Fast, Memory Efficient, and Long Context Finetuning and Inference",
        "venue": "arXiv preprint arXiv:2412.13663",
        "year": "2024",
        "url": "https://arxiv.org/abs/2412.13663",
    },
    {
        "key": "sutton2019bitter",
        "num": "18",
        "short": "Sutton, 2019",
        "authors": "Sutton, Richard",
        "title": "The Bitter Lesson",
        "venue": "Incomplete Ideas",
        "year": "2019",
        "url": "http://www.incompleteideas.net/IncIdeas/BitterLesson.html",
    },
]

CITE_BY_KEY = {c["key"]: c for c in CITATIONS}


SHARED_WIDGET_CSS = """
:root {
  color-scheme: light;
  --viz-bg: #fdfcfa;
  --viz-bg-soft: #f4f1ea;
  --viz-surface: #ffffff;
  --viz-border: #e4e0d8;
  --viz-border-strong: #a1a1aa;
  --viz-ink: #18181b;
  --viz-ink-muted: #52525b;
  --viz-accent: #b11f4b;
  --viz-accent-soft: rgba(177, 31, 75, 0.10);
  --viz-good: #15803d;
  --viz-bad: #dc2626;
  --viz-shadow: 0 12px 32px rgba(0, 0, 0, 0.12);
}
html[data-theme="dark"] {
  color-scheme: dark;
  --viz-bg: #18181b;
  --viz-bg-soft: #27272a;
  --viz-surface: #1f1f23;
  --viz-border: #3f3f46;
  --viz-border-strong: #71717a;
  --viz-ink: #f4f4f5;
  --viz-ink-muted: #a1a1aa;
  --viz-accent: #fb7185;
  --viz-accent-soft: rgba(251, 113, 133, 0.14);
  --viz-good: #4ade80;
  --viz-bad: #f87171;
  --viz-shadow: 0 14px 36px rgba(0, 0, 0, 0.45);
}
.viz-box {
  background: var(--viz-surface);
  border: 1px solid var(--viz-border);
  border-radius: 12px;
  padding: 18px 20px;
  margin: 22px 0;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  color: var(--viz-ink);
}
.viz-header {
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  gap: 14px;
  flex-wrap: wrap;
  margin-bottom: 10px;
}
.viz-title {
  font-size: 15px;
  font-weight: 700;
  margin: 0;
  color: var(--viz-ink);
}
.viz-controls, .viz-controls-sub {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  align-items: center;
}
.viz-seg {
  display: inline-flex;
  flex-wrap: wrap;
  gap: 2px;
  padding: 3px;
  border-radius: 8px;
  background: var(--viz-bg-soft);
  border: 1px solid var(--viz-border);
}
.viz-seg-btn {
  border: 0;
  background: transparent;
  color: var(--viz-ink-muted);
  font-size: 12px;
  font-weight: 600;
  padding: 5px 10px;
  border-radius: 6px;
  cursor: pointer;
}
.viz-seg-btn[aria-pressed="true"] {
  background: var(--viz-accent);
  color: #ffffff;
}
html[data-theme="dark"] .viz-seg-btn[aria-pressed="true"] {
  color: #18181b;
}
.viz-select {
  background: var(--viz-surface);
  color: var(--viz-ink);
  border: 1px solid var(--viz-border);
  border-radius: 7px;
  padding: 6px 10px;
  font-size: 12.5px;
  max-width: 100%;
}
.viz-summary {
  font-size: 12.5px;
  line-height: 1.5;
  color: var(--viz-ink-muted);
  margin: 6px 0 12px;
}
.viz-split {
  display: grid;
  grid-template-columns: minmax(0, 1.35fr) minmax(0, 1fr);
  gap: 18px;
  align-items: start;
}
@media (max-width: 820px) {
  .viz-split { grid-template-columns: 1fr; }
}
.viz-mini-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(195px, 1fr));
  gap: 10px;
}
.viz-mini-card {
  border: 1px solid var(--viz-border);
  border-radius: 8px;
  padding: 8px 10px;
  background: var(--viz-bg);
}
.viz-mini-head {
  display: flex;
  justify-content: space-between;
  gap: 6px;
  font-size: 11px;
  margin-bottom: 4px;
}
.viz-mini-head span {
  color: var(--viz-ink-muted);
  font-variant-numeric: tabular-nums;
}
.viz-kpi-row {
  display: flex;
  flex-wrap: wrap;
  gap: 12px;
  margin: 10px 0;
}
.viz-kpi-mini {
  background: var(--viz-bg);
  border: 1px solid var(--viz-border);
  border-radius: 8px;
  padding: 7px 11px;
  min-width: 110px;
}
.viz-kpi-mini span {
  display: block;
  font-size: 10.5px;
  color: var(--viz-ink-muted);
  text-transform: uppercase;
  letter-spacing: 0.4px;
}
.viz-kpi-mini strong {
  font-size: 13.5px;
  font-variant-numeric: tabular-nums;
}
.viz-arch-note {
  font-size: 12.5px;
  color: var(--viz-ink);
  background: var(--viz-accent-soft);
  border-left: 3px solid var(--viz-accent);
  padding: 8px 12px;
  border-radius: 0 6px 6px 0;
  margin: 8px 0 12px;
}
.viz-details-row {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 12px;
  margin-top: 10px;
}
@media (max-width: 760px) {
  .viz-details-row { grid-template-columns: 1fr; }
}
.viz-details-row details {
  border: 1px solid var(--viz-border);
  border-radius: 8px;
  padding: 8px 12px;
  background: var(--viz-bg);
}
.viz-details-row summary {
  cursor: pointer;
  font-size: 12px;
  font-weight: 600;
  color: var(--viz-ink-muted);
}
.viz-pre {
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 11px;
  line-height: 1.5;
  white-space: pre-wrap;
  overflow-wrap: anywhere;
  max-height: 220px;
  overflow: auto;
  margin: 8px 0 0;
  color: var(--viz-ink);
}
.viz-axis path, .viz-axis line { stroke: var(--viz-border); }
.viz-axis text { fill: var(--viz-ink-muted); font-size: 10.5px; }
.viz-grid line { stroke: var(--viz-border); stroke-dasharray: 2 4; }
.viz-grid path { display: none; }
.viz-label { fill: var(--viz-ink); font-size: 11px; }
.viz-muted { fill: var(--viz-ink-muted); font-size: 10.5px; }
.viz-num { fill: var(--viz-ink); font-size: 11px; font-variant-numeric: tabular-nums; }
.viz-group-label { fill: var(--viz-accent); font-size: 10px; font-weight: 700; letter-spacing: 0.9px; }
.viz-tooltip {
  position: fixed;
  z-index: 9999;
  pointer-events: none;
  max-width: 340px;
  padding: 8px 11px;
  border-radius: 8px;
  background: var(--viz-surface);
  color: var(--viz-ink);
  border: 1px solid var(--viz-border-strong);
  box-shadow: var(--viz-shadow);
  font: 11.5px/1.45 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  white-space: pre-line;
}
"""


def build_widget_payload(data: dict[str, Any], atlas: dict[str, Any], code_map: dict[str, Any]) -> dict[str, Any]:
    """Assemble compact JSON payloads for all 6 interactive blogpost figures."""
    # Figure 1: Campaign forest plot across all 35 searches + random controls
    fig1: dict[str, list[dict[str, Any]]] = {"strongest": [], "sc": []}
    panel_meta = {
        "mmlu": ("MMLU · Mistral-7B", "Self-Consistency with Chain-of-Thought"),
        "mgsm": ("MGSM · Qwen3-30B-A3B", "LLM Debate"),
        "drop": ("DROP · Mistral-7B", "Self-Consistency with Chain-of-Thought"),
        "arc": ("ARC · Phi-4", "Quality-Diversity"),
    }
    for exp in ("arc", "drop", "mgsm", "mmlu"):
        panel = data["panels"][exp]
        grp_label, strong_ref = panel_meta[exp]
        sc_ref = "Self-Consistency with Chain-of-Thought"
        pooled_note = "pooled" if panel["pooled"] else "same cell"
        cells_sorted = sorted(
            panel["cells"],
            key=lambda c: DESIGNER_ORDER.index(c["designer"]) if c["designer"] in DESIGNER_ORDER else 99,
        )
        for c in cells_sorted:
            lbl = DESIGNER_SHORT.get(c["designer"], c["designer"])
            if exp == "mgsm" and c["designer"] == "qwen30":
                lbl += " (self)"
            sub = f"{c['selectedName']} · gen {c['selectedGeneration']} · test {c['test']}%"
            fig1["strongest"].append(
                {
                    "arm": "vllm",
                    "group": grp_label,
                    "groupNote": f"vs {SHORT_REF[strong_ref]} ({pooled_note})",
                    "label": lbl,
                    "sub": sub,
                    "value": c["references"][strong_ref],
                }
            )
            fig1["sc"].append(
                {
                    "arm": "vllm",
                    "group": grp_label,
                    "groupNote": f"vs Self-Consistency ({pooled_note})",
                    "label": lbl,
                    "sub": sub,
                    "value": c["references"].get(sc_ref) or c["references"][strong_ref],
                }
            )

    cp = data["copilot"]
    for mode_key, field_key, ref_lbl in (
        ("strongest", "vsFormat", "Format-CoT"),
        ("sc", "vsSC", "Self-Consistency"),
    ):
        for r in cp["phase2"]:
            fig1[mode_key].append(
                {
                    "arm": "copilot",
                    "group": "Copilot DROP · Claude Haiku 5.5",
                    "groupNote": f"vs {ref_lbl} (300 test Qs)",
                    "label": f"Haiku self · rep {r['rep']}",
                    "sub": f"{r['selected']} · test {r['test']}%",
                    "value": r[field_key],
                }
            )
        for r in cp["effortSearch"]:
            if r["effort"].startswith("Default"):
                continue
            fig1[mode_key].append(
                {
                    "arm": "copilot",
                    "group": "Copilot DROP · Claude Haiku 5.5",
                    "groupNote": f"vs {ref_lbl} (300 test Qs)",
                    "label": f"Haiku self · effort {r['effort'].lower()}",
                    "sub": f"{r['selected']} · test {r['test']}%",
                    "value": r[field_key],
                }
            )
        rnd_h = next(r for r in cp["random"] if r["run"].startswith("Random"))
        fig1[mode_key].append(
            {
                "arm": "copilot",
                "group": "Copilot DROP · Claude Haiku 5.5",
                "label": "Random recombination (control)",
                "style": "control",
                "sub": "40 gens splicing seeds with no designer",
                "value": rnd_h[field_key],
            }
        )
        luna = cp["luna"]
        for r in luna["searches"]:
            who = "Luna self" if r["designer"] == "gpt-6-luna" else "Haiku→Luna"
            m_str = "seq" if r["mode"] == "seq" else "batch-3"
            fig1[mode_key].append(
                {
                    "arm": "copilot",
                    "group": "Copilot DROP · GPT-6 Luna",
                    "groupNote": f"vs {ref_lbl} (300 test Qs)",
                    "label": f"{who} · {m_str} {r['rep']}",
                    "sub": f"{r['selected']} · test {r['test']}%",
                    "value": r[field_key],
                }
            )
        for r in luna["effortSearch"]:
            fig1[mode_key].append(
                {
                    "arm": "copilot",
                    "group": "Copilot DROP · GPT-6 Luna",
                    "label": f"Luna self · effort {r['effort']}",
                    "sub": f"{r['selected']} · test {r['test']}%",
                    "value": r[field_key],
                }
            )
        fig1[mode_key].append(
            {
                "arm": "copilot",
                "group": "Copilot DROP · GPT-6 Luna",
                "label": "Random recombination (control)",
                "style": "control",
                "sub": "40 gens splicing seeds with no designer",
                "value": luna["random"][field_key],
            }
        )

        # Crossover campaign on unsaturated DROP-hard and ARC-hard v2
        xo = data["crossover"]
        xo_short = {"sonnet": "Sonnet", "haiku": "Haiku", "luna": "Luna"}
        for split, worker, grp, strong_k, strong_lbl in (
            ("drop", "luna", "Crossover DROP-hard · GPT-6 Luna", "vsControl", "Format-CoT"),
            ("drop", "sonnet", "Crossover DROP-hard · Claude Sonnet 5.5", "vsControl", "Format-CoT"),
            ("arc", "luna", "Crossover ARC-hard v2 · GPT-6 Luna", "vsBestSeed", "Best Seed (Self-Refine)"),
        ):
            xk = "vsSC" if mode_key == "sc" else strong_k
            note_lbl = "Self-Consistency" if mode_key == "sc" else strong_lbl
            for d_id in ("sonnet", "haiku", "luna"):
                for rep_id in ("a", "b"):
                    s = next(
                        (
                            item
                            for item in xo["searches"]
                            if item["split"] == split
                            and item["designer"] == d_id
                            and item["worker"] == worker
                            and item["rep"] == rep_id
                        ),
                        None,
                    )
                    if not s:
                        continue
                    who = f"{xo_short[d_id]} self" if d_id == worker else f"{xo_short[d_id]}→{xo_short[worker]}"
                    fig1[mode_key].append(
                        {
                            "arm": "crossover",
                            "group": grp,
                            "groupNote": f"vs {note_lbl}",
                            "label": f"{who} · rep {rep_id}",
                            "sub": f"{s['selectedName']} · gen {s['selectedGen']} · test {s['test']:.1f}%",
                            "value": s[xk],
                        }
                    )
            if worker == "luna":
                rnd_x = xo["random"][split]
                fig1[mode_key].append(
                    {
                        "arm": "crossover",
                        "group": grp,
                        "label": "Random recombination (control)",
                        "style": "control",
                        "sub": f"15 gens no designer · test {rnd_x['test']:.1f}%",
                        "value": rnd_x[xk],
                    }
                )

    # Figure 2: Open-weight panels
    panels_out: dict[str, Any] = {}
    labels_map = {"arc": "ARC", "drop": "DROP", "mgsm": "MGSM", "mmlu": "MMLU"}
    for exp in ("arc", "drop", "mgsm", "mmlu"):
        p = data["panels"][exp]
        cells_sorted = sorted(
            p["cells"],
            key=lambda c: DESIGNER_ORDER.index(c["designer"]) if c["designer"] in DESIGNER_ORDER else 99,
        )
        panels_out[exp] = {
            "label": labels_map[exp],
            "worker": p["worker"],
            "strongestShort": SHORT_REF.get(p["strongest"], p["strongest"]),
            "spearman": p["spearman"],
            "spearmanN": p["spearmanN"],
            "brokenThreshold": p["brokenThreshold"],
            "cells": [
                {
                    "cell": c["cell"],
                    "designer": c["designer"],
                    "designerShort": DESIGNER_SHORT.get(c["designer"], c["designer"]),
                    "selectedGeneration": c["selectedGeneration"],
                    "test": c["test"],
                }
                for c in cells_sorted
            ],
            "designs": [
                {
                    "cell": d["cell"],
                    "designerShort": DESIGNER_SHORT.get(d["designer"], d["designer"]),
                    "name": d["name"],
                    "generation": d["generation"],
                    "seed": d["seed"],
                    "selected": d["selected"],
                    "validation": d["validation"],
                    "test": d["test"],
                    "calls": d["calls"],
                    "significance": d["significance"],
                    "vsStrongest": d["vsStrongest"],
                }
                for d in p["designs"]
            ],
        }

    # Figure 3: Curated showcase architectures
    by_id = {d["id"]: d for d in atlas["designs"]}
    showcase_specs = [
        (
            "cpx_a_gpt-6-luna_for_gpt-6-luna_a/g9/a9",
            "ARC-hard v2 · Luna self",
            "Highest-scoring crossover design (92.3% test, +9.9 over best seed Self-Refine, +20.4 over 1-call control; 0/142 with worker disabled). Poses each task across all 8 dihedral rotations/reflections, maps synthesized programs back, and repairs once (caveat: 1 frame inverts ARC-hard v2's symmetry relabeling).",
        ),
        (
            "cpx_a_claude-sonnet-5.5_for_gpt-6-luna_a/g3/a3",
            "ARC-hard v2 · Sonnet→Luna",
            "Stronger designer helping weaker worker (90.8% test, +8.5 over best seed, +19.0 over 1-call control; 0/142 worker-free). Independently invented leave-one-out cross-validation over demonstration pairs before cross-pollinated consensus.",
        ),
        (
            "cpx_d_claude-sonnet-5.5_for_claude-sonnet-5.5_b/g9/a9",
            "DROP-hard · Sonnet self",
            "First clear Copilot win over pooled 1-call Format-CoT (+6.2 F1 [+3.1, +9.3], 82.8% test vs 76.6% pooled Format-CoT, at 5.26 credits/q; note uneven claude-sonnet-5 double-billing and pending worker-free audit). Runs dual independent reasoning pipelines reconciled by an exemplar-guided normalizer.",
        ),
        (
            "par_qwen3.5-35b-a3b_a/g17/a18",
            "ARC · Phi-4",
            "Largest open-weight search gain (+15.1 over best pooled seed QD; 36.0% test). Uses 8 feedback-driven worker calls and 45.4 calls/task with zero worker-free shortcuts.",
        ),
        (
            "par_qwen3.5-27b_a/g10/a11",
            "ARC · Phi-4",
            "Cost-efficient genuine ARC winner (+9.4 over pooled QD; 30.3% test at 9.0 calls/task). Builds a cell-by-cell majority-vote grid across diverse transform programs before refining.",
        ),
        (
            "par_gpt-oss-120b_a/g18/a23",
            "ARC · Phi-4",
            "Designer-as-solver shortcut: embeds a 278-statement deterministic BFS over geometric and color primitives inside forward(), solving 7 of 60 test tasks (11.7%) with zero worker calls.",
        ),
        (
            "pdr_qwen3.5-27b_a/g28/a30",
            "DROP · Mistral-7B",
            "Only open-weight DROP winner (+5.6 over Debate, +5.0 over Format-CoT in Control A; 46.1% F1). Three typed experts debate for two rounds; scores 0.0% without the worker.",
        ),
        (
            "cp2_claude-haiku-5.5_drop_claude-haiku-5.5_a/g7/a7",
            "Copilot DROP · Haiku 5.5",
            "Replicate a winner (95.1% F1, +14.7 over SC, +0.3 vs 1-call Format-CoT). Programmatic 52-statement design reimplementing DROP's token-F1 normalization for Minimum Bayes Risk voting.",
        ),
        (
            "cp2_claude-haiku-5.5_drop_claude-haiku-5.5_b/g21/a21",
            "Copilot DROP · Haiku 5.5",
            "Replicate b winner (93.4% F1, +12.8 over SC, -1.4 vs Format-CoT). Same designer and prompt as replicate a, yet purely prompt-driven (17 statements, loop depth 0) instructing verbatim span extraction.",
        ),
        (
            "cpl_batch3_claude-haiku-5.5_drop_gpt-6-luna_b/r2/p0/a4",
            "Copilot DROP · Haiku→Luna",
            "Best stock DROP search on GPT-6 Luna (93.9% F1, +25.4 over SC, -0.2 vs Format-CoT), discovered in round 2 of 3-proposals-per-round batch search.",
        ),
        (
            "pmg_qwen3.5-35b-a3b_a/g10/a10",
            "MGSM · Qwen3-30B-A3B",
            "Top MGSM test selection (90.2% test): beats Self-Consistency (+2.9) only by matching hand-designed LLM Debate (+0.1 [-1.4, +1.6]) at more than double Debate's calls.",
        ),
        (
            "pmg_nemotron-3-nano-30b_a/g23/a28",
            "MGSM Failure · Qwen3-30B",
            "Illustrates the silent answer-first failure mode: declares output_fields=['answer', 'thinking', 'confidence'], forcing the worker to commit to a number before reasoning (44.6% test, -46.9 vs Debate).",
        ),
        (
            "mgsm-10",
            "Original GPT-3.5 · MGSM",
            "Validation-selected MGSM winner from the original ADAS GPT-3.5 archive (gen 4, 53.4% test vs 39.0% Debate).",
        ),
    ]
    showcase = []
    for did, tag, takeaway in showcase_specs:
        d = by_id.get(did)
        if not d:
            continue
        c_entry = code_map.get(d["hash"], {})
        showcase.append(
            {
                "id": did,
                "tag": tag,
                "name": d["name"],
                "designer": DESIGNER_SHORT.get(d["designer"], d["designer"]),
                "generation": d["generation"],
                "validation": d["validation"],
                "test": d["test"],
                "calls": d["calls"],
                "takeaway": takeaway,
                "graph": atlas["graphs"][d["hash"]],
                "thought": c_entry.get("thought", ""),
                "code": c_entry.get("code", ""),
            }
        )

    # Figure 4: Native reasoning vs Forced JSON
    arc4k_by_w = {r["worker"].split(" (")[0]: r for r in data["reported"]["arc4k"]["rows"]}
    arc_reasoning = []
    trunc_notes = {
        "Nemotron-3-Nano": "45% + 13% missing",
        "Qwen3-30B-A3B": "42% truncated",
        "Qwen3.5-27B": "22% truncated",
        "Phi-4": "<1% truncated",
    }
    for r in data["reported"]["arcNative"]["rows"]:
        w_key = r["worker"].split(" (")[0]
        old = arc4k_by_w.get(w_key)
        best_old = max(old["refine"], old["debate"], old["sc"], old["qd"]) if old else None
        best_nat = max(r["refine"], r["debate"], r["sc"], r["qd"])
        is_phi = w_key == "Phi-4"
        arc_reasoning.append(
            {
                "worker": w_key,
                "jsonCot": old["cot"] if old else r["cot"],
                "jsonBest": best_old if best_old is not None else best_nat,
                "nativeCot": None if is_phi else r["cot"],
                "nativeBest": None if is_phi else best_nat,
                "trunc": trunc_notes.get(w_key, ""),
            }
        )

    mgsm_reasoning = [
        {
            "agent": r["agent"],
            "short": SHORT_REF.get(r["agent"], r["agent"]),
            "testJson": r["testJson"],
            "testNative": r["testNative"],
            "nativeVsJson": r["nativeVsJson"],
            "calls": r["calls"],
            "tokens": r["tokens"],
        }
        for r in data["controls"]["b"]["rows"]
    ]

    # Figure 5: Copilot Pareto, Luna 8-search, Transfer & Format
    pareto_pts = []
    label_offsets = {
        "Haiku 5.5 CoT": (9, 4, "start", False),
        "Haiku 5.5 Format-CoT": (6, -13, "start", True),
        "GPT-6.1 Sol CoT": (9, 4, "start", False),
        "GPT-6.1 Sol Format-CoT": (0, -11, "middle", True),
        "Sonnet 5.5 CoT": (-10, 4, "end", False),
        "Sonnet 5.5 Format-CoT": (-8, -8, "end", False),
        "Searched rep a (6 calls)": (10, -7, "start", False),
        "Searched rep b (5 calls)": (-10, 18, "end", False),
        "Search low effort": (9, 4, "start", False),
        "Search high effort": (-10, 5, "end", False),
    }
    short_w = {
        "claude-haiku-5.5": "Haiku 5.5",
        "gpt-6.1-sol": "GPT-6.1 Sol",
        "claude-sonnet-5.5": "Sonnet 5.5",
    }
    for r in cp["plain"]:
        sw = short_w.get(r["worker"], r["worker"])
        for kind, lbl, val in (
            ("cot", f"{sw} CoT", r["cot"]),
            ("format", f"{sw} Format-CoT", r["format"]),
        ):
            dx, dy, anc, on_f = label_offsets.get(lbl, (8, 4, "start", False))
            pareto_pts.append(
                {
                    "label": lbl,
                    "f1": val,
                    "credits": r["credits"],
                    "kind": kind,
                    "dx": dx,
                    "dy": dy,
                    "anchor": anc,
                    "onFront": on_f,
                }
            )
    for r in cp["phase2"]:
        lbl = f"Searched rep {r['rep']} ({int(r['calls'])} calls)"
        dx, dy, anc, on_f = label_offsets.get(lbl, (8, 4, "start", False))
        pareto_pts.append(
            {
                "label": lbl,
                "f1": r["test"],
                "credits": r["credits"],
                "kind": "design",
                "dx": dx,
                "dy": dy,
                "anchor": anc,
                "onFront": on_f,
            }
        )
    for r in cp["effortSearch"]:
        if r["effort"].startswith("Default"):
            continue
        lbl = f"Search {r['effort'].lower()} effort"
        dx, dy, anc, on_f = label_offsets.get(lbl, (8, 4, "start", False))
        pareto_pts.append(
            {
                "label": lbl,
                "f1": r["test"],
                "credits": r["credits"],
                "kind": "design",
                "dx": dx,
                "dy": dy,
                "anchor": anc,
                "onFront": on_f,
            }
        )

    luna_rows = []
    for grp, key in (
        ("Against Self-Consistency (8/8 clear +5 F1)", "vsSC"),
        ("Against 1-Call Format-CoT (0/8 win, 6/8 lose)", "vsFormat"),
    ):
        for r in cp["luna"]["searches"]:
            who = "Luna self" if r["designer"] == "gpt-6-luna" else "Haiku→Luna"
            luna_rows.append(
                {
                    "group": grp,
                    "label": f"{who} · {r['mode']} {r['rep']}",
                    "sub": f"{r['selected']} · test {r['test']}%",
                    "value": r[key],
                }
            )

    transfer_format_rows = []
    for r in cp["transfer"]:
        if "source" in r["worker"]:
            continue
        transfer_format_rows.append(
            {
                "group": "Cross-Worker Transfer vs Self-Consistency (Apparent Gain)",
                "label": f"Haiku MBR → {r['worker']}",
                "sub": f"Design {r['design']}% vs SC {r['sc']}%",
                "value": r["vsSC"],
            }
        )
    for r in cp["luna"]["transfer"]:
        transfer_format_rows.append(
            {
                "group": "Cross-Worker Transfer vs Self-Consistency (Apparent Gain)",
                "label": f"Luna Contract → {r['worker']}",
                "sub": f"Design {r['design']}% vs SC {r['sc']}%",
                "value": r["vsSC"],
            }
        )
    for r in cp["transfer"]:
        if "source" in r["worker"]:
            continue
        transfer_format_rows.append(
            {
                "group": "Same Transferred Designs vs 1-Call Format-CoT (True Deficit)",
                "label": f"Haiku MBR → {r['worker']}",
                "sub": f"Design {r['design']}% vs Format-CoT {r['format']}%",
                "value": r["vsFormat"],
            }
        )
    for r in cp["luna"]["transfer"]:
        transfer_format_rows.append(
            {
                "group": "Same Transferred Designs vs 1-Call Format-CoT (True Deficit)",
                "label": f"Luna Contract → {r['worker']}",
                "sub": f"Design {r['design']}% vs Format-CoT {r['format']}%",
                "value": r["vsFormat"],
            }
        )
    ctl_a_fmt = data["controls"]["a"]["contrasts"]["Format-CoT vs CoT"]
    transfer_format_rows.append(
        {
            "group": "1-Call Format-CoT Minus Stock CoT on DROP",
            "label": "Mistral-7B (open vLLM)",
            "sub": "Control A, 800 test questions",
            "value": ctl_a_fmt,
        }
    )
    for r in cp["plain"]:
        transfer_format_rows.append(
            {
                "group": "1-Call Format-CoT Minus Stock CoT on DROP",
                "label": r["worker"],
                "sub": f"CoT {r['cot']}% → Format-CoT {r['format']}%",
                "value": r["gain"],
            }
        )

    # Figure 6: Failures + Design Space
    broken_heat = []
    for d_key in DESIGNER_ORDER:
        row_obj: dict[str, Any] = {"designer": DESIGNER_SHORT[d_key]}
        for exp in ("mmlu", "mgsm", "drop"):
            cell = next((c for c in data["panels"][exp]["cells"] if c["designer"] == d_key), None)
            row_obj[exp] = cell["broken"] if cell else None
        broken_heat.append(row_obj)

    sp = atlas["space"]
    by_hash: dict[str, list[dict[str, Any]]] = {}
    for d in atlas["designs"]:
        by_hash.setdefault(d["hash"], []).append(d)

    layer_shorts = {
        "code": ("ModernBERT Code", "Code"),
        "prompts": ("MiniLM Prompts", "Prompts"),
        "rationale": ("Designer Rationale", "Rationale"),
        "tokens": ("Code Tokens (TF-IDF)", "Tokens"),
        "tree": ("AST pq-grams", "AST Tree"),
        "graph": ("Dataflow Graph (WL)", "Graph WL"),
        "structural": ("Rule-Based AST", "Structural"),
    }
    maps_out: dict[str, list[dict[str, Any]]] = {}
    for lid in ("code", "prompts", "rationale", "tokens", "tree", "graph", "structural"):
        m = sp["maps"]["all"].get(lid)
        if not m:
            continue
        pts_list = []
        for h, xv, yv in zip(m["hashes"], m["x"], m["y"]):
            members = by_hash.get(h, [])
            if not members:
                continue
            rep = next((x for x in members if not x["seed"] and x["selected"]), None) or next(
                (x for x in members if not x["seed"]), members[0]
            )
            exp_tag = (
                "seed"
                if rep["seed"] and any(x["experiment"] != rep["experiment"] for x in members)
                else ("gpt35" if rep["experiment"].startswith("gpt35") else rep["experiment"])
            )
            s_info = sp["designs"].get(rep["id"], {})
            kind = "seed" if rep["seed"] else ("dup" if s_info.get("duplicate") else ("prompt" if s_info.get("promptOnly") else "new"))
            pts_list.append(
                {
                    "x": round(float(xv), 3),
                    "y": round(float(yv), 3),
                    "name": rep["name"],
                    "exp": exp_tag,
                    "designer": DESIGNER_SHORT.get(rep["designer"], rep["designer"]),
                    "val": rep["validation"],
                    "test": rep["test"],
                    "seed": bool(rep["seed"]),
                    "selected": any(x["selected"] for x in members if not x["seed"]),
                    "kind": kind,
                }
            )
        maps_out[lid] = pts_list

    fp_all = sp["fingerprints"]["all"]
    fp_rows = []
    for lid in ("rationale", "tokens", "code", "tree", "structural", "prompts", "graph"):
        if lid not in fp_all:
            continue
        lbl, sh = layer_shorts[lid]
        v = fp_all[lid]
        fp_rows.append(
            {
                "id": lid,
                "label": lbl,
                "short": sh,
                "obs": v["designerCross"],
                "nullVal": v["designerCrossNull"],
                "expObs": v["experimentCross"],
            }
        )

    # Crossover Figure payload (DROP-hard 2x2, 16-search forest, 8-layer Designer vs Worker 5-NN, Leaderboard)
    xo = data["crossover"]
    xo_short = {"sonnet": "Sonnet", "haiku": "Haiku", "luna": "Luna"}
    xo_bands = []
    for w_id, w_lbl in (("luna", "Luna"), ("sonnet", "Sonnet")):
        ag = next(
            a for a in xo["references"]["drop"][w_id]["agents"] if "minimal answer format" in a["name"]
        )
        xo_bands.append({"w": w_id, "label": w_lbl, "lo": min(ag["run"], ag["rerun"]), "hi": max(ag["run"], ag["rerun"])})

    xo_drop_pts = []
    for s in xo["searches"]:
        if s["split"] != "drop":
            continue
        who = f"{xo_short[s['designer']]} self" if s["designer"] == s["worker"] else f"{xo_short[s['designer']]}→{xo_short[s['worker']]}"
        xo_drop_pts.append(
            {
                "designer": s["designer"],
                "worker": s["worker"],
                "rep": s["rep"],
                "label": who,
                "selectedName": s["selectedName"],
                "gen": s["selectedGen"],
                "test": s["test"],
                "vsControl": s["vsControl"],
                "calls": s["calls"],
                "credits": s["credits"],
            }
        )

    def _xo_cmp(split_k: str, worker_k: str, a_k: str, b_k: str) -> dict[str, float] | None:
        for c_row in xo["comparisons"]:
            if c_row["split"] == split_k and c_row["worker"] == worker_k and c_row["rep"] == "mean":
                if c_row["a"] == a_k and c_row["b"] == b_k:
                    return c_row["delta"]
                if c_row["a"] == b_k and c_row["b"] == a_k:
                    d = c_row["delta"]
                    return {"estimate": -d["estimate"], "low": -d["high"], "high": -d["low"]}
        return None

    eff = xo["effects"]
    xo_effect_rows = [
        {
            "group": "DROP-hard 2×2 Main Effects & Interaction",
            "label": "Worker (Sonnet − Luna)",
            "sub": "Mean over Haiku & Sonnet designers",
            "value": eff["worker"],
        },
        {
            "group": "DROP-hard 2×2 Main Effects & Interaction",
            "label": "Designer (Sonnet − Haiku)",
            "sub": "Mean over Luna & Sonnet workers",
            "value": eff["designer"],
        },
        {
            "group": "DROP-hard 2×2 Main Effects & Interaction",
            "label": "Interaction",
            "sub": "Designer gain on Sonnet minus on Luna",
            "value": eff["interaction"],
        },
        {
            "group": "Key Replicate-Averaged Contrasts",
            "label": "DROP-hard Luna: Sonnet − Haiku",
            "sub": "Stronger vs lightweight designer on weak worker",
            "value": _xo_cmp("drop", "luna", "sonnet", "haiku"),
        },
        {
            "group": "Key Replicate-Averaged Contrasts",
            "label": "DROP-hard Sonnet: Haiku − Sonnet",
            "sub": "Weaker vs matched designer on strong worker",
            "value": _xo_cmp("drop", "sonnet", "haiku", "sonnet"),
        },
        {
            "group": "Key Replicate-Averaged Contrasts",
            "label": "DROP-hard Luna: Haiku − Luna",
            "sub": "Outside Claude designer vs Luna self-design",
            "value": _xo_cmp("drop", "luna", "haiku", "luna"),
        },
        {
            "group": "Key Replicate-Averaged Contrasts",
            "label": "ARC-hard v2 Luna: Sonnet − Haiku",
            "sub": "Stronger vs lightweight designer on ARC",
            "value": _xo_cmp("arc", "luna", "sonnet", "haiku"),
        },
        {
            "group": "Key Replicate-Averaged Contrasts",
            "label": "ARC-hard v2 Luna: Sonnet − Luna",
            "sub": "Frontier Claude vs lightweight Luna self-design",
            "value": _xo_cmp("arc", "luna", "sonnet", "luna"),
        },
    ]

    xo_forest: dict[str, list[dict[str, Any]]] = {"vsControl": [], "vsBestSeed": []}
    for f_key in ("vsControl", "vsBestSeed"):
        for split_k, worker_k, grp_title in (
            ("drop", "luna", "DROP-hard · GPT-6 Luna Worker"),
            ("drop", "sonnet", "DROP-hard · Claude Sonnet 5.5 Worker"),
            ("arc", "luna", "ARC-hard v2 · GPT-6 Luna Worker"),
        ):
            ctrl_note = (
                ("vs 1-call Format-CoT" if split_k == "drop" else "vs 1-call Format-Explicit Code CoT")
                if f_key == "vsControl"
                else "vs Best Multi-Call Seed"
            )
            for d_id in ("sonnet", "haiku", "luna"):
                for rep_id in ("a", "b"):
                    s = next(
                        (
                            item
                            for item in xo["searches"]
                            if item["split"] == split_k
                            and item["designer"] == d_id
                            and item["worker"] == worker_k
                            and item["rep"] == rep_id
                        ),
                        None,
                    )
                    if not s:
                        continue
                    who = f"{xo_short[d_id]} self" if d_id == worker_k else f"{xo_short[d_id]}→{xo_short[worker_k]}"
                    xo_forest[f_key].append(
                        {
                            "group": grp_title,
                            "groupNote": ctrl_note,
                            "label": f"{who} · rep {rep_id}",
                            "sub": f"{s['selectedName']} (gen {s['selectedGen']}) · test {s['test']:.1f}%",
                            "value": s[f_key],
                        }
                    )
            if worker_k == "luna":
                rnd_s = xo["random"][split_k]
                xo_forest[f_key].append(
                    {
                        "group": grp_title,
                        "label": "Random recombination (control)",
                        "style": "control",
                        "sub": f"No designer · test {rnd_s['test']:.1f}%",
                        "value": rnd_s[f_key],
                    }
                )

    dw_raw = sp.get("designerWorker", {})
    dw_layer_names = [
        ("code", "Code"),
        ("prompts", "Prompts"),
        ("rationale", "Rationale"),
        ("tokens", "Tokens"),
        ("graph", "Graph WL"),
        ("tree", "AST Tree"),
        ("structural", "Rule AST"),
        ("behaviour", "Behaviour"),
    ]
    dw_rows = [
        {"id": lid, "short": s_lbl, "shares": dw_raw["layers"][lid]["shares"]}
        for lid, s_lbl in dw_layer_names
        if lid in dw_raw.get("layers", {})
    ]

    lb_order = data["leaderboard"]["open"]
    lb_out: dict[str, list[dict[str, Any]]] = {}
    for t_key in ("mmlu", "mgsm"):
        p_cells = [c for c in data["panels"][t_key]["cells"] if c["designer"] in lb_order]
        ranked = sorted(p_cells, key=lambda c: -c["test"])
        rank_map = {c["designer"]: idx + 1 for idx, c in enumerate(ranked)}
        cell_map = {c["designer"]: c for c in p_cells}
        lb_out[t_key] = [
            {
                "id": d_id,
                "short": DESIGNER_SHORT[d_id],
                "lbRank": idx + 1,
                "panelRank": rank_map[d_id],
                "test": cell_map[d_id]["test"],
                "share": round(100 * cell_map[d_id]["aboveSeedMean"][0] / cell_map[d_id]["aboveSeedMean"][1]),
            }
            for idx, d_id in enumerate(lb_order)
            if d_id in cell_map
        ]

    return {
        "fig1": fig1,
        "panels": panels_out,
        "showcase": showcase,
        "reasoning": {"arc": arc_reasoning, "mgsm": mgsm_reasoning},
        "copilotFig": {
            "pareto": pareto_pts,
            "lunaRows": luna_rows,
            "transferAndFormat": transfer_format_rows,
        },
        "xoverFig": {
            "bands": xo_bands,
            "dropPoints": xo_drop_pts,
            "effectRows": xo_effect_rows,
            "forest": xo_forest,
            "designerWorker": {"expected": dw_raw.get("expected", {}), "rows": dw_rows},
            "leaderboard": lb_out,
        },
        "spaceFig": {
            "fieldOrder": data["fieldOrder"],
            "brokenHeat": broken_heat,
            "layers": [{"id": k, "label": v[0]} for k, v in layer_shorts.items() if k in maps_out],
            "maps": maps_out,
            "fingerprints": fp_rows,
        },
    }


def export_static_svgs(atlas: dict[str, Any], out_dir: Path) -> dict[str, str]:
    """Render static Sugiyama SVG diagrams via visualization.render.render_svg."""
    out_dir.mkdir(parents=True, exist_ok=True)
    by_id = {d["id"]: d for d in atlas["designs"]}
    targets = [
        (
            "arch_arc_qwen35.svg",
            "par_qwen3.5-35b-a3b_a/g17/a18",
            "ARC Winner: Diagnostic Progressive Verification",
            "Qwen3.5-35B-A3B · gen 17 · Phi-4 worker · 36.0% test (+15.1 vs Quality-Diversity) · 45.4 calls/task",
        ),
        (
            "arch_arc_oss120_bfs.svg",
            "par_gpt-oss-120b_a/g18/a23",
            "ARC Designer-as-Solver: Pruned BFS Primitive Search",
            "gpt-oss-120b · gen 18 · Solves 7/60 test tasks (11.7%) with zero worker calls before Phi-4 fallback",
        ),
        (
            "arch_drop_qwen27.svg",
            "pdr_qwen3.5-27b_a/g28/a30",
            "DROP Winner: Adaptive Type-Aware Debate",
            "Qwen3.5-27B · gen 28 · Mistral-7B worker · 46.1% test F1 (+5.6 vs Debate, +5.0 vs Format-CoT)",
        ),
        (
            "arch_copilot_haiku_mbr.svg",
            "cp2_claude-haiku-5.5_drop_claude-haiku-5.5_a/g7/a7",
            "Hosted DROP Winner: Token-F1 Minimum Bayes Risk Selection",
            "Claude Haiku 5.5 · gen 7 · 95.1% test F1 (+14.7 vs SC, +0.3 vs 1-call Format-CoT)",
        ),
        (
            "arch_xover_drop_sonnet.svg",
            "cpx_d_claude-sonnet-5.5_for_claude-sonnet-5.5_b/g9/a9",
            "DROP-hard Crossover Winner: Dual-Independent-Pipeline Reconciliation",
            "Claude Sonnet 5.5 self-design · gen 9 · 82.8% test F1 (+6.2 vs pooled 1-call Format-CoT, first clear Copilot win)",
        ),
        (
            "arch_xover_arc_dihedral.svg",
            "cpx_a_gpt-6-luna_for_gpt-6-luna_a/g9/a9",
            "ARC-hard v2 Crossover Winner: Dihedral-Frame Equivariant Synthesis",
            "GPT-6 Luna self-design · gen 9 · 92.3% test (+9.9 vs best seed, +20.4 vs 1-call control; 0/142 worker-free)",
        ),
        (
            "arch_mgsm_answer_first.svg",
            "pmg_nemotron-3-nano-30b_a/g23/a28",
            "Silent Failure Mode: Answer-Before-Reasoning Field Order",
            "Nemotron-3-Nano · MGSM gen 23 · output_fields=['answer', 'thinking', 'confidence'] · 44.6% test (-46.9 vs Debate)",
        ),
    ]
    svgs: dict[str, str] = {}
    for fname, did, title, sub in targets:
        d = by_id[did]
        graph = atlas["graphs"][d["hash"]]
        svg_text = viz_render.render_svg(graph, title=title, subtitle=sub, direction="LR", theme="light")
        (out_dir / fname).write_text(svg_text + "\n", encoding="utf-8")
        svgs[fname] = svg_text
    return svgs


def build_bibtex() -> str:
    """Format the BibTeX file for 2026/assets/bibliography/."""
    entries = []
    for c in CITATIONS:
        entries.append(
            f"@article{{{c['key']},\n"
            f"  title={{{c['title']}}},\n"
            f"  author={{{c['authors']}}},\n"
            f"  journal={{{c['venue']}}},\n"
            f"  year={{{c['year']}}},\n"
            f"  url={{{c['url']}}}\n"
            f"}}"
        )
    return "\n\n".join(entries) + "\n"


def render_widget_shell(fig_id: str, title: str, body_html: str) -> str:
    return (
        f'<div class="viz-box" id="{fig_id}">\n'
        f'  <div class="viz-header">\n'
        f'    <p class="viz-title">{html.escape(title)}</p>\n'
        f'    <div class="viz-controls"></div>\n'
        f'  </div>\n'
        f'  <p class="viz-summary"></p>\n'
        f'  {body_html}\n'
        f'</div>'
    )


WIDGET_SPECS = [
    (
        "fig1-campaign-forest",
        "fig1_campaign_forest.html",
        "Interactive Figure 1 · All 52 Designer Searches: Classic Baseline vs Strongest Control",
        '<div class="viz-canvas"></div>',
        1420,
        lambda p: {"fig1": p["fig1"]},
    ),
    (
        "fig2-search-panels",
        "fig2_search_panels.html",
        "Interactive Figure 2 · Open-Weight Search Panels: Generation Trajectories, Generalization, and Call Cost",
        '<div class="viz-split"><div class="viz-left"></div><div class="viz-right"></div></div>',
        490,
        lambda p: {"panels": p["panels"]},
    ),
    (
        "fig3-architecture-inspector",
        "fig3_architecture_inspector.html",
        "Interactive Figure 3 · Discovered Architecture, Rationale, and Code Inspector (13 Highlighted Workflows)",
        (
            '<div style="margin-bottom:10px;"><select class="viz-select viz-arch-select" aria-label="Select discovered agent architecture"></select></div>'
            '<div class="viz-kpi-row viz-arch-meta"></div>'
            '<div class="viz-arch-note"></div>'
            '<div class="viz-arch-dag"></div>'
            '<div class="viz-details-row">'
            '<details><summary>Designer Rationale (thought)</summary><div class="viz-pre viz-arch-thought"></div></details>'
            '<details><summary>Generated Python forward() Source</summary><pre class="viz-pre viz-arch-code"></pre></details>'
            "</div>"
        ),
        560,
        lambda p: {"showcase": p["showcase"]},
    ),
    (
        "fig4-native-reasoning",
        "fig4_native_reasoning.html",
        "Interactive Figure 4 · Native Internal Reasoning vs Forced-JSON Multi-Agent Scaffolds",
        '<div class="viz-canvas"></div>',
        395,
        lambda p: {"reasoning": p["reasoning"]},
    ),
    (
        "fig5-copilot-pareto-transfer",
        "fig5_copilot_pareto_transfer.html",
        "Interactive Figure 5 · Hosted Models on Stock DROP: Pareto Front, GPT-6 Luna Replication, and Transfer",
        '<div class="viz-canvas"></div>',
        470,
        lambda p: {"copilotFig": p["copilotFig"]},
    ),
    (
        "fig-crossover-unsat",
        "fig6_crossover_unsat.html",
        "Interactive Figure 6 · Designer × Worker Crossover on Unsaturated Splits, Fingerprints, and Leaderboard Rank",
        '<div class="viz-canvas"></div>',
        560,
        lambda p: {"xoverFig": p["xoverFig"]},
    ),
    (
        "fig6-failures-design-space",
        "fig7_failures_design_space.html",
        "Interactive Figure 7 · Silent Failure Anatomy and the 8-View Design Space (1,356 Diagrams)",
        '<div class="viz-split"><div class="viz-left"></div><div class="viz-right"></div></div>',
        435,
        lambda p: {"spaceFig": p["spaceFig"]},
    ),
]


def export_iframe_widgets(payload: dict[str, Any], d3_js: str, widget_js: str, html_dir: Path) -> None:
    """Write self-contained interactive HTML widgets for 2026/assets/html/<slug>/."""
    html_dir.mkdir(parents=True, exist_ok=True)
    for fig_id, fname, title, inner_html, _, slicer in WIDGET_SPECS:
        sub_data = json.dumps(slicer(payload), ensure_ascii=True, separators=(",", ":")).replace("<", "\\u003c")
        shell = render_widget_shell(fig_id, title, inner_html)
        doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<style>
* {{ box-sizing: border-box; }}
body {{ margin: 0; padding: 4px; background: transparent; }}
.viz-box {{ margin: 0; }}
{SHARED_WIDGET_CSS}
</style>
</head>
<body>
{shell}
<script>{d3_js}</script>
<script>window.BLOG_DATA = {sub_data};</script>
<script>{widget_js}</script>
</body>
</html>
"""
        (html_dir / fname).write_text(doc, encoding="utf-8")


def cite_md(keys: str) -> str:
    return f'<d-cite key="{keys}"></d-cite>'


def cite_html(keys: str) -> str:
    items = [CITE_BY_KEY[k.strip()] for k in keys.split(",") if k.strip() in CITE_BY_KEY]
    nums = ", ".join(c["num"] for c in items)
    tip = " | ".join(f"[{c['num']}] {c['short']}: {c['title']} ({c['venue']} {c['year']})" for c in items)
    first_ref = f"#ref-{items[0]['key']}" if items else "#references"
    return f'<sup class="d-cite"><a href="{first_ref}" title="{html.escape(tip)}">[{nums}]</a></sup>'


SECTIONS_TOC = [
    ("Executive Summary and Scope", []),
    ("Worker and Domain Headroom", []),
    (
        "Open Weight Search Panels",
        [
            "MMLU with Mistral 7B",
            "MGSM with Qwen3 30B A3B",
            "DROP with Mistral 7B",
            "ARC with Phi 4",
        ],
    ),
    ("Internal Reasoning versus External Scaffolding", []),
    ("Hosted Models and the Answer Format Mirage", []),
    (
        "Designer and Worker Crossover on Unsaturated Splits",
        [
            "DROP hard v1 Crossover",
            "ARC hard v2 Crossover",
        ],
    ),
    ("What Breaks in Automated Agent Search", []),
    ("Geometry of the Discovered Design Space", []),
    ("Synthesis Seven Core Questions and Takeaways", ["Key Takeaways"]),
]


def build_sections(mode: str, svgs: dict[str, str], payload: dict[str, Any]) -> str:
    """Render the article body in either Jekyll Distill Markdown ('md') or standalone HTML ('html')."""
    is_md = mode == "md"
    c = cite_md if is_md else cite_html

    def fig_embed(idx: int) -> str:
        fig_id, fname, title, inner_html, height, _ = WIDGET_SPECS[idx]
        if is_md:
            return (
                f'<div class="l-page">\n'
                f'  <iframe src="{{{{ \'assets/html/{SLUG}/{fname}\' | relative_url }}}}" '
                f'title="{html.escape(title)}" frameborder="0" scrolling="auto" '
                f'height="{height}px" width="100%"></iframe>\n'
                f"</div>"
            )
        return f'<div class="l-page">\n{render_widget_shell(fig_id, title, inner_html)}\n</div>'

    def svg_embed(fname: str, alt: str, caption: str) -> str:
        if is_md:
            return (
                f'{{% include figure.liquid path="assets/img/{SLUG}/{fname}" '
                f'class="img-fluid rounded z-depth-1" alt="{alt}" caption="{caption}" %}}'
            )
        return (
            f'<figure class="svg-figure">\n'
            f'  <div class="svg-frame">{svgs[fname]}</div>\n'
            f'  <figcaption>{html.escape(caption)}</figcaption>\n'
            f"</figure>"
        )

    def md_table_aligned(headers: list[str], rows: list[list[str]]) -> str:
        widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(headers)]
        head = "| " + " | ".join(h.ljust(widths[i]) for i, h in enumerate(headers)) + " |"
        sep = "|" + "|".join("-" * (w + 2) for w in widths) + "|"
        body = ["| " + " | ".join(r[i].ljust(widths[i]) for i, _ in enumerate(headers)) + " |" for r in rows]
        return "\n".join([head, sep, *body])

    if is_md:
        summary_table = md_table_aligned(
            [
                "Campaign Arm",
                "Benchmark / Split",
                "Worker Model",
                "Searches (Designs)",
                "Best Selected Test",
                "vs Self-Consistency (95% CI)",
                "vs Strongest Control (95% CI)",
                "Verdict",
            ],
            [
                [
                    "Open-weight (vLLM)",
                    f'MMLU {c("hendrycks2021measuring")}',
                    "Mistral-7B-v0.2",
                    "8 (240)",
                    "57.1% (Nemotron-Super)",
                    "+1.5 [-1.4, +4.2]",
                    "+1.5 [-1.4, +4.2] vs SC",
                    "Null (0/8 win)",
                ],
                [
                    "Open-weight (vLLM)",
                    f'MGSM {c("shi2023language")}',
                    "Qwen3-30B-A3B",
                    "8 (238)",
                    "90.2% (Qwen3.5-35B)",
                    "+2.9 [+1.2, +4.5]",
                    "+0.1 [-1.4, +1.6] vs Debate",
                    "Null vs Debate (0/8 win)",
                ],
                [
                    "Open-weight (vLLM)",
                    f'DROP {c("dua2019drop")}',
                    "Mistral-7B-v0.2",
                    "3 (90)",
                    "46.1% F1 (Qwen3.5-27B)",
                    "+2.7 [-0.2, +5.6]",
                    "+2.7 [-0.2, +5.6] vs SC (Format-CoT +5.0)",
                    "Null vs SC (0/3 win)",
                ],
                [
                    "Open-weight (vLLM)",
                    f'ARC {c("chollet2019measure")}',
                    "Phi-4 (14.7B)",
                    "3 (75)",
                    "36.0% (Qwen3.5-35B)",
                    "+16.8 [+11.3, +22.7]",
                    "+15.1 [+9.4, +21.1] vs QD",
                    "Clear reproduction (2/3 win)",
                ],
                [
                    "Hosted (Copilot SDK)",
                    f'DROP (stock) {c("dua2019drop")}',
                    "Claude Haiku 5.5",
                    "4 + 1 ctrl (140)",
                    "95.1% F1 (Haiku rep a)",
                    "+14.7 [+11.4, +18.3]",
                    "+0.3 [-1.0, +1.7] vs Format-CoT",
                    "100% explained by format",
                ],
                [
                    "Hosted (Copilot SDK)",
                    f'DROP (stock) {c("dua2019drop")}',
                    "GPT-6 Luna",
                    "10 + 1 ctrl (190)",
                    "93.9% F1 (Haiku batch b)",
                    "+25.4 [+21.4, +29.5]",
                    "-0.2 [-2.4, +2.1] vs Format-CoT",
                    "0/10 beat Format-CoT",
                ],
                [
                    "Crossover (Copilot)",
                    "DROP-hard v1 (unsat.)",
                    "GPT-6 Luna",
                    "6 + 1 ctrl (105)",
                    "72.7% F1 (Sonnet rep a)",
                    "+10.9 [+7.4, +14.4]",
                    "+3.3 [-0.6, +7.2] vs pooled Format-CoT",
                    "0/6 beat pooled Format-CoT",
                ],
                [
                    "Crossover (Copilot)",
                    "DROP-hard v1 (unsat.)",
                    "Claude Sonnet 5.5",
                    "4 (60)",
                    "82.8% F1 (Sonnet rep b)",
                    "+15.8 [+12.0, +19.7]",
                    "+6.2 [+3.1, +9.3] vs pooled Format-CoT",
                    "2/2 Sonnet-self win (5-10x cost*)",
                ],
                [
                    "Crossover (Copilot)",
                    "ARC-hard v2 (unsat.)",
                    "GPT-6 Luna",
                    "6 + 1 ctrl (105)",
                    "92.3% (Luna self rep a)",
                    "+13.4 [+5.6, +21.8]",
                    "+9.9 [+4.2, +16.2] vs Self-Refine",
                    "2/6 beat best seed; 6/6 beat 1-call",
                ],
            ],
        )

        seven_q_table = md_table_aligned(
            ["Synthesis Question", "Verdict", "Core Evidence Across Open-Weight and Hosted Campaigns"],
            [
                [
                    "**1. Does searching for a specialized agent beat standard methods reliably?**",
                    "**No**",
                    "Only **6 of 52 (12%)** searches beat the strongest control (0/8 MMLU, 0/8 MGSM, 0/3 open DROP vs SC, 0/14 stock Copilot DROP, 0/6 DROP-hard Luna vs pooled Format-CoT; wins cluster on unsaturated ARC and Sonnet-for-Sonnet DROP-hard), with 2.5 to 11.8 pt replicate swings.",
                ],
                [
                    "**2. Does choice of designer or choice of worker matter more?**",
                    "**Worker (~2.5x; confounded in 2x2)**",
                    "In the DROP-hard 2x2 crossover, the worker effect is **+8.2 F1 [+5.6, +11.0]** vs **+3.3 F1 [+1.7, +5.0]** for the designer (interaction **+4.7 [+1.7, +7.7]**; caveats: Amendment 2 confounded worker tier with family and `gpt-5.6-luna` split selection, and CIs omit `n = 2` run variance); open worker choice independently spans 47 to 79 pts vs 1 to 3 pts across working designers.",
                ],
                [
                    "**3. Does size of designer or size of worker matter more?**",
                    "**Worker capability & post-training**",
                    "Open designer total and active parameters do not track top test score ($\\rho = -0.31$ to $+0.26$; 27B to 35B Qwen3.5 beats 117B to 121B models). For workers, reasoning RL beats raw parameter count (3.5B-active MoEs 57% to 65% vs 14.7B Phi-4 11% on ARC).",
                ],
                [
                    "**4. Do designer results correlate with public leaderboards?**",
                    "**Moderately positive**",
                    "Artificial Analysis Intelligence Index rank correlates positively with open-panel test accuracy ($\\rho = +0.62$ MMLU, $+0.38$ MGSM) and consistency ($\\rho = +0.53$, $+0.57$). Copilot follows `Sonnet > Haiku > Luna` on DROP-hard, while `Luna > Haiku` on ARC-hard matches agentic sub-benchmarks (`AutomationBench-AA` 53% to 60% vs 35%).",
                ],
                [
                    "**5. Must the designer be bigger, smaller, same-family, or self-design?**",
                    "**Capability-tier match**",
                    "Weak designers bottleneck strong workers (Haiku-for-Sonnet trails Sonnet-for-Sonnet by **-5.7 F1**), whereas bigger designers barely help weak workers (+1.0 on DROP-hard Luna at 60x designer cost). Self-design has no special advantage; cross-family pairing works cleanly.",
                ],
                [
                    "**6. Do open models and Copilot models contradict each other?**",
                    "**No**",
                    "All three apparent divergences (Format-CoT sufficiency on stock DROP vs open Mistral-7B, worker-free DSLs on 11%-CoT Phi-4 vs 0/142 on 72%-CoT Luna, and vLLM context caps vs hosted content filters) resolve via worker capability and serving mechanics.",
                ],
                [
                    "**7. Does benchmark saturation play a central role?**",
                    "**Yes, centrally**",
                    "Classic MMLU, MGSM, GPQA, stock DROP (94% to 95% Format-CoT), and stock 5x5 ARC (92% to 98% 1-call) sit at the ceiling, compressing real gains and turning 4k truncation or format mismatches into fake +13 to +28 pt wins; unsaturated splits immediately restored real signal.",
                ],
            ],
        )

        q_table = md_table_aligned(
            ["Question", "Pre-Registered Focus", "Empirical Answer Across All 56 Search Cells"],
            [
                [
                    "**Q1**",
                    "Does scaffolding still pay when models reason internally?",
                    "**Rarely on saturated tasks; conditionally on unsaturated ones.** Native single-call reasoning matches 7-call Debate on MGSM (90.5% vs 90.6%) and beats 4k scaffolds on ARC (+10 to +26). Scaffolding pays when the worker lacks reasoning (Phi-4 ARC +9.4 to +15.1) or on audited unsaturated tasks with a matched frontier designer (Sonnet DROP-hard +5.5/+6.2 vs pooled Format-CoT; ARC-hard v2 +8.5/+9.9).",
                ],
                [
                    "**Q2**",
                    "Where is the accuracy-cost crossover?",
                    "**Upgrade and format the single-call worker first.** On stock DROP, Haiku Format-CoT (94.8% at 0.022 cr/q) dominates searched scaffolds; on DROP-hard, 1-call Sonnet Format-CoT (76.6% pooled at 0.54 cr/q) beats every multi-call Luna scaffold (best 72.7%), and Sonnet-for-Sonnet wins (+5.9 F1 mean vs pooled) cost 5x to 10x more (2.7 to 5.3 cr/q, including uneven `claude-sonnet-5` pre-call double-billing).",
                ],
                [
                    "**Q3**",
                    "Does unpenalized search know when to stop adding machinery?",
                    "**No.** Without explicit token penalties, meta-agents inflate call counts 4x to 12x (up to 45 calls/task on open ARC and 54 calls/q on MGSM) even when test accuracy plateaus at the baseline.",
                ],
                [
                    "**Q4**",
                    "Are internal reasoning and external scaffolding substitutes or complements?",
                    "**Substitutes on open math/ARC; inert on stock DROP.** Native reasoning replaces multi-call seeds on MGSM and ARC; dialing hosted worker effort from low to high moves Format-CoT and searched designs by <=0.7 F1.",
                ],
                [
                    "**Q5**",
                    "Do discovered designs transfer across workers?",
                    "**Only relative to weak baselines.** Transferred designs keep +4.6 to +14.1 F1 leads over Self-Consistency on unseen workers, but trail 1-call Format-CoT by -3.0 to -14.8 F1 because programmatic post-processors overfit source-worker phrasing.",
                ],
                [
                    "**Q6**",
                    "What actually breaks in meta-agent search?",
                    "**Silent semantics and platform shifts, not syntax.** Answer-first JSON schemas (59/60 broken on MGSM), brittle vote fallbacks, 4k JSON truncation, 65k prompt overflows, and hosted provider shifts (Haiku JSON content-filtering, hidden billed Sonnet pre-calls) dominate.",
                ],
                [
                    "**Q7**",
                    "What do discovered agents actually look like?",
                    "**Typed verification, metric normalizers, leave-one-out synthesis, dihedral ensembling, and occasional hardcoded DSLs.** Leave-one-out cross-validation over ARC examples emerged independently in 4 of 6 ARC-hard searches.",
                ],
                [
                    "**Q8**",
                    "Does designer scale or identity change design character?",
                    "**Designer identity dictates code style; worker identity dictates errors.** Across 1,356 diagrams, rationales (65%) and code (54%) identify the designer across tasks. On DROP-hard, 98% of code nearest neighbors share the designer, while 100% of behavioral error neighbors share the worker.",
                ],
                [
                    "**Q9**",
                    "What predicts whether a generated agent performs well?",
                    "**Validation score ($\\rho = 0.64$ to $0.93$), schema field order, and surface-form alignment.** Static code/graph k-NN surrogates weakly predict within-run rank ($\\rho \\le 0.33$) and lose 1 to 6 winners per benchmark if used for pruning.",
                ],
            ],
        )

        return f"""## Executive Summary and Scope

Automated Design of Agentic Systems (ADAS) introduced Meta Agent Search {c("hu2024adas")}, where a meta-agent iteratively programs new multi-agent workflows in Python to orchestrate a fixed worker model across reasoning, math, reading comprehension, and visual abstraction tasks. The original campaign evaluated `gpt-3.5-turbo-0125`, a non-reasoning 2023 model, and reported test gains across every domain. One year later, modern open-weight and hosted models deliberate internally, follow structured schemas differently, and saturate many classic benchmarks on a single call.

* Across our complete replication, reviewer-control, and designer-by-worker crossover campaigns, we generated and archived **1,243 new agent designs** (**1,133** designer-generated plus **110** random-recombination controls: `643` open-weight vLLM, `330` stock hosted Copilot [80 random], and `270` unsaturated crossover [30 random], plus `164` original GPT-3.5 archive entries = **1,356 distinct static dataflow diagrams**) across **52 designer searches and 4 random-recombination controls** (~390+ H100 GPU-hours on 8 open models from 14.8B to 120.7B parameters, and **106,961 AI credits**, ~$1,069.61, across hosted Claude and OpenAI models).
* Evaluated against Self-Consistency {c("wang2023selfconsistency")}, the classic ADAS reference baseline, **31 of 52 (60%)** completed designer searches clear statistical significance (95% paired bootstrap confidence intervals above zero).
* Evaluated against the **strongest single-call or seed baseline** in each setting (LLM Debate {c("du2023improving")}, Quality-Diversity {c("pugh2016quality")}, Self-Refine {c("madaan2023selfrefine")}, or pooled single-call Format-CoT), **only 6 of 52 (12%) searches win significantly**: two on open ARC {c("chollet2019measure")} with non-reasoning Phi-4 (+15.1 and +9.4), two on audited unsaturated `DROP-hard` (both Sonnet-for-Sonnet runs at +5.5 and +6.2 vs pooled Format-CoT; none of the 6 Luna `DROP-hard` runs clear pooled Format-CoT), and two on relabeled `ARC-hard v2` (+9.9 and +8.5 over Self-Refine, with a dihedral-orientation caveat on the +9.9 run).
* On a pre-registered **2x2 designer-by-worker crossover** (`DROP-hard`), **the worker effect (+8.2 F1 [+5.6, +11.0]) outweighs the designer effect (+3.3 F1 [+1.7, +5.0]) by 2.5x**, with a **+4.7 F1 [+1.7, +7.7] interaction** showing that a stronger designer pays off mainly when paired with an equally strong worker; even the best multi-call scaffold on lightweight GPT-6 Luna (72.7%) loses to a single Format-CoT call on Claude Sonnet 5.5 (76.6% pooled). Caveat: under Amendment 2, replacing Haiku with sibling OpenAI `GPT-6 Luna` on a split filtered by `GPT-5.6 Luna` confounds worker tier with model family and split-selection bias, and question-only CIs omit `n = 2` run-to-run search variance.
* On open-weight reasoning models, enabling **native internal reasoning** (`</think>` separated from JSON output) lifts single-call Chain-of-Thought {c("wei2022chain")} on MGSM {c("shi2023language")} by **+10.3 points** (80.2% to 90.5%), matching the 7-call LLM Debate ceiling (90.6%) that 238 searched designs could not surpass, and beats every 4k-JSON multi-agent scaffold on ARC by **+10 to +26 points** at under half the tokens.
* On stock hosted DROP {c("dua2019drop")}, **14 of 14** designer searches clear Self-Consistency (+2.8 to +25.4 F1), yet a one-line prompt instruction matching the F1 scorer (**Format-CoT**, 1 call) ties or beats **every single search** at **1/7th to 1/13th the cost**; meanwhile, static AST inspection of MGSM uncovered a silent schema-order bug where listing `answer` before `thinking` collapses accuracy below 50% in **59 of 60** designs (median **28.5%** vs **81.2%**).

{fig_embed(0)}

{summary_table}

## Worker and Domain Headroom

Before running evolutionary searches, we screened candidate open-weight and hosted workers across MMLU {c("hendrycks2021measuring")}, MGSM {c("shi2023language")}, DROP {c("dua2019drop")}, GPQA Diamond {c("rein2024gpqa")}, and ARC {c("chollet2019measure")} alongside the hand-designed ADAS seed archive: Chain-of-Thought {c("wei2022chain")}, Self-Consistency {c("wang2023selfconsistency")}, LLM Debate {c("du2023improving")}, Self-Refine / Reflexion {c("madaan2023selfrefine,shinn2023reflexion")}, Step-Back Abstraction {c("zheng2023take")}, Quality-Diversity {c("pugh2016quality")}, and Dynamic Assignment of Roles.

* Most modern open-weight workers sit near benchmark ceilings on MMLU and MGSM before any search begins: Phi-4 (82.7% MGSM CoT, 90.1% MMLU CoT), Qwen3.5-27B (81.2% / 93.0%), Qwen3-30B-A3B (76.3% / 85.2%), Nemotron-3-Nano (75.5% / 87.2%), and gpt-oss-20b (86.2% low effort / 90.9% high effort on MGSM) leave narrow room for multi-agent scaffolding, whereas Mistral-7B-v0.2 is near the floor on MGSM (14.2%) and mid-range on MMLU (46.4% screen; 47.2% across 128 x 5 passes).
* Explicit Chain-of-Thought prompting helps strong open-weight workers far more than weak ones on MGSM (+51.3 points over bare prompting for Phi-4 and +39.8 points for Qwen3.5-27B, compared to +7.6 points for Mistral-7B).
* Hand-designed seed scaffolds yield task-conditional, non-monotonic gains on open models: on MGSM, 5 of 6 non-CoT seeds clear CoT + 5 points for both Mistral-7B (10.9% CoT to 28.1% best seed) and Qwen3-30B-A3B (74.2% to 88.3%), whereas on DROP, where original ADAS reported its largest GPT-3.5 gain (+13.6 F1), almost no seed clears CoT + 5 for modern open models and Step-Back costs Mistral-7B 19.5 F1 points.
* On lightweight hosted models (Claude Haiku 5.5, GPT-6 Luna, GPT-5.6 Luna), hand-designed scaffolds add nothing at all across **72 seed-agent evaluations** (3 workers x 4 domains x 6 seeds), where **0 of 72** beat single-call CoT by 5 points and the mean delta is **-0.1 points** (median +0.1, range -7.9 to +4.9).
* Prompting hosted models to reason step-by-step is equally redundant because bare prompting minus CoT averages **-0.1 points** (-2.1 to +1.9) across MGSM (91% to 94%), MMLU (94% to 96%), DROP (63% to 76% F1), and GPQA Diamond (84% to 89%), as these models allocate internal reasoning tokens regardless of prompt phrasing.
* Our pre-registered hosted **ARC validation screen** (`9` cells, `7,200` model calls, `811.7` credits) stopped mechanically before touching the 60 test tasks because every hosted worker breached both saturation ceilings on ADAS's 5x5 public ARC tasks: 5-pass stock code-CoT hit **94.0%** (Haiku 5.5), **94.0%** (GPT-6 Luna), and **89.0%** (GPT-5.6 Luna) against the `10% to 85%` eligibility band, 1-call Format-Explicit Code CoT hit **97%**, **98%**, and **92%** (above the `90%` ceiling, adding +8.0 [+1.0, +17.0] on Luna over stock code-CoT), and multi-call seeds reached **98% to 100%**. Direct-grid CoT trailed code-writing CoT by 4 to 8 points on every hosted worker.
* In a controlled first-shot screen of 9 candidate open designers (6 proposals each on MGSM at temperature 0.8), every modern reasoning model produced valid executable agent systems (4/6 to 6/6 usable; older non-reasoning Mixtral-8x7B managed 3/6), spontaneously adapted to multilingual inputs (8 of 47 designs translated non-English MGSM questions into English despite no seed doing so), and actively read worker capability metadata (18 of 47 rationales cited the worker's 14.2% baseline).

## Open Weight Search Panels

We executed full ADAS evolutionary panels across four open-weight regimes chosen for non-trivial scaffold headroom, evaluating **643 generated designs** across **22 independent search runs** on held-out test splits using 4,000-resample paired bootstrap intervals (selecting each cell's winner strictly on validation, earliest generation on ties).

{fig_embed(1)}

### MMLU with Mistral 7B

* Across all 8 reasoning designers (30 generations each, 128 validation / 800 test questions, 240 generated designs), **no designer beat Self-Consistency on test**, with validation-selected test accuracies spanning **54.4% to 57.1%** and paired differences against Self-Consistency ranging from **-1.4 [-4.1, +1.4]** (Nemotron-3-Nano) to **+1.5 [-1.4, +4.2]** (Nemotron-3-Super), every 95% CI straddling zero.
* Apparent validation breakthroughs of **64.1% to 68.0%** (roughly +10 points above seed baselines) are statistical selection mirages matching simulated draws of the maximum of 30 binomial trials on 128 noisy questions around the true seed accuracy (median **64.1%**, 90% range 61% to 68%).
* Validation correlates moderately with test among the 206 non-broken designs (Spearman $\\rho = 0.64$), and 12 of 240 generated designs beat Self-Consistency significantly on test (roughly double the ~6 expected under the null, up to +4.6 points under a retrospective test oracle), but 128 validation questions cannot reliably isolate them.
* Worker call budgets vary **5.8x** across designers without buying test accuracy: Nemotron-3-Super averages **35.1 worker calls/question** (41.6 for its selected gen-25 design) and Qwen3-30B-A3B averages **24.6**, whereas Qwen3.5-27B uses **7.0 calls/question** for virtually identical test accuracy (55.9% vs 57.1%).
* Re-evaluating the exact same seed agent on the same 800 test questions across cells shifts accuracy by up to **3.0 percentage points** (CoT: 52.6% to 55.4%; Step-Back: 52.9% to 55.9%), matching the entire spread across meta-agent families.

### MGSM with Qwen3 30B A3B

* Across 8 designers including a **self-design** cell where Qwen3-30B-A3B programs workflows for itself (238 generated designs, 128 validation / 800 test questions), **zero selected designs beat hand-designed LLM Debate** (90.1% to 91.5% across cells), with paired deltas vs Debate spanning **-46.9** (Nemotron-3-Nano) and **-4.8 to +0.1** across the remaining seven designers, four of them significantly worse.
* Across all **237 tested designs**, **0** score significantly above LLM Debate on test and **200** score significantly below it; picking each run's best design on test adds at most +0.9 points, and no generated design is both cheaper than Debate (7 calls, 6.1k tokens/question) and as accurate.
* Comparing only against Self-Consistency creates a false positive in which Qwen3.5-35B-A3B (**+2.9 [+1.2, +4.5]**), Qwen3.5-27B (**+2.9 [+0.9, +5.0]**), and Qwen3-30B-A3B self-design (**+2.2 [+0.4, +4.2]**) all beat CoT-SC significantly, yet they only match Debate while spending **1.3x to 12.4x** Debate's worker tokens (up to 54 calls and 75.7k tokens/question for Qwen3.5-27B's winner).
* Validation-to-test correlation is tight among the 170 working designs (Spearman $\\rho = 0.93$), ruling out validation noise as the bottleneck; instead, the seed union already solves **94.2%** of test questions, and all 293 evaluated agents combined leave only **10 of 800** questions unsolved.

### DROP with Mistral 7B

* Across 3 designers (Qwen3.5-27B, Qwen3.5-35B-A3B, gpt-oss-120b; 30 generations each, 90 designs, 128 validation / 800 test questions), only **Qwen3.5-27B** achieved a positive gain: its gen-28 *Adaptive Type-Aware Debate* reached **46.1% test F1**, beating pooled LLM Debate (40.5%) by **+5.6 [+2.6, +8.5]** and pooled CoT (40.0%) by **+6.1 [+3.1, +9.2]**, while edging the strongest pooled seed on test, CoT-SC (43.4%), by **+2.7 [-0.2, +5.6]** at 7.0 calls/question.
* Both other searches failed to improve over seeds, with gpt-oss-120b's selected *Self-Consistent Ranker* scoring **40.2% F1** (-3.2 [-6.5, -0.0] vs CoT-SC at 23.9 calls/question) and Qwen3.5-35B-A3B's *Confidence-Gated Debate* scoring **41.4% F1** (-2.0 [-4.7, +0.7] vs CoT-SC, with 18 of its 30 designs collapsing below 30 F1).
* Two dedicated reviewer controls (Batch 15 Controls A and A2) verified that Qwen3.5-27B's DROP gain is genuine worker scaffolding rather than a format trick or hardcoded solver: on Mistral-7B, single-call Format-CoT adds only **+1.2 [-2.1, +4.4]** F1 over stock CoT (40.6% vs 39.5%, while increasing zero-F1 questions from 329 to 438), Qwen3.5-27B's selected design beats Format-CoT head-to-head on the same 800 questions by **+5.0 [+1.5, +8.5]**, and re-running all 90 DROP designs against an empty-string stub worker (`worker_free_check`, 683k stub calls) yields **0.0% F1 on 90 of 90 designs**.

### ARC with Phi 4

* Pairing modern designers with **Phi-4** (14.7B dense non-reasoning transformer, 16k context, 9.0% validation CoT baseline), the closest modern analogue to GPT-3.5, **cleanly reproduces and exceeds the original ADAS effect** across 25 generations (20 validation / 60 test tasks x 5 passes = 300 test evaluations per design), lifting selected test accuracy to **30.3% to 36.0%** versus **17.1% to 20.9%** for the five pooled seeds (original ADAS with GPT-3.5 reported 8.0% best seed to 13.7% best test design, or 10.7% under strict validation selection).
* Designer **Qwen3.5-35B-A3B** (*Diagnostic Progressive Verification*, gen 17) achieved **36.0% test accuracy**, beating the best pooled seed on test (Quality-Diversity, 20.9%) by **+15.1 [+9.4, +21.1]** and Self-Refine (19.6%) by **+16.4 [+10.8, +22.9]** using 6 distinct agent roles, example-execution diagnostics, and **45.4 worker calls/task** (0 worker-free tasks).
* Designer **Qwen3.5-27B** (*Consensus-Driven Program Synthesis*, gen 10) achieved **30.3% test accuracy** (**+9.4 [+4.8, +14.6]** over Quality-Diversity) at **9.0 worker calls/task** by ranking candidate Python `transform` functions using example pass rates plus agreement with a cell-by-cell majority-vote grid before targeted refinement (0 worker-free tasks).
* Designer **gpt-oss-120b** (gen 18, **31.3% test**, +10.4 [-0.4, +21.4] vs Quality-Diversity at 7.4 calls/task) gained through a qualitatively different mechanism because **the designer wrote its own 278-statement ARC solver** inside `forward()`, running breadth-first search over rotations, flips, color remappings, separator-line crops, bounding boxes, and pairwise compositions against training pairs. Stub-worker auditing proves this pure-Python search solves **7 of 60 test tasks (11.7%) with zero worker calls**, while its Phi-4 fallback solves 22.3% of the remaining 53 tasks (indistinguishable from seed level).
* Even simpler, gpt-oss-120b's generation-1 design bypassed code synthesis entirely and asked Phi-4 for the output grid directly in a single call (~0.9k tokens/task), scoring **25.0% on test** (+4.1 to +7.9 points above all five code-writing seeds, n.s., at one-eighth of Self-Refine's token cost), showing that ADAS's code-only ARC seed baseline understates Phi-4's direct capability even though searched synthesis designs still add +5 to +11 points above direct grid prediction.

{svg_embed("arch_arc_qwen35.svg", "Static dataflow diagram of Qwen3.5-35B-A3B Diagnostic Progressive Verification on ARC", "Figure 3a. Qwen3.5-35B-A3B's ARC winner (Diagnostic Progressive Verification, gen 17, 36.0% test): multi-role candidate generation, execution feedback loops, routing, and consensus verification.")}

{svg_embed("arch_arc_oss120_bfs.svg", "Static dataflow diagram of gpt-oss-120b Pruned BFS Primitive Search on ARC", "Figure 3b. gpt-oss-120b's ARC selection (Pruned BFS Primitive Search, gen 18, 31.3% test): notice the direct Task-to-Answer edge from the designer's own Python BFS solver, answering 7 of 60 test tasks without calling Phi-4.")}

{svg_embed("arch_drop_qwen27.svg", "Static dataflow diagram of Qwen3.5-27B Adaptive Type-Aware Debate on DROP", "Figure 3c. Qwen3.5-27B's DROP winner (Adaptive Type-Aware Debate, gen 28, 46.1% test F1): compact 22-statement multi-round typed debate (+5.0 F1 over Format-CoT in paired testing).")}

{fig_embed(2)}

## Internal Reasoning versus External Scaffolding

A central question for agentic systems in 2026 (Q1 and Q4) is whether multi-call Python scaffolding still pays off when the underlying worker is post-trained to reason internally, or whether standard JSON-structured agent harnesses artificially handicap reasoning models.

* In our initial ARC worker screen under stock ADAS JSON formatting with a 4,096-token output cap (Batch 11), reasoning workers appeared to benefit massively from multi-agent seeds: Nemotron-3-Nano jumped from 11% (CoT) to 39% (CoT-SC, **+28 points**), Qwen3-30B-A3B from 23% to 42% (**+19**), and Qwen3.5-27B from 63% to 80% (**+17**).
* Call-level inspection revealed that those apparent scaffold gains were an artifact of **JSON output truncation**: forced to write chain-of-thought inside a JSON `thinking` string before `code`, workers hit the 4,096-token ceiling mid-JSON in **42%** of all calls for Qwen3-30B-A3B, **45% (+13% missing fields)** for Nemotron-3-Nano, and **22%** for Qwen3.5-27B (versus <1% for non-reasoning Phi-4 and Mistral-7B). On Qwen3.5-27B, 17 of the 18 runs recovered by Debate over CoT were un-truncated replies rather than corrected logic.
* Serving the exact same three workers with **native reasoning** (`qwen3` and `nemotron_v3` reasoning parsers, JSON enforced only after `</think>`, 32k token budget; Batch 12) caused **single-call plain CoT to beat every 4k-JSON multi-agent scaffold at under half the token cost**:
  * Single-call CoT on **Nemotron-3-Nano** jumped from 11% to **65%**, beating its best 4k-JSON multi-agent scaffold (39%) by **+26 points [+11, +42]** at 13k vs 27k tokens/task.
  * Single-call CoT on **Qwen3-30B-A3B** jumped from 23% to **57%**, beating its best 4k-JSON scaffold (42%) by **+15 points [+6, +25]** at 10k vs 25k tokens/task.
  * Single-call CoT on **Qwen3.5-27B** jumped from 63% to **90%**, beating its best 4k-JSON scaffold (80%) by **+10 points [-3, +25]** at 15k vs 20k tokens/task.
* Once native reasoning is enabled on ARC, hand-designed scaffolds add almost nothing on Qwen3-30B-A3B (+4 [-3, +11] for CoT-SC at 5.8x tokens, while Self-Refine, Debate, and Quality-Diversity score *below* plain CoT) or Qwen3.5-27B (+6 [+1, +12] at 4.7x tokens near the 96% ceiling), leaving only verbose Nemotron-3-Nano with a genuine Debate gain (+14 [+6, +23] at 3.7x tokens).
* Replicating native worker reasoning on **MGSM across 800 test questions (Batch 15 Control B)** confirmed the exact same substitution: serving Qwen3-30B-A3B with native reasoning raised validation CoT (128 x 5) from 78.8% to **88.9%** and held-out test CoT from 80.2% to **90.5%** (**+10.3 [+8.4, +12.1]**) in **1 call and 773 completion tokens/question** (0 truncations), matching the 7-call JSON-forced LLM Debate ceiling (**90.6%**, difference **-0.1 [-1.4, +1.1]**) that 8 full ADAS search runs (238 designs) could not surpass. Under native reasoning, 7-call Debate scores **90.2%**, indistinguishable from 1-call CoT (**-0.2 [-1.6, +1.1]**).
* Across open workers, **neither total nor active parameter count orders performance**: reasoning-trained 3.4B-to-3.6B-active MoE models (Qwen3-30B-A3B and hybrid Mamba-2 Nemotron-3-Nano) beat dense 14.7B non-reasoning Phi-4 by **5x to 6x** on native ARC CoT (57% and 65% vs 11%), while dense 26.9B reasoning Qwen3.5-27B reaches 90%. Training generation (RL reasoning post-training) dominates parameter count, and active compute per token orders models within the reasoning generation.

{fig_embed(3)}

## Hosted Models and the Answer Format Mirage

To test ADAS on modern commercial lightweight and frontier models without local GPUs, we built an OpenAI-compatible gateway over the GitHub Copilot SDK (verified in Phase 0 to add at most ~45 input tokens of overhead per call, zero hidden sub-agent calls, and exact per-token credit billing). Following our pre-registered screening rule, stock DROP {c("dua2019drop")} was the only benchmark among MGSM, MMLU, DROP, and GPQA with sub-85% CoT scores (62.6% to 74.7% F1), so we ran a multi-phase campaign with Claude Haiku 5.5 (8,724 credits) and replicated it across 20 cells with GPT-6 Luna (3,842 credits, ~242,500 calls).

* At face value, ADAS reproduced dramatically on hosted DROP: Claude Haiku 5.5 designing for itself (30 generations, 128 validation / 300 test questions) discovered *Token-F1 Minimum Bayes Risk Selection* (**95.1% test F1**, **+14.7 [+11.4, +18.3]** over Self-Consistency) in replicate a and *Evidence-Weighted Contrastive Selection* (**93.4% test F1**, **+12.8 [+9.5, +16.3]** over Self-Consistency) in replicate b.
* Running a 40-generation **random recombination control** (splicing archive members without a designer LLM) never exceeded the best seed on validation in either campaign (78.3% vs 78.5% on Haiku, test **-1.8 [-4.7, +1.2]** vs SC; 65.6% vs 65.9% on GPT-6 Luna, test **-0.3 [-2.2, +1.6]** vs SC), proving that the LLM designer rather than archive selection noise generated the +13 to +25 F1 jump.
* Reading the discovered code and prompts exposed that **the entire gain on stock hosted DROP is answer formatting**: replicate a reimplemented DROP's F1 string normalizer (stripping articles, converting number words to digits) to select minimum-risk spans, while replicate b instructed every worker to output bare digits and verbatim minimal spans (cues present in 29/30 and 30/30 generated designs, vs 0/40 random recombinations).
* Adding a single sentence of minimal-span formatting instructions to stock single-call CoT (**Format-CoT**) lifts Claude Haiku 5.5 from 82.8% to **94.8% test F1** (**+12.1 [+8.8, +15.4]**) and GPT-6 Luna from 70.2% to **94.0% test F1** (**+23.8 points**), matching Haiku's 30-generation searched scaffolds (**+0.3 [-1.0, +1.7]** and **-1.4 [-3.2, +0.3]**) at **1/7th to 1/13th the per-question cost** (0.022 vs 0.151 and 0.283 credits/question).
* Executing a full **8-search replication on GPT-6 Luna** across sequential (1 proposal/round, 15 gens) and parallel `batch3` (3 proposals/round from one archive snapshot, 5 rounds = 15 gens) modes confirmed both the headline and the explanation: **8 of 8 searches cleared +5 F1 over Self-Consistency** (+5.9 to +25.4 F1), yet **0 of 8 beat 1-call Format-CoT** (94.0% F1) and **6 of 8 scored significantly below Format-CoT** (-3.9 to -19.3 F1). Proposing 3 designs per round matched sequential accuracy with zero within-round near-duplicates.
* Decomposing all 300 GPT-6 Luna test scores into exact matches, partial credit (e.g., `"5 yards"` vs `"5"` scoring 0.67), and zero-F1 failures pinpointed *why* Claude Haiku 5.5 designs beat GPT-6 Luna self-designs (**89.8% vs 78.5%** mean test F1): stock CoT loses 15.8 points to partial credit and 14.0 points to zeros (42 of 300 questions). GPT-6 Luna's own designs asked for a *"concise"* answer matching the expected answer *type*, recovering 35% to 70% of partial-credit loss while leaving zero-scored failures untouched (**43 to 46 zeros**, of which 1-call Format-CoT answers **34 to 38** *exact*!). By contrast, Haiku's winning designs appended a Format Normalizer (authored with `temperature=0.0`, though the Copilot SDK ignores `temperature` and serves provider defaults across all hosted calls and seeds) stripping units, currency symbols, and commas, cutting zero-F1 questions down to **12 to 14**.
* On the **accuracy-vs-cost Pareto frontier (Q2)**, a lightweight hosted model with 1-call Format-CoT (Haiku 5.5 at **94.8% F1 and 0.022 credits/q**) dominates every multi-call searched workflow on stock DROP; scaling to **GPT-6.1 Sol Format-CoT** adds **+1.6 F1 [+0.2, +3.3]** (96.5%) at **8.4x the cost** (0.184 credits/q), while **Claude Sonnet 5.5 Format-CoT** scores **94.1% F1** (-0.7) at **23x the cost** (0.508 credits/q; note that Copilot billed a hidden `claude-sonnet-5` pre-call on Sonnet worker requests, inflating Sonnet's apparent per-call cost by ~63% to 81%).
* Varying **worker reasoning effort (Q4)** from low to high shifts Format-CoT and searched designs by <=0.7 F1 on both Haiku 5.5 and GPT-6 Luna (high effort adds +3.1 [+1.0, +5.3] to Luna's plain CoT *only* while the format is wrong), and **cross-worker transfer (Q5)** keeps +4.6 to +14.1 F1 leads over Self-Consistency on unseen workers while trailing 1-call Format-CoT by **-3.0 to -14.8 F1**.

{svg_embed("arch_copilot_haiku_mbr.svg", "Static dataflow diagram of Claude Haiku 5.5 Token-F1 Minimum Bayes Risk Selection on DROP", "Figure 5a. Claude Haiku 5.5 replicate a winner (Token-F1 Minimum Bayes Risk Selection, gen 7, 95.1% F1): five diverse candidate extractors plus a programmatic Python MBR voter normalizing articles and numerals, matched in 1 call by Format-CoT (94.8% F1).")}

{fig_embed(4)}

## Designer and Worker Crossover on Unsaturated Splits

Because ceiling compression (~94% to 98% one-call accuracy) masked genuine architectural differences on stock hosted benchmarks, we pre-registered a **designer-by-worker crossover campaign** (`16` searches + `2` random controls, `270` generated designs, `93,424` total AI credits across ~346,000 model calls over 66 wall-clock hours) on two newly constructed, unsaturated splits where no fixed baseline approaches the ceiling:

* **`DROP-hard v1` (428 questions: 128 validation / 300 test):** Filtered from 7,772 unused DROP dev questions answered twice with Format-CoT by held-out GPT-5.6 Luna (1,124 candidates with mean F1 < 1.0), audited for gold-label validity by held-out GPT-6.1 Sol (discarding incorrect and ambiguous keys to retain 807 clean items), and sampled (`drophard-134db743-v1`). Validation Format-CoT sits at **68.8%** for GPT-6 Luna and **74.5%** for Claude Sonnet 5.5.
* **`ARC-hard v2` (101 tasks: 30 validation / 71 test x 2 passes = 142 test task runs):** Built from all single-test ARC-AGI-1 public evaluation tasks with grids up to 12x12, each transformed under a deterministic task-seeded color permutation (`1` to `9`) and one of the 8 dihedral rotations/reflections (`arcsplit-cceb9854-f8002623-v1`) to limit memorization and avoid public-file content filters. Validation CoT sits at **65.0%**, 1-call Format-Explicit Code CoT at **70.0%**, and best multi-call seed Self-Refine at **83.3%** on GPT-6 Luna. (Under pre-registered Amendments 1 to 3, GPT-6 Luna replaced Claude Haiku 5.5 as the weaker worker after Copilot began content-filtering 100% of Haiku JSON worker replies, Claude Sonnet 5.5 ran as the stronger worker on DROP-hard only due to ~6.6 credits/call ARC costs, and seed test runs were shared per worker.)

### DROP hard v1 Crossover

* **Worker capability outweighs designer capability by 2.5x, with a strong positive interaction (and key Amendment 2 caveats):** in the 2x2 factorial (`Haiku 5.5` vs `Sonnet 5.5` designers x `GPT-6 Luna` vs `Sonnet 5.5` workers, replicates averaged), the **worker main effect is +8.2 F1 [+5.6, +11.0]**, the **designer main effect is +3.3 F1 [+1.7, +5.0]**, and the **interaction is +4.7 F1 [+1.7, +7.7]**. Three methodological caveats qualify these estimates: (a) under Amendment 2, replacing Haiku with OpenAI `GPT-6 Luna` on a split filtered by sibling `GPT-5.6 Luna` confounds worker tier with model family and split-selection bias; (b) only one frontier designer (`Sonnet`, same family as the Sonnet worker) was tested; and (c) bootstrap CIs resample the 300 test questions only, omitting `n = 2` run-to-run search variance.
* **No designer beat pooled 1-call Format-CoT on GPT-6 Luna, and a frontier designer did not beat lightweight Haiku:** designing for GPT-6 Luna, Claude Sonnet 5.5 (**72.7%** and **71.0%** test F1) and Claude Haiku 5.5 (**71.2%** and **70.5%**) tied (**+1.0 [-1.4, +3.3]**), even though Sonnet cost **480 to 840 designer credits/search** versus ~10 for Haiku. Against the pooled two-run Format-CoT baseline (**69.5%**: 68.0% Run 1, 70.9% Run 2), all four outside-designer runs are non-significant (+1.1 to +3.3; earlier single-run reporting against Run 1 alone put Sonnet rep a at +4.8 [+0.6, +9.0], which drops to **+3.3 [-0.6, +7.2]** when pooled). Both beat GPT-6 Luna self-design (**61.8%** and **65.5%**) by **+7.3 to +8.3 F1**, while Luna self-design trailed pooled Format-CoT (-7.7 and -4.0) and matched random recombination (**61.6%**). Even the best multi-call workflow on Luna (72.7% at 0.063 credits/q) scored below a single plain Format-CoT call on Sonnet (**76.6%** pooled: 76.2% / 77.0% at 0.544 credits/q).
* **A strong worker requires a matched strong designer to beat 1-call Format-CoT:** Claude Sonnet 5.5 designing for itself achieved **82.1% and 82.8% test F1**, beating pooled Sonnet Format-CoT (**76.6%**) in both replicates (**+5.5 [+2.2, +8.6]** and **+6.2 [+3.1, +9.3]**), the **first clear Copilot win over Format-CoT** in the entire project, at **5x to 10x** Format-CoT's reported credit cost (2.73 and 5.26 credits/question; note that uneven `claude-sonnet-5` pre-call double-billing inflated affected Sonnet calls by +63% to +81%). By contrast, lightweight Haiku 5.5 designing for Sonnet (**75.8%** and **77.7%**) stalled at pooled Format-CoT (**-0.8** and **+1.1**) and fell **-5.7 F1 [-7.9, -3.5]** behind Sonnet self-design.
* **Empty-worker verification:** across the five DROP-hard cells audited with `worker_free_check` (35 seed runs and 75 generated designs), **0 of 75** designs scored anything without the worker; the remaining six DROP-hard cells (including both `Sonnet -> Sonnet` runs) were blocked by a file-level content-exclusion policy and remain queued for audit.

### ARC hard v2 Crossover

* **Every search beat the 1-call control by +11.3 to +20.4 points, and a stronger Claude designer helped the weaker worker:** on GPT-6 Luna, all six searches beat 1-call Format-Explicit Code CoT (**71.8%**) with 95% CIs far above zero, though multi-call seeds already capture much of that gap (Self-Refine **82.4%**, random recombination **81.7%**). Averaged across replicates, **Claude Sonnet 5.5** (**90.8%** and **86.6%**, mean **88.7%**) outperformed **Claude Haiku 5.5** (**83.8%** and **84.5%**, mean **84.2%**) by **+4.6 points [+0.7, +8.8]**, with Haiku staying within noise of Self-Refine (+1.4 and +2.1).
* **Cross-family rank inversion and genuine test-time algorithms:** **GPT-6 Luna designing for itself** tied Sonnet on average (**87.7%** mean; Sonnet minus Luna **+1.1 [-2.1, +4.2]**) and discovered the highest-scoring workflow of the entire crossover in replicate a: ***Dihedral-Frame Equivariant Synthesis* (92.3% test, +9.9 [+4.2, +16.2] over best seed Self-Refine, +20.4 [+12.0, +28.9] over 1-call control)**. At the same time, replicate variance remained wide: Luna's replicate b selected a design at **83.1%** (+0.7 vs Self-Refine), missing a **90.1%** design in its own top-5 archive due to 30-task validation noise (1 task = 3.3 points).
* **Convergent discovery of leave-one-out validation, plus an orientation-relabeling caveat:** four of the six ARC-hard searches (`Sonnet a` in 13/15 generations, `Haiku a`, and both `Luna` runs) **independently invented leave-one-out cross-validation** over demonstration pairs, synthesizing Python `transform` code while withholding one training pair and scoring candidates on the held-out pair (*Leave-One-Out Validated Cross-Pollination Consensus*, **90.8%**). Meanwhile, Luna's *Dihedral-Frame Equivariant Synthesis* queries the worker across all 8 rotated/reflected frames and maps programs back; because one of those 8 frames inverts ARC-hard v2's geometric relabeling (while colors stay permuted), part of its 92.3% score may combine orientation recall with equivariant ensembling.
* **Zero worker-free shortcuts (`cpx_aattrib_archard_gpt-6-luna`):** re-running all six selected ARC-hard designs on all 142 test task runs with `--worker_disabled` produced **0 crashes and 0 / 142 correct grids (0.0%)** for every selection (versus 3.2 to 9.1 worker calls/run in normal evaluation), confirming 100% of the accuracy comes from worker-synthesized programs.

{svg_embed("arch_xover_drop_sonnet.svg", "Static dataflow diagram of Claude Sonnet 5.5 Dual-Independent-Pipeline with Exemplar-Guided Reconciliation on DROP-hard", "Figure 6a. Claude Sonnet 5.5 self-design winner on unsaturated DROP-hard (Dual-Independent-Pipeline with Exemplar-Guided Reconciliation, gen 9, 82.8% test F1): first hosted design to beat pooled 1-call Format-CoT (+6.2 F1), at 5.26 credits/question (includes platform double-billing).")}

{svg_embed("arch_xover_arc_dihedral.svg", "Static dataflow diagram of GPT-6 Luna Dihedral-Frame Equivariant Synthesis on ARC-hard v2", "Figure 6b. GPT-6 Luna self-design winner on unsaturated ARC-hard v2 (Dihedral-Frame Equivariant Synthesis, gen 9, 92.3% test, +9.9 over best seed): synthesizes transform programs across all 8 dihedral symmetries, scores on demonstrations, and repairs once (0/142 with worker disabled).")}

{fig_embed(5)}

## What Breaks in Automated Agent Search

Tracking failure modes across all **56 search cells** (Q6) showed that modern LLMs rarely fail to emit syntactically valid JSON or Python; instead, searches are degraded by **silent semantic bugs**, **schema-order traps**, **archive context bloat**, **evaluation-parser mismatches**, and **live provider harness shifts**.

* Declaring **answer-before-reasoning field ordering** destroys math performance because `LLMAgentBase` renders requested `output_fields` into the worker's JSON prompt in the exact list order written by the designer. On MGSM, **60 of 238** generated designs declared no reasoning field ahead of `answer` (e.g., `['answer', 'thinking', 'confidence']` or `['answer', 'expression']`), and **59 of those 60 scored below 50% on validation (median 28.5%)**, compared to **8 of 177** reasoning-first designs (median **81.2%**).
* Field-order inversion is a **persistent model-specific designer habit**: Nemotron-3-Nano placed `answer` first in **30/30** MGSM designs and **29/30** MMLU designs; gpt-oss-20b did so in **28/30** MGSM designs; gpt-oss-120b in **2/30**; and all four Qwen designers in **0/118**. Because single-letter MMLU recall barely suffers when answering first (50% to 59% validation), the habit stayed hidden on MMLU and caused catastrophic collapse only when multi-step calculation was required on MGSM.
* Silent **parsing and voting fallback bugs** outnumber crashes: on MMLU, **22 of 30** Nemotron-3-Nano designs and **6 of 30** gpt-oss-20b/Qwen3-30B designs ran with zero Python exceptions yet scored near random guessing (<30%) because custom vote-parsing code fell back to default wrong letters; on DROP, **18 of 30** Qwen3.5-35B-A3B and **11 of 30** gpt-oss-120b designs similarly scored below 30 F1.
* Uncontrolled **archive prompt growth** overflows context windows because each archived ADAS generation appends 1.7k to 2.6k tokens to the meta-agent prompt (~60k+ tokens by generation 25 to 30), causing three 65,536-context open designers to fail every proposal after generations 23 to 25 on MMLU until upgraded to 131,072 context, and causing YaRN-extended Qwen3-14B to overflow on 42 of 90 attempts on MGSM (stopping at 28 generations). Similarly, Qwen3-30B-A3B truncated 42% of its MMLU designer proposals under a 4,096-token output cap before raising its designer cap to 12,288 tokens.
* Unpenalized search breeds **runaway worker call counts and sandbox timeouts**: without a token penalty, designers routinely construct 32-to-104-call ensembles; 13 MGSM test evaluations hit the 1-hour sandbox timeout until test caps were scaled dynamically, and two ARC-hard designs spun CPU until halted by the 4-hour evaluation cap.
* Strict **output-parser rules** masquerade as capability gaps in both stacks: on MMLU, 27% of Mistral-7B's CoT replies (`D. Mass and acceleration`) had no extractable letter under stock ADAS's strict regex (`64.5%` accuracy when parsed vs `47.2%` scored). On Copilot, Claude Haiku 5.5 frequently replied in Python dict syntax (`{{'answer': ...}}`) with unescaped apostrophes (`'officials' personalities'`), silently zeroing 2% to 9% of answers and depressing MMLU CoT from **95.6% to 87.8%** and GPQA from **85.4% to 81.2%** until repaired in the gateway.
* **Hosted APIs shift beneath long-running campaigns:** between October and November 2026, Copilot began withholding **100%** of Claude Haiku 5.5 worker replies requesting JSON (`finish_reason: content_filter` with empty/placeholder text; 2,329 of 2,700 calls blocked in voided wave 1, while Haiku *designer* calls saw only 2.4% filtering), ignored `temperature` across all SDK calls, billed a hidden `claude-sonnet-5` pre-call on 71,394 of 89,264 Claude Sonnet 5.5 requests (+63% to +81% cost per affected call), rejected ADAS worker system prompts on Claude Opus 5.5 with HTTP 400, and experienced a 3-hour service outage across the 346k-call crossover run. A post-campaign code audit also caught and fixed `LLMAgentBase.query` swallowing HTTP 422 / bare-scalar worker errors as empty answers and unpacking JSON keys in arrival order rather than `output_fields` order.
* Auditing **stock ADAS uncovered five silent harness bugs** fixed and locked down with 222+ offline end-to-end checks prior to campaigning (numeric JSON answers on MGSM, binary median collapse, blind-prompt metadata leaks, `vLLM 0.28` `guided_json` no-ops, and `_arc/search.py` `exec()` scope / `eval()` / grid-mutation / `test_iuput` bugs), while our fidelity audit's blind stock-format MGSM control (`pmg_qwen3.5-35b-a3b_stock`) remains queued on our HPC cluster.

{svg_embed("arch_mgsm_answer_first.svg", "Static dataflow diagram of Nemotron-3-Nano answer-first MGSM design", "Figure 7a. Anatomy of a silent failure: Nemotron-3-Nano's MGSM selection (gen 23, 44.6% test, -46.9 vs Debate). Amber nodes flag LLMAgentBase instances where 'answer' is requested before 'thinking', suppressing chain-of-thought deliberation.")}

{fig_embed(6)}

## Geometry of the Discovered Design Space

Because test accuracy compresses near benchmark ceilings or format plateaus, scalar fitness hides whether different meta-agents explore genuinely different architectures (Q7, Q8, Q9). We embedded all **1,356 distinct diagrams** (`1,243` newly generated/control designs across open-weight, hosted, and crossover campaigns + `164` original GPT-3.5 entries) across **seven static representations** (12 canonical AST features + diagram traits, canonical AST pq-grams {c("augsten2005approximate")} correlating with exact tree edit distance at $\\rho = 0.81$, Weisfeiler-Lehman dataflow graph kernels {c("shervashidze2011weisfeiler")}, raw code TF-IDF tokens, `all-MiniLM-L6-v2` prompt embeddings, `gte-modernbert-base` full-`forward()` code embeddings {c("warner2024modernbert")}, and rationale embeddings) plus within-benchmark **behavioral error-set Jaccard** distance (computed over held-out test questions for open vLLM panels and over validation questions for lean-tested Copilot campaigns).

* Meta-agents leave **recognizable cross-run and cross-benchmark fingerprints in prose and code far more than in graph wiring (Q8)**: across all experiments, **5-nearest-neighbor classification** excluding the same run identifies which designer wrote a workflow at **65.0%** from rationales (permutation null 11.2%), **58.2%** from code tokens (null 11.2%), and **53.7%** from ModernBERT code embeddings (null 10.8%), dropping to **31.2%** on pure Weisfeiler-Lehman dataflow topology (null 10.9%). Restricting neighbors strictly to **unseen benchmarks** (excluding same-benchmark Copilot replicates) preserves the exact pattern: **65.2%** rationale (null 15.1%), **56.2%** code tokens (null 16.4%), **53.2%** ModernBERT code (null 15.6%), and **30.3%** WL graph topology (null 15.4%).
* **Designers write their own signature code regardless of the worker, while the worker dictates which questions fail:** in the `DROP-hard` 2x2 crossover (`120` generated designs across `8` runs), **7 of 7 static views** group designs by *designer* rather than *worker*; under ModernBERT code embeddings, **98.1%** of a design's 5 nearest neighbors from other runs share the **same designer** versus **36.3%** sharing the **same worker** (`42.9%` expected by chance). Under **behavioral error overlap** (validation questions), the relationship flips completely: **100.0%** of nearest neighbors share the **same worker** versus **47.5%** sharing the designer (`0.0%` same designer on the other worker)!
* Within-designer **run-to-run variance can still exceed cross-designer structural differences**: in Phase 2 on DROP, identical prompts to Claude Haiku 5.5 produced a deeply programmatic workflow family in replicate a (median **66 statements**, structural depth **10**, question-type routing in 11/30 designs) and a flat prompt-only family in replicate b (median **17 statements**, depth **0**, role specialization in 29/30 designs) that achieved the same test F1 (95.1% vs 93.4%).
* **Active parameter count, rather than total MoE size**, tracks multi-agent breadth on open models: dense 14.8B and 26.9B Qwen designers build larger topologies (up to 6.9 agents/design) than 3.4B-to-5.7B-active MoEs (gpt-oss-120b writes no larger graphs than gpt-oss-20b despite 5.6x total parameters), while Nemotron-3-Super pairs few static roles with high loop multiplicity (~35 calls/question on both MMLU and MGSM).
* Static **code similarity predicts shared failure modes** mainly when designs diversify structurally: Mantel Spearman correlation between ModernBERT code distance and per-question error overlap is strong on **open ARC ($\\rho = 0.68$)** and **Copilot Haiku DROP ($\\rho = 0.70$)**, moderate on **DROP-hard ($\\rho = 0.28$)**, open MMLU ($\\rho = 0.29$), MGSM ($\\rho = 0.25$), and DROP ($\\rho = 0.22$), and weak on ARC-hard v2 ($\\rho = 0.10$) and stock Luna DROP ($\\rho = -0.09$).
* Substantial **search compute goes to re-evaluating near-copies**, and **static embeddings cannot safely prune evaluations (Q9)**: **10% to 35%** of validation worker calls across MMLU, MGSM, DROP, and DROP-hard (**59%** on stock Haiku DROP; **14%** on ARC-hard v2; **0%** on open ARC) evaluate near-identical duplicates or prompt-only edits, yet 52.9% of near-identical edits on open DROP swing validation F1 by >10 points, and causal prefix-only k-NN surrogates ($\\rho \\le 0.33$) lose **1 to 6 actual validation winners** per benchmark.

## Synthesis Seven Core Questions and Takeaways

Synthesizing all **52 designer searches**, **4 random controls**, **batch-15 reviewer controls**, and the **1,356-diagram structural analysis** directly answers both the seven overarching synthesis questions from our post-crossover study assessment and our nine pre-registered research questions (`Q1` to `Q9`) {c("sutton2019bitter")}.

{seven_q_table}

{q_table}

### Key Takeaways

* Always benchmark automated agent search against the **strongest single-call and seed baselines** (pooling repeated baseline runs), never Self-Consistency alone, because switching from Self-Consistency to the strongest seed or pooled format-matched CoT flips our headline win rate across 52 searches from **31/52 (60%)** to **6/52 (12%)**.
* **Upgrade and properly format the worker before searching over multi-agent scaffolds:** in our 2x2 crossover on `DROP-hard`, the worker contrast was **2.5x** the designer contrast (**+8.2 vs +3.3 F1**, subject to Amendment 2 family and split-selection caveats), and a single Format-CoT call on Sonnet 5.5 (76.6% pooled) beat every multi-call workflow searched for GPT-6 Luna (best 72.7%).
* **Match designer capability to worker capability when search is warranted, regardless of model family:** weak designers bottleneck strong workers (Haiku-for-Sonnet trailed Sonnet-for-Sonnet by **-5.7 F1**), frontier designers add little over capable lightweight designers on weak text workers (+1.0 F1 on Luna DROP-hard at ~60x designer cost), and self-design confers no special advantage over cross-family pairing.
* **Screen for benchmark saturation (<85% best fixed baseline) and audit answer formatting before running search:** ceiling compression on classic MMLU, MGSM, GPQA, stock DROP (94% to 95% Format-CoT), and stock 5x5 ARC (92% to 98% 1-call) masks real interaction effects while turning output-parser or format mismatches into +12 to +25 point mirages.
* **Never force reasoning models to emit chain-of-thought inside capped JSON strings, and forbid `answer`-first field schemas:** separating native `<think>...</think>` channels eliminates 22% to 45% call truncation and lets 1 call match 7-call Debate on MGSM (90.5% vs 90.6%), while enforcing reasoning-before-answer JSON schemas prevents **59 of 60** catastrophic math collapses.
* **Target unsaturated tasks with executable ground-truth feedback, and always run empty-worker attribution (`worker_free_check` / `--worker_disabled`):** genuine algorithmic discoveries, such as consensus program synthesis (+9.4 to +15.1 on Phi-4 ARC), leave-one-out demonstration cross-validation (+8.5 on ARC-hard v2), and dihedral test-time augmentation (+9.9 on ARC-hard v2), arise when candidate code can be verified on examples, and zero-worker audits cleanly separate worker orchestration (0/142 on ARC-hard v2) from designer-written solvers (7/60 on Phi-4 ARC).
"""

    # HTML version for standalone Distill blogpost
    return f"""<section id="executive-summary-and-scope">
  <h2>Executive Summary and Scope</h2>
  <p class="section-lead">
    Automated Design of Agentic Systems (ADAS) introduced Meta Agent Search {c("hu2024adas")}, where a meta-agent iteratively programs new multi-agent workflows in Python to orchestrate a fixed worker model across reasoning, math, reading comprehension, and visual abstraction tasks. One year after its original evaluation on non-reasoning <code>gpt-3.5-turbo-0125</code>, modern open-weight and hosted models deliberate internally, follow structured schemas differently, and saturate many classic benchmarks on a single call.
  </p>

  <div class="kpi-strip">
    <div class="kpi-card">
      <span class="kpi-label">Designs Archived &amp; Drawn</span>
      <strong class="kpi-val">1,243 <small>+ 164 orig</small></strong>
      <span class="kpi-sub">1,133 designer + 110 random · 1,356 diagrams</span>
    </div>
    <div class="kpi-card">
      <span class="kpi-label">Beat Strongest Control</span>
      <strong class="kpi-val accent">6 / 52</strong>
      <span class="kpi-sub">Phi-4 ARC (2), DROP-hard Sonnet (2), ARC-hard v2 (2)</span>
    </div>
    <div class="kpi-card">
      <span class="kpi-label">Beat Self-Consistency Instead</span>
      <strong class="kpi-val">31 / 52</strong>
      <span class="kpi-sub">Weak baselines create a mirage of widespread search gains</span>
    </div>
    <div class="kpi-card">
      <span class="kpi-label">Worker vs Designer Effect</span>
      <strong class="kpi-val good">+8.2 vs +3.3</strong>
      <span class="kpi-sub">DROP-hard 2×2 F1 (see family &amp; split caveats)</span>
    </div>
  </div>

  <ul>
    <li>Across our complete replication, reviewer-control, and designer-by-worker crossover campaigns, we generated and archived <strong>1,243 new agent designs</strong> (<strong>1,133</strong> designer-generated plus <strong>110</strong> random-recombination controls: <code>643</code> open-weight vLLM, <code>330</code> stock hosted Copilot [80 random], and <code>270</code> unsaturated crossover [30 random], plus <code>164</code> original GPT-3.5 archive entries = <strong>1,356 distinct static dataflow diagrams</strong>) across <strong>52 designer searches and 4 random-recombination controls</strong> (~390+ H100 GPU-hours on 8 open models from 14.8B to 120.7B parameters, and <strong>106,961 AI credits</strong>, ~$1,069.61, across hosted Claude and OpenAI models).</li>
    <li>Evaluated against Self-Consistency {c("wang2023selfconsistency")}, the classic ADAS reference baseline, <strong>31 of 52 (60%)</strong> completed designer searches clear statistical significance (95% paired bootstrap confidence intervals above zero).</li>
    <li>Evaluated against the <strong>strongest single-call or seed baseline</strong> in each setting (LLM Debate {c("du2023improving")}, Quality-Diversity {c("pugh2016quality")}, Self-Refine {c("madaan2023selfrefine")}, or pooled single-call Format-CoT), <strong>only 6 of 52 (12%) searches win significantly</strong>: two on open ARC {c("chollet2019measure")} with non-reasoning Phi-4 (+15.1 and +9.4), two on audited unsaturated <code>DROP-hard</code> (both Sonnet-for-Sonnet runs at +5.5 and +6.2 vs pooled Format-CoT; 0 of 6 Luna <code>DROP-hard</code> runs clear pooled Format-CoT), and two on relabeled <code>ARC-hard v2</code> (+9.9 and +8.5 over Self-Refine, with a dihedral-orientation caveat on the +9.9 run).</li>
    <li>On a pre-registered <strong>2×2 designer-by-worker crossover</strong> (<code>DROP-hard</code>), <strong>the worker effect (+8.2 F1 [+5.6, +11.0]) outweighs the designer effect (+3.3 F1 [+1.7, +5.0]) by 2.5×</strong>, with a <strong>+4.7 F1 [+1.7, +7.7] interaction</strong> showing that a stronger designer pays off mainly when paired with an equally strong worker; even the best multi-call scaffold on lightweight GPT-6 Luna (72.7%) loses to a single Format-CoT call on Claude Sonnet 5.5 (76.6% pooled). Caveat: under Amendment 2, replacing Haiku with sibling OpenAI <code>GPT-6 Luna</code> on a split filtered by <code>GPT-5.6 Luna</code> confounds worker tier with model family and split-selection bias, and question-only CIs omit <code>n = 2</code> run-to-run search variance.</li>
    <li>On open-weight reasoning models, enabling <strong>native internal reasoning</strong> (<code>&lt;/think&gt;</code> separated from JSON output) lifts single-call Chain-of-Thought {c("wei2022chain")} on MGSM {c("shi2023language")} by <strong>+10.3 points</strong> (80.2% to 90.5%), matching the 7-call LLM Debate ceiling (90.6%) that 238 searched designs could not surpass, and beats every 4k-JSON multi-agent scaffold on ARC by <strong>+10 to +26 points</strong> at under half the tokens.</li>
    <li>On stock hosted DROP {c("dua2019drop")}, <strong>14 of 14</strong> designer searches clear Self-Consistency (+2.8 to +25.4 F1), yet a one-line prompt instruction matching the F1 scorer (<strong>Format-CoT</strong>, 1 call) ties or beats <strong>every single search</strong> at <strong>1/7th to 1/13th the cost</strong>; meanwhile, static AST inspection of MGSM uncovered a silent schema-order bug where listing <code>answer</code> before <code>thinking</code> collapses accuracy below 50% in <strong>59 of 60</strong> designs (median <strong>28.5%</strong> vs <strong>81.2%</strong>).</li>
  </ul>

  {fig_embed(0)}

  <div class="table-scroll l-body-outset">
    <table>
      <thead>
        <tr>
          <th>Campaign Arm</th>
          <th>Benchmark / Split</th>
          <th>Worker Model</th>
          <th>Searches (Designs)</th>
          <th>Best Selected Test</th>
          <th>vs Self-Consistency (95% CI)</th>
          <th>vs Strongest Control (95% CI)</th>
          <th>Verdict</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td>Open-weight (vLLM)</td>
          <td>MMLU {c("hendrycks2021measuring")}</td>
          <td>Mistral-7B-v0.2</td>
          <td>8 (240)</td>
          <td>57.1% (Nemotron-Super)</td>
          <td>+1.5 [-1.4, +4.2]</td>
          <td>+1.5 [-1.4, +4.2] vs SC</td>
          <td>Null (0/8 win)</td>
        </tr>
        <tr>
          <td>Open-weight (vLLM)</td>
          <td>MGSM {c("shi2023language")}</td>
          <td>Qwen3-30B-A3B</td>
          <td>8 (238)</td>
          <td>90.2% (Qwen3.5-35B)</td>
          <td class="good-txt">+2.9 [+1.2, +4.5]</td>
          <td>+0.1 [-1.4, +1.6] vs Debate</td>
          <td>Null vs Debate (0/8 win)</td>
        </tr>
        <tr>
          <td>Open-weight (vLLM)</td>
          <td>DROP {c("dua2019drop")}</td>
          <td>Mistral-7B-v0.2</td>
          <td>3 (90)</td>
          <td>46.1% F1 (Qwen3.5-27B)</td>
          <td>+2.7 [-0.2, +5.6]</td>
          <td>+2.7 [-0.2, +5.6] vs SC (Format-CoT +5.0)</td>
          <td>Null vs SC (0/3 win)</td>
        </tr>
        <tr>
          <td>Open-weight (vLLM)</td>
          <td>ARC {c("chollet2019measure")}</td>
          <td>Phi-4 (14.7B)</td>
          <td>3 (75)</td>
          <td>36.0% (Qwen3.5-35B)</td>
          <td class="good-txt">+16.8 [+11.3, +22.7]</td>
          <td class="good-txt">+15.1 [+9.4, +21.1] vs QD</td>
          <td class="good-txt"><strong>Clear reproduction (2/3 win)</strong></td>
        </tr>
        <tr>
          <td>Hosted (Copilot SDK)</td>
          <td>DROP (stock) {c("dua2019drop")}</td>
          <td>Claude Haiku 5.5</td>
          <td>4 + 1 ctrl (140)</td>
          <td>95.1% F1 (Haiku rep a)</td>
          <td class="good-txt">+14.7 [+11.4, +18.3]</td>
          <td>+0.3 [-1.0, +1.7] vs Format-CoT</td>
          <td>100% explained by format</td>
        </tr>
        <tr>
          <td>Hosted (Copilot SDK)</td>
          <td>DROP (stock) {c("dua2019drop")}</td>
          <td>GPT-6 Luna</td>
          <td>10 + 1 ctrl (190)</td>
          <td>93.9% F1 (Haiku batch b)</td>
          <td class="good-txt">+25.4 [+21.4, +29.5]</td>
          <td>-0.2 [-2.4, +2.1] vs Format-CoT</td>
          <td class="bad-txt">0/10 beat Format-CoT</td>
        </tr>
        <tr>
          <td>Crossover (Copilot)</td>
          <td>DROP-hard v1 (unsat.)</td>
          <td>GPT-6 Luna</td>
          <td>6 + 1 ctrl (105)</td>
          <td>72.7% F1 (Sonnet rep a)</td>
          <td class="good-txt">+10.9 [+7.4, +14.4]</td>
          <td>+3.3 [-0.6, +7.2] vs pooled Format-CoT</td>
          <td>0/6 beat pooled Format-CoT</td>
        </tr>
        <tr>
          <td>Crossover (Copilot)</td>
          <td>DROP-hard v1 (unsat.)</td>
          <td>Claude Sonnet 5.5</td>
          <td>4 (60)</td>
          <td>82.8% F1 (Sonnet rep b)</td>
          <td class="good-txt">+15.8 [+12.0, +19.7]</td>
          <td class="good-txt">+6.2 [+3.1, +9.3] vs pooled Format-CoT</td>
          <td class="good-txt"><strong>2/2 Sonnet-self win (5–10× cost*)</strong></td>
        </tr>
        <tr>
          <td>Crossover (Copilot)</td>
          <td>ARC-hard v2 (unsat.)</td>
          <td>GPT-6 Luna</td>
          <td>6 + 1 ctrl (105)</td>
          <td>92.3% (Luna self rep a)</td>
          <td class="good-txt">+13.4 [+5.6, +21.8]</td>
          <td class="good-txt">+9.9 [+4.2, +16.2] vs Self-Refine</td>
          <td class="good-txt"><strong>2/6 beat best seed; 6/6 beat 1-call</strong></td>
        </tr>
      </tbody>
    </table>
  </div>
</section>

<section id="worker-and-domain-headroom">
  <h2>Worker and Domain Headroom</h2>
  <p class="section-lead">
    Before launching evolutionary searches, we screened open-weight and hosted workers across MMLU {c("hendrycks2021measuring")}, MGSM {c("shi2023language")}, DROP {c("dua2019drop")}, GPQA Diamond {c("rein2024gpqa")}, and ARC {c("chollet2019measure")} alongside ADAS's seven hand-designed seed scaffolds: Chain-of-Thought {c("wei2022chain")}, Self-Consistency {c("wang2023selfconsistency")}, LLM Debate {c("du2023improving")}, Self-Refine / Reflexion {c("madaan2023selfrefine,shinn2023reflexion")}, Step-Back Abstraction {c("zheng2023take")}, Quality-Diversity {c("pugh2016quality")}, and Dynamic Assignment of Roles.
  </p>
  <ul>
    <li>Most modern open-weight workers sit near benchmark ceilings on MMLU and MGSM before any search begins: Phi-4 (82.7% MGSM CoT, 90.1% MMLU CoT), Qwen3.5-27B (81.2% / 93.0%), Qwen3-30B-A3B (76.3% / 85.2%), Nemotron-3-Nano (75.5% / 87.2%), and gpt-oss-20b (86.2% low effort / 90.9% high effort on MGSM) leave narrow room for multi-agent scaffolding, whereas Mistral-7B-v0.2 is near the floor on MGSM (14.2%) and mid-range on MMLU (46.4% screen; 47.2% across 128 × 5 passes).</li>
    <li>Explicit Chain-of-Thought prompting helps strong open-weight workers far more than weak ones on MGSM (+51.3 points over bare prompting for Phi-4 and +39.8 points for Qwen3.5-27B, compared to +7.6 points for Mistral-7B).</li>
    <li>Hand-designed seed scaffolds yield task-conditional, non-monotonic gains on open models: on MGSM, 5 of 6 non-CoT seeds clear CoT + 5 points for both Mistral-7B (10.9% CoT to 28.1% best seed) and Qwen3-30B-A3B (74.2% to 88.3%), whereas on DROP, where original ADAS reported its largest GPT-3.5 gain (+13.6 F1), almost no seed clears CoT + 5 for modern open models and Step-Back costs Mistral-7B 19.5 F1 points.</li>
    <li>On lightweight hosted models (Claude Haiku 5.5, GPT-6 Luna, GPT-5.6 Luna), hand-designed scaffolds add nothing at all: across <strong>72 seed-agent evaluations</strong> (3 workers × 4 domains × 6 seeds), <strong>0 of 72</strong> beat single-call CoT by 5 points, with a mean delta of <strong>-0.1 points</strong> (median +0.1, range -7.9 to +4.9).</li>
    <li>Prompting hosted models to reason step-by-step is equally redundant: bare prompting minus CoT averages <strong>-0.1 points</strong> (-2.1 to +1.9) across MGSM (91% to 94%), MMLU (94% to 96%), DROP (63% to 76% F1), and GPQA Diamond (84% to 89%), because these models allocate internal reasoning tokens regardless of prompt phrasing.</li>
    <li>Our pre-registered hosted <strong>ARC validation screen</strong> (<code>9</code> cells, <code>7,200</code> model calls, <code>811.7</code> credits) stopped mechanically before touching the 60 test tasks because every hosted worker breached both saturation ceilings on ADAS's 5×5 public ARC tasks: 5-pass stock code-CoT hit <strong>94.0%</strong> (Haiku 5.5), <strong>94.0%</strong> (GPT-6 Luna), and <strong>89.0%</strong> (GPT-5.6 Luna) against the <code>10%–85%</code> eligibility band, 1-call Format-Explicit Code CoT hit <strong>97%</strong>, <strong>98%</strong>, and <strong>92%</strong> (above the <code>90%</code> ceiling, adding +8.0 [+1.0, +17.0] on Luna over stock code-CoT), and multi-call seeds reached <strong>98% to 100%</strong>. Direct-grid CoT trailed code-writing CoT by 4 to 8 points on every hosted worker.</li>
    <li>In a controlled first-shot screen of 9 candidate open designers (6 proposals each on MGSM at temperature 0.8), every modern reasoning model produced valid executable agent systems (4/6 to 6/6 usable; older non-reasoning Mixtral-8x7B managed 3/6), spontaneously adapted to multilingual inputs (8 of 47 designs translated non-English MGSM questions into English despite no seed doing so), and actively read worker capability metadata (18 of 47 rationales cited the worker's 14.2% baseline).</li>
  </ul>
</section>

<section id="open-weight-search-panels">
  <h2>Open Weight Search Panels</h2>
  <p class="section-lead">
    We executed full ADAS evolutionary panels across four open-weight regimes chosen for non-trivial scaffold headroom, evaluating <strong>643 generated designs</strong> across <strong>22 independent search runs</strong> on held-out test splits using 4,000-resample paired bootstrap intervals (selecting each cell's winner strictly on validation, earliest generation on ties).
  </p>

  {fig_embed(1)}

  <h3 id="mmlu-with-mistral-7b">MMLU with Mistral 7B</h3>
  <ul>
    <li>Across all 8 reasoning designers (30 generations each, 128 validation / 800 test questions, 240 generated designs), <strong>no designer beat Self-Consistency on test</strong>: validation-selected test accuracies span <strong>54.4% to 57.1%</strong>, with paired differences against Self-Consistency ranging from <strong>-1.4 [-4.1, +1.4]</strong> (Nemotron-3-Nano) to <strong>+1.5 [-1.4, +4.2]</strong> (Nemotron-3-Super), every 95% CI straddling zero.</li>
    <li>Apparent validation breakthroughs of <strong>64.1% to 68.0%</strong> (roughly +10 points above seed baselines) are statistical selection mirages: simulating the maximum of 30 binomial draws on 128 noisy questions around the true seed accuracy yields a median best-of-30 validation score of <strong>64.1%</strong> (90% range 61% to 68%).</li>
    <li>Validation correlates moderately with test among the 206 non-broken designs (Spearman ρ = 0.64), and 12 of 240 generated designs beat Self-Consistency significantly on test (roughly double the ~6 expected under the null, up to +4.6 points under a retrospective test oracle), but 128 validation questions cannot reliably isolate them.</li>
    <li>Worker call budgets vary <strong>5.8×</strong> across designers without buying test accuracy: Nemotron-3-Super averages <strong>35.1 worker calls/question</strong> (41.6 for its selected gen-25 design) and Qwen3-30B-A3B averages <strong>24.6</strong>, whereas Qwen3.5-27B uses <strong>7.0 calls/question</strong> for virtually identical test accuracy (55.9% vs 57.1%).</li>
    <li>Re-evaluating the exact same seed agent on the same 800 test questions across cells shifts accuracy by up to <strong>3.0 percentage points</strong> (CoT: 52.6% to 55.4%; Step-Back: 52.9% to 55.9%), matching the entire spread across meta-agent families.</li>
  </ul>

  <h3 id="mgsm-with-qwen3-30b-a3b">MGSM with Qwen3 30B A3B</h3>
  <ul>
    <li>Across 8 designers including a <strong>self-design</strong> cell where Qwen3-30B-A3B programs workflows for itself (238 generated designs, 128 validation / 800 test questions), <strong>zero selected designs beat hand-designed LLM Debate</strong> (90.1% to 91.5% across cells): paired deltas vs Debate span <strong>-46.9</strong> (Nemotron-3-Nano) and <strong>-4.8 to +0.1</strong> across the remaining seven designers, with four significantly worse.</li>
    <li>Across all <strong>237 tested designs</strong>, <strong>0</strong> score significantly above LLM Debate on test and <strong>200</strong> score significantly below it; even cheating by picking each run's best design on test adds at most +0.9 points, and no generated design is both cheaper than Debate (7 calls, 6.1k tokens/question) and as accurate.</li>
    <li>Comparing only against Self-Consistency creates a false positive: Qwen3.5-35B-A3B (<strong>+2.9 [+1.2, +4.5]</strong>), Qwen3.5-27B (<strong>+2.9 [+0.9, +5.0]</strong>), and Qwen3-30B-A3B self-design (<strong>+2.2 [+0.4, +4.2]</strong>) all beat CoT-SC significantly, yet they only match Debate while spending <strong>1.3× to 12.4×</strong> Debate's worker tokens (up to 54 calls and 75.7k tokens/question for Qwen3.5-27B's winner).</li>
    <li>Validation-to-test correlation is very tight among the 170 working designs (Spearman ρ = 0.93), ruling out validation noise as the bottleneck; instead, the seed union already solves <strong>94.2%</strong> of test questions, and all 293 evaluated agents combined leave just <strong>10 of 800</strong> questions unsolved.</li>
  </ul>

  <h3 id="drop-with-mistral-7b">DROP with Mistral 7B</h3>
  <ul>
    <li>Across 3 designers (Qwen3.5-27B, Qwen3.5-35B-A3B, gpt-oss-120b; 30 generations each, 90 designs, 128 validation / 800 test questions), only <strong>Qwen3.5-27B</strong> achieved a positive gain: its gen-28 <em>Adaptive Type-Aware Debate</em> reached <strong>46.1% test F1</strong>, beating pooled LLM Debate (40.5%) by <strong>+5.6 [+2.6, +8.5]</strong> and pooled CoT (40.0%) by <strong>+6.1 [+3.1, +9.2]</strong>, while edging the strongest pooled seed on test, CoT-SC (43.4%), by <strong>+2.7 [-0.2, +5.6]</strong> at 7.0 calls/question.</li>
    <li>Both other searches failed to improve over seeds: gpt-oss-120b's selected <em>Self-Consistent Ranker</em> scored <strong>40.2% F1</strong> (-3.2 [-6.5, -0.0] vs CoT-SC at 23.9 calls/question), and Qwen3.5-35B-A3B's <em>Confidence-Gated Debate</em> scored <strong>41.4% F1</strong> (-2.0 [-4.7, +0.7] vs CoT-SC, with 18 of its 30 designs collapsing below 30 F1).</li>
    <li>Two dedicated reviewer controls (Batch 15 Controls A and A2) verified that Qwen3.5-27B's DROP gain is genuine worker scaffolding rather than a format trick or hardcoded solver: on Mistral-7B, single-call Format-CoT adds only <strong>+1.2 [-2.1, +4.4]</strong> F1 over stock CoT (40.6% vs 39.5%, while increasing zero-F1 questions from 329 to 438), Qwen3.5-27B's selected design beats Format-CoT head-to-head on the same 800 questions by <strong>+5.0 [+1.5, +8.5]</strong>, and re-running all 90 DROP designs against an empty-string stub worker (<code>worker_free_check</code>, 683k stub calls) yields <strong>0.0% F1 on 90 of 90 designs</strong>.</li>
  </ul>

  <h3 id="arc-with-phi-4">ARC with Phi 4</h3>
  <ul>
    <li>Pairing modern designers with <strong>Phi-4</strong> (14.7B dense non-reasoning transformer, 16k context, 9.0% validation CoT baseline), the closest modern analogue to GPT-3.5, <strong>cleanly reproduces and exceeds the original ADAS effect</strong>: across 25 generations (20 validation / 60 test tasks × 5 passes = 300 test evaluations per design), selected designs reach <strong>30.3% to 36.0%</strong> on test versus <strong>17.1% to 20.9%</strong> for the five pooled seeds (original ADAS with GPT-3.5 reported 8.0% best seed to 13.7% best test design, or 10.7% under strict validation selection).</li>
    <li><strong>Qwen3.5-35B-A3B</strong> (<em>Diagnostic Progressive Verification</em>, gen 17) achieved <strong>36.0% test accuracy</strong>, beating the best pooled seed on test (Quality-Diversity, 20.9%) by <strong>+15.1 [+9.4, +21.1]</strong> and Self-Refine (19.6%) by <strong>+16.4 [+10.8, +22.9]</strong> using 6 distinct agent roles, example-execution diagnostics, and <strong>45.4 worker calls/task</strong> (0 worker-free tasks).</li>
    <li><strong>Qwen3.5-27B</strong> (<em>Consensus-Driven Program Synthesis</em>, gen 10) achieved <strong>30.3% test accuracy</strong> (<strong>+9.4 [+4.8, +14.6]</strong> over Quality-Diversity) at just <strong>9.0 worker calls/task</strong> by ranking candidate Python <code>transform</code> functions using example pass rates plus agreement with a cell-by-cell majority-vote grid before targeted refinement (0 worker-free tasks).</li>
    <li><strong>gpt-oss-120b</strong> (gen 18, <strong>31.3% test</strong>, +10.4 [-0.4, +21.4] vs Quality-Diversity at 7.4 calls/task) gained through a qualitatively different mechanism: <strong>the designer wrote its own 278-statement ARC solver</strong> inside <code>forward()</code>, running breadth-first search over rotations, flips, color remappings, separator-line crops, bounding boxes, and pairwise compositions against training pairs. Stub-worker auditing proves this pure-Python search solves <strong>7 of 60 test tasks (11.7%) with zero worker calls</strong>, while its Phi-4 fallback solves 22.3% of the remaining 53 tasks (indistinguishable from seed level).</li>
    <li>Even simpler, gpt-oss-120b's generation-1 design bypassed code synthesis entirely and asked Phi-4 for the output grid directly in a single call (~0.9k tokens/task), scoring <strong>25.0% on test</strong> (+4.1 to +7.9 points above all five code-writing seeds, n.s., at one-eighth of Self-Refine's token cost), showing that ADAS's code-only ARC seed baseline understates Phi-4's direct capability, though searched synthesis designs still add +5 to +11 points above direct grid prediction.</li>
  </ul>

  <div class="l-body-outset">
    {svg_embed("arch_arc_qwen35.svg", "Static dataflow diagram of Qwen3.5-35B-A3B Diagnostic Progressive Verification on ARC", "Figure 3a. Qwen3.5-35B-A3B's ARC winner (Diagnostic Progressive Verification, gen 17, 36.0% test): multi-role candidate generation, execution feedback loops, routing, and consensus verification.")}
    {svg_embed("arch_arc_oss120_bfs.svg", "Static dataflow diagram of gpt-oss-120b Pruned BFS Primitive Search on ARC", "Figure 3b. gpt-oss-120b's ARC selection (Pruned BFS Primitive Search, gen 18, 31.3% test): notice the direct Task-to-Answer edge from the designer's own Python BFS solver, answering 7 of 60 test tasks without calling Phi-4.")}
    {svg_embed("arch_drop_qwen27.svg", "Static dataflow diagram of Qwen3.5-27B Adaptive Type-Aware Debate on DROP", "Figure 3c. Qwen3.5-27B's DROP winner (Adaptive Type-Aware Debate, gen 28, 46.1% test F1): compact 22-statement multi-round typed debate (+5.0 F1 over Format-CoT in paired testing).")}
  </div>

  {fig_embed(2)}
</section>

<section id="internal-reasoning-versus-external-scaffolding">
  <h2>Internal Reasoning versus External Scaffolding</h2>
  <p class="section-lead">
    A central question for agentic systems in 2026 (Q1 and Q4) is whether multi-call Python scaffolding still pays off when the underlying worker is post-trained to reason internally, or whether standard JSON-structured agent harnesses artificially handicap reasoning models.
  </p>
  <ul>
    <li>In our initial ARC worker screen under stock ADAS JSON formatting with a 4,096-token output cap (Batch 11), reasoning workers appeared to benefit massively from multi-agent seeds: Nemotron-3-Nano jumped from 11% (CoT) to 39% (CoT-SC, <strong>+28 points</strong>), Qwen3-30B-A3B from 23% to 42% (<strong>+19</strong>), and Qwen3.5-27B from 63% to 80% (<strong>+17</strong>).</li>
    <li>Call-level inspection revealed that those apparent scaffold gains were an artifact of <strong>JSON output truncation</strong>: forced to write chain-of-thought inside a JSON <code>thinking</code> string before <code>code</code>, workers hit the 4,096-token ceiling mid-JSON in <strong>42%</strong> of all calls for Qwen3-30B-A3B, <strong>45% (+13% missing fields)</strong> for Nemotron-3-Nano, and <strong>22%</strong> for Qwen3.5-27B (versus &lt;1% for non-reasoning Phi-4 and Mistral-7B). On Qwen3.5-27B, 17 of the 18 runs recovered by Debate over CoT were un-truncated replies rather than corrected logic.</li>
    <li>Serving the exact same three workers with <strong>native reasoning</strong> (<code>qwen3</code> and <code>nemotron_v3</code> reasoning parsers, JSON enforced only after <code>&lt;/think&gt;</code>, 32k token budget; Batch 12) caused <strong>single-call plain CoT to beat every 4k-JSON multi-agent scaffold at under half the token cost</strong>:
      <ul>
        <li><strong>Nemotron-3-Nano</strong> single-call CoT jumped from 11% to <strong>65%</strong>, beating its best 4k-JSON multi-agent scaffold (39%) by <strong>+26 points [+11, +42]</strong> at 13k vs 27k tokens/task.</li>
        <li><strong>Qwen3-30B-A3B</strong> single-call CoT jumped from 23% to <strong>57%</strong>, beating its best 4k-JSON scaffold (42%) by <strong>+15 points [+6, +25]</strong> at 10k vs 25k tokens/task.</li>
        <li><strong>Qwen3.5-27B</strong> single-call CoT jumped from 63% to <strong>90%</strong>, beating its best 4k-JSON scaffold (80%) by <strong>+10 points [-3, +25]</strong> at 15k vs 20k tokens/task.</li>
      </ul>
    </li>
    <li>Once native reasoning is enabled on ARC, hand-designed scaffolds add almost nothing on Qwen3-30B-A3B (+4 [-3, +11] for CoT-SC at 5.8× tokens, while Self-Refine, Debate, and Quality-Diversity score <em>below</em> plain CoT) or Qwen3.5-27B (+6 [+1, +12] at 4.7× tokens near the 96% ceiling), leaving only verbose Nemotron-3-Nano with a genuine Debate gain (+14 [+6, +23] at 3.7× tokens).</li>
    <li><strong>Batch 15 Control B confirmed the exact same substitution on MGSM (800 test questions):</strong> serving Qwen3-30B-A3B with native reasoning raised validation CoT (128 × 5) from 78.8% to <strong>88.9%</strong> and held-out test CoT from 80.2% to <strong>90.5%</strong> (<strong>+10.3 [+8.4, +12.1]</strong>) in <strong>1 call and 773 completion tokens/question</strong> (0 truncations), matching the 7-call JSON-forced LLM Debate ceiling (<strong>90.6%</strong>, difference <strong>-0.1 [-1.4, +1.1]</strong>) that 8 full ADAS search runs (238 designs) could not surpass. Under native reasoning, 7-call Debate scores <strong>90.2%</strong>, indistinguishable from 1-call CoT (<strong>-0.2 [-1.6, +1.1]</strong>).</li>
    <li>Across open workers, <strong>neither total nor active parameter count orders performance</strong>: reasoning-trained 3.4B-to-3.6B-active MoE models (Qwen3-30B-A3B and hybrid Mamba-2 Nemotron-3-Nano) beat dense 14.7B non-reasoning Phi-4 by <strong>5× to 6×</strong> on native ARC CoT (57% and 65% vs 11%), while dense 26.9B reasoning Qwen3.5-27B reaches 90%. Training generation (RL reasoning post-training) dominates parameter count, and active compute per token orders models within the reasoning generation.</li>
  </ul>

  {fig_embed(3)}
</section>

<section id="hosted-models-and-the-answer-format-mirage">
  <h2>Hosted Models and the Answer Format Mirage</h2>
  <p class="section-lead">
    To evaluate ADAS on commercial lightweight and frontier models without local GPUs, we built an OpenAI-compatible gateway over the GitHub Copilot SDK (verified in Phase 0 to add at most ~45 input tokens of overhead per call, zero hidden sub-agent calls, and exact per-token credit billing). Because stock DROP {c("dua2019drop")} was the only benchmark with sub-85% CoT scores (62.6% to 74.7% F1), we ran a multi-phase campaign with Claude Haiku 5.5 (8,724 credits) and replicated it across 20 cells with GPT-6 Luna (3,842 credits, ~242,500 calls).
  </p>
  <ul>
    <li>At face value, ADAS reproduced dramatically on hosted DROP: Claude Haiku 5.5 designing for itself (30 generations, 128 validation / 300 test questions) discovered <em>Token-F1 Minimum Bayes Risk Selection</em> (<strong>95.1% test F1</strong>, <strong>+14.7 [+11.4, +18.3]</strong> over Self-Consistency) in replicate a and <em>Evidence-Weighted Contrastive Selection</em> (<strong>93.4% test F1</strong>, <strong>+12.8 [+9.5, +16.3]</strong> over Self-Consistency) in replicate b.</li>
    <li>A 40-generation <strong>random recombination control</strong> (splicing archive members without a designer LLM) never exceeded the best seed on validation in either campaign (78.3% vs 78.5% on Haiku, test <strong>-1.8 [-4.7, +1.2]</strong> vs SC; 65.6% vs 65.9% on GPT-6 Luna, test <strong>-0.3 [-2.2, +1.6]</strong> vs SC), proving that the LLM designer rather than archive selection noise generated the +13 to +25 F1 jump.</li>
    <li>Reading the discovered code and prompts exposed the true mechanism: <strong>the entire gain on stock hosted DROP is answer formatting</strong>. Replicate a reimplemented DROP's F1 string normalizer (stripping articles, converting number words to digits) to select minimum-risk spans, while replicate b instructed every worker to output bare digits and verbatim minimal spans (cues present in 29/30 and 30/30 generated designs, vs 0/40 random recombinations).</li>
    <li>Adding a single sentence of minimal-span formatting instructions to stock single-call CoT (<strong>Format-CoT</strong>) lifts Claude Haiku 5.5 from 82.8% to <strong>94.8% test F1</strong> (<strong>+12.1 [+8.8, +15.4]</strong>) and GPT-6 Luna from 70.2% to <strong>94.0% test F1</strong> (<strong>+23.8 points</strong>), matching Haiku's 30-generation searched scaffolds (<strong>+0.3 [-1.0, +1.7]</strong> and <strong>-1.4 [-3.2, +0.3]</strong>) at <strong>1/7th to 1/13th the per-question cost</strong> (0.022 vs 0.151 and 0.283 credits/question).</li>
    <li><strong>Full 8-search replication on GPT-6 Luna confirmed both the headline and the explanation:</strong> across sequential (1 proposal/round, 15 gens) and parallel <code>batch3</code> (3 proposals/round from one archive snapshot, 5 rounds = 15 gens) searches with both GPT-6 Luna self-design and Claude Haiku 5.5 designing for Luna, <strong>8 of 8 searches cleared +5 F1 over Self-Consistency</strong> (+5.9 to +25.4 F1), yet <strong>0 of 8 beat 1-call Format-CoT</strong> (94.0% F1) and <strong>6 of 8 scored significantly below Format-CoT</strong> (-3.9 to -19.3 F1). Proposing 3 designs per round matched sequential accuracy with zero within-round near-duplicates.</li>
    <li><strong>Exact / partial / zero error decomposition explains the 11.3-point designer gap on Luna (89.8% Haiku vs 78.5% Luna):</strong> plain CoT on Luna loses 15.8 points to partial credit (e.g., <code>"5 yards"</code> vs <code>"5"</code>) and 14.0 points to zero-F1 failures (42 of 300 questions). Luna's own designs asked for a <em>"concise"</em> answer matching the answer <em>type</em>, recovering 35% to 70% of partial-credit loss while leaving zero-scored failures untouched (<strong>43 to 46 zeros</strong>, of which 1-call Format-CoT answers <strong>34 to 38</strong> exact!). Haiku's winning designs ended with a Format Normalizer (authored with <code>temperature=0.0</code>, though the Copilot SDK ignores <code>temperature</code> and serves provider defaults across all hosted calls and seeds) stripping units, currency symbols, and commas, cutting zero-F1 questions down to <strong>12 to 14</strong>.</li>
    <li><strong>Accuracy-vs-cost Pareto frontier (Q2):</strong> on stock DROP, a lightweight hosted model with 1-call Format-CoT (Haiku 5.5: <strong>94.8% F1 at 0.022 credits/q</strong>) dominates every multi-call searched workflow. Scaling to <strong>GPT-6.1 Sol Format-CoT</strong> reaches <strong>96.5% F1</strong> (<strong>+1.6 [+0.2, +3.3]</strong>) at <strong>8.4× the cost</strong> (0.184 credits/q), while <strong>Claude Sonnet 5.5 Format-CoT</strong> scores <strong>94.1% F1</strong> (-0.7) at <strong>23× the cost</strong> (0.508 credits/q; note that Copilot billed a hidden <code>claude-sonnet-5</code> pre-call on Sonnet worker requests, inflating Sonnet's apparent per-call cost by ~63% to 81%).</li>
    <li><strong>Worker reasoning effort (Q4) and cross-worker transfer (Q5):</strong> dialing effort from low to high shifts Format-CoT and searched designs by &le;0.7 F1 on both Haiku 5.5 and GPT-6 Luna (high effort adds +3.1 [+1.0, +5.3] to Luna's plain CoT only while the format is wrong), and transferring searched designs across workers retains +4.6 to +14.1 F1 leads over Self-Consistency while falling <strong>-3.0 to -14.8 F1</strong> below 1-call Format-CoT on target workers.</li>
  </ul>

  <div class="l-body-outset">
    {svg_embed("arch_copilot_haiku_mbr.svg", "Static dataflow diagram of Claude Haiku 5.5 Token-F1 Minimum Bayes Risk Selection on DROP", "Figure 5a. Claude Haiku 5.5 replicate a winner (Token-F1 Minimum Bayes Risk Selection, gen 7, 95.1% F1): five diverse candidate extractors plus a programmatic Python MBR voter normalizing articles and numerals, matched in 1 call by Format-CoT (94.8% F1).")}
  </div>

  {fig_embed(4)}
</section>

<section id="designer-and-worker-crossover-on-unsaturated-splits">
  <h2>Designer and Worker Crossover on Unsaturated Splits</h2>
  <p class="section-lead">
    Because ceiling compression (~94% to 98% one-call accuracy) masked genuine architectural differences on stock hosted benchmarks, we pre-registered a <strong>designer-by-worker crossover campaign</strong> (<code>16</code> searches + <code>2</code> random controls, <code>270</code> generated designs, <code>93,424</code> total AI credits across ~346,000 model calls over 66 wall-clock hours) on two newly constructed, unsaturated splits where no fixed baseline approaches the ceiling.
  </p>
  <ul>
    <li><strong><code>DROP-hard v1</code> (428 questions: 128 validation / 300 test):</strong> filtered from 7,772 unused DROP dev questions answered twice with Format-CoT by held-out GPT-5.6 Luna (1,124 candidates with mean F1 &lt; 1.0), audited for gold-label validity by held-out GPT-6.1 Sol (retaining 807 clean items after discarding incorrect and ambiguous keys), and sampled (<code>drophard-134db743-v1</code>). Validation Format-CoT sits at <strong>68.8%</strong> for GPT-6 Luna and <strong>74.5%</strong> for Claude Sonnet 5.5.</li>
    <li><strong><code>ARC-hard v2</code> (101 tasks: 30 validation / 71 test × 2 passes = 142 test task runs):</strong> built from all single-test ARC-AGI-1 public evaluation tasks with grids up to 12×12, each transformed under a deterministic task-seeded color permutation (<code>1</code>–<code>9</code>) and one of the 8 dihedral rotations/reflections (<code>arcsplit-cceb9854-f8002623-v1</code>). Validation CoT sits at <strong>65.0%</strong>, 1-call Format-Explicit Code CoT at <strong>70.0%</strong>, and best multi-call seed Self-Refine at <strong>83.3%</strong> on GPT-6 Luna. (Under pre-registered Amendments 1–3, GPT-6 Luna replaced Claude Haiku 5.5 as the weaker worker after Copilot began content-filtering 100% of Haiku JSON worker replies, Claude Sonnet 5.5 ran as the stronger worker on DROP-hard only due to ~6.6 credits/call ARC costs, and seed test runs were shared per worker.)</li>
  </ul>

  <h3 id="drop-hard-v1-crossover">DROP hard v1 Crossover</h3>
  <ul>
    <li><strong>Worker capability outweighs designer capability by 2.5×, with a strong positive interaction (and key Amendment 2 caveats):</strong> in the 2×2 factorial (<code>Haiku 5.5</code> vs <code>Sonnet 5.5</code> designers × <code>GPT-6 Luna</code> vs <code>Sonnet 5.5</code> workers, replicates averaged), the <strong>worker main effect is +8.2 F1 [+5.6, +11.0]</strong>, the <strong>designer main effect is +3.3 F1 [+1.7, +5.0]</strong>, and the <strong>interaction is +4.7 F1 [+1.7, +7.7]</strong>. Three methodological caveats qualify these estimates: (a) under Amendment 2, replacing Haiku with OpenAI <code>GPT-6 Luna</code> on a split filtered by sibling <code>GPT-5.6 Luna</code> confounds worker tier with model family and split-selection bias; (b) only one frontier designer (<code>Sonnet</code>, same family as the Sonnet worker) was tested; and (c) bootstrap CIs resample the 300 test questions only, omitting <code>n = 2</code> run-to-run search variance.</li>
    <li><strong>No designer beat pooled 1-call Format-CoT on GPT-6 Luna, and a frontier designer did not beat lightweight Haiku:</strong> designing for GPT-6 Luna, Claude Sonnet 5.5 (<strong>72.7%</strong> and <strong>71.0%</strong> test F1) and Claude Haiku 5.5 (<strong>71.2%</strong> and <strong>70.5%</strong>) tied (<strong>+1.0 [-1.4, +3.3]</strong>), even though Sonnet cost <strong>480 to 840 designer credits/search</strong> versus ~10 for Haiku. Against the pooled two-run Format-CoT baseline (<strong>69.5%</strong>: 68.0% Run 1, 70.9% Run 2), all four outside-designer runs are non-significant (+1.1 to +3.3; earlier single-run reporting against Run 1 alone put Sonnet rep a at +4.8 [+0.6, +9.0], which drops to <strong>+3.3 [-0.6, +7.2]</strong> when pooled). Both beat GPT-6 Luna self-design (<strong>61.8%</strong> and <strong>65.5%</strong>) by <strong>+7.3 to +8.3 F1</strong>, while Luna self-design trailed pooled Format-CoT (-7.7 and -4.0) and matched random recombination (<strong>61.6%</strong>). Even the best multi-call workflow on Luna (72.7% at 0.063 credits/q) scored below a single plain Format-CoT call on Sonnet (<strong>76.6%</strong> pooled: 76.2% / 77.0% at 0.544 credits/q).</li>
    <li><strong>A strong worker requires a matched strong designer to beat 1-call Format-CoT:</strong> Claude Sonnet 5.5 designing for itself achieved <strong>82.1% and 82.8% test F1</strong>, beating pooled Sonnet Format-CoT (<strong>76.6%</strong>) in both replicates (<strong>+5.5 [+2.2, +8.6]</strong> and <strong>+6.2 [+3.1, +9.3]</strong>), the <strong>first clear Copilot win over Format-CoT</strong> in the entire project, at <strong>5× to 10×</strong> Format-CoT's reported credit cost (2.73 and 5.26 credits/question; note that uneven <code>claude-sonnet-5</code> pre-call double-billing inflated affected Sonnet calls by +63% to +81%). By contrast, lightweight Haiku 5.5 designing for Sonnet (<strong>75.8%</strong> and <strong>77.7%</strong>) stalled at pooled Format-CoT (<strong>-0.8</strong> and <strong>+1.1</strong>) and fell <strong>-5.7 F1 [-7.9, -3.5]</strong> behind Sonnet self-design.</li>
    <li><strong>Empty-worker verification:</strong> across the five DROP-hard cells audited with <code>worker_free_check</code> (35 seed runs and 75 generated designs), <strong>0 of 75</strong> designs scored anything without the worker; the remaining six DROP-hard cells (including both <code>Sonnet → Sonnet</code> runs) were blocked by a file-level content-exclusion policy and remain queued for audit.</li>
  </ul>

  <h3 id="arc-hard-v2-crossover">ARC hard v2 Crossover</h3>
  <ul>
    <li><strong>Every search beat the 1-call control by +11.3 to +20.4 points, and a stronger Claude designer helped the weaker worker:</strong> on GPT-6 Luna, all six searches beat 1-call Format-Explicit Code CoT (<strong>71.8%</strong>) with 95% CIs far above zero, though multi-call seeds already capture much of that gap (Self-Refine <strong>82.4%</strong>, random recombination <strong>81.7%</strong>). Averaged across replicates, <strong>Claude Sonnet 5.5</strong> (<strong>90.8%</strong> and <strong>86.6%</strong>, mean <strong>88.7%</strong>) outperformed <strong>Claude Haiku 5.5</strong> (<strong>83.8%</strong> and <strong>84.5%</strong>, mean <strong>84.2%</strong>) by <strong>+4.6 points [+0.7, +8.8]</strong>, with Haiku staying within noise of Self-Refine (+1.4 and +2.1).</li>
    <li><strong>Cross-family rank inversion and genuine test-time algorithms:</strong> <strong>GPT-6 Luna designing for itself</strong> tied Sonnet on average (<strong>87.7%</strong> mean; Sonnet minus Luna <strong>+1.1 [-2.1, +4.2]</strong>) and discovered the highest-scoring workflow of the entire crossover in replicate a: <strong><em>Dihedral-Frame Equivariant Synthesis</em> (92.3% test, +9.9 [+4.2, +16.2] over best seed Self-Refine, +20.4 [+12.0, +28.9] over 1-call control)</strong>. At the same time, replicate variance remained wide: Luna's replicate b selected a design at <strong>83.1%</strong> (+0.7 vs Self-Refine), missing a <strong>90.1%</strong> design in its own top-5 archive due to 30-task validation noise (1 task = 3.3 points).</li>
    <li><strong>Convergent discovery of leave-one-out validation, plus an orientation-relabeling caveat:</strong> four of the six ARC-hard searches (<code>Sonnet a</code> in 13/15 generations, <code>Haiku a</code>, and both <code>Luna</code> runs) <strong>independently invented leave-one-out cross-validation</strong> over demonstration pairs, synthesizing Python <code>transform</code> code while withholding one training pair and scoring candidates on the held-out pair (<em>Leave-One-Out Validated Cross-Pollination Consensus</em>, <strong>90.8%</strong>). Meanwhile, Luna's <em>Dihedral-Frame Equivariant Synthesis</em> queries the worker across all 8 rotated/reflected frames and maps programs back; because one of those 8 frames inverts ARC-hard v2's geometric relabeling (while colors stay permuted), part of its 92.3% score may combine orientation recall with equivariant ensembling.</li>
    <li><strong>Zero worker-free shortcuts (<code>cpx_aattrib_archard_gpt-6-luna</code>):</strong> re-running all six selected ARC-hard designs on all 142 test task runs with <code>--worker_disabled</code> produced <strong>0 crashes and 0 / 142 correct grids (0.0%)</strong> for every selection (versus 3.2 to 9.1 worker calls/run in normal evaluation), confirming 100% of the accuracy comes from worker-synthesized programs.</li>
  </ul>

  <div class="l-body-outset">
    {svg_embed("arch_xover_drop_sonnet.svg", "Static dataflow diagram of Claude Sonnet 5.5 Dual-Independent-Pipeline with Exemplar-Guided Reconciliation on DROP-hard", "Figure 6a. Claude Sonnet 5.5 self-design winner on unsaturated DROP-hard (Dual-Independent-Pipeline with Exemplar-Guided Reconciliation, gen 9, 82.8% test F1): first hosted design to beat pooled 1-call Format-CoT (+6.2 F1), at 5.26 credits/question (includes platform double-billing).")}
    {svg_embed("arch_xover_arc_dihedral.svg", "Static dataflow diagram of GPT-6 Luna Dihedral-Frame Equivariant Synthesis on ARC-hard v2", "Figure 6b. GPT-6 Luna self-design winner on unsaturated ARC-hard v2 (Dihedral-Frame Equivariant Synthesis, gen 9, 92.3% test, +9.9 over best seed): synthesizes transform programs across all 8 dihedral symmetries, scores on demonstrations, and repairs once (0/142 with worker disabled).")}
  </div>

  {fig_embed(5)}
</section>

<section id="what-breaks-in-automated-agent-search">
  <h2>What Breaks in Automated Agent Search</h2>
  <p class="section-lead">
    Tracking failure modes across all <strong>56 search cells</strong> (Q6) showed that modern LLMs rarely fail to emit syntactically valid JSON or Python; instead, searches are degraded by <strong>silent semantic bugs</strong>, <strong>schema-order traps</strong>, <strong>archive context bloat</strong>, <strong>evaluation-parser mismatches</strong>, and <strong>live provider harness shifts</strong>.
  </p>
  <ul>
    <li><strong>Answer-before-reasoning field ordering destroys math performance:</strong> in ADAS, <code>LLMAgentBase</code> renders requested <code>output_fields</code> into the worker's JSON prompt in the exact list order written by the designer. On MGSM, <strong>60 of 238</strong> generated designs declared no reasoning field ahead of <code>answer</code> (e.g., <code>['answer', 'thinking', 'confidence']</code> or <code>['answer', 'expression']</code>); <strong>59 of those 60 scored below 50% on validation (median 28.5%)</strong>, compared to just <strong>8 of 177</strong> reasoning-first designs (median <strong>81.2%</strong>).</li>
    <li>Field-order inversion is a <strong>persistent model-specific designer habit</strong>: Nemotron-3-Nano placed <code>answer</code> first in <strong>30/30</strong> MGSM designs and <strong>29/30</strong> MMLU designs; gpt-oss-20b did so in <strong>28/30</strong> MGSM designs; gpt-oss-120b in <strong>2/30</strong>; and all four Qwen designers in <strong>0/118</strong>. Because single-letter MMLU recall barely suffers when answering first (50% to 59% validation), the habit stayed hidden on MMLU and caused catastrophic collapse only when multi-step calculation was required on MGSM.</li>
    <li><strong>Silent fallback bugs outnumber crashes:</strong> on MMLU, <strong>22 of 30</strong> Nemotron-3-Nano designs and <strong>6 of 30</strong> gpt-oss-20b/Qwen3-30B designs ran with zero Python exceptions yet scored near random guessing (&lt;30%) because custom vote-parsing code fell back to default wrong letters; on DROP, <strong>18 of 30</strong> Qwen3.5-35B-A3B and <strong>11 of 30</strong> gpt-oss-120b designs similarly scored below 30 F1.</li>
    <li><strong>Uncontrolled archive growth overflows context windows:</strong> each archived ADAS generation appends 1.7k to 2.6k tokens to the meta-agent prompt (~60k+ tokens by generation 25 to 30), causing three 65,536-context open designers to fail every proposal after generations 23 to 25 on MMLU until upgraded to 131,072 context, and causing YaRN-extended Qwen3-14B to overflow on 42 of 90 attempts on MGSM (stopping at 28 generations). Similarly, Qwen3-30B-A3B truncated 42% of its MMLU designer proposals under a 4,096-token output cap before raising its designer cap to 12,288 tokens.</li>
    <li><strong>Unpenalized search breeds runaway worker call counts and timeouts:</strong> without a token penalty, designers routinely construct 32-to-104-call ensembles; 13 MGSM test evaluations hit the 1-hour sandbox timeout until test caps were scaled dynamically, and two ARC-hard designs spun CPU until halted by the 4-hour evaluation cap.</li>
    <li><strong>Parser strictness masquerades as capability gaps in both stacks:</strong> on MMLU, 27% of Mistral-7B's CoT replies (<code>D. Mass and acceleration</code>) had no extractable letter under stock ADAS's strict regex (<code>64.5%</code> accuracy when parsed vs <code>47.2%</code> scored). On Copilot, Claude Haiku 5.5 frequently replied in Python dict syntax (<code>{{'answer': ...}}</code>) with unescaped apostrophes (<code>'officials' personalities'</code>), silently zeroing 2% to 9% of answers and depressing MMLU CoT from <strong>95.6% to 87.8%</strong> and GPQA from <strong>85.4% to 81.2%</strong> until repaired in the gateway.</li>
    <li><strong>Hosted APIs shift beneath long-running campaigns:</strong> between October and November 2026, Copilot began withholding <strong>100%</strong> of Claude Haiku 5.5 worker replies requesting JSON (<code>finish_reason: content_filter</code>; 2,329 of 2,700 calls blocked in voided wave 1, while Haiku <em>designer</em> calls saw only 2.4% filtering), ignored <code>temperature</code> across all SDK calls, billed a hidden <code>claude-sonnet-5</code> pre-call on 71,394 of 89,264 Claude Sonnet 5.5 requests (+63% to +81% cost per affected call), rejected ADAS worker system prompts on Claude Opus 5.5 with HTTP 400, and experienced a 3-hour service outage across the 346k-call crossover run. A post-campaign code audit also caught and fixed <code>LLMAgentBase.query</code> swallowing HTTP 422 / bare-scalar worker errors as empty answers and unpacking JSON keys in arrival order rather than <code>output_fields</code> order.</li>
    <li><strong>Auditing stock ADAS uncovered five silent harness bugs</strong> fixed and regression-tested (222+ offline end-to-end assertions) prior to campaigning: (1) numeric JSON values scored wrong on MGSM; (2) median of binary 0/1 per-question scores collapsing to 0 or 1; (3) analysis metadata leaking into blind designer prompts; (4) <code>vLLM 0.28</code> silently ignoring deprecated <code>guided_json</code>; and (5) in <code>_arc/search.py</code>, <code>exec(code, {{}}, locals)</code> hiding top-level imports and helper functions from <code>transform()</code>, unsafe <code>eval()</code>, in-place mutation of shared task grids, and a <code>test_iuput</code> attribute typo. Our fidelity audit's blind stock-format MGSM control (<code>pmg_qwen3.5-35b-a3b_stock</code>) remains queued on our HPC cluster.</li>
  </ul>

  <div class="l-body-outset">
    {svg_embed("arch_mgsm_answer_first.svg", "Static dataflow diagram of Nemotron-3-Nano answer-first MGSM design", "Figure 7a. Anatomy of a silent failure: Nemotron-3-Nano's MGSM selection (gen 23, 44.6% test, -46.9 vs Debate). Amber nodes flag LLMAgentBase instances where 'answer' is requested before 'thinking', suppressing chain-of-thought deliberation.")}
  </div>

  {fig_embed(6)}
</section>

<section id="geometry-of-the-discovered-design-space">
  <h2>Geometry of the Discovered Design Space</h2>
  <p class="section-lead">
    Because test accuracy compresses near benchmark ceilings or format plateaus, scalar fitness hides whether different meta-agents explore genuinely different architectures (Q7, Q8, Q9). We embedded all <strong>1,356 distinct diagrams</strong> (<code>1,243</code> newly generated/control designs across open-weight, hosted, and crossover campaigns + <code>164</code> original GPT-3.5 entries) across <strong>seven static representations</strong>: 12 canonical AST features + diagram traits, canonical AST pq-grams {c("augsten2005approximate")} (correlating with exact tree edit distance at ρ = 0.81), Weisfeiler-Lehman dataflow graph kernels {c("shervashidze2011weisfeiler")}, raw code TF-IDF tokens, <code>all-MiniLM-L6-v2</code> prompt embeddings, <code>gte-modernbert-base</code> full-<code>forward()</code> code embeddings {c("warner2024modernbert")}, and rationale embeddings, plus within-benchmark <strong>behavioral error-set Jaccard</strong> distance (computed over held-out test questions for open vLLM panels and over validation questions for lean-tested Copilot campaigns).
  </p>
  <ul>
    <li><strong>Designers leave recognizable cross-run and cross-benchmark fingerprints in prose and code far more than in graph wiring (Q8):</strong> across all experiments, <strong>5-nearest-neighbor classification</strong> excluding the same run identifies which designer wrote a workflow at <strong>65.0%</strong> from rationales (permutation null 11.2%), <strong>58.2%</strong> from code tokens (null 11.2%), and <strong>53.7%</strong> from ModernBERT code embeddings (null 10.8%), dropping to <strong>31.2%</strong> on pure Weisfeiler-Lehman dataflow topology (null 10.9%). Restricting neighbors strictly to <strong>unseen benchmarks</strong> (excluding same-benchmark Copilot replicates) preserves the pattern: <strong>65.2%</strong> rationale (null 15.1%), <strong>56.2%</strong> code tokens (null 16.4%), <strong>53.2%</strong> ModernBERT code (null 15.6%), and <strong>30.3%</strong> WL graph topology (null 15.4%).</li>
    <li><strong>Designers write their own signature code regardless of the worker, while the worker dictates which questions fail:</strong> in the <code>DROP-hard</code> 2×2 crossover (<code>120</code> generated designs across <code>8</code> runs), <strong>7 of 7 static views</strong> group designs by <em>designer</em> rather than <em>worker</em>; under ModernBERT code embeddings, <strong>98.1%</strong> of a design's 5 nearest neighbors from other runs share the <strong>same designer</strong> versus <strong>36.3%</strong> sharing the <strong>same worker</strong> (<code>42.9%</code> expected by chance). Under <strong>behavioral error overlap</strong> (validation questions), the relationship flips completely: <strong>100.0%</strong> of nearest neighbors share the <strong>same worker</strong> versus <strong>47.5%</strong> sharing the designer (<code>0.0%</code> same designer on the other worker)!</li>
    <li><strong>Within-designer run-to-run variance can still exceed cross-designer structural differences:</strong> in Phase 2 on DROP, identical prompts to Claude Haiku 5.5 produced a deeply programmatic workflow family in replicate a (median <strong>66 statements</strong>, structural depth <strong>10</strong>, question-type routing in 11/30 designs) and a flat prompt-only family in replicate b (median <strong>17 statements</strong>, depth <strong>0</strong>, role specialization in 29/30 designs) that achieved the same test F1 (95.1% vs 93.4%).</li>
    <li><strong>Active parameter count, rather than total MoE size, tracks multi-agent breadth on open models:</strong> dense 14.8B and 26.9B Qwen designers build larger topologies (up to 6.9 agents/design) than 3.4B-to-5.7B-active MoEs (gpt-oss-120b writes no larger graphs than gpt-oss-20b despite 5.6× total parameters), while Nemotron-3-Super pairs few static roles with high loop multiplicity (~35 calls/question on both MMLU and MGSM).</li>
    <li><strong>Code similarity predicts shared failure modes mainly when designs diversify structurally:</strong> Mantel Spearman correlation between ModernBERT code distance and per-question error overlap is strong on <strong>open ARC (ρ = 0.68)</strong> and <strong>Copilot Haiku DROP (ρ = 0.70)</strong>, moderate on <strong>DROP-hard (ρ = 0.28)</strong>, open MMLU (ρ = 0.29), MGSM (ρ = 0.25), and DROP (ρ = 0.22), and weak on ARC-hard v2 (ρ = 0.10) and stock Luna DROP (ρ = -0.09).</li>
    <li><strong>Substantial search compute goes to re-evaluating near-copies, and static embeddings cannot safely prune evaluations (Q9):</strong> <strong>10% to 35%</strong> of validation worker calls across MMLU, MGSM, DROP, and DROP-hard (<strong>59%</strong> on stock Haiku DROP; <strong>14%</strong> on ARC-hard v2; <strong>0%</strong> on open ARC) evaluate near-identical duplicates or prompt-only edits, yet 52.9% of near-identical edits on open DROP swing validation F1 by &gt;10 points, and causal prefix-only k-NN surrogates (ρ &le; 0.33) lose <strong>1 to 6 actual validation winners</strong> per benchmark.</li>
  </ul>
</section>

<section id="synthesis-seven-core-questions-and-takeaways">
  <h2>Synthesis Seven Core Questions and Takeaways</h2>
  <p class="section-lead">
    Synthesizing all <strong>52 designer searches</strong>, <strong>4 random controls</strong>, <strong>batch-15 reviewer controls</strong>, and the <strong>1,356-diagram structural analysis</strong> directly answers both the seven overarching synthesis questions from our post-crossover assessment and our nine pre-registered research questions (<code>Q1</code>–<code>Q9</code>) {c("sutton2019bitter")}.
  </p>

  <div class="table-scroll l-body-outset">
    <table>
      <thead>
        <tr>
          <th>Synthesis Question</th>
          <th>Verdict</th>
          <th>Core Evidence Across Open-Weight and Hosted Campaigns</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td><strong>1. Does searching for a specialized agent beat standard methods reliably?</strong></td>
          <td class="bad-txt"><strong>No</strong></td>
          <td>Only <strong>6 of 52 (12%)</strong> searches beat the strongest control (0/8 MMLU, 0/8 MGSM, 0/3 open DROP vs SC, 0/14 stock Copilot DROP, 0/6 DROP-hard Luna vs pooled Format-CoT; wins cluster on unsaturated ARC and Sonnet-for-Sonnet DROP-hard), with 2.5 to 11.8 pt replicate swings.</td>
        </tr>
        <tr>
          <td><strong>2. Does choice of designer or choice of worker matter more?</strong></td>
          <td><strong>Worker (~2.5×; confounded in 2×2)</strong></td>
          <td>In the DROP-hard 2×2 crossover, the worker effect is <strong>+8.2 F1 [+5.6, +11.0]</strong> vs <strong>+3.3 F1 [+1.7, +5.0]</strong> for the designer (interaction <strong>+4.7 [+1.7, +7.7]</strong>; caveats: Amendment 2 confounded worker tier with family and <code>gpt-5.6-luna</code> split selection, and CIs omit <code>n = 2</code> run variance); open worker choice independently spans 47 to 79 pts vs 1 to 3 pts across working designers.</td>
        </tr>
        <tr>
          <td><strong>3. Does size of designer or size of worker matter more?</strong></td>
          <td><strong>Worker capability &amp; post-training</strong></td>
          <td>Open designer total and active parameters do not track top test score (ρ = -0.31 to +0.26; 27B–35B Qwen3.5 beats 117B–121B models). For workers, reasoning RL beats raw parameter count (3.5B-active MoEs 57%–65% vs 14.7B Phi-4 11% on ARC).</td>
        </tr>
        <tr>
          <td><strong>4. Do designer results correlate with public leaderboards?</strong></td>
          <td><strong>Moderately positive</strong></td>
          <td>Artificial Analysis Intelligence Index rank correlates positively with open-panel test accuracy (ρ = +0.62 MMLU, +0.38 MGSM) and consistency (ρ = +0.53, +0.57). Copilot follows <code>Sonnet &gt; Haiku &gt; Luna</code> on DROP-hard, while <code>Luna &gt; Haiku</code> on ARC-hard matches agentic sub-benchmarks (<code>AutomationBench-AA</code> 53%–60% vs 35%).</td>
        </tr>
        <tr>
          <td><strong>5. Must the designer be bigger, smaller, same-family, or self-design?</strong></td>
          <td><strong>Capability-tier match</strong></td>
          <td>Weak designers bottleneck strong workers (Haiku-for-Sonnet trails Sonnet-for-Sonnet by <strong>-5.7 F1</strong>), whereas bigger designers barely help weak workers (+1.0 on DROP-hard Luna at 60× designer cost). Self-design has no special advantage; cross-family pairing works cleanly.</td>
        </tr>
        <tr>
          <td><strong>6. Do open models and Copilot models contradict each other?</strong></td>
          <td class="good-txt"><strong>No</strong></td>
          <td>All three apparent divergences (Format-CoT sufficiency on stock DROP vs open Mistral-7B, worker-free DSLs on 11%-CoT Phi-4 vs 0/142 on 72%-CoT Luna, and vLLM context caps vs hosted content filters) resolve via worker capability and serving mechanics.</td>
        </tr>
        <tr>
          <td><strong>7. Does benchmark saturation play a central role?</strong></td>
          <td class="good-txt"><strong>Yes, centrally</strong></td>
          <td>Classic MMLU, MGSM, GPQA, stock DROP (94%–95% Format-CoT), and stock 5×5 ARC (92%–98% 1-call) sit at the ceiling, compressing real gains and turning 4k truncation or format mismatches into fake +13 to +28 pt wins; unsaturated splits immediately restored real signal.</td>
        </tr>
      </tbody>
    </table>
  </div>

  <div class="table-scroll l-body-outset">
    <table>
      <thead>
        <tr>
          <th>ID</th>
          <th>Pre-Registered Question</th>
          <th>Empirical Answer Across All 56 Search Cells</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td><strong>Q1</strong></td>
          <td>Does scaffolding still pay when models reason internally?</td>
          <td><strong>Rarely on saturated tasks; conditionally on unsaturated ones.</strong> Native single-call reasoning matches 7-call Debate on MGSM (90.5% vs 90.6%) and beats 4k scaffolds on ARC (+10 to +26). Scaffolding pays when the worker lacks reasoning (Phi-4 ARC +9.4 to +15.1) or on audited unsaturated tasks with a matched frontier designer (Sonnet DROP-hard +5.5/+6.2 vs pooled Format-CoT; ARC-hard v2 +8.5/+9.9).</td>
        </tr>
        <tr>
          <td><strong>Q2</strong></td>
          <td>Where is the accuracy–cost crossover?</td>
          <td><strong>Upgrade and format the single-call worker first.</strong> On stock DROP, Haiku Format-CoT (94.8% at 0.022 cr/q) dominates searched scaffolds; on DROP-hard, 1-call Sonnet Format-CoT (76.6% pooled at 0.54 cr/q) beats every multi-call Luna scaffold (best 72.7%), and Sonnet-for-Sonnet wins (+5.9 F1 mean vs pooled) cost 5× to 10× more (2.7 to 5.3 cr/q, including uneven <code>claude-sonnet-5</code> pre-call double-billing).</td>
        </tr>
        <tr>
          <td><strong>Q3</strong></td>
          <td>Does unpenalized search know when to stop adding machinery?</td>
          <td><strong>No.</strong> Without explicit token penalties, meta-agents inflate call counts 4× to 12× (up to 45 calls/task on open ARC and 54 calls/q on MGSM) even when test accuracy plateaus at the baseline.</td>
        </tr>
        <tr>
          <td><strong>Q4</strong></td>
          <td>Are internal reasoning and external scaffolding substitutes or complements?</td>
          <td><strong>Substitutes on open math/ARC; inert on stock DROP.</strong> Native reasoning replaces multi-call seeds on MGSM and ARC; dialing hosted worker effort from low to high moves Format-CoT and searched designs by &le;0.7 F1.</td>
        </tr>
        <tr>
          <td><strong>Q5</strong></td>
          <td>Do discovered designs transfer across workers?</td>
          <td><strong>Only relative to weak baselines.</strong> Transferred designs keep +4.6 to +14.1 F1 leads over Self-Consistency on unseen workers, but trail 1-call Format-CoT by -3.0 to -14.8 F1 because programmatic post-processors overfit source-worker phrasing.</td>
        </tr>
        <tr>
          <td><strong>Q6</strong></td>
          <td>What actually breaks in meta-agent search?</td>
          <td><strong>Silent semantics and platform shifts, not syntax.</strong> Answer-first JSON schemas (59/60 broken on MGSM), brittle vote fallbacks, 4k JSON truncation, 65k prompt overflows, and hosted provider shifts (Haiku JSON content-filtering, hidden billed Sonnet pre-calls) dominate.</td>
        </tr>
        <tr>
          <td><strong>Q7</strong></td>
          <td>What do discovered agents actually look like?</td>
          <td><strong>Typed verification, metric normalizers, leave-one-out synthesis, dihedral ensembling, and occasional hardcoded DSLs.</strong> Leave-one-out cross-validation over ARC examples emerged independently in 4 of 6 ARC-hard searches.</td>
        </tr>
        <tr>
          <td><strong>Q8</strong></td>
          <td>Does designer scale or identity change design character?</td>
          <td><strong>Designer identity dictates code style; worker identity dictates errors.</strong> Across 1,356 diagrams, rationales (65%) and code (54%) identify the designer across tasks. On DROP-hard, 98% of code nearest neighbors share the designer, while 100% of behavioral error neighbors share the worker.</td>
        </tr>
        <tr>
          <td><strong>Q9</strong></td>
          <td>What predicts whether a generated agent performs well?</td>
          <td><strong>Validation score (ρ = 0.64–0.93), schema field order, and surface-form alignment.</strong> Static code/graph k-NN surrogates weakly predict within-run rank (ρ &le; 0.33) and lose 1 to 6 winners per benchmark if used for pruning.</td>
        </tr>
      </tbody>
    </table>
  </div>

  <div class="takeaways-box">
    <h3 id="key-takeaways">Key Takeaways</h3>
    <ul>
      <li><strong>Benchmark against the strongest single-call and seed baselines (pooling repeated baseline runs), never Self-Consistency alone:</strong> across 52 designer searches, switching the reference baseline from Self-Consistency to the strongest seed or pooled format-matched CoT flips our headline win rate from <strong>31/52 (60%)</strong> to <strong>6/52 (12%)</strong>.</li>
      <li><strong>Upgrade and properly format the worker before searching over multi-agent scaffolds:</strong> in our 2×2 crossover on <code>DROP-hard</code>, the worker contrast was <strong>2.5×</strong> the designer contrast (<strong>+8.2 vs +3.3 F1</strong>, subject to Amendment 2 family and split-selection caveats), and a single Format-CoT call on Sonnet 5.5 (76.6% pooled) beat every multi-call workflow searched for GPT-6 Luna (best 72.7%).</li>
      <li><strong>Match designer capability to worker capability when search is warranted, regardless of model family:</strong> weak designers bottleneck strong workers (Haiku-for-Sonnet trailed Sonnet-for-Sonnet by <strong>-5.7 F1</strong>), frontier designers add little over capable lightweight designers on weak text workers (+1.0 F1 on Luna DROP-hard at ~60× designer cost), and self-design confers no special advantage over cross-family pairing.</li>
      <li><strong>Screen for benchmark saturation (&lt;85% best fixed baseline) and audit answer formatting before running search:</strong> ceiling compression on classic MMLU, MGSM, GPQA, stock DROP (94%–95% Format-CoT), and stock 5×5 ARC (92%–98% 1-call) masks real interaction effects while turning output-parser or format mismatches into +12 to +25 point mirages.</li>
      <li><strong>Never force reasoning models to emit chain-of-thought inside capped JSON strings, and forbid <code>answer</code>-first field schemas:</strong> separating native <code>&lt;think&gt;...&lt;/think&gt;</code> channels eliminates 22% to 45% call truncation and lets 1 call match 7-call Debate on MGSM (90.5% vs 90.6%), while enforcing reasoning-before-answer JSON schemas prevents <strong>59 of 60</strong> catastrophic math collapses.</li>
      <li><strong>Target unsaturated tasks with executable ground-truth feedback, and always run empty-worker attribution (<code>worker_free_check</code> / <code>--worker_disabled</code>):</strong> genuine algorithmic discoveries, such as consensus program synthesis (+9.4 to +15.1 on Phi-4 ARC), leave-one-out demonstration cross-validation (+8.5 on ARC-hard v2), and dihedral test-time augmentation (+9.9 on ARC-hard v2), arise when candidate code can be verified on examples, and zero-worker audits cleanly separate worker orchestration (0/142 on ARC-hard v2) from designer-written solvers (7/60 on Phi-4 ARC).</li>
    </ul>
  </div>
</section>
"""


def build_jekyll_markdown(svgs: dict[str, str], payload: dict[str, Any]) -> str:
    """Compose the complete 2026/_posts/2026-04-27-adas-after-a-year.md file."""
    toc_lines = []
    for sec_name, subs in SECTIONS_TOC:
        toc_lines.append(f"  - name: {sec_name}")
        if subs:
            toc_lines.append("    subsections:")
            for sub in subs:
                toc_lines.append(f"      - name: {sub}")
    toc_yaml = "\n".join(toc_lines)
    body = build_sections("md", svgs, payload).strip()
    return f"""---
layout: distill
title: {POST_TITLE}
description: {POST_DESCRIPTION}
date: 2026-04-27
future: true
htmlwidgets: true

authors:
  - name: Anonymous

bibliography: {SLUG}.bib

toc:
{toc_yaml}

_styles: >
  .post.distill ul li {{
    margin-bottom: 0.55rem;
    line-height: 1.62;
  }}
  .post.distill table {{
    font-size: 0.86rem;
    width: 100%;
    margin: 1.5rem 0;
  }}
  .post.distill th, .post.distill td {{
    padding: 0.5rem 0.65rem;
    vertical-align: top;
  }}
---

{body}
"""


def slugify_heading(text: str) -> str:
    return "-".join(text.lower().split())


def build_standalone_html(
    svgs: dict[str, str],
    payload: dict[str, Any],
    d3_js: str,
    widget_js: str,
) -> str:
    """Compose the standalone Distill-styled HTML blogpost at ./adas-after-a-year-blogpost.html."""
    body_html = build_sections("html", svgs, payload)
    data_json = json.dumps(payload, ensure_ascii=True, separators=(",", ":")).replace("<", "\\u003c")

    toc_html_items = []
    for sec_name, subs in SECTIONS_TOC:
        sid = slugify_heading(sec_name)
        sub_html = ""
        if subs:
            sub_links = "".join(f'<li><a href="#{slugify_heading(s)}">{html.escape(s)}</a></li>' for s in subs)
            sub_html = f"<ul>{sub_links}</ul>"
        toc_html_items.append(f'<div><a href="#{sid}">{html.escape(sec_name)}</a>{sub_html}</div>')
    toc_nav = "\n".join(toc_html_items)

    refs_items = []
    for c in CITATIONS:
        refs_items.append(
            f'<li id="ref-{c["key"]}">'
            f'<strong>[{c["num"]}]</strong> {html.escape(c["authors"])} ({c["year"]}). '
            f'<em>{html.escape(c["title"])}</em>. {html.escape(c["venue"])}. '
            f'<a href="{html.escape(c["url"])}" target="_blank" rel="noopener">{html.escape(c["url"])}</a>'
            f"</li>"
        )
    refs_html = "\n".join(refs_items)

    bibtex_self = (
        "@inproceedings{anonymous2026adasaftera,\n"
        "  author = {Anonymous},\n"
        f"  title = {{{POST_TITLE}}},\n"
        f"  abstract = {{{POST_DESCRIPTION}}},\n"
        "  booktitle = {ICLR Blogposts 2026},\n"
        "  year = {2026},\n"
        "  date = {November 30, 2026}\n"
        "}"
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(POST_TITLE)} | ICLR Blogposts Track</title>
<meta name="description" content="{html.escape(POST_DESCRIPTION)}">
<link rel="icon" href="data:,">
<script>
  (() => {{
    const saved = localStorage.getItem("adas-blog-theme");
    const dark = saved ? saved === "dark" : window.matchMedia("(prefers-color-scheme: dark)").matches;
    document.documentElement.setAttribute("data-theme", dark ? "dark" : "light");
  }})();
</script>
<style>
{SHARED_WIDGET_CSS}
* {{ box-sizing: border-box; }}
html {{ scroll-behavior: smooth; }}
body {{
  margin: 0;
  background: var(--viz-bg);
  color: var(--viz-ink);
  font: 17px/1.68 Georgia, "Iowan Old Style", "Source Serif 4", "Times New Roman", serif;
  -webkit-font-smoothing: antialiased;
}}
code, pre {{
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 0.86em;
}}
p code, li code, td code {{
  background: var(--viz-bg-soft);
  border: 1px solid var(--viz-border);
  padding: 1px 5px;
  border-radius: 4px;
}}
a {{ color: var(--viz-accent); text-underline-offset: 3px; }}
.topbar {{
  position: sticky;
  top: 0;
  z-index: 50;
  background: var(--viz-surface);
  border-bottom: 1px solid var(--viz-border);
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
}}
.topbar-inner {{
  max-width: 1240px;
  margin: 0 auto;
  padding: 10px 28px;
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
}}
.topbar-brand {{
  font-size: 13px;
  font-weight: 600;
  color: var(--viz-ink-muted);
  letter-spacing: 0.3px;
}}
.topbar-brand strong {{ color: var(--viz-ink); }}
.theme-btn {{
  border: 1px solid var(--viz-border);
  background: var(--viz-bg);
  color: var(--viz-ink);
  border-radius: 7px;
  padding: 5px 11px;
  font-size: 12px;
  font-weight: 600;
  cursor: pointer;
}}
.d-header {{
  border-bottom: 1px solid var(--viz-border);
  background: var(--viz-surface);
  padding: 52px 28px 36px;
}}
.d-header-inner {{
  max-width: 900px;
  margin: 0 auto;
}}
.d-kicker {{
  font: 700 11.5px/1.2 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  text-transform: uppercase;
  letter-spacing: 1.6px;
  color: var(--viz-accent);
  margin-bottom: 12px;
}}
.d-header h1 {{
  font-size: clamp(32px, 4.2vw, 48px);
  line-height: 1.12;
  letter-spacing: -0.8px;
  margin: 0 0 16px;
  font-weight: 700;
}}
.d-abstract {{
  font-size: 18.5px;
  line-height: 1.58;
  color: var(--viz-ink-muted);
  margin: 0 0 24px;
}}
.d-byline {{
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
  gap: 16px;
  padding-top: 18px;
  border-top: 1px solid var(--viz-border);
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  font-size: 12.5px;
}}
.d-byline span {{
  display: block;
  font-size: 10.5px;
  text-transform: uppercase;
  letter-spacing: 0.8px;
  color: var(--viz-ink-muted);
  margin-bottom: 3px;
}}
.d-layout {{
  max-width: 1240px;
  margin: 0 auto;
  padding: 36px 28px 64px;
  display: grid;
  grid-template-columns: 230px minmax(0, 1fr);
  gap: 44px;
  align-items: start;
}}
@media (max-width: 1024px) {{
  .d-layout {{ grid-template-columns: 1fr; gap: 24px; }}
  .d-toc {{ position: static !important; border-right: 0 !important; border-bottom: 1px solid var(--viz-border); padding-bottom: 16px; }}
}}
.d-toc {{
  position: sticky;
  top: 66px;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  font-size: 12.5px;
  line-height: 1.45;
  border-right: 1px solid var(--viz-border);
  padding-right: 18px;
}}
.d-toc h3 {{
  font-size: 11px;
  text-transform: uppercase;
  letter-spacing: 1.2px;
  color: var(--viz-ink-muted);
  margin: 0 0 10px;
}}
.d-toc div {{ margin-bottom: 8px; }}
.d-toc a {{
  color: var(--viz-ink-muted);
  text-decoration: none;
  font-weight: 600;
}}
.d-toc a:hover {{ color: var(--viz-accent); }}
.d-toc ul {{
  list-style: none;
  padding-left: 12px;
  margin: 4px 0 6px;
}}
.d-toc li a {{ font-weight: 400; font-size: 12px; }}
.d-article {{
  min-width: 0;
  max-width: 860px;
}}
.d-article section {{
  margin-bottom: 46px;
  scroll-margin-top: 68px;
}}
.d-article h2 {{
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  font-size: 26px;
  line-height: 1.24;
  letter-spacing: -0.4px;
  margin: 0 0 12px;
  padding-bottom: 8px;
  border-bottom: 1px solid var(--viz-border);
}}
.d-article h3 {{
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  font-size: 19px;
  margin: 26px 0 10px;
  scroll-margin-top: 68px;
}}
.section-lead {{
  font-size: 17.5px;
  color: var(--viz-ink-muted);
  margin: 0 0 16px;
}}
.d-article ul {{
  padding-left: 22px;
  margin: 12px 0 18px;
}}
.d-article li {{
  margin-bottom: 10px;
}}
.d-article li ul {{
  margin-top: 8px;
  margin-bottom: 6px;
}}
.d-cite a {{
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  font-size: 11px;
  font-weight: 600;
  text-decoration: none;
  color: var(--viz-accent);
  padding: 0 1px;
}}
.kpi-strip {{
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 12px;
  margin: 20px 0 24px;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
}}
@media (max-width: 760px) {{
  .kpi-strip {{ grid-template-columns: repeat(2, 1fr); }}
}}
.kpi-card {{
  background: var(--viz-surface);
  border: 1px solid var(--viz-border);
  border-radius: 10px;
  padding: 14px 16px;
}}
.kpi-label {{
  display: block;
  font-size: 11px;
  color: var(--viz-ink-muted);
  text-transform: uppercase;
  letter-spacing: 0.5px;
}}
.kpi-val {{
  display: block;
  font-size: 27px;
  line-height: 1.18;
  margin: 5px 0;
  letter-spacing: -0.8px;
  font-variant-numeric: tabular-nums;
}}
.kpi-val small {{ font-size: 13px; font-weight: 500; color: var(--viz-ink-muted); }}
.kpi-val.accent {{ color: var(--viz-accent); }}
.kpi-val.good {{ color: var(--viz-good); }}
.kpi-sub {{
  display: block;
  font-size: 11.5px;
  line-height: 1.38;
  color: var(--viz-ink-muted);
}}
.l-page, .l-body-outset {{
  width: 100%;
  margin: 22px 0;
}}
.table-scroll {{
  overflow-x: auto;
  border: 1px solid var(--viz-border);
  border-radius: 10px;
  background: var(--viz-surface);
}}
table {{
  width: 100%;
  border-collapse: collapse;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  font-size: 12.5px;
  line-height: 1.45;
}}
th, td {{
  padding: 9px 11px;
  border-bottom: 1px solid var(--viz-border);
  text-align: left;
  vertical-align: top;
}}
th {{
  background: var(--viz-bg-soft);
  color: var(--viz-ink-muted);
  font-weight: 600;
  font-size: 11.5px;
}}
tr:last-child td {{ border-bottom: 0; }}
.good-txt {{ color: var(--viz-good); font-weight: 600; }}
.bad-txt {{ color: var(--viz-bad); font-weight: 600; }}
.svg-figure {{
  margin: 18px 0;
  background: #ffffff;
  border: 1px solid var(--viz-border);
  border-radius: 12px;
  padding: 12px;
}}
.svg-frame {{
  overflow-x: auto;
}}
.svg-frame svg {{
  display: block;
  max-width: 100%;
  height: auto;
  margin: 0 auto;
}}
.svg-figure figcaption {{
  margin-top: 8px;
  padding-top: 8px;
  border-top: 1px solid #e2e8f0;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  font-size: 12px;
  line-height: 1.45;
  color: #475569;
}}
.takeaways-box {{
  background: var(--viz-surface);
  border: 1px solid var(--viz-border);
  border-left: 4px solid var(--viz-accent);
  border-radius: 10px;
  padding: 18px 22px;
  margin-top: 24px;
}}
.takeaways-box h3 {{ margin-top: 0; }}
.d-appendix {{
  border-top: 1px solid var(--viz-border);
  background: var(--viz-surface);
  padding: 40px 28px 56px;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  font-size: 13px;
}}
.d-appendix-inner {{
  max-width: 900px;
  margin: 0 auto;
}}
.d-appendix h2 {{ font-size: 18px; margin: 0 0 12px; }}
.ref-list {{ padding-left: 20px; line-height: 1.55; color: var(--viz-ink-muted); }}
.ref-list li {{ margin-bottom: 7px; }}
.bib-pre {{
  background: var(--viz-bg);
  border: 1px solid var(--viz-border);
  border-radius: 8px;
  padding: 12px 14px;
  font-size: 12px;
  overflow-x: auto;
}}
</style>
</head>
<body>
<header class="topbar">
  <div class="topbar-inner">
    <div class="topbar-brand"><strong>ICLR 2026 Blogposts Track</strong> · Double-Blind Submission Preview</div>
    <button type="button" class="theme-btn" id="toggle-theme">Toggle Dark / Light</button>
  </div>
</header>

<div class="d-header">
  <div class="d-header-inner">
    <div class="d-kicker">ICLR Blogposts Track · Empirical Replication &amp; Analysis</div>
    <h1>{html.escape(POST_TITLE)}</h1>
    <p class="d-abstract">{html.escape(POST_DESCRIPTION)}</p>
    <div class="d-byline">
      <div><span>Authors</span><strong>Anonymous</strong></div>
      <div><span>Affiliation</span>Anonymous (Double-Blind Review)</div>
      <div><span>Updated</span>November 30, 2026 (ICLR Blogposts Track preview)</div>
      <div><span>Scope</span>1,243 Archived Designs (1,133 Designer + 110 Random) · 56 Cells · 7 Splits</div>
    </div>
  </div>
</div>

<div class="d-layout">
  <nav class="d-toc" aria-label="Table of contents">
    <h3>Contents</h3>
    {toc_nav}
    <div><a href="#references">References &amp; BibTeX</a></div>
  </nav>

  <main class="d-article">
    {body_html}
  </main>
</div>

<footer class="d-appendix" id="references">
  <div class="d-appendix-inner">
    <h2>References</h2>
    <ol class="ref-list">
      {refs_html}
    </ol>
    <h2 style="margin-top:28px;">Citation (Anonymized)</h2>
    <pre class="bib-pre">{html.escape(bibtex_self)}</pre>
  </div>
</footer>

<script>
  document.getElementById("toggle-theme").addEventListener("click", () => {{
    const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    localStorage.setItem("adas-blog-theme", next);
    window.dispatchEvent(new Event("resize"));
  }});
</script>
<script>{d3_js}</script>
<script>window.BLOG_DATA = {data_json};</script>
<script>{widget_js}</script>
</body>
</html>
"""


def create_parser() -> argparse.ArgumentParser:
    """Create CLI parser for building the blogpost artifacts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--html-output",
        type=Path,
        default=ROOT / "adas-after-a-year-blogpost.html",
        help="Output path for standalone HTML blogpost.",
    )
    parser.add_argument(
        "--track-root",
        type=Path,
        default=ROOT / "2026",
        help="Path to the ICLR 2026 Blogposts Track repository directory.",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable verbose logging.")
    return parser


def configure_logging(verbose: bool = False) -> None:
    """Configure console logging."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=level, format="%(levelname)s: %(message)s")


def run(args: argparse.Namespace) -> int:
    """Build standalone HTML blogpost and ICLR 2026 Blogposts Track submission files."""
    logger.info("Loading and verifying campaign archives via visualization/build_site.py...")
    data, atlas, code_map = build_site.build_data()
    payload = build_widget_payload(data, atlas, code_map)

    d3_lic = (HERE / "vendor" / "LICENSE").read_text(encoding="utf-8")
    d3_js = f"/*\n{d3_lic}\n*/\n" + (HERE / "vendor" / "d3.v7.min.js").read_text(encoding="utf-8")
    widget_js = (HERE / "blogpost_widgets.js").read_text(encoding="utf-8")

    track_root: Path = args.track_root.resolve()
    img_dir = track_root / "assets" / "img" / SLUG
    html_dir = track_root / "assets" / "html" / SLUG
    bib_path = track_root / "assets" / "bibliography" / f"{SLUG}.bib"
    post_path = track_root / "_posts" / f"{SLUG}.md"

    logger.info("Rendering static Sugiyama SVG diagrams via visualization/render.py...")
    svgs = export_static_svgs(atlas, img_dir)

    logger.info("Exporting interactive HTML figures to %s...", html_dir)
    export_iframe_widgets(payload, d3_js, widget_js, html_dir)

    logger.info("Writing BibTeX bibliography to %s...", bib_path)
    bib_path.parent.mkdir(parents=True, exist_ok=True)
    bib_path.write_text(build_bibtex(), encoding="utf-8")

    logger.info("Writing Jekyll Distill post to %s...", post_path)
    post_path.parent.mkdir(parents=True, exist_ok=True)
    post_path.write_text(build_jekyll_markdown(svgs, payload), encoding="utf-8")

    out_html: Path = args.html_output.resolve()
    logger.info("Composing standalone HTML blogpost at %s...", out_html)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    standalone = build_standalone_html(svgs, payload, d3_js, widget_js)
    out_html.write_text(standalone, encoding="utf-8")

    logger.info(
        "Done! Standalone HTML: %s (%s bytes) | Track post: %s | %d SVGs | %d interactive HTML figures",
        out_html.name,
        f"{out_html.stat().st_size:,}",
        post_path.relative_to(ROOT),
        len(svgs),
        len(WIDGET_SPECS),
    )
    return EXIT_SUCCESS


def main() -> int:
    """CLI entry point."""
    try:
        parser = create_parser()
        args = parser.parse_args()
        configure_logging(args.verbose)
        return run(args)
    except KeyboardInterrupt:
        print("\nInterrupted by user", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return EXIT_FAILURE


if __name__ == "__main__":
    sys.exit(main())
