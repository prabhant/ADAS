#!/usr/bin/env python3
"""Build the offline ADAS results explorer from the evidence in this repository.

    .venv/bin/python visualization/build_site.py [--output PATH]

Reads the written reports (findings.md, findings_copilot.md, RUNLOG.md), the raw
search archives under experiments/results and experiments/results_copilot, and the
original GPT-3.5 archives under results/. Panel statistics are recomputed from the
archives and checked against the reported tables; the batch-15 control tables come
from experiments/analysis/controls_report.py. Design diagrams are a static reading of
each design's code (nothing is executed). Design similarity (design_space.py) is cached in
visualization/cache; its neural layers come from embed_neural.py, run in a separate env.
The designer x worker crossover (crossover_data.py) reuses experiments/local/crossover_report.py
and is checked against findings_copilot_crossover.md. The page is a single offline HTML file.
"""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import gzip
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS = ROOT / "experiments" / "results"
COPILOT = ROOT / "experiments" / "results_copilot"
DEFAULT_OUTPUT = ROOT / "adas-design-explorer.html"
sys.path.insert(0, str(HERE))

import design_graph  # noqa: E402
import panel_stats  # noqa: E402
import design_space  # noqa: E402
import crossover_data  # noqa: E402
import render as viz_render  # noqa: E402

DESIGNERS = [
    # key, name, short, family, total B, active B
    ("qwen30", "Qwen3-30B-A3B", "Qwen3-30B", "Qwen", 30.5, 3.4),
    ("qwen35", "Qwen3.5-35B-A3B", "Qwen3.5-35B", "Qwen", 34.7, 3.5),
    ("nano", "Nemotron-3-Nano", "Nemotron-Nano", "Nemotron", 31.6, 3.6),
    ("oss20", "gpt-oss-20b", "gpt-oss-20b", "GPT-OSS", 20.9, 4.2),
    ("oss120", "gpt-oss-120b", "gpt-oss-120b", "GPT-OSS", 116.8, 5.7),
    ("super", "Nemotron-3-Super", "Nemotron-Super", "Nemotron", 120.7, 12.8),
    ("qwen14", "Qwen3-14B", "Qwen3-14B", "Qwen", 14.8, 14.8),
    ("qwen27", "Qwen3.5-27B", "Qwen3.5-27B", "Qwen", 26.9, 26.9),
    ("haiku", "Claude Haiku 5.5", "Haiku 5.5", "Copilot", None, None),
    ("luna", "GPT-6 Luna", "GPT-6 Luna", "Copilot", None, None),
    ("sonnet", "Claude Sonnet 5.5", "Sonnet 5.5", "Copilot", None, None),
    ("random", "Random recombination (no designer)", "Random", "Control", None, None),
    ("gpt35", "GPT-3.5 (Original ADAS)", "GPT-3.5", "OpenAI", None, None),
]
SOURCES = ("findings.md", "findings_copilot.md", "findings_copilot_crossover.md", "study_assessment_2026-11-26.md",
           "RUNLOG.md", "questions.md", "experimental_plan.md", "experimental_plan_copilot.md",
           "experimental_plan_copilot_crossover.md", "README.md", "LICENSE")
COPILOT_CELLS = [
    # cell, experiment, designer, label
    ("cp2_claude-haiku-5.5_drop_claude-haiku-5.5_a", "copilot-haiku", "haiku", "Haiku self-design · rep a"),
    ("cp2_claude-haiku-5.5_drop_claude-haiku-5.5_b", "copilot-haiku", "haiku", "Haiku self-design · rep b"),
    ("cp3_effort_drop_claude-haiku-5.5_low", "copilot-haiku", "haiku", "Worker effort low"),
    ("cp3_effort_drop_claude-haiku-5.5_high", "copilot-haiku", "haiku", "Worker effort high"),
    ("cp3_random_drop_claude-haiku-5.5", "copilot-haiku", "random", "Random recombination"),
    ("cpl_seq_gpt-6-luna_drop_gpt-6-luna_a", "copilot-luna", "luna", "Luna self-design · sequential a"),
    ("cpl_seq_gpt-6-luna_drop_gpt-6-luna_b", "copilot-luna", "luna", "Luna self-design · sequential b"),
    ("cpl_batch3_gpt-6-luna_drop_gpt-6-luna_a", "copilot-luna", "luna", "Luna self-design · batch-3 a"),
    ("cpl_batch3_gpt-6-luna_drop_gpt-6-luna_b", "copilot-luna", "luna", "Luna self-design · batch-3 b"),
    ("cpl_seq_claude-haiku-5.5_drop_gpt-6-luna_a", "copilot-luna", "haiku", "Haiku for Luna · sequential a"),
    ("cpl_seq_claude-haiku-5.5_drop_gpt-6-luna_b", "copilot-luna", "haiku", "Haiku for Luna · sequential b"),
    ("cpl_batch3_claude-haiku-5.5_drop_gpt-6-luna_a", "copilot-luna", "haiku", "Haiku for Luna · batch-3 a"),
    ("cpl_batch3_claude-haiku-5.5_drop_gpt-6-luna_b", "copilot-luna", "haiku", "Haiku for Luna · batch-3 b"),
    ("cpl_effort_gpt-6-luna_drop_gpt-6-luna_low", "copilot-luna", "luna", "Luna worker effort low"),
    ("cpl_effort_gpt-6-luna_drop_gpt-6-luna_high", "copilot-luna", "luna", "Luna worker effort high"),
    ("cpl_random_drop_gpt-6-luna", "copilot-luna", "random", "Random recombination"),
]
# Designer x worker crossover: every search, and random recombination on each split.
_XOVER_NAMES = {"claude-haiku-5.5": ("haiku", "Haiku"), "claude-sonnet-5.5": ("sonnet", "Sonnet"), "gpt-6-luna": ("luna", "Luna")}
for _split, _workers in (("d", {"gpt-6-luna": ("claude-sonnet-5.5", "claude-haiku-5.5", "gpt-6-luna"),
                                "claude-sonnet-5.5": ("claude-haiku-5.5", "claude-sonnet-5.5")}),
                         ("a", {"gpt-6-luna": ("claude-sonnet-5.5", "claude-haiku-5.5", "gpt-6-luna")})):
    for _worker, _designers in _workers.items():
        _experiment = f"xover-{'drop' if _split == 'd' else 'arc'}-{_XOVER_NAMES[_worker][0]}"
        for _designer in _designers:
            for _rep in "ab":
                _who = f"{_XOVER_NAMES[_designer][1]} self" if _designer == _worker else f"{_XOVER_NAMES[_designer][1]} for {_XOVER_NAMES[_worker][1]}"
                COPILOT_CELLS.append((f"cpx_{_split}_{_designer}_for_{_worker}_{_rep}", _experiment,
                                      _XOVER_NAMES[_designer][0], f"{_who} · rep {_rep}"))
COPILOT_CELLS += [("cpx_drandom_drophard_gpt-6-luna", "xover-drop-luna", "random", "Random recombination"),
                  ("cpx_arandom_archard_gpt-6-luna", "xover-arc-luna", "random", "Random recombination")]
EXPERIMENTS = [
    {"id": "mmlu", "label": "MMLU", "worker": "Mistral-7B", "family": "vllm", "metric": "accuracy",
     "protocol": "30 generations · 128 validation / 800 test questions"},
    {"id": "mgsm", "label": "MGSM", "worker": "Qwen3-30B-A3B", "family": "vllm", "metric": "accuracy",
     "protocol": "30 generations · 128 validation / 800 test questions"},
    {"id": "drop", "label": "DROP", "worker": "Mistral-7B", "family": "vllm", "metric": "F1",
     "protocol": "30 generations · 128 validation / 800 test questions"},
    {"id": "arc", "label": "ARC", "worker": "Phi-4", "family": "vllm", "metric": "accuracy",
     "protocol": "25 generations · 20 validation / 60 test tasks · 5 runs each"},
    {"id": "copilot-haiku", "label": "Copilot DROP · Haiku", "worker": "Claude Haiku 5.5", "family": "copilot",
     "metric": "F1", "protocol": "20–40 generations · 128 validation / 300 test questions (seeds + top 5 tested)"},
    {"id": "copilot-luna", "label": "Copilot DROP · Luna", "worker": "GPT-6 Luna", "family": "copilot",
     "metric": "F1", "protocol": "15–40 generations · 128 validation / 300 test questions (seeds + top 5 tested)"},
    {"id": "xover-drop-luna", "label": "DROP-hard · Luna", "worker": "GPT-6 Luna", "family": "crossover",
     "metric": "F1", "protocol": "Crossover · 15 generations · 128 validation / 300 test questions (seeds + top 5 tested)"},
    {"id": "xover-drop-sonnet", "label": "DROP-hard · Sonnet", "worker": "Claude Sonnet 5.5", "family": "crossover",
     "metric": "F1", "protocol": "Crossover · 15 generations · 128 validation / 300 test questions (seeds + top 5 tested)"},
    {"id": "xover-arc-luna", "label": "ARC-hard v2 · Luna", "worker": "GPT-6 Luna", "family": "crossover",
     "metric": "accuracy", "protocol": "Crossover · 15 generations · 30 validation / 71 test tasks × 2 passes (seeds + top 5 tested)"},
    {"id": "gpt35-mmlu", "label": "GPT-3.5 · MMLU", "worker": "GPT-3.5-Turbo", "family": "gpt35",
     "metric": "accuracy", "protocol": "Original ADAS archive · 29 generated + 6 seed designs"},
    {"id": "gpt35-mgsm", "label": "GPT-3.5 · MGSM", "worker": "GPT-3.5-Turbo", "family": "gpt35",
     "metric": "accuracy", "protocol": "Original ADAS archive · 29 generated + 7 seed designs"},
    {"id": "gpt35-drop", "label": "GPT-3.5 · DROP", "worker": "GPT-3.5-Turbo", "family": "gpt35",
     "metric": "F1", "protocol": "Original ADAS archive · 28 generated + 7 seed designs"},
    {"id": "gpt35-gpqa", "label": "GPT-3.5 · GPQA", "worker": "GPT-3.5-Turbo", "family": "gpt35",
     "metric": "accuracy", "protocol": "Original ADAS archive · 25 generated + 6 seed designs"},
    {"id": "gpt35-arc", "label": "GPT-3.5 · ARC", "worker": "GPT-3.5-Turbo", "family": "gpt35",
     "metric": "accuracy", "protocol": "Original ADAS archive · 22 generated + 5 seed designs"},
]


# --------------------------------------------------------------------------------------
# Markdown helpers
# --------------------------------------------------------------------------------------

def line_of(text: str, marker: str, start: int = 0) -> int:
    for number, line in enumerate(text.splitlines(), 1):
        if number > start and marker in line:
            return number
    raise ValueError(f"marker not found: {marker!r}")


def md_table(text: str, marker: str, occurrence: int = 0, stop: str | None = None) -> dict:
    """The n-th markdown table after the first line containing ``marker``."""
    lines = text.splitlines()
    begin = line_of(text, marker)
    found, current, start = [], [], None
    for index in range(begin, len(lines)):
        line = lines[index]
        if stop and index > begin and re.match(stop, line):
            break
        if line.startswith("|"):
            if start is None:
                start = index + 1
            current.append((index + 1, line))
        elif current:
            found.append((start, current))
            current, start = [], None
            if len(found) > occurrence:
                break
    if current:
        found.append((start, current))
    if len(found) <= occurrence:
        raise ValueError(f"table {occurrence} after {marker!r} not found")
    start, rows = found[occurrence]
    cells = [[c.strip() for c in line.strip().strip("|").split("|")] for _, line in rows]
    body = [(n, c) for (n, _), c in zip(rows, cells) if not all(re.fullmatch(r":?-+:?", x) for x in c)]
    return {"start": start, "end": rows[-1][0], "header": body[0][1],
            "rows": [c for _, c in body[1:]], "lines": [n for n, _ in body[1:]]}


def section(text: str, marker: str, level: str = "#") -> dict:
    lines = text.splitlines()
    start = line_of(text, marker)
    end = len(lines)
    for index in range(start, len(lines)):
        if re.match(rf"^{re.escape(level)} ", lines[index]):
            end = index
            break
    return {"start": start, "end": end}


NUMBER = r"[+\-\u2212]?\d+(?:\.\d+)?"


def number(text: str):
    match = re.search(NUMBER, text or "")
    return None if not match else float(match.group().replace("\u2212", "-"))


def interval(text: str):
    values = re.findall(NUMBER, text or "")
    if len(values) < 3:
        return None
    estimate, low, high = (float(v.replace("\u2212", "-")) for v in values[:3])
    return {"estimate": estimate, "low": low, "high": high}


def ratio(text: str):
    match = re.search(r"(\d+)/(\d+)", text or "")
    return None if not match else [int(match.group(1)), int(match.group(2))]


# --------------------------------------------------------------------------------------
# Reported tables (for display where no raw data exists, and as checks)
# --------------------------------------------------------------------------------------

def reported(findings: str) -> dict:
    out = {}
    workers = md_table(findings, "## 1. Workers")
    out["workers"] = {"ref": [workers["start"], workers["end"]], "rows": [
        {"worker": r[0], "mgsmBare": number(r[1]), "mgsmCot": number(r[2]), "mmluCot": number(r[3]), "cells": r[1:4]}
        for r in workers["rows"]]}
    shots = md_table(findings, "## 2. Designers")
    out["firstShots"] = {"ref": [shots["start"], shots["end"]], "rows": []}
    for r in shots["rows"]:
        total, active = (float(v) for v in re.findall(r"[\d.]+(?=B)", r[1]))
        out["firstShots"]["rows"].append({"name": r[0], "totalB": total, "activeB": active, "usable": ratio(r[2]),
                                          "agents": number(r[3]), "tokens": int(r[4].replace(",", "")), "failure": r[5]})
    seeds = md_table(findings, "# Where do hand-designed scaffolds")
    out["seedScreen"] = {"ref": [seeds["start"], seeds["end"]], "rows": [
        {"worker": r[0], "mgsm": {"cot": number(r[1]), "best": number(r[2]), "count": ratio(r[3])},
         "drop": {"cot": number(r[4]), "best": number(r[5]), "count": ratio(r[6])}} for r in seeds["rows"]]}
    arc4k = md_table(findings, "# ARC worker screen")
    out["arc4k"] = {"ref": [arc4k["start"], arc4k["end"]], "rows": [
        {"worker": r[0], "architecture": r[1], "params": r[2], "cot": number(r[3]), "refine": number(r[4]),
         "debate": number(r[5]), "sc": number(r[6]), "qd": number(r[7]), "gain": interval(r[8]) or {"estimate": 0, "low": 0, "high": 0},
         "solved": ratio(r[9])} for r in arc4k["rows"]]}
    native = md_table(findings, "# ARC screen with native worker reasoning")
    out["arcNative"] = {"ref": [native["start"], native["end"]], "rows": [
        {"worker": r[0], "cot": number(r[1]), "refine": number(r[2]), "debate": number(r[3]), "sc": number(r[4]),
         "qd": number(r[5]), "gain": interval(r[6]), "gainNote": re.sub(r"^[^(]*\(?", "", r[6]).rstrip(")"),
         "oracle": number(r[7]), "json4k": r[8]} for r in native["rows"]]}
    arc_panel = md_table(findings, "# ARC designer panel")
    out["arcPanel"] = {"ref": [arc_panel["start"], arc_panel["end"]], "rows": [
        {"designer": r[0], "gens": r[1], "validation": number(r[2]), "test": number(re.sub(r"\*", "", r[3])),
         "vsRefine": interval(re.sub(r"\*", "", r[4])), "vsQD": interval(re.sub(r"\*", "", r[5])),
         "calls": number(r[6]), "workerFree": r[7]} for r in arc_panel["rows"]]}
    for key, marker, column in (("mmlu", "# MMLU panel completed", 4), ("mgsm", "# MGSM panel", 4)):
        table = md_table(findings, marker)
        out[f"{key}Panel"] = {"ref": [table["start"], table["end"]], "rows": [
            {"designer": r[0], "selectedGeneration": int(re.search(r"\((\d+)\)", r[2]).group(1)),
             "validation": number(r[2]), "test": number(r[3]), "vsStrongest": interval(r[column]),
             "vsSC": interval(r[5]) if key == "mgsm" else interval(r[4])} for r in table["rows"]]}
    return out


def check_panels(panels: dict, rep: dict, runlog: str):
    """Recomputed numbers must agree with every written table (rounding and resampling aside)."""
    order = [d[0] for d in DESIGNERS[:8]]
    for key, strongest in (("mmlu", panel_stats.SC), ("mgsm", panel_stats.DEBATE)):
        cells = {c["designer"]: c for c in panels[key]["cells"]}
        for designer, row in zip(order, rep[f"{key}Panel"]["rows"]):
            cell = cells[designer]
            assert cell["selectedGeneration"] == row["selectedGeneration"], (key, designer)
            assert abs(cell["validation"] - row["validation"]) < 0.06, (key, designer)
            if row["test"] is not None:
                assert abs(cell["test"] - row["test"]) < 0.06, (key, designer, cell["test"], row["test"])
                computed, written = cell["references"][strongest], row["vsStrongest"]
                assert abs(computed["estimate"] - written["estimate"]) < 0.06, (key, designer)
                assert abs(computed["low"] - written["low"]) < 0.6 and abs(computed["high"] - written["high"]) < 0.6, (key, designer)
    arc = {c["designer"]: c for c in panels["arc"]["cells"]}
    for designer, row in zip(("qwen35", "oss120", "qwen27"), rep["arcPanel"]["rows"]):
        assert abs(arc[designer]["test"] - row["test"]) < 0.06, ("arc", designer)
        assert abs(arc[designer]["references"][panel_stats.QD]["estimate"] - row["vsQD"]["estimate"]) < 0.06
    drop = {c["designer"]: c for c in panels["drop"]["cells"]}
    # RUNLOG 2026-11-02 headline: qwen3.5-27b gen 28 test 46.1, +5.6 [+2.6, +8.5] vs pooled Debate.
    assert "+5.6 [+2.6, +8.5]" in runlog
    assert round(drop["qwen27"]["test"], 1) == 46.1 and round(drop["qwen27"]["references"][panel_stats.DEBATE]["estimate"], 1) == 5.6
    assert round(drop["oss120"]["test"], 1) == 40.2 and round(drop["qwen35"]["test"], 1) == 41.4


# --------------------------------------------------------------------------------------
# Batch-15 controls (repository script) and worker-free reports
# --------------------------------------------------------------------------------------

def check_crossover(xover: dict, text: str):
    """Recomputed crossover selections against the written search tables (one decimal)."""
    short = {"Sonnet": "sonnet", "Haiku": "haiku", "Luna": "luna"}
    searches = {(s["split"], s["designer"], s["worker"], s["rep"]): s for s in xover["searches"]}
    near = lambda a, b: a is not None and b is not None and abs(a - b) <= 0.051  # noqa: E731
    def same(value, written):
        return value and written and all(near(value[k], written[k]) for k in ("estimate", "low", "high"))
    drop = md_table(text, "Searches (selected = best validation, earliest generation on ties")
    arc = md_table(text, "Searches, all with the GPT-6 Luna worker")
    checked = 0
    for split, table in (("drop", drop), ("arc", arc)):
        for row in table["rows"]:
            if split == "drop":
                designer, worker, rep, selected, *_rest = row
                test, vs_seed, vs_control = row[6], row[7], row[8]
            else:
                designer, rep, selected = row[0], row[1], row[2]
                worker, test, vs_seed, vs_control = "Luna", row[5], row[6], row[7]
            s = searches[(split, short[designer], short[worker], rep)]
            name = re.sub(r"\s*\((\d+)\)$", "", selected)
            problems = []
            if name != s["selectedName"] or f"({s['selectedGen']})" not in selected:
                problems.append(f"selected {s['selectedName']} ({s['selectedGen']})")
            if not near(s["test"], number(test)):
                problems.append(f"test {s['test']}")
            if not same(s["vsBestSeed"], interval(vs_seed)):
                problems.append(f"vs best seed {s['vsBestSeed']}")
            if not same(s["vsControl"], interval(vs_control)):
                problems.append(f"vs control {s['vsControl']}")
            if problems:
                raise ValueError(f"crossover {split} {designer}/{worker}/{rep} differs from the written table: {problems}")
            checked += 1
    assert checked == 16, checked
    return {"drop": [drop["start"], drop["end"]], "arc": [arc["start"], arc["end"]]}


def git_stamp() -> str:
    try:
        out = subprocess.run(["git", "-C", str(ROOT), "log", "-1", "--format=%h (%ad)", "--date=short"],
                             capture_output=True, text=True, check=True).stdout.strip()
        return out or "unknown"
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def controls() -> dict:
    sys.path.insert(0, str(ROOT))
    try:
        from experiments.analysis import controls_report
    finally:
        sys.path.remove(str(ROOT))
    text = "\n\n".join(check(str(RESULTS)) for check in
                        (controls_report.check_a, controls_report.check_b, controls_report.check_c)) + "\n"

    def bullets(block):
        found = {}
        for line in block.splitlines():
            match = re.match(rf"^\* (.+?): ({NUMBER}) \[({NUMBER}), ({NUMBER})\]", line)
            if match:
                found[match.group(1)] = {"estimate": float(match.group(2)), "low": float(match.group(3)), "high": float(match.group(4))}
        return found

    a_text = text[text.index("## A."):text.index("## B.")]
    b_text = text[text.index("## B."):text.index("## C.")]
    c_text = text[text.index("## C."):]
    a_table = md_table(a_text, "## A.")
    wf_table = md_table(a_text, "### Worker-free check")
    b_table = md_table(b_text, "## B.")
    baseline = re.search(r"native (\d+\.\d)%.*?JSON-forced (\d+\.\d)%", b_text)
    cot_runs = re.search(r"CoT across the four runs on these questions: (.+)", a_text)
    rerun = re.search(r"panel run vs this re-run: (\d+\.\d)% vs (\d+\.\d)%", a_text)
    worker_free = []
    for cell in ("pdr_gpt-oss-120b_a", "pdr_qwen3.5-27b_a", "pdr_qwen3.5-35b-a3b_a"):
        report = json.loads((RESULTS / "_worker_free" / cell / "worker_free_report.json").read_text())
        worker_free.append({"cell": cell, "designs": len(report["designs"]), "stubCalls": report["stub_calls"],
                            "minutes": round(report["wallclock_s"] / 60, 1)})
    return {
        "markdown": text,
        "a": {"agents": [{"agent": r[0], "f1": number(r[1]), "zero": int(r[2])} for r in a_table["rows"]],
              "contrasts": bullets(a_text), "cotRuns": [number(x) for x in cot_runs.group(1).split(",")] if cot_runs else [],
              "rerun": None if not rerun else [float(rerun.group(1)), float(rerun.group(2))],
              "workerFree": [{"cell": r[0], "seeds": ratio(r[1]), "designs": ratio(r[2]), "failed": int(r[5])} for r in wf_table["rows"]],
              "workerFreeRuns": worker_free},
        "b": {"rows": [{"agent": r[0], "valJson": number(r[1]), "valNative": number(r[2]), "testJson": number(r[3]),
                        "testNative": number(r[4]), "nativeVsJson": interval(r[5]), "vsJsonDebate": interval(r[6]),
                        "calls": number(r[7]), "tokens": number(r[8].replace(",", "")), "truncated": int(r[9])} for r in b_table["rows"]],
              "contrasts": bullets(b_text),
              "cotBaseline": None if not baseline else {"native": float(baseline.group(1)), "json": float(baseline.group(2))}},
        "c": {"pending": "no results yet" in c_text, "cell": "pmg_qwen3.5-35b-a3b_stock"},
    }


# --------------------------------------------------------------------------------------
# Copilot arm
# --------------------------------------------------------------------------------------

def copilot(findings_copilot: str) -> dict:
    def rows(marker, occurrence=0, stop=r"^## "):
        table = md_table(findings_copilot, marker, occurrence, stop)
        return table, table["rows"]

    out = {"refs": {}}
    table, data = rows("## Phase 1")
    out["screen"] = [{"domain": r[0], "worker": r[1], "bare": number(r[2]), "cot": number(r[3]), "best": r[4],
                      "bestScore": number(r[4].split()[-1]), "count": ratio(r[5]), "credits": number(r[6])} for r in data]
    out["refs"]["screen"] = [table["start"], table["end"]]
    table, data = rows("## Phase 2")
    out["phase2"] = [{"rep": r[0], "gens": r[1], "selected": r[2], "validation": number(r[3]), "test": number(r[4]),
                      "vsSC": interval(r[5]), "vsCot": number(r[6]), "vsFormat": interval(r[7]), "calls": number(r[8]),
                      "credits": number(r[9])} for r in data]
    out["refs"]["phase2"] = [table["start"], table["end"]]
    table, data = rows("## Phase 3.1")
    out["random"] = [{"run": r[0], "designs": int(r[1]), "aboveMean": int(r[2]), "aboveBest": int(r[3]),
                      "bestVal": number(r[4]), "test": number(r[5]), "vsSC": interval(r[6]), "vsFormat": interval(r[7])} for r in data]
    out["refs"]["random"] = [table["start"], table["end"]]
    table, data = rows("## Phase 3.2")
    out["plain"] = [{"worker": r[0], "cot": number(r[1]), "format": number(r[2]), "gain": interval(r[3]), "credits": number(r[4])} for r in data]
    out["refs"]["plain"] = [table["start"], table["end"]]
    table, data = rows("## Phase 3.3")
    out["effortContrast"] = [{"agent": r[0], "low": number(r[1]), "default": number(r[2]), "high": number(r[3]),
                              "diff": interval(r[4])} for r in data]
    out["refs"]["effort"] = [table["start"], None]
    table, data = rows("## Phase 3.3", 1)
    out["effortSearch"] = [{"effort": r[0], "bestVal": r[1], "medianVal": r[2], "selected": r[3], "test": number(r[4]),
                            "vsSC": interval(r[5]), "vsFormat": interval(r[6]), "credits": number(r[7])} for r in data]
    out["refs"]["effort"][1] = table["end"]
    table, data = rows("## Phase 3.4")
    out["transfer"] = [{"worker": r[0], "design": number(r[1]), "cot": number(r[2]), "sc": number(r[3]),
                        "format": number(r[4]), "vsSC": interval(r[5]), "vsFormat": interval(r[6])} for r in data]
    out["refs"]["transfer"] = [table["start"], table["end"]]
    table, data = rows("## Spend")
    out["spend"] = [{"item": r[0], "credits": number(r[1].replace(",", ""))} for r in data]
    out["refs"]["spend"] = [table["start"], table["end"]]
    table, data = rows("### Overhead audit", stop=r"^### ")
    out["audit"] = [{"worker": r[0], "tokens": int(r[1]), "calls": int(r[2]), "match": r[3]} for r in data]
    table, data = rows("### Answer format: Claude Haiku", stop=r"^### ")
    out["parseFix"] = [{"domain": r[0], "before": number(r[1]), "after": number(r[2])} for r in data]
    out["refs"]["parseFix"] = [table["start"], table["end"]]
    out["refs"]["summary"] = [line_of(findings_copilot, "## Summary"), line_of(findings_copilot, "## Phase 0")]

    report = json.loads((COPILOT / "_analysis" / "luna" / "report.json").read_text())
    markdown = report["markdown"]
    luna = {"markdown": markdown, "credits": round(report["credits"], 1)}
    table = md_table(markdown, "## Reference agents")
    luna["formatRuns"] = [{"cell": r[0], "cot": number(r[1]), "format": number(r[2])} for r in table["rows"]]
    table = md_table(markdown, "## Designer searches")
    luna["searches"] = [{"mode": r[0], "designer": r[1], "rep": r[2], "gens": r[3], "selected": r[4],
                         "validation": number(r[5]), "test": number(r[6]), "vsSC": interval(r[7]),
                         "vsFormat": interval(r[8]), "calls": number(r[9]), "creditsPerQ": number(r[10]),
                         "credits": number(r[11])} for r in table["rows"]]
    table = md_table(markdown, "## Designer: GPT-6 Luna vs Claude Haiku")
    luna["designerCues"] = [{"mode": r[0], "designer": r[1], "tests": r[2], "medians": r[3], "cues": r[4]} for r in table["rows"]]
    table = md_table(markdown, "## Designer: GPT-6 Luna vs Claude Haiku", 1)
    luna["haikuVsTransfer"] = [{"search": r[0], "test": number(r[1]), "diff": interval(r[2])} for r in table["rows"]]
    table = md_table(markdown, "## Batch (3 per round)")
    luna["batchVsSeq"] = [{"designer": r[0], "mode": r[1], "rep": r[2], "bestVal": number(r[3]), "medianVal": number(r[4]),
                           "aboveBestSeed": int(r[5]), "test": number(r[6]), "withinRound": r[7], "duplicates": r[8],
                           "consecutive": number(r[9]), "hours": number(r[10])} for r in table["rows"]]
    table = md_table(markdown, "## Random recombination")
    r = table["rows"][0]
    luna["random"] = {"designs": int(r[0]), "aboveMean": int(r[1]), "aboveBest": int(r[2]), "bestVal": number(r[3]),
                      "bestSeedVal": number(r[4]), "test": number(r[5]), "vsSC": interval(r[6]), "vsFormat": interval(r[7]), "cues": r[8]}
    table = md_table(markdown, "## Worker effort")
    luna["effortContrast"] = [{"agent": r[0], "low": number(r[1]), "high": number(r[2]), "diff": interval(r[3])} for r in table["rows"]]
    table = md_table(markdown, "## Worker effort", 1)
    luna["effortSearch"] = [{"effort": r[0], "bestVal": number(r[1]), "medianVal": number(r[2]), "selected": r[3],
                             "test": number(r[4]), "vsSC": interval(r[5]), "vsFormat": interval(r[6])} for r in table["rows"]]
    table = md_table(markdown, "## Transfer of self-design")
    luna["transfer"] = [{"worker": r[0], "design": number(r[1]), "cot": number(r[2]), "sc": number(r[3]), "format": number(r[4]),
                         "vsSC": interval(r[5]), "vsFormat": interval(r[6])} for r in table["rows"]]
    out["luna"] = luna

    arc = json.loads((COPILOT / "_analysis" / "arc" / "screen.json").read_text())
    out["arc"] = {"rows": [{k: v for k, v in row.items() if not isinstance(v, (list, dict))} for row in arc["rows"]],
                  "considered": arc["decision"]["considered"], "pick": arc["decision"]["pick"]}
    return out


def copilot_designs():
    designs, cells = [], []
    for cell, experiment, designer, label in COPILOT_CELLS:
        archive_path = COPILOT / cell / f"{cell}_run_archive.json"
        evaluated_path = COPILOT / cell / f"{cell}_run_archive_evaluate.json"
        archive = json.loads(archive_path.read_text())
        evaluated = json.loads(evaluated_path.read_text()) if evaluated_path.exists() else []
        generated = [(i, e) for i, e in enumerate(archive) if isinstance(e.get("generation"), int)]
        best = max(np.mean(e["valid_per_question"]) for _, e in generated)
        selected = sorted((e["generation"], e.get("attempt") or 0, i) for i, e in generated
                          if abs(np.mean(e["valid_per_question"]) - best) < 1e-9)[0][2]
        for index, entry in enumerate(archive):
            test = evaluated[index] if index < len(evaluated) else {}
            if test and test.get("name") != entry.get("name"):
                raise ValueError(f"{cell}: misaligned evaluation at {index}")
            resource = entry.get("resource") or {}
            tested = test.get("test_per_question") if test and not test.get("test_error") and not test.get("test_skipped") else None
            seed = not isinstance(entry.get("generation"), int)
            designs.append({
                "id": entry.get("design_id") or f"{cell}/{index}", "cell": cell, "experiment": experiment,
                "designer": "seed" if seed else designer, "name": entry.get("name"), "generation": entry.get("generation"),
                "attempt": entry.get("attempt"), "seed": seed,
                "validation": round(100 * float(np.mean(entry["valid_per_question"])), 2) if entry.get("valid_per_question") else None,
                "test": round(100 * float(np.mean(tested)), 2) if tested else None, "testError": False,
                "calls": None if resource.get("calls_per_question") is None else round(resource["calls_per_question"], 2),
                "tokens": None if resource.get("tokens_per_question") is None else round(resource["tokens_per_question"]),
                "credits": None if resource.get("credits_per_question") is None else round(resource["credits_per_question"], 4),
                "selected": index == selected, "tied": False, "significance": None, "vsStrongest": None, "broken": None,
                "code": entry.get("code", ""), "thought": entry.get("thought", ""),
            })
        cells.append({"cell": cell, "experiment": experiment, "designer": designer, "label": label,
                      "generations": len(generated), "selected": archive[selected].get("design_id"),
                      "selectedName": archive[selected]["name"], "selectedGeneration": archive[selected]["generation"],
                      "tested": sum(1 for e in evaluated if e.get("test_per_question") and not e.get("test_skipped"))})
    return designs, cells


# --------------------------------------------------------------------------------------
# Original GPT-3.5 archives
# --------------------------------------------------------------------------------------

def score(text):
    if text is None:
        return None
    match = re.fullmatch(r"95% Bootstrap Confidence Interval: \(([\d.]+)%, ([\d.]+)%\), Median: ([\d.]+)%", text)
    if not match:
        raise ValueError(f"unexpected archive score: {text!r}")
    low, high, median = map(float, match.groups())
    return {"estimate": median, "low": low, "high": high}


def original():
    result = {}
    for domain in ("arc", "drop", "gpqa", "mgsm", "mmlu"):
        filename = f"results/{domain}_gpt3.5_results.json"
        records = json.loads((ROOT / filename).read_text())
        result[domain] = [{
            "id": f"{domain}-{index}", "name": row["name"], "generation": row["generation"],
            "seed": row["generation"] == "initial", "validation": score(row["fitness"]),
            "test": score(row.get("test_fitness")), "thought": row["thought"], "code": row["code"],
            "source": filename, "graph": design_graph.read(row["code"]),
        } for index, row in enumerate(records)]
    transfers = []
    transfer_file = "results/mgsm_transfer_domains_results.json"
    for row in json.loads((ROOT / transfer_file).read_text()):
        transfers.append({"name": row["name"], "generation": row["generation"], "seed": row["generation"] == "initial",
                          "scores": {k: score(v) for k, v in row.items() if k.startswith("test_fitness")}})
    return result, transfers


# --------------------------------------------------------------------------------------
# Assembly
# --------------------------------------------------------------------------------------

def packed(value) -> str:
    raw = json.dumps(value, ensure_ascii=True, separators=(",", ":")).encode()
    return base64.b64encode(gzip.compress(raw, 9, mtime=0)).decode()


def atlas(panels: dict, orig: dict | None = None, extra_archives=()):
    designs, cells = [], []
    experiments = list(EXPERIMENTS)
    for key, panel in panels.items():
        for cell in panel["cells"]:
            cells.append({"cell": cell["cell"], "experiment": key, "designer": cell["designer"],
                          "label": next(d[1] for d in DESIGNERS if d[0] == cell["designer"]),
                          "generations": cell["generations"], "selected": cell["selected"],
                          "selectedName": cell["selectedName"], "selectedGeneration": cell["selectedGeneration"]})
        for design in panel["designs"]:
            designs.append(dict(design, credits=None))
    copilot_rows, copilot_cells = copilot_designs()
    designs += copilot_rows
    cells += copilot_cells

    if orig:
        for domain in ("mmlu", "mgsm", "drop", "gpqa", "arc"):
            entries = orig.get(domain) or []
            exp_id = f"gpt35-{domain}"
            cell_id = f"gpt35_{domain}"
            generated = [e for e in entries if not e["seed"] and e["validation"] is not None]
            best_val = max((e["validation"]["estimate"] for e in generated), default=None)
            selected_entry = next(
                (e for e in generated if best_val is not None and abs(e["validation"]["estimate"] - best_val) < 1e-9),
                generated[-1] if generated else entries[-1],
            )
            cells.append({
                "cell": cell_id, "experiment": exp_id, "designer": "gpt35",
                "label": f"Original ADAS · {domain.upper()}",
                "generations": len(generated), "selected": selected_entry["id"],
                "selectedName": selected_entry["name"], "selectedGeneration": selected_entry["generation"],
            })
            for entry in entries:
                designs.append({
                    "id": entry["id"], "cell": cell_id, "experiment": exp_id,
                    "designer": "seed" if entry["seed"] else "gpt35",
                    "name": entry["name"], "generation": entry["generation"], "attempt": 1,
                    "seed": entry["seed"],
                    "validation": entry["validation"]["estimate"] if entry["validation"] else None,
                    "valCI": [entry["validation"]["low"], entry["validation"]["high"]] if entry["validation"] else None,
                    "test": entry["test"]["estimate"] if entry["test"] else None,
                    "testCI": [entry["test"]["low"], entry["test"]["high"]] if entry["test"] else None,
                    "testError": False, "calls": None, "tokens": None, "credits": None,
                    "selected": entry["id"] == selected_entry["id"], "tied": False,
                    "significance": None, "vsStrongest": None, "broken": None,
                    "code": entry["code"], "thought": viz_render.normalize_thought(entry["thought"]),
                })

    for extra_idx, extra_path in enumerate(extra_archives):
        extra_records = viz_render.load_archive_file(extra_path, experiment=f"custom-{extra_idx + 1}")
        if not extra_records:
            continue
        exp_id = extra_records[0]["experiment"]
        cell_id = extra_records[0]["cell"]
        experiments.append({
            "id": exp_id, "label": f"Custom · {Path(extra_path).stem}", "worker": "custom",
            "family": "custom", "metric": "score", "protocol": f"Imported from {Path(extra_path).name}",
        })
        sel = next((r for r in extra_records if r.get("selected")), extra_records[-1])
        cells.append({
            "cell": cell_id, "experiment": exp_id, "designer": sel.get("designer") or "custom",
            "label": Path(extra_path).stem, "generations": sum(1 for r in extra_records if not r["seed"]),
            "selected": sel["id"], "selectedName": sel["name"], "selectedGeneration": sel["generation"],
        })
        for rec in extra_records:
            rec.pop("graph", None)
            designs.append(rec)

    by_cell: dict[str, list[dict]] = {}
    for design in designs:
        design["thought"] = viz_render.normalize_thought(design.get("thought"))
        by_cell.setdefault(design["cell"], []).append(design)
    for cell_items in by_cell.values():
        viz_render.annotate_cell_lineage(cell_items)

    code, graphs, traits_cache = {}, {}, {}
    for design in designs:
        raw_code = design["code"]
        digest = hashlib.sha1(raw_code.encode()).hexdigest()[:12]
        if digest not in graphs:
            graphs[digest] = design_graph.read(raw_code)
            traits_cache[digest] = viz_render.analyze_code_traits(raw_code)
            code[digest] = {"code": design.pop("code"), "thought": design.pop("thought")}
        else:
            design.pop("code"), design.pop("thought")
        design["hash"] = digest
        design["flags"] = graphs[digest].get("flags", {})
        design["features"], design["motifs"] = traits_cache[digest]

    return {
        "experiments": experiments,
        "cells": cells,
        "designs": designs,
        "graphs": graphs,
        "featureNames": list(viz_render.FEATURE_NAMES),
        "motifNames": list(viz_render.MOTIFS),
    }, code


def motif_table(atlas_data):
    """Share of generated designs per designer and experiment with each structural trait."""
    traits = ("parallel", "iterative", "routing", "vote", "exec", "directTask", "answerFirst")
    groups = {}
    for design in atlas_data["designs"]:
        if design["seed"]:
            continue
        key = (design["experiment"], design["designer"])
        group = groups.setdefault(key, {"n": 0, **{t: 0 for t in traits}, "roles": [], "statements": []})
        group["n"] += 1
        for trait in traits:
            group[trait] += bool(design["flags"].get(trait))
        group["roles"].append(design["flags"].get("roles") or 0)
        group["statements"].append(design["flags"].get("statements") or 0)
    rows = []
    for (experiment, designer), group in groups.items():
        rows.append({"experiment": experiment, "designer": designer, "n": group["n"],
                     **{t: round(group[t] / group["n"], 3) for t in traits},
                     "medianRoles": float(np.median(group["roles"])), "medianStatements": float(np.median(group["statements"]))})
    return rows


def build_data(extra_archives=()):
    texts = {name: (ROOT / name).read_text() for name in SOURCES}
    findings, runlog, findings_copilot = texts["findings.md"], texts["RUNLOG.md"], texts["findings_copilot.md"]
    rep = reported(findings)
    panels = {key: panel_stats.panel(RESULTS, key) for key in ("mmlu", "mgsm", "drop", "arc")}
    check_panels(panels, rep, runlog)
    orig, transfer = original()
    atlas_data, code = atlas(panels, orig=orig, extra_archives=extra_archives)
    # Similarity of designs (static embeddings, behaviour, search dynamics); cached by fingerprint.
    atlas_data["space"] = design_space.load_or_compute(atlas_data, code, RESULTS, COPILOT)
    for panel in panels.values():
        panel["designs"] = [{k: v for k, v in d.items() if k not in ("code", "thought")} for d in panel["designs"]]
    # Deduplicate GPT-3.5 raw code/graph payloads since they now live in atlas_data + code.
    orig_compact = {
        domain: [
            {
                "id": item["id"], "name": item["name"], "generation": item["generation"],
                "seed": item["seed"], "validation": item["validation"], "test": item["test"],
                "source": item["source"], "hash": hashlib.sha1(item["code"].encode()).hexdigest()[:12],
            }
            for item in items
        ]
        for domain, items in orig.items()
    }
    ctl = controls()
    texts["controls_report.md (generated)"] = ctl.pop("markdown")
    cp = copilot(findings_copilot)
    texts["luna report (generated)"] = cp["luna"].pop("markdown")
    xtext, atext = texts["findings_copilot_crossover.md"], texts["study_assessment_2026-11-26.md"]
    ptext = texts["experimental_plan_copilot_crossover.md"]
    xover = crossover_data.build(COPILOT)
    xtables = check_crossover(xover, xtext)
    xsec = lambda marker, level="##": [section(xtext, marker, level)["start"], section(xtext, marker, level)["end"]]  # noqa: E731
    xref = {
        "summary": xsec("## Summary"), "splits": xsec("## Splits and screen"), "drop": xsec("## DROP-hard"),
        "arc": xsec("## ARC-hard v2"), "ops": xsec("## How it ran"), "deviations": xsec("## Deviations"),
        "dropSearches": xtables["drop"], "arcSearches": xtables["arc"],
        "screen": [line_of(xtext, "Validation screen, by the saturation rule"), md_table(xtext, "Validation screen, by the saturation rule")["end"]],
        "effects": [line_of(xtext, "Crossover, replicates averaged"), md_table(xtext, "Crossover, replicates averaged")["end"]],
        "dropDesigns": [line_of(xtext, "What the designs are"), line_of(xtext, "## ARC-hard v2") - 1],
        "arcDesigns": [line_of(xtext, "What the designs are", line_of(xtext, "## ARC-hard v2")), line_of(xtext, "Worker-free attribution (") - 1],
        "dihedral": [line_of(xtext, "Luna's Dihedral-Frame Equivariant Synthesis gives"), line_of(xtext, "Worker-free attribution (") - 1],
        "attribution": [line_of(xtext, "Worker-free attribution ("), line_of(xtext, "## How it ran") - 1],
        "calls": [line_of(xtext, "Calls in the reported cells"), line_of(xtext, "For the GPT-6 Luna worker, 4,582") + 4],
        "answers": [line_of(xtext, "Answers to the three questions"), line_of(xtext, "## Splits and screen") - 1],
    }
    aref = {f"q{n}": [section(atext, f"### {n}. ", "###")["start"], section(atext, f"### {n}. ", "###")["end"]] for n in range(1, 8)}
    aref["headline"] = [line_of(atext, "### Crossover headline numbers"), line_of(atext, "## Answers to the seven questions") - 1]
    aref["open"] = [line_of(atext, "## Open verification items"), len(atext.splitlines())]
    pref = {"question": [line_of(ptext, "## Question and scope"), line_of(ptext, "## Unsaturated splits") - 1],
            "splits": [line_of(ptext, "## Unsaturated splits"), line_of(ptext, "## Cells") - 1],
            "rule": [line_of(ptext, "### Saturation rule"), line_of(ptext, "## Cells") - 1],
            "amendments": [line_of(ptext, "## Amendment 1"), line_of(ptext, "## Budget") - 1]}

    refs = {
        "workers": rep["workers"]["ref"], "firstShots": rep["firstShots"]["ref"], "seedScreen": rep["seedScreen"]["ref"],
        "arc4k": [section(findings, "# ARC worker screen")["start"], section(findings, "# ARC worker screen")["end"]],
        "arcNative": [section(findings, "# ARC screen with native")["start"], section(findings, "# ARC screen with native")["end"]],
        "arcPanel": [section(findings, "# ARC designer panel")["start"], section(findings, "# ARC designer panel")["end"]],
        "mmluPanel": [section(findings, "# MMLU panel completed")["start"], section(findings, "# MMLU panel completed")["end"]],
        "mgsmPanel": [section(findings, "# MGSM panel")["start"], section(findings, "# MGSM panel")["end"]],
        "fieldOrder": [line_of(findings, "3. **The commonest failure is asking"), line_of(findings, "4. **Validation is far more informative")],
        "dropPanel": [line_of(runlog, "### 2026-11-02 - batch14 complete"), line_of(runlog, "### 2026-10-28/29 - Copilot SDK arm") - 1],
        "dropSetup": [line_of(runlog, "### 2026-10-30 - batch14: DROP designer panel"), line_of(runlog, "### 2026-11-02 - batch14 complete") - 1],
        "batch15": [line_of(runlog, "### 2026-11-09 - merge 33a9443"), line_of(runlog, "### 2026-11-09 21:10") - 1],
        "workerFree": [line_of(runlog, "### 2026-11-09 - batch15: e2e gate passed"), line_of(runlog, "### 2026-11-11 - correction") - 1],
        "fidelity": [line_of(runlog, "### 2026-10-20 - fidelity audit"), line_of(runlog, "### 2026-10-20 15:55") - 1],
        "mgsmFinal": [line_of(runlog, "### 2026-10-19 - batch10 done"), line_of(runlog, "### 2026-10-20 - fidelity audit") - 1],
        "arcTruncation": [line_of(findings, "1. **The reasoning-trained workers mostly fail"), line_of(findings, "2. **Much of the scaffold")],
        "dslSolver": [line_of(findings, "**gpt-oss-120b (generations 17–22"), line_of(findings, "3. **A simpler fixed pattern") - 1],
        "copilot": cp["refs"],
        "questions": {q: [line_of(texts["questions.md"], f"## {q}."), line_of(texts["questions.md"], f"## {q}.") + 4]
                      for q in ("Q1", "Q2", "Q3", "Q4", "Q5", "Q6", "Q7", "Q8", "Q9")},
        "lunaPlan": [line_of(texts["experimental_plan_copilot.md"], "## Replication with GPT-6 Luna"),
                     line_of(texts["experimental_plan_copilot.md"], "## Deferred") - 1],
        "xover": xref, "assess": aref, "xplan": pref,
        "crossoverLog": [line_of(runlog, "- 2026-11-24: designer x worker crossover"), line_of(runlog, "### 2026-11-09 - merge 33a9443") - 1],
    }
    sources = {name: {"text": text, "sha256": hashlib.sha256(text.encode()).hexdigest()} for name, text in texts.items()}
    data = {
        "meta": {"built": dt.date.today().isoformat(), "findingsThrough": "2026-11-26", "runlogThrough": "2026-11-27",
                 "copilotThrough": "2026-11-26", "dataCommit": git_stamp()},
        "designers": [{"id": d[0], "name": d[1], "short": d[2], "family": d[3], "totalB": d[4], "activeB": d[5]} for d in DESIGNERS],
        "experiments": EXPERIMENTS,
        "panels": panels, "reported": rep, "controls": ctl, "copilot": cp,
        "motifs": motif_table(atlas_data),
        "fieldOrder": [{"label": "Answer first", "total": 60, "broken": 59, "median": 28.5},
                       {"label": "Reasoning first", "total": 177, "broken": 8, "median": 81.2}],
        "arcTruncation": [
            {"worker": "Qwen3-30B-A3B", "share": 42, "extra": 0}, {"worker": "Nemotron-3-Nano", "share": 45, "extra": 13},
            {"worker": "Qwen3.5-27B", "share": 22, "extra": 0}, {"worker": "Phi-4", "share": 1, "extra": 0, "under": True},
            {"worker": "Mistral-7B", "share": 1, "extra": 0, "under": True}],
        "original": orig_compact, "transfer": transfer, "refs": refs, "sources": sources,
        "crossover": xover,
        # Public leaderboard positions as cited in study_assessment_2026-11-26.md (Q4): the open
        # designers in the order written there (the "~" pairs kept in that order), and AAII v5.
        "leaderboard": {"open": ["qwen27", "qwen35", "super", "oss120", "oss20", "nano", "qwen30", "qwen14"],
                        "openNote": "Artificial Analysis Intelligence Index v4.3.2 / v4.0, order as listed in the assessment",
                        "copilot": {"sonnet": 56, "haiku": 43, "luna": 38}, "copilotNote": "Artificial Analysis Intelligence Index v5"},
    }
    counts = {}
    for design in atlas_data["designs"]:
        bucket = counts.setdefault(design["experiment"], {"generated": 0, "seeds": 0, "tested": 0})
        bucket["seeds" if design["seed"] else "generated"] += 1
        bucket["tested"] += (not design["seed"]) and design["test"] is not None
    data["meta"]["counts"] = counts
    data["meta"]["diagrams"] = len(atlas_data["graphs"])
    validate(data, atlas_data)
    return data, atlas_data, code


def validate(data, atlas_data):
    panels = data["panels"]
    assert sum(c["generations"] for c in panels["mmlu"]["cells"]) == 240
    assert sum(c["generations"] for c in panels["mgsm"]["cells"]) == 238
    assert sum(c["generations"] for c in panels["drop"]["cells"]) == 90
    assert sum(c["generations"] for c in panels["arc"]["cells"]) == 75
    mgsm_first = [d for d in atlas_data["designs"] if d["experiment"] == "mgsm" and not d["seed"]]
    split = {True: [0, 0], False: [0, 0]}
    for design in mgsm_first:
        value = design["flags"].get("answerFirst")
        if value is not None:
            split[value][0] += 1
            split[value][1] += design["validation"] < 50
    assert split == {True: [60, 59], False: [177, 8]}, split
    assert data["controls"]["a"]["workerFree"] and all(r["designs"][0] == 0 for r in data["controls"]["a"]["workerFree"])
    assert len(data["copilot"]["luna"]["searches"]) == 8
    assert sum(len(v) for v in data["original"].values()) == 164
    errors = [h for h, g in atlas_data["graphs"].items() if "error" in g]
    assert not errors, errors
    xsel = {s["cell"]: (s["selectedName"], s["selectedGen"]) for s in data["crossover"]["searches"]}
    xcells = [c for c in atlas_data["cells"] if c["cell"] in xsel]
    assert len(xcells) == 16 and all((c["selectedName"], c["selectedGeneration"]) == xsel[c["cell"]] for c in xcells)
    phase2 = {c["cell"]: c for c in atlas_data["cells"] if c["cell"].startswith("cp2_")}
    assert phase2["cp2_claude-haiku-5.5_drop_claude-haiku-5.5_a"]["selectedGeneration"] == 7
    assert phase2["cp2_claude-haiku-5.5_drop_claude-haiku-5.5_b"]["selectedGeneration"] == 21


def build_explorer(output: Path | None = None, extra_archives=()) -> Path:
    dest = output or DEFAULT_OUTPUT
    data, atlas_data, code = build_data(extra_archives=extra_archives)
    template = (HERE / "template.html").read_text(encoding="utf-8")
    scripts = "\n;\n".join(p.read_text(encoding="utf-8") for p in sorted((HERE / "js").glob("*.js")))
    d3 = f"/*\n{(HERE / 'vendor/LICENSE').read_text(encoding='utf-8')}\n*/\n" + (HERE / "vendor/d3.v7.min.js").read_text(encoding="utf-8")
    encoded = json.dumps(data, ensure_ascii=True, separators=(",", ":")).replace("<", "\\u003c")
    replacements = (("/*__D3__*/", d3), ("/*__DATA__*/", encoded), ("/*__ATLAS__*/", packed(atlas_data)),
                    ("/*__CODE__*/", packed(code)), ("/*__APP__*/", scripts))
    for token, value in replacements:
        if template.count(token) != 1:
            raise ValueError(f"expected one template token: {token}")
        template = template.replace(token, value)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(template, encoding="utf-8")
    print(f"Built {dest} ({dest.stat().st_size:,} bytes; {len(atlas_data['designs'])} designs, "
          f"{len(atlas_data['graphs'])} distinct diagrams)")
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Destination (replaces an existing file).")
    parser.add_argument("--archive", type=Path, action="append", default=[], help="Extra archive .json or .py file(s).")
    args = parser.parse_args()
    build_explorer(output=args.output, extra_archives=args.archive)


if __name__ == "__main__":
    main()
