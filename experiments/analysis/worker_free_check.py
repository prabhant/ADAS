"""Worker-free check: how much of a design's test score needs no worker at all.

A designer can write code that answers some questions by itself (a hand-coded ARC
program search did, batch 13). Such answers measure the designer's knowledge of the
task, not a better use of the worker, so they are credited separately.

Every design of a finished cell is re-run through the production test path
(``_<domain>/search.py --evaluate_only``: same sandbox, split and scorer) against a
local stub worker that answers every requested field with an empty string. Whatever
a design still scores comes from its own code. CPU only, no model.

    python -m experiments.analysis.worker_free_check pdr_gpt-oss-120b_a --domain drop
"""

from __future__ import annotations

import argparse
import ast
import http.server
import json
import os
import re
import subprocess
import sys
import threading
import time
from typing import Dict, List, Optional

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FORMAT_BLOCK = re.compile(r"following JSON format\.\n(.*?)\nDO NOT MISS", re.S)
STUB_MODEL = "worker-free-stub"


def requested_fields(system_prompt: str) -> List[str]:
    """The output fields an LLMAgentBase asked for, read from its FORMAT_INST block."""
    match = FORMAT_BLOCK.search(system_prompt)
    if match:
        try:
            fields = ast.literal_eval(match.group(1))
            if isinstance(fields, dict) and fields:
                return [str(k) for k in fields]
        except (ValueError, SyntaxError):
            pass
    return re.findall(r"'([^']+)': ['\"]Your", system_prompt) or ["answer"]


class EmptyWorker:
    """Answers every call with each requested field present and empty."""

    def __init__(self):
        self.lock = threading.Lock()
        self.calls = 0

    def serve(self) -> http.server.ThreadingHTTPServer:
        stub = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def _send(self, payload):
                data = json.dumps(payload).encode()
                try:
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def do_GET(self):
                self._send({"data": [{"id": STUB_MODEL}]} if "models" in self.path else {})

            def do_POST(self):
                request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                with stub.lock:
                    stub.calls += 1
                fields = requested_fields(str(request["messages"][0]["content"]))
                self._send({
                    "id": "stub", "object": "chat.completion", "created": int(time.time()),
                    "model": request["model"],
                    "choices": [{"index": 0, "finish_reason": "stop",
                                 "message": {"role": "assistant",
                                             "content": json.dumps({f: "" for f in fields})}}],
                    "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                })

            def log_message(self, *args):
                pass

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return server


def load(path):
    with open(path) as handle:
        return json.load(handle)


def selected_index(archive: List[dict]) -> Optional[int]:
    """The validation-selected design: best validation score, earliest generation on ties."""
    generated = [i for i, e in enumerate(archive) if isinstance(e.get("generation"), int)]
    if not generated:
        return None
    return max(generated, key=lambda i: (archive[i].get("raw_median_accuracy", 0.0), -archive[i]["generation"]))


def check_cell(cell: str, args) -> dict:
    cell_dir = os.path.join(args.results_root, cell)
    archive = load(os.path.join(cell_dir, f"{cell}_run_archive.json"))
    real_path = os.path.join(cell_dir, f"{cell}_run_archive_evaluate.json")
    real = load(real_path) if os.path.exists(real_path) else []

    run_id = f"wf_{cell}"
    out_dir = os.path.join(args.results_root, "_worker_free", cell)
    os.makedirs(out_dir, exist_ok=True)
    stripped = [{k: e[k] for k in ("thought", "name", "code", "generation", "design_id") if k in e}
                for e in archive]
    archive_path = os.path.join(out_dir, f"{run_id}_run_archive.json")
    eval_path = os.path.join(out_dir, f"{run_id}_run_archive_evaluate.json")
    if args.fresh or not os.path.exists(archive_path):
        with open(archive_path, "w") as handle:
            json.dump(stripped, handle, indent=2)
        if os.path.exists(eval_path):
            os.remove(eval_path)

    stub = EmptyWorker()
    server = stub.serve()
    url = f"http://127.0.0.1:{server.server_address[1]}/v1"
    argv = [
        sys.executable, "search.py", "--domain", args.domain,
        "--save_dir", out_dir, "--expr_name", run_id, "--run_id", run_id,
        "--worker_model", STUB_MODEL, "--worker_base_url", url, "--meta_base_url", url,
        "--valid_size", str(args.valid_size), "--test_size", str(args.test_size),
        "--n_repreat", str(args.n_repreat), "--shuffle_seed", "0",
        "--max_workers", str(args.max_workers), "--test_timeout", str(args.test_timeout),
        "--request_timeout", "60", "--evaluate_only", *args.search_args,
    ]
    env = dict(os.environ, PYTHONPATH=ROOT, OPENAI_API_KEY="local-vllm")
    started = time.time()
    with open(os.path.join(out_dir, "evaluate.log"), "w") as log:
        proc = subprocess.run(argv, cwd=os.path.join(ROOT, f"_{args.domain}"), env=env,
                              stdout=log, stderr=subprocess.STDOUT)
    server.shutdown()
    if proc.returncode != 0:
        raise SystemExit(f"{cell}: worker-free evaluation exited {proc.returncode}; see {out_dir}/evaluate.log")

    stubbed = load(eval_path)
    chosen = selected_index(archive)
    rows = []
    for i, entry in enumerate(archive):
        free = stubbed[i] if i < len(stubbed) else {}
        free_vec = np.array(free.get("test_per_question") or [], dtype=float)
        real_vec = np.array((real[i] if i < len(real) else {}).get("test_per_question") or [], dtype=float)
        answered = free_vec > 0
        row = {
            "index": i,
            "generation": entry.get("generation"),
            "name": entry.get("name"),
            "design_id": entry.get("design_id"),
            "selected": i == chosen,
            "validation": entry.get("raw_median_accuracy"),
            "worker_free_error": free.get("test_error"),
            "worker_free_test": float(free_vec.mean()) if free_vec.size else None,
            "worker_free_answered": int(answered.sum()) if free_vec.size else None,
            "real_test": float(real_vec.mean()) if real_vec.size else None,
        }
        if free_vec.size and real_vec.size == free_vec.size:
            # The real run's score on the questions the code answers alone, and on the rest.
            row["real_on_worker_free"] = float(real_vec[answered].mean()) if answered.any() else None
            row["real_on_rest"] = float(real_vec[~answered].mean()) if (~answered).any() else None
            row["real_test_from_worker_free"] = float(real_vec[answered].sum() / real_vec.size)
        rows.append(row)

    report = {
        "cell": cell, "domain": args.domain, "valid_size": args.valid_size, "test_size": args.test_size,
        "n_repreat": args.n_repreat, "stub_calls": stub.calls, "wallclock_s": round(time.time() - started, 1),
        "designs": rows,
    }
    with open(os.path.join(out_dir, "worker_free_report.json"), "w") as handle:
        json.dump(report, handle, indent=2)
    return report


def pct(value):
    return "-" if value is None else f"{100 * value:.1f}"


def print_report(report: dict) -> None:
    rows = report["designs"]
    seeds = [r for r in rows if r["generation"] == "initial"]
    designs = [r for r in rows if r["generation"] != "initial"]
    print(f"\n## {report['cell']} ({report['domain']}, {report['test_size']} test questions; "
          f"{report['stub_calls']} stub worker calls, {report['wallclock_s']:.0f} s)\n")
    leaks = [r for r in seeds if (r["worker_free_test"] or 0) > 0]
    print(f"seed agents scoring above 0 with the empty worker: {len(leaks)} of {len(seeds)} "
          f"(must be 0: seeds answer only through the worker)")
    errors = [r for r in rows if r["worker_free_error"]]
    if errors:
        print(f"worker-free runs that failed: {len(errors)} "
              f"({', '.join(str(r['generation']) for r in errors)})")
    scoring = [r for r in designs if (r["worker_free_test"] or 0) > 0]
    print(f"designs scoring above 0 with no worker: {len(scoring)} of {len(designs)}\n")
    print("| Gen | Design | Sel | Val | Real test | Worker-free test | Questions answered worker-free "
          "| Real F1 on those | Real F1 on the rest |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in designs:
        if not ((r["worker_free_test"] or 0) > 0 or r["selected"] or r["worker_free_error"]):
            continue
        print(f"| {r['generation']} | {r['name']} | {'*' if r['selected'] else ''} | {pct(r['validation'])} "
              f"| {pct(r['real_test'])} | {pct(r['worker_free_test'])}"
              f"{' (' + r['worker_free_error'][:40] + ')' if r['worker_free_error'] else ''} "
              f"| {r['worker_free_answered'] if r['worker_free_answered'] is not None else '-'} "
              f"| {pct(r.get('real_on_worker_free'))} | {pct(r.get('real_on_rest'))} |")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("cells", nargs="+")
    parser.add_argument("--domain", default="drop", choices=["drop", "mgsm", "mmlu", "arc"])
    parser.add_argument("--results_root", default=os.path.join(ROOT, "experiments", "results"))
    parser.add_argument("--valid_size", type=int, default=128)
    parser.add_argument("--test_size", type=int, default=800)
    parser.add_argument("--n_repreat", type=int, default=1)
    parser.add_argument("--max_workers", type=int, default=64)
    parser.add_argument("--test_timeout", type=float, default=1800)
    parser.add_argument("--fresh", action="store_true", help="Discard earlier worker-free results.")
    parser.add_argument("--search_args", nargs=argparse.REMAINDER, default=[],
                        help="Passed on to search.py last, e.g. --data_filename for a non-stock split.")
    args = parser.parse_args()
    for cell in args.cells:
        print_report(check_cell(cell, args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
