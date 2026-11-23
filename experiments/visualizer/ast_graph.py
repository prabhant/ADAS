"""Static architecture diagrams for ADAS designs.

Each design's ``forward`` is parsed (never executed) and read as a small dataflow
program. Nodes are worker agents (one per distinct LLMAgentBase role, with how many
instances the code builds), the task input, the final answer, and two kinds of plain
Python step that recur across designs: ranking/voting over worker outputs, and
running code a worker wrote. An edge A -> B means something A produced can reach
B's inputs. A self-edge means an agent reads its own earlier output (refinement or
debate rounds).

This is a static reading: it shows what the code *can* do, not which branch a given
question took. Conditional calls are flagged; runtime call counts come from the logs.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field

TASK, OUTPUT, SELECT, EXEC = "task", "output", "op:select", "op:exec"
CTL = "ctl:"


def plain(sources) -> set:
    return {s[len(CTL):] if s.startswith(CTL) else s for s in sources}


def control(sources) -> set:
    return {s if s.startswith(CTL) else CTL + s for s in sources}
SELECT_NAMES = {"Counter", "most_common", "majority", "majority_vote", "mode", "multimode", "bincount", "argmax"}
KEYED_SELECT = {"max", "min", "sorted"}
EXEC_NAMES = {"exec", "eval"}
EXEC_METHODS = {"run_examples_and_get_feedback", "get_test_output_from_code"}
REASONING = {"thinking", "reasoning", "rationale", "analysis", "explanation", "steps", "work",
             "scratchpad", "thought", "thoughts", "chain_of_thought", "solution_steps"}


@dataclass
class Spec:
    key: str
    label: str
    fields: list
    role: str | None
    temperature: float | None
    instances: int | None = 1
    calls: int = 0
    in_loop: bool = False
    conditional: bool = False
    routed: bool = False
    lines: set[int] = field(default_factory=set)
    call_lines: set[int] = field(default_factory=set)
    instructions: list[str] = field(default_factory=list)


@dataclass
class State:
    env: dict = field(default_factory=dict)
    agents: dict = field(default_factory=dict)
    literals: dict = field(default_factory=dict)
    strings: dict = field(default_factory=dict)

    def copy(self):
        return State(
            dict(self.env),
            {k: set(v) for k, v in self.agents.items()},
            dict(self.literals),
            dict(self.strings),
        )


class Reader:
    def __init__(self, tree: ast.FunctionDef):
        self.forward = tree
        self.specs: dict[str, Spec] = {}
        self.site_spec: dict[tuple, str] = {}
        self.edges: dict[tuple, dict] = {}
        self.functions: dict[str, ast.FunctionDef] = {}
        self.returns: set = set()
        self.return_lines: set[int] = set()
        self.op_lines: dict[str, set[int]] = {}
        self.loop_factor: list = []
        self.condition: list = []
        self.depth = 0
        self.cache: dict = {}
        self.direct_task_return = False
        self.alias: dict[str, str] = {}

    # ----- helpers -------------------------------------------------------------------
    def edge(self, sources, target, kind="data"):
        for source in sources:
            edge_kind = kind
            if source.startswith(CTL):
                source, edge_kind = source[len(CTL):], "control"
                if source == TASK:
                    continue
            if source == target and (edge_kind != "data" or not source.startswith("agent:")):
                continue
            key = (source, target)
            item = self.edges.setdefault(key, {"source": source, "target": target, "kinds": set()})
            item["kinds"].add(edge_kind)

    def count(self, node, state) -> int | None:
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id == "range" and node.args:
                values = [self.const(a, state) for a in node.args[:2]]
                if any(v is None for v in values):
                    return None
                return max(0, values[0]) if len(values) == 1 else max(0, values[1] - values[0])
            if node.func.id in ("enumerate", "zip", "list", "reversed") and node.args:
                counts = [self.count(a, state) for a in node.args]
                counts = [c for c in counts if c is not None]
                return min(counts) if counts else None
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            return len(node.elts)
        if isinstance(node, ast.Dict):
            return len(node.keys)
        if isinstance(node, ast.Name):
            return state.literals.get(f"__len__{node.id}")
        return None

    def const(self, node, state):
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            return node.value
        if isinstance(node, ast.Name) and isinstance(state.literals.get(node.id), int):
            return state.literals[node.id]
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "len" and node.args:
            return self.count(node.args[0], state)
        if isinstance(node, ast.BinOp):
            left, right = self.const(node.left, state), self.const(node.right, state)
            if left is None or right is None:
                return None
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
        return None

    def factor(self):
        total = 1
        for value in self.loop_factor:
            if value is None:
                return None
            total *= value
        return total

    @staticmethod
    def text(node) -> str | None:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        if isinstance(node, ast.JoinedStr):
            parts = []
            for value in node.values:
                if isinstance(value, ast.Constant):
                    parts.append(str(value.value))
                else:
                    parts.append("{…}")
            return "".join(parts)
        return None

    def resolve_text(self, node, state) -> str | None:
        if node is None:
            return None
        direct = self.text(node)
        if direct is not None:
            return direct
        if isinstance(node, ast.Name) and isinstance(state.strings.get(node.id), str):
            return state.strings[node.id]
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            left, right = self.resolve_text(node.left, state), self.resolve_text(node.right, state)
            if left is not None and right is not None:
                return left + right
        if isinstance(node, ast.JoinedStr):
            parts = []
            for value in node.values:
                if isinstance(value, ast.Constant):
                    parts.append(str(value.value))
                elif isinstance(value, ast.FormattedValue):
                    resolved = self.resolve_text(value.value, state)
                    parts.append(resolved if resolved is not None else "{…}")
                else:
                    parts.append("{…}")
            return "".join(parts)
        return None

    def construct(self, call: ast.Call, state, extra=1):
        site = (call.lineno, call.col_offset)
        if site in self.site_spec:
            spec = self.specs[self.site_spec[site]]
            if getattr(call, "lineno", None):
                spec.lines.add(call.lineno)
        else:
            fields_node = call.args[0] if call.args else next((k.value for k in call.keywords if k.arg == "output_fields"), None)
            fields = None
            if isinstance(fields_node, (ast.List, ast.Tuple)):
                fields = [e.value if isinstance(e, ast.Constant) else "?" for e in fields_node.elts]
            name_node = call.args[1] if len(call.args) > 1 else next((k.value for k in call.keywords if k.arg == "agent_name"), None)
            label = self.text(name_node) if name_node is not None else None
            if label is None and isinstance(name_node, ast.Name):
                label = f"{name_node.id} (varies)"
            role_node = next((k.value for k in call.keywords if k.arg == "role"), None)
            role = self.resolve_text(role_node, state) if role_node is not None else None
            if role is None and role_node is not None:
                role = "varies"
            temperature_node = next((k.value for k in call.keywords if k.arg == "temperature"), None)
            temperature = temperature_node.value if isinstance(temperature_node, ast.Constant) and isinstance(temperature_node.value, (int, float)) else None
            label = (label or "Agent").strip()
            key = f"agent:{label}|{','.join(fields or ['?'])}"
            spec = self.specs.get(key)
            if spec is None:
                spec = Spec(key, label, fields or [], role, temperature, instances=0)
                self.specs[key] = spec
            if getattr(call, "lineno", None):
                spec.lines.add(call.lineno)
            self.site_spec[site] = key
            multiplicity = self.factor()
            multiplicity = None if multiplicity is None or extra is None else multiplicity * extra
            if spec.instances is not None:
                spec.instances = None if multiplicity is None else spec.instances + multiplicity
            if role and spec.role and role != spec.role:
                spec.role = "varies"
        return spec.key

    def group(self, keys):
        """Agents built together in one container with the same fields act as one panel."""
        keys = list(dict.fromkeys(keys))
        if len(keys) < 2 or len({tuple(self.specs[k].fields) for k in keys}) != 1:
            return
        root = next((self.alias[k] for k in keys if k in self.alias), None) or "group:" + keys[0]
        for key in keys:
            previous = self.alias.get(key)
            if previous and previous != root:
                for other, value in list(self.alias.items()):
                    if value == previous:
                        self.alias[other] = root
            self.alias[key] = root

    def agent_refs(self, func, state) -> set:
        if isinstance(func, ast.Name):
            return set(state.agents.get(func.id, ()))
        if isinstance(func, ast.Subscript):
            return self.agent_refs(func.value, state)
        if isinstance(func, ast.Call) and isinstance(func.func, ast.Name) and func.func.id == "LLMAgentBase":
            return {self.construct(func, state)}
        if isinstance(func, ast.Attribute) and func.attr in ("__call__", "query"):
            return self.agent_refs(func.value, state)
        return set()

    def call_name(self, func):
        if isinstance(func, ast.Name):
            return func.id
        if isinstance(func, ast.Attribute):
            return func.attr
        return None

    # ----- expressions -----------------------------------------------------------------
    def expr(self, node, state) -> set:
        if node is None:
            return set()
        if isinstance(node, ast.Name):
            if node.id == "taskInfo":
                return {TASK}
            return set(state.env.get(node.id, ()))
        if isinstance(node, ast.Attribute):
            if isinstance(node.value, ast.Name) and node.value.id == "self":
                return {TASK}
            return self.expr(node.value, state)
        if isinstance(node, ast.Call):
            return self.call(node, state)
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            inner = state.copy()
            multiplicity = 1
            for generator in node.generators:
                sources = self.expr(generator.iter, inner)
                self.bind(generator.target, sources, inner, agents=self.agents_of(generator.iter, inner))
                count = self.count(generator.iter, inner)
                multiplicity = None if multiplicity is None or count is None else multiplicity * count
                for condition in generator.ifs:
                    self.expr(condition, inner)
            self.loop_factor.append(multiplicity)
            try:
                if isinstance(node, ast.DictComp):
                    result = self.expr(node.key, inner) | self.expr(node.value, inner)
                else:
                    result = self.expr(node.elt, inner)
            finally:
                self.loop_factor.pop()
            return result
        if isinstance(node, ast.Lambda):
            return set()
        result = set()
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.expr):
                result |= self.expr(child, state)
        return result

    def agents_of(self, node, state) -> set:
        if isinstance(node, ast.Name):
            return set(state.agents.get(node.id, ()))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("enumerate", "zip", "reversed", "list") and node.args:
            found = set()
            for arg in node.args:
                found |= self.agents_of(arg, state)
            return found
        if isinstance(node, ast.Subscript):
            return self.agents_of(node.value, state)
        if isinstance(node, (ast.List, ast.Tuple, ast.Dict)):
            elements = node.values if isinstance(node, ast.Dict) else node.elts
            found, direct = set(), []
            for element in elements:
                if isinstance(element, ast.Call) and isinstance(element.func, ast.Name) and element.func.id == "LLMAgentBase":
                    key = self.construct(element, state)
                    found.add(key)
                    direct.append(key)
                else:
                    found |= self.agents_of(element, state)
            self.group(direct)
            return found
        if isinstance(node, (ast.ListComp, ast.GeneratorExp)) and isinstance(node.elt, ast.Call) \
                and isinstance(node.elt.func, ast.Name) and node.elt.func.id == "LLMAgentBase":
            inner = state.copy()
            multiplicity = 1
            for generator in node.generators:
                self.bind(generator.target, self.expr(generator.iter, inner), inner)
                count = self.count(generator.iter, inner)
                multiplicity = None if multiplicity is None or count is None else multiplicity * count
            return {self.construct(node.elt, inner, extra=multiplicity)}
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in ("values", "items", "get"):
            return self.agents_of(node.func.value, state)
        if isinstance(node, ast.IfExp):
            return self.agents_of(node.body, state) | self.agents_of(node.orelse, state)
        return set()

    def call(self, node: ast.Call, state) -> set:
        func = node.func
        if isinstance(func, ast.Name) and func.id == "LLMAgentBase":
            self.construct(node, state)
            return set()
        inputs = set()
        for arg in node.args:
            inputs |= self.expr(arg, state)
        for keyword in node.keywords:
            inputs |= self.expr(keyword.value, state)
        refs = self.agent_refs(func, state)
        if refs:
            selector = set()
            if isinstance(func, ast.Subscript):
                selector = self.expr(func.slice, state)
            inst_node = node.args[1] if len(node.args) > 1 else next(
                (k.value for k in node.keywords if k.arg == "instruction"), None
            )
            inst_text = self.resolve_text(inst_node, state)
            if inst_text:
                inst_text = " ".join(inst_text.strip().split())
                if len(inst_text) > 220:
                    inst_text = inst_text[:219] + "…"
            for key in refs:
                spec = self.specs[key]
                spec.calls += 1
                if getattr(node, "lineno", None):
                    spec.call_lines.add(node.lineno)
                if inst_text and inst_text not in spec.instructions and len(spec.instructions) < 4:
                    spec.instructions.append(inst_text)
                spec.in_loop = spec.in_loop or bool(self.loop_factor)
                decided = plain(set().union(*self.condition)) if self.condition else set()
                if decided:
                    spec.conditional = True
                routed = {s for s in decided | plain(selector) if s.startswith("agent:")}
                if routed:
                    spec.routed = True
                    self.edge(routed - {key}, key, "control")
                self.edge(inputs, key)
            return set(refs)
        name = self.call_name(func)
        if isinstance(func, ast.Name) and func.id in self.functions:
            return self.inline(func.id, node, state)
        if isinstance(func, ast.Attribute):
            inputs |= self.expr(func.value, state)
            base = func.value
            while isinstance(base, (ast.Subscript, ast.Attribute)):
                base = base.value
            if func.attr in ("append", "extend", "add", "update", "insert") and isinstance(base, ast.Name):
                target = base.id
                state.env[target] = set(state.env.get(target, ())) | inputs
                found = set()
                for arg in node.args:
                    found |= self.agents_of(arg, state)
                    if isinstance(arg, ast.Call) and isinstance(arg.func, ast.Name) and arg.func.id == "LLMAgentBase":
                        found.add(self.construct(arg, state))
                if found:
                    state.agents[target] = set(state.agents.get(target, ())) | found
                return set()
        agentish = {s for s in plain(inputs) if s.startswith("agent:") or s == EXEC}
        if name in EXEC_METHODS or (name in EXEC_NAMES and agentish):
            self.edge(inputs, EXEC)
            if getattr(node, "lineno", None):
                self.op_lines.setdefault(EXEC, set()).add(node.lineno)
            return {EXEC}
        keyed = name in KEYED_SELECT and any(k.arg == "key" for k in node.keywords)
        if (name in SELECT_NAMES or keyed) and agentish:
            self.edge(inputs, SELECT)
            if getattr(node, "lineno", None):
                self.op_lines.setdefault(SELECT, set()).add(node.lineno)
            return {SELECT}
        return inputs

    def inline(self, name: str, call: ast.Call, state) -> set:
        function = self.functions[name]
        argument_sources = [self.expr(a, state) for a in call.args]
        signature = (name, tuple(frozenset(s) for s in argument_sources),
                     tuple(sorted((k.arg or "", frozenset(self.expr(k.value, state))) for k in call.keywords)))
        if signature in self.cache:
            return set(self.cache[signature])
        if self.depth > 4:
            return set().union(*argument_sources) if argument_sources else set()
        self.cache[signature] = set().union(*argument_sources) if argument_sources else set()
        inner = state.copy()
        params = [a.arg for a in function.args.args]
        if params and params[0] == "self":
            params = params[1:]
        for param, sources, arg in zip(params, argument_sources, call.args):
            inner.env[param] = sources
            agents = self.agents_of(arg, state)
            if agents:
                inner.agents[param] = agents
        for keyword in call.keywords:
            if keyword.arg:
                inner.env[keyword.arg] = self.expr(keyword.value, state)
                agents = self.agents_of(keyword.value, state)
                if agents:
                    inner.agents[keyword.arg] = agents
        saved = self.returns
        self.returns = set()
        self.depth += 1
        try:
            self.block(function.body, inner)
            self.block(function.body, inner)
            result = set(self.returns)
        finally:
            self.depth -= 1
            self.returns = saved
        self.cache[signature] = result
        return result

    # ----- statements ------------------------------------------------------------------
    def bind(self, target, sources, state, agents=None):
        if isinstance(target, ast.Name):
            state.env[target.id] = set(sources)
            if agents:
                state.agents[target.id] = set(agents)
            elif target.id in state.agents and agents is not None:
                state.agents.pop(target.id, None)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for element in target.elts:
                self.bind(element, sources, state, agents)
        elif isinstance(target, ast.Starred):
            self.bind(target.value, sources, state, agents)
        elif isinstance(target, (ast.Subscript, ast.Attribute)):
            base = target.value
            while isinstance(base, (ast.Subscript, ast.Attribute)):
                base = base.value
            if isinstance(base, ast.Name):
                state.env[base.id] = set(state.env.get(base.id, ())) | set(sources)
                if agents:
                    state.agents[base.id] = set(state.agents.get(base.id, ())) | set(agents)

    def literal(self, target, value, state):
        if not isinstance(target, ast.Name):
            return
        if isinstance(value, ast.Constant) and isinstance(value.value, int) and not isinstance(value.value, bool):
            state.literals[target.id] = value.value
        elif isinstance(value, (ast.List, ast.Tuple, ast.Dict, ast.Set)):
            state.literals[f"__len__{target.id}"] = len(value.keys) if isinstance(value, ast.Dict) else len(value.elts)
        resolved = self.resolve_text(value, state)
        if resolved is not None:
            state.strings[target.id] = resolved

    def block(self, statements, state):
        for statement in statements:
            self.statement(statement, state)

    def statement(self, node, state):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            self.functions[node.name] = node
            return
        if isinstance(node, ast.Assign):
            agents = self.agents_of(node.value, state)
            if isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name) and node.value.func.id == "LLMAgentBase":
                agents = {self.construct(node.value, state)}
                sources = set()
            else:
                sources = self.expr(node.value, state)
            for target in node.targets:
                self.literal(target, node.value, state)
                self.bind(target, sources, state, agents if agents else {})
            return
        if isinstance(node, ast.AnnAssign) and node.value is not None:
            self.bind(node.target, self.expr(node.value, state), state, self.agents_of(node.value, state) or {})
            return
        if isinstance(node, ast.AugAssign):
            sources = self.expr(node.value, state)
            self.bind(node.target, sources | self.expr(node.target, state), state)
            return
        if isinstance(node, ast.Expr):
            self.expr(node.value, state)
            return
        if isinstance(node, ast.Return):
            sources = self.expr(node.value, state)
            if self.depth == 0:
                self.edge(sources, OUTPUT)
                if getattr(node, "lineno", None):
                    self.return_lines.add(node.lineno)
                if TASK in sources and not any(s.startswith("agent:") or s.startswith("op:") for s in plain(sources)):
                    self.direct_task_return = True
            self.returns |= sources
            return
        if isinstance(node, (ast.For, ast.AsyncFor)):
            sources = self.expr(node.iter, state)
            self.bind(node.target, sources, state, self.agents_of(node.iter, state))
            self.loop_factor.append(self.count(node.iter, state))
            try:
                for _ in range(2):
                    self.block(node.body, state)
            finally:
                self.loop_factor.pop()
            self.block(node.orelse, state)
            return
        if isinstance(node, ast.While):
            condition = self.expr(node.test, state)
            self.loop_factor.append(None)
            self.condition.append(condition)
            before = dict(state.env)
            try:
                for _ in range(2):
                    self.block(node.body, state)
            finally:
                self.condition.pop()
                self.loop_factor.pop()
            gate = control(self.expr(node.test, state)) - {CTL + TASK}
            for name, value in list(state.env.items()):
                if value is not before.get(name):
                    state.env[name] = set(value) | gate
            self.block(node.orelse, state)
            return
        if isinstance(node, ast.If):
            condition = self.expr(node.test, state)
            self.condition.append(condition)
            try:
                body, orelse = state.copy(), state.copy()
                before = dict(state.env)
                self.block(node.body, body)
                self.block(node.orelse, orelse)
            finally:
                self.condition.pop()
            gate = control(condition) - {CTL + TASK}
            for name in set(body.env) | set(orelse.env):
                merged = set(body.env.get(name, ())) | set(orelse.env.get(name, ()))
                changed = body.env.get(name) is not before.get(name) or orelse.env.get(name) is not before.get(name)
                state.env[name] = merged | gate if changed else merged
            for name in set(body.agents) | set(orelse.agents):
                state.agents[name] = set(body.agents.get(name, ())) | set(orelse.agents.get(name, ()))
            state.literals.update(body.literals)
            return
        if isinstance(node, ast.Try) or type(node).__name__ == "TryStar":
            branches = []
            body = state.copy()
            self.block(node.body, body)
            self.block(node.orelse, body)
            branches.append(body)
            for handler in node.handlers:
                caught = body.copy()
                self.block(handler.body, caught)
                branches.append(caught)
            for branch in branches:
                for name, value in branch.agents.items():
                    state.agents[name] = set(state.agents.get(name, ())) | set(value)
                state.literals.update(branch.literals)
            merged = {}
            for branch in branches:
                for name, value in branch.env.items():
                    merged.setdefault(name, set()).update(value)
            state.env.update(merged)
            self.block(node.finalbody, state)
            return
        if isinstance(node, (ast.With, ast.AsyncWith)):
            self.block(node.body, state)
            return
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.expr):
                self.expr(child, state)


def read(code: str) -> dict:
    """Diagram and structural flags for one design."""
    try:
        module = ast.parse(code)
    except SyntaxError as error:
        return {"error": f"SyntaxError: {error.msg}"}
    forward = next((n for n in module.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == "forward"), None)
    sibling_scope = module.body
    if forward is None:
        for cls in module.body:
            if isinstance(cls, ast.ClassDef):
                found = next((n for n in cls.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == "forward"), None)
                if found is not None:
                    forward = found
                    sibling_scope = list(module.body) + list(cls.body)
                    break
    if forward is None:
        return {"error": "no forward()"}
    reader = Reader(forward)
    for item in sibling_scope:
        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item is not forward:
            reader.functions[item.name] = item
    state = State()
    reader.block(forward.body, state)

    def short(label):
        return "Role-varied agents" if label.endswith("(varies)") else label

    def group_label(labels):
        labels = list(dict.fromkeys(short(l) for l in labels))
        if len(labels) == 1:
            return labels[0]
        words = [l.split() for l in labels]
        suffix = []
        while all(len(w) > len(suffix) + 1 for w in words) and len({tuple(w[len(w) - len(suffix) - 1:]) for w in words}) == 1:
            suffix = words[0][len(words[0]) - len(suffix) - 1:]
        if suffix:
            head = " / ".join(" ".join(w[: len(w) - len(suffix)]) for w in words)
            text = f"{head} {' '.join(suffix)}"
        else:
            text = " / ".join(labels)
        return text if len(text) <= 72 else text[:70] + "…"

    members: dict[str, list] = {}
    for spec in reader.specs.values():
        if spec.calls == 0 and spec.key not in reader.alias:
            continue
        members.setdefault(reader.alias.get(spec.key, spec.key), []).append(spec)
    alias = {spec.key: root for root, specs in members.items() for spec in specs}
    nodes = [{"id": TASK, "type": "task", "label": "Task", "lines": [forward.lineno] if getattr(forward, "lineno", None) else []}]
    for root, specs in members.items():
        if not any(spec.calls for spec in specs):
            continue
        fields = specs[0].fields
        answer_index = fields.index("answer") if "answer" in fields else None
        roles = {spec.role for spec in specs if spec.role}
        instances = [spec.instances for spec in specs]
        temperatures = sorted({spec.temperature for spec in specs if spec.temperature is not None})
        instructions: list[str] = []
        for spec in specs:
            for inst in spec.instructions:
                if inst not in instructions and len(instructions) < 4:
                    instructions.append(inst)
        node_entry = {
            "id": root, "type": "agent", "label": group_label([spec.label for spec in specs]),
            "members": len(specs), "fields": fields[:8],
            "role": None if not roles else ("varies" if len(roles) > 1 else next(iter(roles))[:140]),
            "temperature": temperatures[0] if len(temperatures) == 1 else (temperatures or None),
            "instances": None if any(i is None for i in instances) else sum(instances),
            "callSites": sum(spec.calls for spec in specs),
            "inLoop": any(spec.in_loop for spec in specs),
            "conditional": any(spec.conditional for spec in specs),
            "routed": any(spec.routed for spec in specs),
            "answerFirst": None if answer_index is None else not any(f in REASONING for f in fields[:answer_index]),
            "lines": sorted({ln for spec in specs for ln in spec.lines}),
            "callLines": sorted({ln for spec in specs for ln in spec.call_lines}),
            "instructions": instructions,
        }
        if len(specs) > 1:
            node_entry["memberDetails"] = [
                {
                    "label": short(spec.label),
                    "role": spec.role[:140] if spec.role else None,
                    "temperature": spec.temperature,
                    "lines": sorted(spec.lines),
                }
                for spec in specs
            ]
        nodes.append(node_entry)
    edge_map = {}
    for item in reader.edges.values():
        source, target = alias.get(item["source"], item["source"]), alias.get(item["target"], item["target"])
        if source == target and not source.startswith(("agent:", "group:")):
            continue
        entry = edge_map.setdefault((source, target), set())
        entry |= item["kinds"]
    used = {k[0] for k in edge_map} | {k[1] for k in edge_map}
    for op, label in ((SELECT, "Python: rank / vote"), (EXEC, "Run worker-written code")):
        if op in used:
            nodes.append({
                "id": op,
                "type": "op",
                "label": label,
                "callLines": sorted(reader.op_lines.get(op, ())),
            })
    nodes.append({"id": OUTPUT, "type": "output", "label": "Answer", "lines": sorted(reader.return_lines)})
    ids = {n["id"] for n in nodes}
    edges = [{"source": s_, "target": t, "kind": "control" if kinds == {"control"} else "data"}
             for (s_, t), kinds in edge_map.items() if s_ in ids and t in ids]
    agents = [n for n in nodes if n["type"] == "agent"]
    self_loops = {e["source"] for e in edges if e["source"] == e["target"]}
    known = [n["instances"] for n in agents if n["instances"] is not None]
    return {
        "nodes": nodes, "edges": edges,
        "flags": {
            "roles": len(agents),
            "instances": sum(known) if len(known) == len(agents) else None,
            "parallel": any((n["instances"] or 0) >= 2 for n in agents),
            "iterative": bool(self_loops & {n["id"] for n in agents}),
            "routing": any(n["routed"] for n in agents),
            "vote": SELECT in ids,
            "exec": EXEC in ids,
            "answerFirst": None if not any(n["answerFirst"] is not None for n in agents) else not any(n["answerFirst"] is False for n in agents),
            "directTask": reader.direct_task_return,
            "statements": sum(isinstance(n, ast.stmt) for n in ast.walk(forward)),
        },
    }
