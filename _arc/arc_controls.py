"""Fixed reference agents for the Copilot ARC study (experimental_plan_copilot_arc.md).

Frozen before the validation screen. They run through the same evaluator as the
seed agents, so a design's gain over them is measured on equal terms:

* direct-grid answers, with and without step-by-step thinking (no code);
* the stock code CoT with one formatting instruction for the code field;
* five independent samples with a whole-grid plurality vote, for code and for
  direct grids: what extra worker calls buy without any designed structure.
"""

DIRECT_GRID_COT = {
    "thought": "Ask the worker for the test output grid directly after thinking step by step, with no code.",
    "name": "Direct-Grid CoT",
    "code": """def forward(self, taskInfo):
    instruction = "Please think step by step, then give the output grid for the test input directly. Do not write code."
    agent = LLMAgentBase(['thinking', 'answer'], 'Direct Grid Agent')
    thinking, answer = agent([taskInfo], instruction)
    return answer
""",
}

BARE_DIRECT_GRID = {
    "thought": "One call, answer only: the output grid with no reasoning field and no code.",
    "name": "Bare Direct Grid",
    "code": """def forward(self, taskInfo):
    agent = LLMAgentBase(['answer'], 'Bare Agent')
    answer = agent([taskInfo], "Solve the task. Reply with the final answer only.")[0]
    return answer
""",
}

FORMAT_CODE_COT = {
    "thought": "The stock code CoT with one instruction on the form of the code field.",
    "name": "Format-Explicit Code CoT",
    "code": """def forward(self, taskInfo):
    cot_instruction = "Please think step by step and then solve the task by writing the code. In the code field, return only executable Python that defines transform(grid): no markdown fences, no tests and no example usage."
    cot_agent = LLMAgentBase(['thinking', 'code'], 'Chain-of-Thought Agent')
    thinking, code = cot_agent([taskInfo], cot_instruction)
    answer = self.get_test_output_from_code(code)
    return answer
""",
}

CODE_SAMPLE_VOTE = {
    "thought": "Five independent code CoT samples; the most frequent output grid wins, earliest sample on ties.",
    "name": "Code Sample Vote (5)",
    "code": """def forward(self, taskInfo):
    instruction = "Please think step by step and then solve the task by writing the code."
    N = 5
    agents = [LLMAgentBase(['thinking', 'code'], 'Chain-of-Thought Agent', temperature=0.7) for _ in range(N)]
    outputs = []
    for i in range(N):
        thinking, code = agents[i]([taskInfo], instruction)
        outputs.append(self.get_test_output_from_code(code))
    keys = [''.join(str(o.content).split()) for o in outputs]
    valid = [i for i in range(N) if keys[i].startswith('[[')]
    if not valid:
        return outputs[0]
    best = max(valid, key=lambda i: (sum(1 for j in valid if keys[j] == keys[i]), -i))
    return outputs[best]
""",
}

DIRECT_SAMPLE_VOTE = {
    "thought": "Five independent direct-grid CoT samples; the most frequent grid wins, earliest sample on ties.",
    "name": "Direct-Grid Sample Vote (5)",
    "code": """def forward(self, taskInfo):
    instruction = "Please think step by step, then give the output grid for the test input directly. Do not write code."
    N = 5
    agents = [LLMAgentBase(['thinking', 'answer'], 'Direct Grid Agent', temperature=0.7) for _ in range(N)]
    answers = []
    for i in range(N):
        thinking, answer = agents[i]([taskInfo], instruction)
        answers.append(answer)
    keys = [''.join(str(a.content).split()) for a in answers]
    valid = [i for i in range(N) if keys[i].startswith('[[')]
    if not valid:
        return answers[0]
    best = max(valid, key=lambda i: (sum(1 for j in valid if keys[j] == keys[i]), -i))
    return answers[best]
""",
}


def get_controls():
    return [DIRECT_GRID_COT, BARE_DIRECT_GRID, FORMAT_CODE_COT, CODE_SAMPLE_VOTE, DIRECT_SAMPLE_VOTE]
