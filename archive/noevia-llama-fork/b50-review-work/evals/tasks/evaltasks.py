"""Custom Inspect tasks for the ms02 local-model eval suite.

Public / synthetic data only.
  math500        MATH-500 (HuggingFaceH4/MATH-500), bare generation, sympy exact-match scorer
  math500_tools  same items, agent with a sandboxed python tool
  humaneval_tools HumanEval with a sandboxed python tool (agent may test before submitting)
  minifix        10 synthetic bug-fix repos, agent with bash+python tools, scored by hidden tests
  svg_art        8 fixed SVG drawing prompts; scored only for well-formed SVG (gallery is the output)
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample, hf_dataset
from inspect_ai.model import GenerateConfig
from inspect_ai.scorer import CORRECT, INCORRECT, Score, Target, accuracy, scorer, stderr
from inspect_ai.solver import TaskState, basic_agent, generate, prompt_template, system_message
from inspect_ai.tool import bash, python
from inspect_ai.util import sandbox

from inspect_evals.math.utils import is_equiv_sympy, normalize_final_answer, extract_answer
from inspect_evals.humaneval.humaneval import INSTRUCTION as HE_INSTRUCTION

HERE = Path(__file__).parent
SANDBOX = ("docker", str(HERE.parent / "sandbox" / "compose.yaml"))

MATH_PROMPT = """Solve the following math problem step by step. The last line of your response should be of the form "ANSWER: $ANSWER" (without quotes) where $ANSWER is the answer to the problem.

{prompt}

Remember to put your answer on its own line at the end in the form "ANSWER: $ANSWER" (without quotes) where $ANSWER is the answer to the problem, and you do not need to use a \\boxed command."""

MATH_TOOLS_SYS = """You are solving a competition math problem. You have a python tool (numpy, sympy, scipy available; no internet) that you may use to compute or check work. Use print() to see results. When you are confident, call the submit() tool with ONLY the final answer (a number or LaTeX expression, no explanation)."""


def _math_record(r):
    return Sample(
        id=r["unique_id"],
        input=r["problem"],
        target=r["answer"],
        metadata={"level": str(r["level"]), "subject": r["subject"]},
    )


def math500_dataset():
    return hf_dataset("HuggingFaceH4/MATH-500", split="test", sample_fields=_math_record)


async def _math_score(answer: str, target: Target) -> Score:
    if not answer:
        return Score(value=INCORRECT, answer="", explanation="no answer extracted")
    a = await normalize_final_answer(answer)
    t = await normalize_final_answer(target.text)
    ok = await is_equiv_sympy(a, t)
    return Score(value=CORRECT if ok else INCORRECT, answer=answer)


def last_boxed(text: str) -> str:
    """content of the last \\boxed{...} (nested braces allowed), or "" """
    i = text.rfind("\\boxed{")
    if i < 0:
        return ""
    j, depth = i + len("\\boxed{"), 1
    for k in range(j, len(text)):
        depth += {"{": 1, "}": -1}.get(text[k], 0)
        if depth == 0:
            return text[j:k]
    return ""


@scorer(metrics=[accuracy(), stderr()])
def math_answer():
    async def score(state: TaskState, target: Target) -> Score:
        c = state.output.completion
        # extract_answer only matches an "ANSWER:" line that ends the completion; with thinking off many
        # models end on \boxed{} instead, which is just as unambiguous
        return await _math_score(extract_answer(c) or last_boxed(c), target)
    return score


@scorer(metrics=[accuracy(), stderr()])
def math_submitted():
    async def score(state: TaskState, target: Target) -> Score:
        c = state.output.completion.strip()
        ans = extract_answer(c) or c.splitlines()[-1].strip() if c else ""
        ans = re.sub(r"^\$+|\$+$", "", ans).strip()
        m = re.fullmatch(r"\\boxed\{(.*)\}", ans)
        if m:
            ans = m.group(1)
        return await _math_score(ans, target)
    return score


@task
def math500() -> Task:
    return Task(
        dataset=math500_dataset(),
        solver=[prompt_template(MATH_PROMPT), generate()],
        scorer=math_answer(),
        config=GenerateConfig(temperature=0.0, max_tokens=4096),
    )


@task
def math500_tools() -> Task:
    return Task(
        dataset=math500_dataset(),
        solver=basic_agent(
            init=system_message(MATH_TOOLS_SYS),
            tools=[python(timeout=60)],
            max_attempts=1,
            message_limit=24,
        ),
        scorer=math_submitted(),
        sandbox=SANDBOX,
        config=GenerateConfig(temperature=0.0, max_tokens=4096),
    )


HE_TOOLS_SYS = """You are an expert Python programmer. You have a python tool (sandboxed, no internet) to run and test code. Implement the requested function, test it against the examples in the docstring, then call submit() with the complete function definition (including the def line and any imports it needs) as plain code."""


@scorer(metrics=[accuracy(), stderr()])
def he_verify():
    async def score(state: TaskState, target: Target) -> Score:
        sub = state.output.completion
        # whole fenced block, NOT inspect_evals' find_code: that strips everything before the first ":\n    "
        # (helpers, imports, the def line) and so failed correct submissions that define a helper first
        blocks = re.findall(r"```[ \t]*(?:python|py|python3)?[ \t]*\r?\n(.*?)```", sub, re.S | re.I)
        code = (max(blocks, key=len) if blocks else sub).replace("\r\n", "\n")
        # submitted text is a full definition; run prompt (for imports/helpers) then the submission
        prog = state.metadata["prompt"] + "\n    pass\n\n" + code + "\n\n" + state.metadata["test"] + f"\n\ncheck({state.metadata['entry_point']})\n"
        try:
            r = await sandbox().exec(["python", "-c", prog], timeout=30)
            ok = r.success
            err = r.stderr[-1500:]
        except TimeoutError:
            ok, err = False, "timeout"
        return Score(value=CORRECT if ok else INCORRECT, answer=code, explanation=err)
    return score


@task
def humaneval_tools() -> Task:
    def rec(r):
        return Sample(
            id=r["task_id"],
            input=HE_INSTRUCTION + r["prompt"],
            target=r["canonical_solution"],
            metadata={"prompt": r["prompt"], "test": r["test"], "entry_point": r["entry_point"]},
        )
    return Task(
        dataset=hf_dataset("openai/openai_humaneval", split="test", sample_fields=rec,
                           revision="7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544"),
        solver=basic_agent(init=system_message(HE_TOOLS_SYS), tools=[python(timeout=30)],
                           max_attempts=1, message_limit=20),
        scorer=he_verify(),
        sandbox=SANDBOX,
        config=GenerateConfig(temperature=0.0, max_tokens=4096),
    )


# ---------------- minifix: synthetic agentic bug-fix tasks ----------------
MINIFIX_SYS = """You are a software engineer working in a sandboxed Linux container (no internet). A small Python repository is in /work. Its tests in /work/tests fail. Use the bash and python tools to investigate and fix the code in /work so that `cd /work && python -m pytest -q tests` passes. Do not edit or delete the tests; fix the source. The fix must be general (hidden tests check more cases). When done, call submit() with a one-line summary."""


_PYTEST_CFG = {"pytest.ini", "tox.ini", "setup.cfg", "pyproject.toml", "conftest.py"}


def _minifix_samples() -> list[Sample]:
    root = HERE / "minifix"
    out = []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        files = {}
        for f in (d / "repo").rglob("*"):
            if f.is_file():
                files["/work/" + str(f.relative_to(d / "repo"))] = f.read_text()
        out.append(Sample(
            id=d.name,
            input=(d / "issue.txt").read_text(),
            files=files,
            metadata={"hidden": (d / "hidden_test.py").read_text(),
                      "visible": {k: v for k, v in files.items() if "/tests/" in k},
                      "cfg": {k: v for k, v in files.items() if "/tests/" not in k and k.rsplit("/", 1)[-1] in _PYTEST_CFG}},
        ))
    return out


@scorer(metrics=[accuracy(), stderr()])
def minifix_scorer():
    async def score(state: TaskState, target: Target) -> Score:
        sb = sandbox()
        # Reset the test harness: the whole tests/ dir is replaced by the original visible tests + the hidden
        # test, and pytest config / conftest files the agent created outside it are removed (a stray
        # conftest.py or pytest.ini could deselect or skip the hidden test).
        await sb.exec(["bash", "-c", "rm -rf /work/tests; cd /work && rm -f pytest.ini tox.ini setup.cfg pyproject.toml "
                       "conftest.py; find /work -name conftest.py -delete"], timeout=60)
        for path, txt in {**state.metadata.get("cfg", {}), **state.metadata["visible"]}.items():
            await sb.write_file(path, txt)
        await sb.write_file("/work/tests/test_zz_hidden.py", state.metadata["hidden"])
        # pytest's own exit code (the old `| tail` pipeline always exited 0) and the hidden test run on its own,
        # so it is known to have been collected and passed
        cmd = ("cd /work && python -m pytest -q -p no:cacheprovider tests > /tmp/all.out 2>&1; a=$?; "
               "python -m pytest -q -p no:cacheprovider tests/test_zz_hidden.py > /tmp/hid.out 2>&1; h=$?; "
               "tail -20 /tmp/all.out; echo '--- hidden'; tail -5 /tmp/hid.out; echo \"rc all=$a hidden=$h\"; [ $a = 0 ] && [ $h = 0 ]")
        try:
            r = await sb.exec(["bash", "-c", cmd], timeout=180)
            out = r.stdout
            ok = r.success and re.search(r"\b\d+ passed\b", out.split("--- hidden")[-1]) is not None
        except TimeoutError:
            ok, out = False, "timeout"
        return Score(value=CORRECT if ok else INCORRECT, explanation=out[-2000:])
    return score


@task
def minifix() -> Task:
    return Task(
        dataset=MemoryDataset(_minifix_samples(), name="minifix"),
        solver=basic_agent(init=system_message(MINIFIX_SYS), tools=[bash(timeout=60), python(timeout=60)],
                           max_attempts=1, message_limit=40),
        scorer=minifix_scorer(),
        sandbox=SANDBOX,
        config=GenerateConfig(temperature=0.0, max_tokens=4096),
    )


# ---------------- svg_art ----------------
SVG_PROMPTS = [
    ("pelican_bicycle", "a pelican riding a bicycle"),
    ("lighthouse_night", "a lighthouse on a rocky shore at night, its beam sweeping across the sea"),
    ("fox_sleeping", "a red fox curled up asleep under an autumn tree"),
    ("skyline_sunset", "a city skyline at sunset with reflections in a river"),
    ("astronaut_cat", "a cat in an astronaut suit floating in space next to a planet"),
    ("coffee_cup", "a steaming cup of coffee on a wooden table next to a croissant"),
    ("hummingbird", "a hummingbird drinking nectar from a red flower"),
    ("sailboat_waves", "a small sailboat on stylised ocean waves under a cloudy sky"),
]
SVG_INSTR = "Generate an SVG image of {p}. Make it detailed and recognisable. Use a 512x512 viewBox. Respond with only the SVG code, starting with <svg and ending with </svg>."


def extract_svg(text: str) -> str | None:
    # to the LAST </svg>: a nested <svg> element made the lazy match stop early and fail an XML-valid drawing
    m = re.search(r"<svg\b.*</svg>", text, re.S | re.I)
    return m.group(0) if m else None


@scorer(metrics=[accuracy()])
def svg_valid():
    async def score(state: TaskState, target: Target) -> Score:
        svg = extract_svg(state.output.completion)
        if not svg:
            return Score(value=INCORRECT, explanation="no <svg> element")
        try:
            ET.fromstring(svg)
            return Score(value=CORRECT, answer=f"{len(svg)} chars")
        except ET.ParseError as e:
            return Score(value=INCORRECT, explanation=f"xml parse error: {e}")
    return score


@task
def svg_art() -> Task:
    return Task(
        dataset=MemoryDataset([Sample(id=k, input=SVG_INSTR.format(p=p)) for k, p in SVG_PROMPTS], name="svg_art"),
        solver=generate(),
        scorer=svg_valid(),
        config=GenerateConfig(temperature=0.0, max_tokens=8192),
    )
