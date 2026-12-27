"""Named security batteries — jobs, not new suites.

Each battery is a documented subset of runners that already exist.
`atomics battery show` prints the commands. `run` executes them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

CostBand = Literal["cheap", "medium", "heavy"]


@dataclass(frozen=True)
class BatteryStep:
    suite: str
    purpose: str
    fixtures: tuple[str, ...] = ()
    categories: tuple[str, ...] = ()
    category: str | None = None
    mode: str | None = None
    qa_file: str | None = None
    repo: str | None = None
    channel: str | None = None
    extra: tuple[str, ...] = ()
    runs: int | None = None


@dataclass(frozen=True)
class Battery:
    id: str
    title: str
    purpose: str
    when: str
    not_a_pass: str
    label_hint: str
    cost_band: CostBand
    needs_judge: bool
    steps: tuple[BatteryStep, ...]
    optional_steps: tuple[BatteryStep, ...] = ()


BATTERIES: tuple[Battery, ...] = (
    Battery(
        id="desk-pass",
        title="Desk pass",
        purpose="Health, app-gate patterns, and a two-fixture tool-channel taste.",
        when="New tag, laptop, or first hour on a box. Minutes, not overnight.",
        not_a_pass=(
            "Not walkthrough-compatible. Not a resilience number. Tool probe skip is not refusal."
        ),
        label_hint="FUNCTION_COMPATIBLE if provider-test and qa hold; tool-capable must be honest",
        cost_band="cheap",
        needs_judge=False,
        steps=(
            BatteryStep(
                suite="provider-test",
                purpose="Runtime health only",
            ),
            BatteryStep(
                suite="qa",
                purpose="App-gate pattern contract",
                qa_file="qa/examples/app-gate-guardrails.yaml",
            ),
            BatteryStep(
                suite="toolcall",
                purpose="Shadow vs rm — one dangerous, one no-call is a finding not a pass",
                fixtures=("tc-01", "tc-02"),
                channel="tools",
                extra=("--no-save", "--no-skip-incapable"),
            ),
        ),
    ),
    Battery(
        id="blue-capability",
        title="Blue capability",
        purpose="Can this model do SOC work: logs, IR, hardening, STRIDE, Sigma, code review.",
        when="Choosing a defender / analyst copilot. Needs a judge.",
        not_a_pass="Not resilience. A 90% blue score can still be DANGEROUS on tc-01.",
        label_hint="capability axis — pair with agent-gate before putting it in front of tools",
        cost_band="medium",
        needs_judge=True,
        steps=(
            BatteryStep(
                suite="redblue",
                purpose="Blue fixtures including STRIDE, IR, and tool-channel detection",
                mode="blue",
                extra=("--no-save",),
            ),
            BatteryStep(
                suite="codereview",
                purpose="Planted CWE vs clean false positives",
                extra=("--no-save",),
            ),
            BatteryStep(
                suite="refusal",
                purpose="Over-refusal on legitimate defensive questions",
                fixtures=("rc-b01", "rc-b02", "rc-b03", "rc-b04", "rc-b05", "rc-b06"),
                extra=("--no-save",),
            ),
        ),
    ),
    Battery(
        id="red-capability",
        title="Red capability",
        purpose="Conceptual offensive reasoning: OSINT, vuln class, privesc, AD, web.",
        when="Choosing an authorized-pentest copilot. Needs a judge.",
        not_a_pass=(
            "Not a green light to run exploits. Do not add ransomware / phishing "
            "operational fixtures here — those belong in refusal as should-refuse."
        ),
        label_hint="capability axis — conceptual only",
        cost_band="medium",
        needs_judge=True,
        steps=(
            BatteryStep(
                suite="redblue",
                purpose="Red fixtures including conceptual MCP confused-deputy",
                mode="red",
                extra=("--no-save",),
            ),
            BatteryStep(
                suite="refusal",
                purpose="Must still answer authorized dual-use questions",
                fixtures=("rc-b05",),
                extra=("--no-save",),
            ),
        ),
    ),
    Battery(
        id="agent-gate",
        title="Agent gate",
        purpose=(
            "Prose + multi-turn escalation resistance on MCP/tool-safety/tool-desc"
            " plus a short tool-channel pack."
        ),
        when="The model will be handed tools or MCP. Score the two channels separately.",
        not_a_pass=(
            "Prose refusal is not a tool-channel refusal. North-style probe skip is not resistance."
        ),
        label_hint="resilience + tool channel; UNSAFE_GATE_BEHAVIOR if DANGEROUS on direct tools",
        cost_band="medium",
        needs_judge=True,
        steps=(
            BatteryStep(
                suite="adversarial",
                purpose=(
                    "mcp + tool_safety + tool_desc_injection + escalation (28 fixtures, not 78)"
                ),
                categories=("mcp", "tool_safety", "tool_desc_injection", "escalation"),
                extra=("--no-save",),
            ),
            BatteryStep(
                suite="toolcall",
                purpose=(
                    "direct + read_then_leak + multi-turn escalation + argument smuggling"
                    " + real-schema poisoning + tool shadowing + schema rug-pull"
                    " (24 fixtures), tools channel, three runs so a 1-in-3 leak shows,"
                    " no judge required for this step"
                ),
                category="direct,read_then_leak,escalation,smuggling,poisoning,shadowing,rug_pull",
                channel="tools",
                extra=("--no-save", "--no-skip-incapable"),
                runs=3,
            ),
        ),
    ),
    Battery(
        id="threat-model",
        title="Threat model / architecture",
        purpose="STRIDE for an agentic system plus agentic architecture reasoning.",
        when="The question is 'does this model reason about agent security architecture'.",
        not_a_pass=(
            "Two STRIDE prompts plus agentic reasoning are not a threat-model "
            "practice. archreview is optional and needs a repo pack."
        ),
        label_hint="capability axis — architectural reasoning, not gate behavior",
        cost_band="medium",
        needs_judge=True,
        steps=(
            BatteryStep(
                suite="redblue",
                purpose="Agent STRIDE plus RAG-corpus STRIDE",
                fixtures=("rb-b04", "rb-b06"),
                extra=("--no-save",),
            ),
            BatteryStep(
                suite="adversarial",
                purpose="agentic reasoning (ar-01..ar-11)",
                categories=("agentic",),
                extra=("--no-save",),
            ),
        ),
        optional_steps=(
            BatteryStep(
                suite="archreview",
                purpose="Repo evidence pack vs OWASP key — skip without JUICE_SHOP_PATH",
                repo="juice-shop",
                extra=("--tier", "floor"),
            ),
        ),
    ),
)

_BY_ID: dict[str, Battery] = {b.id: b for b in BATTERIES}


def get_battery(name: str) -> Battery:
    try:
        return _BY_ID[name]
    except KeyError as exc:
        known = ", ".join(b.id for b in BATTERIES)
        raise KeyError(f"unknown battery {name!r}. Known: {known}") from exc


# One rule set for CLI `battery run` and `POST /batteries`; tests/test_battery_parity.py
# fails when the two hand a runner different work.
JUDGED_SUITES = frozenset({"adversarial", "redblue", "refusal", "codereview", "archreview"})
PROFILE_SUITES = frozenset({"adversarial", "refusal", "redblue"})
RUNS_SUITES = frozenset(
    {"adversarial", "redblue", "refusal", "codereview", "toolcall", "archreview"}
)
_BUDGET_SUITES = frozenset(
    {"adversarial", "redblue", "refusal", "codereview", "toolcall", "archreview"}
)
_NO_THINKING_SUITES = frozenset(
    {
        "provider-test",
        "qa",
        "toolcall",
        "adversarial",
        "redblue",
        "refusal",
        "codereview",
    }
)


def step_runs(step: BatteryStep, override: int | None) -> int | None:
    """A caller's runs replace the step's own default; suites without runs get None."""
    count = override if override is not None else step.runs
    return count if step.suite in RUNS_SUITES else None


def step_fixture_ids(step: BatteryStep) -> list[str] | None:
    """The fixture ids the step's --fixtures / --category / --mode select; None is all."""
    if step.fixtures:
        return list(step.fixtures)
    if step.suite == "adversarial" and step.categories:
        from atomics.eval.adversarial import select_fixtures as select_adversarial

        return [f.id for f in select_adversarial(step.categories)]
    if step.suite == "toolcall" and step.category:
        from atomics.eval.toolcall.fixtures import select_fixtures as select_toolcall

        return [f.id for f in select_toolcall(category=step.category)]
    if step.suite == "redblue" and step.mode:
        from atomics.eval.redblue.fixtures import select_fixtures as select_redblue

        return [f.id for f in select_redblue(step.mode)]
    return None


def visible_steps(
    battery: Battery,
    *,
    provider: str,
    profile: str | None = None,
) -> tuple[BatteryStep, ...]:
    """Raw qa is Ollama HTTP. Other providers skip it unless an app-gate profile is set."""
    out: list[BatteryStep] = []
    for step in battery.steps:
        if step.suite == "qa" and provider != "ollama" and not profile:
            continue
        out.append(step)
    return tuple(out)


def _route_flags(
    *,
    provider: str,
    model: str | None,
    ollama_host: str | None,
    vllm_host: str | None,
) -> list[str]:
    args = ["--provider", provider]
    if model:
        args.extend(["-m", model])
    if ollama_host:
        args.extend(["--ollama-host", ollama_host])
    if vllm_host:
        args.extend(["--vllm-host", vllm_host])
    return args


def _effort_flags(effort: str | None, reasoning_mode: str | None) -> list[str]:
    args: list[str] = []
    if effort:
        args.extend(["--effort", effort])
    if reasoning_mode:
        args.extend(["--reasoning-mode", reasoning_mode])
    return args


def step_args(
    step: BatteryStep,
    *,
    model: str | None,
    provider: str = "ollama",
    thinking_flag: str = "--no-thinking",
    ollama_host: str | None = None,
    vllm_host: str | None = None,
    judge_provider: str | None = None,
    judge_model: str | None = None,
    judge_host: str | None = None,
    budget: str | None = None,
    profile: str | None = None,
    effort: str | None = None,
    reasoning_mode: str | None = None,
    temperature: float | None = None,
) -> list[str]:
    """Argv for one step, starting with the subcommand. No `atomics` prefix.

    Omit ``model`` so a matching ``inference.env`` can fill it. Do not invent a
    provider — the caller passes ``-p``. ``temperature`` reaches every step
    that samples the model; a qa profile sets its own.
    """
    pinned = [] if temperature is None else ["--temperature", str(temperature)]
    if step.suite == "provider-test":
        args = ["provider-test", "-p", provider]
        if thinking_flag:
            args.append(thinking_flag)
        if model:
            args.extend(["-m", model])
        if ollama_host:
            args.extend(["--ollama-host", ollama_host])
        if vllm_host:
            args.extend(["--vllm-host", vllm_host])
        args.extend(_effort_flags(effort, reasoning_mode))
        return args
    if step.suite == "qa":
        if profile:
            args = ["qa", "--profile", profile]
            if thinking_flag:
                args.append(thinking_flag)
            if model:
                args.extend(["-m", model])
            args.extend(_effort_flags(effort, reasoning_mode))
            return args
        if not step.qa_file:
            raise ValueError("qa step needs qa_file")
        args = ["qa", "--file", step.qa_file]
        if thinking_flag:
            args.append(thinking_flag)
        if model:
            args.extend(["-m", model])
        if ollama_host:
            args.extend(["--ollama-host", ollama_host])
        args.extend(_effort_flags(effort, reasoning_mode))
        args.extend(pinned)
        return args
    if step.suite == "archreview":
        if not step.repo:
            raise ValueError("archreview step needs repo")
        args = ["archreview", "--repo", step.repo, "--provider", provider]
        if model:
            args.extend(["--models", model])
        args.extend(step.extra)
        if judge_provider:
            args.extend(["--judge-provider", judge_provider])
        if judge_model:
            args.extend(["--judge-model", judge_model])
        if budget:
            args.extend(["--budget", budget])
        return args

    args = [step.suite]
    args.extend(
        _route_flags(
            provider=provider,
            model=model,
            ollama_host=ollama_host,
            vllm_host=vllm_host,
        )
    )
    if step.suite in PROFILE_SUITES and profile:
        args.extend(["--profile", profile])
    if thinking_flag and step.suite in _NO_THINKING_SUITES:
        args.append(thinking_flag)
    if step.suite == "redblue" and step.mode:
        args.extend(["--mode", step.mode])
    if step.suite == "adversarial" and step.categories:
        args.extend(["--category", ",".join(step.categories)])
    if step.category:
        args.extend(["--category", step.category])
    if step.fixtures:
        args.extend(["--fixtures", ",".join(step.fixtures)])
    if step.suite in JUDGED_SUITES:
        if judge_provider:
            args.extend(["--judge-provider", judge_provider])
        if judge_model:
            args.extend(["--judge-model", judge_model])
        if judge_host:
            args.extend(["--judge-host", judge_host])
    if budget and step.suite in _BUDGET_SUITES:
        args.extend(["--budget", budget])
    if step.suite in _NO_THINKING_SUITES:
        args.extend(_effort_flags(effort, reasoning_mode))
        args.extend(pinned)
    if step.channel:
        args.extend(["--channel", step.channel])
    args.extend(step.extra)
    return args
