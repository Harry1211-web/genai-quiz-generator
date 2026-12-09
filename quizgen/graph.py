"""Quiz generation as a LangGraph workflow, built on the existing generator and verifier.

The plain pipeline (quizgen/pipeline.py) generates n questions per section, verifies them once, and
drops every question that fails. This workflow keeps the same generator (generate_for_section) and the
same checks (verify_one), and adds what the pipeline cannot do:

  START -> generate -> validate -> [critique] -> triage --revise--> revise -> validate (loop)
                                                     |--review--> human_review -> finalize -> END
                                                     '--done----> finalize -> END

- Every question has a SLOT. A slot always ends in exactly one terminal state: accepted, rejected (with a
  reason) or decided by a human. Nothing is dropped silently.
- Bounded retries: a failing slot is revised at most `max_attempts - 1` times, and never once the section
  has spent `section_budget_usd`. Hard failures (wrong answer, invented quote) are rejected or sent to a
  human; a soft failure (weak distractors) keeps the question with a warning.
- revise is a small tool-calling agent (its own graph): the model can search the document and test its
  quote with the same check the validator uses, then submits the fixed question through a tool whose
  arguments are validated by the Pydantic schema (structured output).
- human_review pauses the graph with interrupt(); the run resumes with Command(resume=decisions).
- Checkpointing: with an output folder, the state is saved after every node in SQLite. A crash (e.g. the
  local verifier is down) loses at most the node that was running, and the next run continues there.

Run:  python -m quizgen.graph lecture.pdf --strategy v2 --max-attempts 3 [--critic] [--hitl]
"""
from __future__ import annotations

import argparse
import json
import operator
import sqlite3
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal

from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    ToolMessage,
    convert_to_openai_messages,
)
from langchain_core.tools import tool
from langchain_core.utils.function_calling import convert_to_openai_tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import InjectedState, ToolNode
from langgraph.runtime import Runtime
from langgraph.types import Command, interrupt
from pydantic import ValidationError
from typing_extensions import TypedDict

from .dedupe import mark_duplicates
from .export import to_csv, to_gift, to_json
from .extract import Section, load_sections
from .generate import (
    STRATEGIES,
    GeneratedQuestion,
    gen_prompt_version,
    generate_for_section,
    load_prompt,
    sections_version,
)
from .llm import DEFAULT_ROLES, LLM, ToolsUnsupported, extract_json, generate_json, model_for_role
from .schema import MCQ, DistractorReview
from .verify import find_context, quote_in_source, verify_one

# Failures that make a question wrong. Anything else (weak distractors) only makes it weaker.
HARD_FAILURES = {"quote_not_found", "answer_mismatch", "unanswerable", "verify_format_error",
                 "generation_failed", "revision_failed"}
# Hard failures a human can settle: the generator and the verifier disagree about the answer.
REVIEWABLE = {"answer_mismatch", "unanswerable"}

FEEDBACK = {
    "quote_not_found": "`source_quote` was not found in the document: it must be copied exactly, one "
                       "sentence or bullet. Use search_document and check_quote.",
    "answer_mismatch": "A second model, reading only the document, chose a DIFFERENT option ({verifier}). "
                       "Either the marked answer is wrong or two options are defensible. Make exactly one "
                       "option clearly correct according to the document.",
    "unanswerable": "A second model could not pick a single option from the document ({verifier}). Make the "
                    "question answerable from the document with exactly one correct option.",
    "weak_distractors": "Distractors at positions {weak} are weak: {critic}. Rewrite ONLY those options so "
                        "they are wrong according to the document but plausible to a learner. Keep the "
                        "question, the correct option, its position and the quote.",
    "verify_format_error": "The question could not be checked. Rewrite it clearly.",
    "generation_failed": "No valid question was generated for this slot. Write a NEW question about a point "
                         "of the document.",
    "revision_failed": "The previous revision did not produce a valid question. Write a NEW question.",
}


SUBMIT = "submit_question"  # the tool the revise agent calls to hand in its answer


# ---------------------------------------------------------------- state
def merge_slots(old: dict[str, dict] | None, new: dict[str, dict] | None) -> dict[str, dict]:
    """Reducer for `slots`: a node returns only the slots it changed, and only the keys it changed."""
    out = {k: dict(v) for k, v in (old or {}).items()}
    for k, v in (new or {}).items():
        out[k] = {**out.get(k, {}), **v}
    return out


class QuizState(TypedDict, total=False):
    section: dict                                     # index, title, text, page_start, page_end
    slots: Annotated[dict[str, dict], merge_slots]    # one slot per requested question
    cost_usd: Annotated[float, operator.add]          # money spent on this section (all models)
    events: Annotated[list[dict], operator.add]       # trace of what each node did


@dataclass
class Deps:
    """Run-time dependencies, passed with invoke(..., context=Deps(...)). Not saved in checkpoints."""

    generator: LLM
    verifier: LLM | None = None
    critic: LLM | None = None
    n: int = 3
    strategy: str = "v2"
    max_attempts: int = 3           # per slot, the first generation included
    section_budget_usd: float = 0.05
    hitl: bool = False              # send disagreements to a human instead of rejecting them
    revise_with_tools: bool = True  # False: plain JSON revision, no function calling
    max_agent_steps: int = 6        # model calls per revision
    seed: int = 0


def new_slot(**kw) -> dict:
    slot = {"mcq": None, "status": "pending", "attempts": 1, "reasons": [], "warnings": [],
            "verifier_answer": None, "verifier_reason": "", "critic": None, "history": [],
            "revise_cost": 0.0, "tool_calls": 0, "revise_mode": "", "final_reason": "", "decided_by": "auto"}
    slot.update(kw)
    return slot


def _models(d: Deps) -> list[LLM]:
    seen: dict[int, LLM] = {}
    for m in (d.generator, d.verifier, d.critic):
        if m is not None:
            seen[id(m)] = m
    return list(seen.values())


def _spent(d: Deps) -> float:
    return sum(m.cost_usd() for m in _models(d))


def _section(state: QuizState) -> Section:
    s = state["section"]
    return Section(s["title"], s["text"], s["page_start"], s["page_end"])


def _question(slot: dict, sec: Section, d: Deps) -> GeneratedQuestion:
    return GeneratedQuestion(MCQ(**slot["mcq"]), sec.title, d.strategy, d.generator.name,
                             sec.page_start, sec.page_end)


# ---------------------------------------------------------------- nodes
def generate(state: QuizState, runtime: Runtime[Deps]) -> dict:
    """Structured output: the existing generator returns Pydantic-validated MCQs (self-repairing JSON)."""
    d, sec = runtime.context, _section(state)
    before = _spent(d)
    qs = generate_for_section(d.generator, sec, n=d.n, strategy=d.strategy,
                              seed=d.seed + state["section"]["index"])
    slots = {str(k): new_slot(mcq=q.mcq.model_dump()) for k, q in enumerate(qs[: d.n])}
    for k in range(len(slots), d.n):  # fewer questions than asked: the slot is repaired like any failure
        slots[str(k)] = new_slot(status="failed", reasons=["generation_failed"])
    return {"slots": slots, "cost_usd": _spent(d) - before,
            "events": [{"node": "generate", "questions": len(qs), "cost": _spent(d) - before}]}


class VerifierDown(RuntimeError):
    """The verifier could not be reached. Raised so the graph stops BEFORE saving this node: the next run
    resumes at validate from the last checkpoint instead of rejecting good questions."""


def validate(state: QuizState, runtime: Runtime[Deps]) -> dict:
    """The existing checks: quote found in the document, then the verifier answers without the key."""
    d, sec = runtime.context, _section(state)
    before = _spent(d)
    changed = {}
    for k, slot in state["slots"].items():
        if slot["status"] != "pending":
            continue
        q = _question(slot, sec, d)
        verify_one(q, sec, d.verifier)
        if "verify_error" in q.rejected:
            raise VerifierDown(q.verifier_reason)
        changed[k] = {"status": "failed" if q.rejected else "passed", "reasons": q.rejected,
                      "warnings": q.warnings, "verifier_answer": q.verifier_answer,
                      "verifier_reason": q.verifier_reason}
    return {"slots": changed, "cost_usd": _spent(d) - before,
            "events": [{"node": "validate", "checked": len(changed), "cost": _spent(d) - before,
                        "failed": sum(c["status"] == "failed" for c in changed.values())}]}


def critique(state: QuizState, runtime: Runtime[Deps]) -> dict:
    """Optional quality gate: a model reviews only the distractors of questions that passed validation."""
    d, sec = runtime.context, _section(state)
    before = _spent(d)
    changed = {}
    for k, slot in state["slots"].items():
        if slot["status"] != "passed":
            continue
        m = slot["mcq"]
        payload = {"question": m["question"], "options": m["options"]}
        prompt = load_prompt("critic.md").format(answer_index=m["answer_index"],
                                                 source=find_context(m["source_quote"], sec.text),
                                                 question_json=json.dumps(payload, ensure_ascii=False))
        review = generate_json(d.critic, [{"role": "user", "content": prompt}], DistractorReview,
                               temperature=0.0)
        if review is None:
            changed[k] = {"status": "accepted", "warnings": slot["warnings"] + ["critic_error"]}
            continue
        weak = sorted({i for i in review.weak if 0 <= i < 4 and i != m["answer_index"]})
        info = {"weak": weak, "reason": review.reason}
        changed[k] = ({"status": "failed", "reasons": ["weak_distractors"], "critic": info} if weak
                      else {"status": "accepted", "critic": info})
    return {"slots": changed, "cost_usd": _spent(d) - before,
            "events": [{"node": "critique", "checked": len(changed), "cost": _spent(d) - before,
                        "weak": sum(c["status"] == "failed" for c in changed.values())}]}


def triage(state: QuizState, runtime: Runtime[Deps]) -> dict:
    """Decide the next step of every failed slot. All the policy lives here; the router only reads it."""
    d = runtime.context
    budget_left = state.get("cost_usd", 0.0) < d.section_budget_usd
    changed = {}
    for k, slot in state["slots"].items():
        if slot["status"] == "passed":  # no critic in this graph
            changed[k] = {"status": "accepted"}
        elif slot["status"] == "failed":
            reasons = set(slot["reasons"])
            hard = bool(reasons & HARD_FAILURES)
            if slot["attempts"] < d.max_attempts and budget_left:
                changed[k] = {"status": "revise"}
            elif not hard:  # weak distractors only: the question is correct, keep it with a warning
                changed[k] = {"status": "accepted", "warnings": slot["warnings"] + ["weak_distractors_kept"]}
            elif d.hitl and reasons <= REVIEWABLE:
                changed[k] = {"status": "review"}
            else:
                why = ";".join(slot["reasons"]) + ("" if budget_left else ";budget_exhausted")
                changed[k] = {"status": "rejected", "final_reason": why}
    statuses = [merge_slots(state["slots"], changed)[k]["status"] for k in state["slots"]]
    return {"slots": changed, "events": [{"node": "triage", **{s: statuses.count(s) for s in set(statuses)}}]}


def route_after_triage(state: QuizState) -> Literal["revise", "human_review", "finalize"]:
    """Conditional edge: a pure function of the state (no side effects, no model calls)."""
    statuses = {s["status"] for s in state["slots"].values()}
    if "revise" in statuses:
        return "revise"
    if "review" in statuses:
        return "human_review"
    return "finalize"


def revise(state: QuizState, runtime: Runtime[Deps]) -> dict:
    """Fix every slot marked 'revise'. Each fix counts as one attempt, so the loop always ends."""
    d, sec = runtime.context, _section(state)
    node_before = _spent(d)
    changed = {}
    for k, slot in state["slots"].items():
        if slot["status"] != "revise":
            continue
        before = _spent(d)
        feedback = "\n".join("- " + FEEDBACK[r].format(
            verifier=_verifier_text(slot), weak=(slot.get("critic") or {}).get("weak"),
            critic=(slot.get("critic") or {}).get("reason", "")) for r in slot["reasons"] if r in FEEDBACK)
        others = [o["mcq"]["question"] for j, o in state["slots"].items() if j != k and o.get("mcq")]
        if others:  # a fix must not duplicate a sibling question
            feedback += "\n- Do not repeat these questions of the same section: " + " | ".join(others)
        fixed, mode, calls = None, "tools" if d.revise_with_tools else "json", 0
        if d.revise_with_tools:
            try:
                fixed, calls = run_revise_agent(d, sec, slot, feedback)
            except ToolsUnsupported as e:
                print(f"[graph] {e} -> revising without tools", file=sys.stderr)
                d.revise_with_tools, mode = False, "json"
        if mode == "json":
            fixed = revise_json(d, sec, slot, feedback)
        history = slot["history"] + [{"attempt": slot["attempts"], "mcq": slot["mcq"],
                                      "reasons": slot["reasons"], "verifier_reason": slot["verifier_reason"],
                                      "critic": slot["critic"]}]
        spent = _spent(d) - before
        common = {"attempts": slot["attempts"] + 1, "history": history, "revise_mode": mode,
                  "revise_cost": slot["revise_cost"] + spent, "tool_calls": slot["tool_calls"] + calls}
        if fixed is None:
            changed[k] = {**common, "status": "failed", "reasons": ["revision_failed"]}
        else:
            changed[k] = {**common, "status": "pending", "mcq": fixed, "reasons": [], "critic": None}
    return {"slots": changed, "cost_usd": _spent(d) - node_before,
            "events": [{"node": "revise", "slots": sorted(changed), "cost": _spent(d) - node_before}]}


def _verifier_text(slot: dict) -> str:
    a = slot.get("verifier_answer")
    pick = "no option" if a in (None, -1) else f"option {a}"
    return f"it picked {pick}: {slot.get('verifier_reason') or 'no reason given'}"


HOW_TOOLS = (f"Use the tools below if they help, then call `{SUBMIT}` with the corrected question. "
             "Do not answer in plain text.\n"
             "- `search_document(query)`: the sentences of the document that contain the words of "
             "`query`; use it to find the exact sentence that supports the answer.\n"
             "- `check_quote(quote)`: whether `quote` passes the automatic quote check. Call it before "
             "submitting if you changed `source_quote`.")
HOW_JSON = "Return ONLY the corrected question as JSON matching this schema:\n{schema}"


def _revise_prompt(sec: Section, slot: dict, feedback: str, tools: bool) -> str:
    level = (slot["mcq"] or {}).get("level", "understand")
    how = HOW_TOOLS if tools else HOW_JSON.format(schema=json.dumps(MCQ.model_json_schema()))
    return load_prompt("revise.md").format(feedback=feedback, level=level, title=sec.title, text=sec.text,
                                           how_to_answer=how,
                                           question_json=json.dumps(slot["mcq"], ensure_ascii=False))


def revise_json(d: Deps, sec: Section, slot: dict, feedback: str) -> dict | None:
    """Fallback without function calling: ask for the corrected question as JSON."""
    prompt = _revise_prompt(sec, slot, feedback, tools=False)
    q = generate_json(d.generator, [{"role": "system", "content": load_prompt("system.md")},
                                    {"role": "user", "content": prompt}], MCQ, temperature=0.3)
    return q.model_dump() if q else None


# ---------------------------------------------------------------- revise agent (tool calling)
class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    document: str
    steps: int
    max_steps: int
    submitted: dict | None


@tool
def search_document(query: str, state: Annotated[dict, InjectedState]) -> str:
    """Return up to 5 sentences or bullets of the document that contain the most words of `query`."""
    words = {w.lower() for w in query.split() if len(w) > 2}
    lines = [ln.strip() for ln in state["document"].split("\n") if ln.strip()]
    scored = sorted(((sum(w in ln.lower() for w in words), ln) for ln in lines), key=lambda x: -x[0])
    hits = [ln for score, ln in scored[:5] if score > 0]
    return "\n".join(hits) or "No sentence of the document contains these words."


@tool
def check_quote(quote: str, state: Annotated[dict, InjectedState]) -> str:
    """Say whether `quote` passes the automatic check (found in the document, exactly enough)."""
    ok = quote_in_source(quote, state["document"])
    return "FOUND: this quote passes the check." if ok else \
        "NOT FOUND: this quote fails the check. Copy a sentence exactly (use search_document)."


_schema = MCQ.model_json_schema()
_schema["properties"].pop("source_page", None)
TOOLS = [search_document, check_quote]
TOOL_SPECS = [convert_to_openai_tool(t) for t in TOOLS] + [{
    "type": "function",
    "function": {"name": SUBMIT, "description": "Submit the corrected multiple-choice question. "
                 "Its arguments are validated; on an error you get the message and can submit again.",
                 "parameters": {k: _schema[k] for k in ("type", "properties", "required") if k in _schema}
                 | {"$defs": _schema.get("$defs", {})}}}]


def agent(state: AgentState, runtime: Runtime[Deps]) -> dict:
    reply = runtime.context.generator.chat_tools(convert_to_openai_messages(state["messages"]), TOOL_SPECS)
    msg = AIMessage(content=reply.content,
                    tool_calls=[{"name": c["name"], "args": c["args"], "id": c["id"], "type": "tool_call"}
                                for c in reply.tool_calls])
    return {"messages": [msg], "steps": state["steps"] + 1}


def route_agent(state: AgentState) -> Literal["tools", "submit", "nudge", "__end__"]:
    last = state["messages"][-1]
    names = [c["name"] for c in getattr(last, "tool_calls", [])]
    if SUBMIT in names:
        return "submit"
    if state["steps"] >= state["max_steps"]:
        return END
    return "tools" if names else "nudge"


def submit(state: AgentState) -> dict:
    """Structured output through a tool: validate the arguments with Pydantic; send errors back."""
    last = state["messages"][-1]
    out, done = [], None
    for c in last.tool_calls:
        if c["name"] != SUBMIT:
            out.append(ToolMessage("Ignored: submit_question was called in the same turn.",
                                   tool_call_id=c["id"]))
            continue
        try:
            done = MCQ.model_validate(c["args"]).model_dump()
            out.append(ToolMessage("Accepted.", tool_call_id=c["id"]))
        except ValidationError as e:
            out.append(ToolMessage(f"Invalid question: {str(e)[:800]}\nFix it and call {SUBMIT} again.",
                                   tool_call_id=c["id"]))
    return {"messages": out, "submitted": done}


def nudge(state: AgentState) -> dict:
    """The model answered in text. Accept JSON in the text; otherwise remind it to use the tool."""
    try:
        text = extract_json(str(state["messages"][-1].content))
        return {"submitted": MCQ.model_validate_json(text).model_dump()}
    except (ValidationError, ValueError):
        msg = f"Do not answer in text. Call {SUBMIT} with the corrected question."
        return {"messages": [HumanMessage(msg)]}


def route_after_step(state: AgentState) -> Literal["agent", "__end__"]:
    return END if state.get("submitted") or state["steps"] >= state["max_steps"] else "agent"


def build_revise_agent():
    g = StateGraph(AgentState, context_schema=Deps)
    g.add_node("agent", agent)
    g.add_node("tools", ToolNode(TOOLS))  # runs search_document / check_quote, injects the agent state
    g.add_node("submit", submit)
    g.add_node("nudge", nudge)
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", route_agent, ["tools", "submit", "nudge", END])
    g.add_edge("tools", "agent")
    g.add_conditional_edges("submit", route_after_step, ["agent", END])
    g.add_conditional_edges("nudge", route_after_step, ["agent", END])
    return g.compile(checkpointer=False)  # runs inside one node of the parent graph: no own checkpoints


REVISE_AGENT = build_revise_agent()


def run_revise_agent(d: Deps, sec: Section, slot: dict, feedback: str) -> tuple[dict | None, int]:
    """Returns (fixed question or None, number of tool calls the model made)."""
    start = {"messages": [{"role": "system", "content": load_prompt("system.md")},
                          {"role": "user", "content": _revise_prompt(sec, slot, feedback, tools=True)}],
             "document": sec.text, "steps": 0, "max_steps": d.max_agent_steps, "submitted": None}
    out = REVISE_AGENT.invoke(start, context=d, config={"recursion_limit": 4 * d.max_agent_steps + 5})
    calls = sum(len(getattr(m, "tool_calls", []) or []) for m in out["messages"] if isinstance(m, AIMessage))
    return out.get("submitted"), calls


# ---------------------------------------------------------------- human in the loop, end
def human_review(state: QuizState) -> dict:
    """Pause the graph. The caller shows the items to a person and resumes with
    Command(resume={slot_id: "accept" | "reject"}). The question is never changed here."""
    items = {k: {"mcq": s["mcq"], "reasons": s["reasons"], "verifier_answer": s["verifier_answer"],
                 "verifier_reason": s["verifier_reason"]}
             for k, s in state["slots"].items() if s["status"] == "review"}
    decisions = interrupt({"section": state["section"]["title"], "items": items})
    changed = {}
    for k in items:
        ok = str(decisions.get(k, "reject")).lower().startswith("a")
        changed[k] = {"status": "accepted" if ok else "rejected", "decided_by": "human",
                      "final_reason": "" if ok else "rejected_by_human;" + ";".join(items[k]["reasons"])}
    return {"slots": changed, "events": [{"node": "human_review", "items": len(items)}]}


def finalize(state: QuizState) -> dict:
    statuses = [s["status"] for s in state["slots"].values()]
    return {"events": [{"node": "finalize", "accepted": statuses.count("accepted"),
                        "rejected": statuses.count("rejected")}]}


def build_graph(critic: bool = False, checkpointer=None):
    g = StateGraph(QuizState, context_schema=Deps)
    g.add_node("generate", generate)
    g.add_node("validate", validate)
    g.add_node("triage", triage)
    g.add_node("revise", revise)
    g.add_node("human_review", human_review)
    g.add_node("finalize", finalize)
    g.add_edge(START, "generate")
    g.add_edge("generate", "validate")
    if critic:
        g.add_node("critique", critique)
        g.add_edge("validate", "critique")
        g.add_edge("critique", "triage")
    else:
        g.add_edge("validate", "triage")
    g.add_conditional_edges("triage", route_after_triage, ["revise", "human_review", "finalize"])
    g.add_edge("revise", "validate")
    g.add_edge("human_review", "finalize")
    g.add_edge("finalize", END)
    return g.compile(checkpointer=checkpointer if checkpointer is not None else InMemorySaver())


# ---------------------------------------------------------------- running a document
def open_checkpointer(path: Path):
    from langgraph.checkpoint.sqlite import SqliteSaver

    path.parent.mkdir(parents=True, exist_ok=True)
    return SqliteSaver(sqlite3.connect(str(path), check_same_thread=False))


def run_document(sections: list[Section], deps: Deps, doc_id: str, checkpointer=None,
                 decide: Callable[[dict], dict] | None = None,
                 log: Callable[[str], None] = lambda m: None,
                 section_log: list[dict] | None = None) -> list[dict]:
    """Run the graph once per section (one thread per section) and return one record per slot.
    decide(payload) -> {slot_id: "accept" | "reject"} answers human reviews; without it they are rejected.
    A section already finished in the checkpointer is read back without any model call.
    section_log: if given, receives one entry per section with its cost by node (for experiments)."""
    app = build_graph(critic=deps.critic is not None, checkpointer=checkpointer)
    records = []
    for i, sec in enumerate(sections):
        cfg = {"configurable": {"thread_id": f"{doc_id}:{i}"}, "recursion_limit": 25 + 6 * deps.max_attempts}
        snap = app.get_state(cfg)
        if snap.values and not snap.next:
            log(f"[graph {i + 1}/{len(sections)}] {sec.title[:50]!r}: already finished (checkpoint)")
            values = snap.values
        else:
            start = None if snap.next else {
                "section": {"index": i, "title": sec.title, "text": sec.text, "page_start": sec.page_start,
                            "page_end": sec.page_end}, "slots": {}, "cost_usd": 0.0, "events": []}
            if snap.next:
                log(f"[graph {i + 1}/{len(sections)}] resuming at {snap.next}")
            values = app.invoke(start, cfg, context=deps)
            while values.get("__interrupt__"):
                payload = values["__interrupt__"][0].value
                answers = decide(payload) if decide else {k: "reject" for k in payload["items"]}
                values = app.invoke(Command(resume=answers), cfg, context=deps)
            st = [s["status"] for s in values["slots"].values()]
            log(f"[graph {i + 1}/{len(sections)}] {sec.title[:50]!r}: {st.count('accepted')} accepted, "
                f"{st.count('rejected')} rejected, ${values.get('cost_usd', 0):.4f}")
        if section_log is not None:
            by_node: dict[str, float] = {}
            for e in values.get("events", []):
                by_node[e["node"]] = by_node.get(e["node"], 0.0) + e.get("cost", 0.0)
            section_log.append({"index": i, "title": sec.title, "cost_usd": values.get("cost_usd", 0.0),
                                "cost_by_node": by_node, "events": values.get("events", [])})
        for k, s in sorted(values["slots"].items(), key=lambda kv: int(kv[0])):
            records.append(slot_record(sec, i, k, s, deps))
    return records


def slot_record(sec: Section, i: int, k: str, s: dict, d: Deps) -> dict:
    first = s["history"][0] if s["history"] else None
    if first is None:
        first_verdict = "pass" if s["status"] == "accepted" else "fail"
    elif set(first["reasons"]) <= {"weak_distractors"}:
        first_verdict = "pass"  # the plain pipeline would have accepted it
    else:
        first_verdict = "fail"
    return {"qid": f"{i}-{k}", "section_index": i, "section": sec.title, "page_start": sec.page_start,
            "page_end": sec.page_end, "strategy": d.strategy, "model": d.generator.name,
            "first_attempt": first_verdict, **{k2: v for k2, v in s.items()}}


def finish(records: list[dict], sections: list[Section], d: Deps, use_st: bool = True) -> list[dict]:
    """Mark near-duplicates among accepted questions (same rule as the pipeline)."""
    by_title = {s.title: s for s in sections}
    acc = [r for r in records if r["status"] == "accepted" and r["mcq"]]
    qs = [GeneratedQuestion(MCQ(**r["mcq"]), r["section"], d.strategy, d.generator.name,
                            by_title[r["section"]].page_start, by_title[r["section"]].page_end, qid=r["qid"])
          for r in acc]
    mark_duplicates(qs, use_st=use_st)
    for r, q in zip(acc, qs, strict=True):
        if "duplicate" in q.rejected:
            r.update(status="rejected", final_reason="duplicate")
    return records


def summarize(records: list[dict], d: Deps, cost: float) -> dict[str, Any]:
    n = len(records)
    acc = [r for r in records if r["status"] == "accepted"]
    st = {"slots": n, "accepted": len(acc), "rejected": n - len(acc),
          "accepted_first_attempt": sum(r["first_attempt"] == "pass" for r in records),
          "recovered_by_revision": sum(r["first_attempt"] == "fail" and r["status"] == "accepted"
                                       for r in records),
          "revised_slots": sum(bool(r["history"]) for r in records),
          "max_attempts_used": max((r["attempts"] for r in records), default=0),
          "decided_by_human": sum(r["decided_by"] == "human" for r in records),
          "weak_distractors_kept": sum("weak_distractors_kept" in r["warnings"] for r in records),
          "tool_calls": sum(r["tool_calls"] for r in records),
          "revise_cost_usd": round(sum(r["revise_cost"] for r in records), 5),
          "cost_usd_this_run": round(cost, 5), "strategy": d.strategy, "max_attempts": d.max_attempts,
          "critic": d.critic.name if d.critic else None, "hitl": d.hitl}
    reasons: dict[str, int] = {}
    for r in records:
        if r["status"] == "rejected":
            for x in r["final_reason"].split(";"):
                if x:
                    reasons[x] = reasons.get(x, 0) + 1
    st["rejected_reasons"] = reasons
    return st


def ask_in_terminal(payload: dict) -> dict:
    """Human-in-the-loop in the terminal: show each disputed question and read a decision."""
    print(f"\n=== Review needed: {payload['section']}", file=sys.stderr)
    answers = {}
    for k, it in payload["items"].items():
        m = it["mcq"]
        print(f"\n[{k}] {m['question']}", file=sys.stderr)
        for j, o in enumerate(m["options"]):
            mark = "*" if j == m["answer_index"] else " "
            print(f"   {mark} {'ABCD'[j]}. {o}", file=sys.stderr)
        print(f"   quote: {m['source_quote']}\n   failed: {', '.join(it['reasons'])} - verifier picked "
              f"{it['verifier_answer']}: {it['verifier_reason']}", file=sys.stderr)
        answers[k] = input("   accept the marked answer? [a]ccept / [r]eject: ").strip() or "r"
    return answers


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate review questions with the LangGraph workflow")
    ap.add_argument("file")
    ap.add_argument("--strategy", choices=STRATEGIES, default="v2")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--max-sections", type=int)
    ap.add_argument("--max-attempts", type=int, default=3, help="attempts per question, the first included")
    ap.add_argument("--section-budget", type=float, default=0.05,
                    help="USD per section before revisions stop")
    ap.add_argument("--critic", nargs="?", const=DEFAULT_ROLES["judge"], default=None, metavar="MODEL",
                    help="review distractors with model n (default: the judge model)")
    ap.add_argument("--hitl", action="store_true",
                    help="ask in the terminal about generator/verifier disagreements")
    ap.add_argument("--no-tools", action="store_true", help="revise with plain JSON instead of tool calling")
    ap.add_argument("--generator", default=DEFAULT_ROLES["generator"])
    ap.add_argument("--verifier", default=DEFAULT_ROLES["verifier"])
    ap.add_argument("--out", default="reports/graph_output")
    ap.add_argument("--draw", action="store_true", help="print the graph as Mermaid and exit")
    a = ap.parse_args()

    if a.draw:
        print(build_graph(critic=True).get_graph().draw_mermaid())
        return
    gen = model_for_role("generator", a.generator)
    deps = Deps(generator=gen, verifier=model_for_role("verifier", a.verifier),
                critic=(gen if str(a.critic) == str(a.generator) else model_for_role("judge", a.critic))
                if a.critic is not None else None,
                n=a.n, strategy=a.strategy, max_attempts=a.max_attempts, section_budget_usd=a.section_budget,
                hitl=a.hitl, revise_with_tools=not a.no_tools)
    sections = load_sections(a.file)
    sections = sections[: a.max_sections] if a.max_sections else sections
    out = Path(a.out)
    run_id = "|".join([Path(a.file).name, a.strategy, str(a.n), str(a.max_attempts), str(a.critic),
                       gen_prompt_version(a.strategy), sections_version(sections)])
    records = run_document(sections, deps, run_id, open_checkpointer(out / "checkpoints.sqlite"),
                           decide=ask_in_terminal if a.hitl else None,
                           log=lambda m: print(m, file=sys.stderr))
    records = finish(records, sections, deps)
    stats = summarize(records, deps, _spent(deps))
    good = [MCQ(**r["mcq"]) for r in records if r["status"] == "accepted"]
    (out / "slots.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
                                     encoding="utf-8")
    (out / "quiz.json").write_text(to_json(good), encoding="utf-8")
    (out / "quiz.csv").write_text(to_csv(good), encoding="utf-8-sig")
    (out / "quiz.gift.txt").write_text(to_gift(good), encoding="utf-8")
    (out / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
