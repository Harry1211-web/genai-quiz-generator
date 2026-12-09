"""The LangGraph workflow: bounded retries, explicit rejection, budget, tool loop, human review, resume.
Scripted fake models make every path deterministic; no network and no API key."""
import json
import re

import httpx
import pytest

from quizgen.extract import load_sections
from quizgen.graph import (
    Deps,
    VerifierDown,
    build_graph,
    finish,
    open_checkpointer,
    route_after_triage,
    run_document,
    run_revise_agent,
    summarize,
)
from quizgen.llm import FakeLLM, ToolReply, ToolsUnsupported

SAMPLE = "data/samples/transport_layer_tcp_udp.md"


@pytest.fixture(scope="module")
def section():
    return load_sections(SAMPLE)[:1]


class Verifier(FakeLLM):
    """Answers like FakeLLM, but disagrees with the marked answer on the first `disagree` calls
    (disagree=-1: always). Disagreeing = saying no option is supported (unanswerable)."""

    def __init__(self, disagree=0):
        super().__init__(name="verifier")
        self.disagree = disagree

    def chat(self, messages, temperature=0.2, json_mode=True):
        out = json.loads(super().chat(messages, temperature, json_mode))
        if self.disagree == -1 or self.usage.calls <= self.disagree:
            out["answer_index"] = -1
        return json.dumps(out)


class PricedGenerator(FakeLLM):
    """A fake generator that costs $0.01 per call."""

    def cost_usd(self):
        return 0.01 * self.usage.calls


class Critic(FakeLLM):
    def chat(self, messages, temperature=0.2, json_mode=True):
        self.usage.calls += 1
        return json.dumps({"weak": [1, 2], "reason": "too easy"})


def statuses(records):
    return [r["status"] for r in records]


def test_rejects_after_bounded_attempts(section):
    gen = FakeLLM()
    d = Deps(generator=gen, verifier=Verifier(disagree=-1), n=3, max_attempts=3)
    recs = run_document(section, d, "t")
    assert statuses(recs) == ["rejected"] * 3
    assert all(r["attempts"] == 3 and len(r["history"]) == 2 for r in recs)
    assert all("unanswerable" in r["final_reason"] for r in recs)
    # 1 generation call + per slot 2 revisions x (search + submit)
    assert gen.usage.calls == 1 + 3 * 2 * 2


def test_revision_recovers_failed_questions(section):
    d = Deps(generator=FakeLLM(), verifier=Verifier(disagree=3), n=3, max_attempts=3)
    recs = finish(run_document(section, d, "t"), section, d, use_st=False)
    first_pass = [r for r in recs if r["first_attempt"] == "pass"]
    st = summarize(recs, d, 0.0)
    assert first_pass == []  # the plain pipeline would have kept nothing
    assert st["recovered_by_revision"] >= 1
    assert all(r["status"] in ("accepted", "rejected") and r["final_reason"] in ("", "duplicate")
               for r in recs)


def test_budget_stops_revisions(section):
    d = Deps(generator=PricedGenerator(), verifier=Verifier(disagree=-1), n=3, max_attempts=5,
             section_budget_usd=0.005)  # generation alone costs $0.01
    recs = run_document(section, d, "t")
    assert all(r["attempts"] == 1 for r in recs)
    assert all(r["final_reason"].endswith("budget_exhausted") for r in recs)


def test_weak_distractors_are_a_soft_failure(section):
    # verifier=None: only the quote check runs, which the fake questions always pass
    d = Deps(generator=FakeLLM(), verifier=None, critic=Critic(name="critic"), n=2, max_attempts=2)
    recs = run_document(section, d, "t")
    assert statuses(recs) == ["accepted", "accepted"]
    assert all("weak_distractors_kept" in r["warnings"] and r["attempts"] == 2 for r in recs)
    assert all(r["first_attempt"] == "pass" for r in recs)  # the plain pipeline accepts them too


def test_human_review_interrupt_and_resume(section):
    d = Deps(generator=FakeLLM(), verifier=Verifier(disagree=-1), n=3, max_attempts=1, hitl=True)
    seen = []

    def decide(payload):
        seen.append(payload)
        return {"0": "accept"}  # the others are rejected by default

    recs = run_document(section, d, "t", decide=decide)
    assert len(seen) == 1 and set(seen[0]["items"]) == {"0", "1", "2"}
    assert statuses(recs) == ["accepted", "rejected", "rejected"]
    assert recs[0]["decided_by"] == "human" and recs[1]["final_reason"].startswith("rejected_by_human")


def test_graph_pauses_at_human_review(section):
    from langgraph.types import Command

    d = Deps(generator=FakeLLM(), verifier=Verifier(disagree=-1), n=1, max_attempts=1, hitl=True)
    app = build_graph()
    cfg = {"configurable": {"thread_id": "x"}}
    s = section[0]
    start = {"section": {"index": 0, "title": s.title, "text": s.text, "page_start": 1, "page_end": 1}}
    out = app.invoke(start, cfg, context=d)
    assert out["__interrupt__"] and app.get_state(cfg).next == ("human_review",)
    done = app.invoke(Command(resume={"0": "accept"}), cfg, context=d)
    assert done["slots"]["0"]["status"] == "accepted" and app.get_state(cfg).next == ()


class DownVerifier(FakeLLM):
    def chat(self, messages, temperature=0.2, json_mode=True):
        raise httpx.ConnectError("ollama is not running")


def test_resume_from_checkpoint_without_paying_twice(section, tmp_path):
    db = tmp_path / "checkpoints.sqlite"
    gen = FakeLLM()
    with pytest.raises(VerifierDown):
        run_document(section, Deps(generator=gen, verifier=DownVerifier(), n=2), "doc", open_checkpointer(db))
    assert gen.usage.calls == 1
    recs = run_document(section, Deps(generator=gen, verifier=None, n=2), "doc", open_checkpointer(db))
    assert gen.usage.calls == 1  # generation was NOT repeated: the run resumed at validate
    assert statuses(recs) == ["accepted", "accepted"]
    down = Deps(generator=gen, verifier=DownVerifier(), n=2)
    again = run_document(section, down, "doc", open_checkpointer(db))
    assert statuses(again) == statuses(recs)  # a finished section is read back, no model is called


class BadThenGoodSubmitter(FakeLLM):
    """Submits an invalid question first (3 options), then a valid one."""

    def chat_tools(self, messages, tools):
        self.usage.calls += 1
        q = {"question": "What does TCP guarantee for delivered bytes?",
             "options": ["order", "speed", "size"],
             "answer_index": 0, "explanation": "TCP keeps the byte order.", "level": "remember",
             "source_quote": "TCP delivers bytes in order."}
        if any(m.get("role") == "tool" for m in messages):
            q["options"].append("color")
        return ToolReply("", [{"id": f"c{self.usage.calls}", "name": "submit_question", "args": q}])


def test_agent_sends_schema_errors_back(section):
    gen = BadThenGoodSubmitter()
    d = Deps(generator=gen, verifier=None)
    slot = {"mcq": None, "reasons": ["generation_failed"]}
    fixed, calls = run_revise_agent(d, section[0], slot, "- write a question")
    assert fixed is not None and len(fixed["options"]) == 4
    assert gen.usage.calls == 2 and calls == 2


def test_agent_uses_document_tools(section):
    gen = FakeLLM()
    fixed, calls = run_revise_agent(Deps(generator=gen), section[0], {"mcq": None, "reasons": []}, "- fix")
    assert fixed is not None and calls == 2  # search_document, then submit_question
    assert re.search(r"_____", fixed["question"])


class NoTools(FakeLLM):
    def chat_tools(self, messages, tools):
        raise ToolsUnsupported("tools are not supported")


def test_falls_back_to_json_revision(section):
    d = Deps(generator=NoTools(), verifier=Verifier(disagree=1), n=1, max_attempts=2)
    recs = run_document(section, d, "t")
    assert recs[0]["revise_mode"] == "json" and not d.revise_with_tools


def test_router_is_a_pure_function():
    def st(*xs):
        return {"slots": {str(i): {"status": x} for i, x in enumerate(xs)}}

    assert route_after_triage(st("accepted", "revise", "review")) == "revise"
    assert route_after_triage(st("accepted", "review")) == "human_review"
    assert route_after_triage(st("accepted", "rejected")) == "finalize"


def test_experiment_pairs_before_and_after(section, tmp_path):
    from eval.graph_experiment import blind_pairs

    d = Deps(generator=FakeLLM(), verifier=None, critic=Critic(name="critic"), n=2, max_attempts=2)
    recs = run_document(section, d, "t")
    for r in recs:
        r["doc"] = "sample.md"
    assert blind_pairs(recs, tmp_path) == 2
    key = (tmp_path / "blind_pairs_key.csv").read_text(encoding="utf-8-sig")
    assert "before" in key and "after" in key
    assert "before" not in (tmp_path / "blind_pairs.csv").read_text(encoding="utf-8-sig")


def test_experiment_runs_end_to_end(tmp_path):
    import subprocess
    import sys

    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text(open(SAMPLE, encoding="utf-8").read(), encoding="utf-8")
    out = tmp_path / "out"
    cmd = [sys.executable, "-m", "eval.graph_experiment", str(docs), "--max-sections", "1", "--out", str(out),
           "--generator", "fake", "--verifier", "fake", "--judge", "fake"]
    subprocess.run(cmd, check=True, capture_output=True)
    report = (out / "report.md").read_text(encoding="utf-8")
    assert "## A. Control" in report and "## C. Quality" in report
    rerun = subprocess.run(cmd, check=True, capture_output=True, text=True)
    assert "already finished (checkpoint)" in rerun.stderr
