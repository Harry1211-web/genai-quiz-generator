"""Does the LangGraph workflow do better than the plain pipeline, or does it only change the framework?

The comparison is PAIRED inside one run: every slot keeps its first-attempt question and its history, so
"accepted at the first attempt" is exactly what the plain pipeline (generate once, verify once, drop
failures) would have delivered with the same questions. Everything the workflow adds is measured against
that, on the same questions, without the run-to-run noise of a second generation.

  A. Control: every slot ends in a known state, attempts never exceed the bound, sections fully delivered.
  B. Cost: what the extra steps cost, per recovered question and per accepted question.
  C. Quality (LLM judge, eval/rubric.md): recovered questions vs first-attempt ones; with --critic, the
     SAME question before and after the distractor revision (paired), plus a blind A/B sheet for a human.

Run (one experiment = one output folder; reruns resume from checkpoints and from the judge cache):
  python -m eval.graph_experiment data/private/eval_set --exclude-sections "$EXCL" \
      --out reports/graph_eval/repair
  python -m eval.graph_experiment data/private/eval_set --exclude-sections "$EXCL" --critic 1 \\
      --out reports/graph_eval/critic
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

import pandas as pd

from eval.judge import judge_one
from eval.kappa import write_sheet
from quizgen.extract import load_sections
from quizgen.generate import STRATEGIES, GeneratedQuestion, gen_prompt_version, sections_version
from quizgen.graph import REVIEWABLE, Deps, _spent, finish, open_checkpointer, run_document, summarize
from quizgen.llm import DEFAULT_ROLES, model_for_role
from quizgen.schema import MCQ, RUBRIC_KEYS

DOC_TYPES = {".pdf", ".pptx", ".md", ".txt"}


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def load_docs(folder: Path, exclude: str | None, max_sections: int | None) -> dict:
    rx = re.compile(exclude, re.IGNORECASE) if exclude else None
    docs = {}
    for f in sorted(folder.iterdir()):
        if f.suffix.lower() not in DOC_TYPES or f.name.startswith(("~$", ".")):
            continue
        secs = [s for s in load_sections(f) if not (rx and rx.search(s.title))]
        docs[f.name] = secs[:max_sections] if max_sections else secs
    return docs


def read_cache(path: Path) -> dict:
    if not path.exists():
        return {}
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    return {r["key"]: r for r in rows}


def judge_versions(judge, records: list[dict], docs: dict, cache_path: Path) -> dict:
    """Judge the final version of every accepted question, and the first version of questions the critic
    sent back (paired before/after). Results are cached, so a rerun pays only for what is missing."""
    cache = read_cache(cache_path)
    todo = []
    for r in records:
        if r["status"] != "accepted":
            continue
        todo.append((f"{r['doc']}|{r['qid']}|final", r, r["mcq"]))
        first = r["history"][0] if r["history"] else None
        if first and r["first_attempt"] == "pass" and first["mcq"]:
            todo.append((f"{r['doc']}|{r['qid']}|first", r, first["mcq"]))
    secs = {(d, s.title): s for d, ss in docs.items() for s in ss}
    with cache_path.open("a", encoding="utf-8") as f:
        for n, (key, r, mcq) in enumerate(todo, 1):
            if key in cache:
                continue
            sec = secs[(r["doc"], r["section"])]
            q = GeneratedQuestion(MCQ(**mcq), sec.title, r["strategy"], r["model"], sec.page_start,
                                  sec.page_end)
            score = judge_one(judge, q, sec)
            row = {"key": key, **(score.model_dump() if score else {"error": "format"})}
            cache[key] = row
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            if n % 20 == 0:
                log(f"[judge] {n}/{len(todo)}  ${judge.cost_usd():.4f}")
    return cache


def mean_scores(rows: list[dict]) -> dict:
    ok = [r for r in rows if "error" not in r]
    means = {k: round(sum(r[k] for r in ok) / len(ok), 3) if ok else None for k in RUBRIC_KEYS}
    return {"n": len(ok), **means}


def blind_pairs(records: list[dict], out: Path, seed: int = 0) -> int:
    """Before/after versions of the critic-revised questions in random A/B order, for a human to rate
    without knowing which is which. The key is written to a separate file."""
    rng = random.Random(seed)
    sheet, key = [], []
    for r in records:
        first = r["history"][0] if r["history"] else None
        if not (r["status"] == "accepted" and first and r["first_attempt"] == "pass" and first["mcq"]):
            continue
        pair = [("before", first["mcq"]), ("after", r["mcq"])]
        rng.shuffle(pair)
        pid = f"p{len(sheet) + 1:03d}"
        row = {"pair": pid, "question": r["mcq"]["question"]}
        for tag, (_, m) in zip("AB", pair, strict=True):
            row[f"options_{tag}"] = " | ".join(("*" if i == m["answer_index"] else "") + o
                                               for i, o in enumerate(m["options"]))
        row["better (A/B/same)"] = ""
        sheet.append(row)
        key.append({"pair": pid, "A": pair[0][0], "B": pair[1][0], "doc": r["doc"], "qid": r["qid"]})
    if sheet:
        write_sheet(pd.DataFrame(sheet), out / "blind_pairs.csv")
        write_sheet(pd.DataFrame(key), out / "blind_pairs_key.csv")
    return len(sheet)


def table(rows: list[dict]) -> str:
    return pd.DataFrame(rows).to_markdown(index=False)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("docs")
    ap.add_argument("--exclude-sections", default=None)
    ap.add_argument("--max-sections", type=int, default=None)
    ap.add_argument("--strategy", choices=STRATEGIES, default="v2")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--max-attempts", type=int, default=3)
    ap.add_argument("--section-budget", type=float, default=0.05)
    ap.add_argument("--critic", default=None, metavar="MODEL", help="model number for the distractor critic")
    ap.add_argument("--no-tools", action="store_true")
    ap.add_argument("--generator", default=DEFAULT_ROLES["generator"])
    ap.add_argument("--verifier", default=DEFAULT_ROLES["verifier"])
    ap.add_argument("--judge", default=DEFAULT_ROLES["judge"])
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--out", default="reports/graph_eval/repair")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    gen = model_for_role("generator", a.generator)
    critic = None
    if a.critic is not None:
        critic = gen if str(a.critic) == str(a.generator) else model_for_role("judge", a.critic)
    deps = Deps(generator=gen, verifier=model_for_role("verifier", a.verifier), critic=critic, n=a.n,
                strategy=a.strategy, max_attempts=a.max_attempts, section_budget_usd=a.section_budget,
                revise_with_tools=not a.no_tools)
    docs = load_docs(Path(a.docs), a.exclude_sections, a.max_sections)
    saver = open_checkpointer(out / "checkpoints.sqlite")
    records, sections_log = [], []
    for name, secs in docs.items():
        log(f"\n== {name}: {len(secs)} sections")
        run_id = "|".join([name, a.strategy, str(a.n), str(a.max_attempts), str(a.critic),
                           gen_prompt_version(a.strategy), sections_version(secs)])
        slog: list[dict] = []
        recs = finish(run_document(secs, deps, run_id, saver, log=log, section_log=slog), secs, deps)
        for r in recs:
            r["doc"] = name
        for s in slog:
            s["doc"] = name
        records += recs
        sections_log += slog
    (out / "slots.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
                                     encoding="utf-8")
    (out / "sections.jsonl").write_text(
        "".join(json.dumps(s, ensure_ascii=False) + "\n" for s in sections_log), encoding="utf-8")
    stats = summarize(records, deps, _spent(deps))

    # ---- A. control
    n_sections = len(sections_log)
    by_sec: dict[tuple, list[dict]] = {}
    for r in records:
        by_sec.setdefault((r["doc"], r["section_index"]), []).append(r)
    full_first = sum(all(r["first_attempt"] == "pass" for r in rs) for rs in by_sec.values())
    full_final = sum(all(r["status"] == "accepted" for r in rs) for rs in by_sec.values())
    reviewable = sum(r["status"] == "rejected" and set(r["final_reason"].split(";")) <= REVIEWABLE
                     for r in records)
    unknown = sum(r["status"] not in ("accepted", "rejected") for r in records)
    control = [
        {"metric": "question slots requested", "plain pipeline (1st attempt)": len(records),
         "workflow": len(records)},
        {"metric": "accepted", "plain pipeline (1st attempt)": stats["accepted_first_attempt"],
         "workflow": stats["accepted"]},
        {"metric": "sections with all questions delivered", "plain pipeline (1st attempt)":
            f"{full_first}/{n_sections}", "workflow": f"{full_final}/{n_sections}"},
        {"metric": "slots without a final state", "plain pipeline (1st attempt)": "-", "workflow": unknown},
        {"metric": "most attempts used by one slot (bound)", "plain pipeline (1st attempt)": 1,
         "workflow": f"{stats['max_attempts_used']} (max {a.max_attempts})"},
        {"metric": "rejected, a human could settle them (--hitl)", "plain pipeline (1st attempt)": "-",
         "workflow": reviewable},
    ]

    # ---- B. cost
    node_cost: dict[str, float] = {}
    for s in sections_log:
        for k, v in s["cost_by_node"].items():
            node_cost[k] = node_cost.get(k, 0.0) + v
    # the plain pipeline = generation + the FIRST validation of each section; later validations re-check
    # revised questions and are counted with the revisions
    first_cost = 0.0
    for s in sections_log:
        validations = [e for e in s["events"] if e["node"] == "validate"]
        first_cost += s["cost_by_node"].get("generate", 0.0)
        first_cost += validations[0].get("cost", 0.0) if validations else 0.0
    total = sum(node_cost.values())
    revise_cost = total - first_cost - node_cost.get("critique", 0.0)
    rec = stats["recovered_by_revision"]
    cost = [
        {"item": "generation + verification of the first attempt (= plain pipeline)",
         "usd": round(first_cost, 4)},
        {"item": "critic (distractor review)", "usd": round(node_cost.get("critique", 0.0), 4)},
        {"item": "revisions (tool-calling agent) and their re-verification", "usd": round(revise_cost, 4)},
        {"item": "total", "usd": round(total, 4)},
        {"item": "USD per 100 accepted, plain pipeline", "usd":
            round(100 * first_cost / max(stats["accepted_first_attempt"], 1), 4)},
        {"item": "USD per 100 accepted, workflow", "usd": round(100 * total / max(stats["accepted"], 1), 4)},
        {"item": f"USD per recovered question ({rec} recovered)", "usd":
            round(revise_cost / rec, 4) if rec else "-"},
    ]

    # ---- C. quality
    quality, paired = [], []
    judge = None
    if not a.no_judge:
        judge = model_for_role("judge", a.judge)
        scores = judge_versions(judge, records, docs, out / "judged.jsonl")
        acc = [r for r in records if r["status"] == "accepted"]

        def final_of(rs):
            keys = [f"{r['doc']}|{r['qid']}|final" for r in rs]
            return [scores[k] for k in keys if k in scores]

        quality = [
            {"group": "all accepted (workflow)", **mean_scores(final_of(acc))},
            {"group": "accepted at the 1st attempt, final version",
             **mean_scores(final_of([r for r in acc if r["first_attempt"] == "pass"]))},
            {"group": "recovered by revision",
             **mean_scores(final_of([r for r in acc if r["first_attempt"] == "fail"]))},
        ]
        pairs = [(scores.get(f"{r['doc']}|{r['qid']}|first"), scores.get(f"{r['doc']}|{r['qid']}|final"))
                 for r in acc]
        pairs = [(b, f) for b, f in pairs if b and f and "error" not in b and "error" not in f]
        if pairs:
            for k in RUBRIC_KEYS:
                paired.append({"criterion": k, "pairs": len(pairs),
                               "before": round(sum(b[k] for b, _ in pairs) / len(pairs), 3),
                               "after": round(sum(f[k] for _, f in pairs) / len(pairs), 3),
                               "better": sum(f[k] > b[k] for b, f in pairs),
                               "worse": sum(f[k] < b[k] for b, f in pairs)})
    n_blind = blind_pairs(records, out)

    lines = [f"# LangGraph workflow vs plain pipeline - {out.name}", "",
             f"Strategy {a.strategy}, {a.n} questions per section, "
             f"max {a.max_attempts} attempts per question, "
             f"critic: {critic.name if critic else 'off'}, revision: "
             f"{'JSON' if not deps.revise_with_tools else 'tool calling'}. {n_sections} sections.", "",
             "The plain-pipeline column is the first attempt of the SAME slots (paired, same questions).", "",
             "## A. Control", "", table(control), "",
             f"Rejected reasons: {stats['rejected_reasons'] or 'none'}", "",
             "## B. Cost", "", table(cost), ""]
    if quality:
        lines += ["## C. Quality (LLM judge)", "", table(quality), ""]
    if paired:
        lines += ["### Same question before and after the critic's revision (paired)", "", table(paired), "",
                  f"A blind A/B sheet of these {n_blind} pairs is in blind_pairs.csv "
                  "(key in blind_pairs_key.csv).",
                  ""]
    if judge is not None:
        lines += [f"Judge cost: ${judge.cost_usd():.4f}."]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    summary = {**stats, "cost_by_node": node_cost, "sections": n_sections,
               "sections_full_first": full_first, "sections_full_final": full_final}
    (out / "stats.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
