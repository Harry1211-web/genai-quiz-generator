# LangGraph workflow

`quizgen/graph.py` runs the same generator and the same checks as the plain pipeline
(`quizgen/pipeline.py`), as a LangGraph state graph. The point is not the framework: the graph adds
behaviour the pipeline does not have, and `eval/graph_experiment.py` measures whether that behaviour is
worth its cost.

## What the plain pipeline cannot do

| Plain pipeline | Workflow |
|---|---|
| A question that fails verification is dropped. A section can deliver 2 of 3 questions, or none, and nothing says so. | Every question has a slot that ends in exactly one state: accepted, rejected with a reason, or decided by a human. |
| No second chance. | A failed slot is revised with the failure reason, at most `max_attempts - 1` times. |
| Spending is capped per process only. | Revisions stop once a section has spent `section_budget_usd`; the reason is recorded. |
| Generator/verifier disagreements are auto-rejected, although some are verifier mistakes. | With `--hitl` they pause the graph for a person, who accepts or rejects. |
| Distractor quality (the weakest judge score, about 0.7) is not checked. | Optional critic node; weak distractors are revised, and a question that stays weak is kept with a warning, because it is still correct. |
| Resume works by re-reading JSONL files written by custom code. | The checkpointer saves the state after every node; a run continues at the node that failed. |

## The graph

```mermaid
graph TD;
  START([start]) --> generate
  generate --> validate
  validate --> critique
  critique --> triage
  triage -.->|a slot to fix| revise
  triage -.->|a disagreement, --hitl| human_review
  triage -.->|all slots decided| finalize
  revise --> validate
  human_review --> finalize
  finalize --> END([end])
```

`critique` exists only with `--critic`; without it, `validate` goes straight to `triage`.
`python -m quizgen.graph x --draw` prints the compiled graph.

The `revise` node runs its own small graph, a tool-calling agent:

```mermaid
graph TD;
  START([start]) --> agent
  agent -.->|search_document / check_quote| tools
  agent -.->|submit_question| submit
  agent -.->|plain text| nudge
  agent -.->|step limit| END([end])
  tools --> agent
  submit -.->|invalid arguments| agent
  submit -.->|valid| END
  nudge -.-> agent
  nudge -.-> END
```

## Concept to code

| Concept | Where | What it does here |
|---|---|---|
| **State** | `QuizState` | One section: `section`, `slots` (one per question), `cost_usd`, `events`. |
| Reducers | `merge_slots`, `operator.add` | A node returns only the slots and keys it changed; costs and the trace add up instead of being overwritten. |
| **Nodes** | `generate`, `validate`, `critique`, `triage`, `revise`, `human_review`, `finalize` | Plain functions `state -> partial update`. `generate` and `validate` call the existing `generate_for_section` and `verify_one`. |
| Runtime context | `Deps`, `Runtime[Deps]` | Models and settings are passed with `invoke(..., context=Deps(...))`, so they are not stored in checkpoints. |
| **Edges** | `build_graph` | Fixed order: generate, then validate, then triage; `revise -> validate` closes the loop. |
| **Conditional routing** | `route_after_triage`, `route_agent`, `route_after_step` | Pure functions of the state. All the policy is in the `triage` node, so routing is easy to test (`test_router_is_a_pure_function`). |
| Bounded loop | `triage` | Each revision increments `attempts`; at `max_attempts`, or when the budget is spent, the slot leaves the loop. |
| **Structured outputs** | `generate_json`, `submit` | Generation: Pydantic-validated JSON with self-repair (existing code). Revision: the answer is the arguments of the `submit_question` tool, validated against `MCQ`; errors go back to the model as a tool message. |
| **Tool calling** | `search_document`, `check_quote`, `ToolNode`, `InjectedState` | The model can look up exact sentences and test its quote with the same check the validator uses. `InjectedState` gives the tools the document without the model passing it. |
| **Checkpointing** | `open_checkpointer` (`SqliteSaver`), `run_document` | One thread per section. A finished section is read back without model calls; an unfinished one continues at its next node. `VerifierDown` stops the graph before `validate` is saved. |
| **Human-in-the-loop** | `human_review`, `interrupt`, `Command(resume=...)` | The graph pauses with the disputed questions; `run_document` gets decisions from `decide()` and resumes the same thread. |

## Failure policy (`triage`)

| Failure | Kind | Attempts left and budget left | Otherwise |
|---|---|---|---|
| `quote_not_found` | hard | revise | rejected |
| `answer_mismatch`, `unanswerable` | hard | revise | human review with `--hitl`, else rejected |
| `generation_failed`, `revision_failed`, `verify_format_error` | hard | revise | rejected |
| `weak_distractors` (critic) | soft | revise | accepted with warning `weak_distractors_kept` |
| `verify_error` (verifier unreachable) | infrastructure | the run stops; the next run resumes at `validate` | |

## Running

```bash
pip install -r requirements.txt
python -m quizgen.graph lecture.pdf --strategy v2 --max-attempts 3              # repair loop only
python -m quizgen.graph lecture.pdf --strategy v2 --critic 1 --hitl             # + distractor critic, ask me
python -m quizgen.graph lecture.pdf --no-tools                                  # revise with plain JSON
```

Outputs go to `reports/graph_output/`: `slots.jsonl` (every slot with its history), `quiz.json`,
`quiz.csv`, `quiz.gift.txt`, `stats.json`, `checkpoints.sqlite`. Run the same command again to resume.

## Experiment

The comparison is paired inside one run: each slot keeps its first-attempt question, so "accepted at the
first attempt" is exactly what the plain pipeline would deliver with the same questions. This avoids the
run-to-run noise (about ±0.1 on judge scores) that makes two separate runs hard to compare.

```bash
EXCL="Acknowledgement|Policies for students|COURSE HANDOUT|EXAM DOMAINS"
# 1) repair loop only: control, yield and cost (about $0.07 with the judge)
python -m eval.graph_experiment data/private/eval_set --exclude-sections "$EXCL" --out reports/graph_eval/repair
# 2) with the distractor critic: quality before/after on the same questions (about $0.12)
python -m eval.graph_experiment data/private/eval_set --exclude-sections "$EXCL" --critic 1 \
    --out reports/graph_eval/critic
```

Each folder gets `report.md` with three parts:

- **A. Control**: slots requested and accepted, sections with all questions delivered, slots without a
  final state (must be 0), most attempts used (must not exceed the bound), rejections a human could settle.
- **B. Cost**: first attempt (= plain pipeline), critic, revisions; USD per 100 accepted questions for both;
  USD per recovered question.
- **C. Quality**: judge scores of first-attempt and recovered questions; with the critic, the same question
  before and after its revision, and `blind_pairs.csv`, an A/B sheet in random order for a person to rate
  without knowing which version is which (`blind_pairs_key.csv` holds the answer).

What counts as an improvement:

- **Control** is shown by the counts: 0 slots without a state, attempts within the bound, every rejection
  with a reason. These do not depend on noise.
- **Yield** is the number of sections delivering all their questions, first attempt vs final.
- **Quality** with the critic: the paired before/after distractor score, and the blind human sheet. The
  critic and the judge are the same model, so the judge may simply agree with its own critique; the blind
  sheet is the check that does not have this problem.
- **Cost**: the workflow is worth it if the USD per 100 accepted questions stays close to the plain
  pipeline's, or if the extra cost buys a measurable quality gain.

## Results

To be filled in after the two runs above.
