<task>revise</task>
The multiple-choice question below FAILED a check. Fix it so it passes.

What failed:
{feedback}

{how_to_answer}

Rules:
- Use ONLY the document. Keep the cognitive level "{level}" unless the failure is about the level.
- Exactly 4 options and exactly one correct option; no "all of the above" / "none of the above".
- `source_quote` is copied EXACTLY from the document (one sentence or bullet).
- Change only what the failure is about. If the question cannot be fixed, write a new question about
  the same point.

<document title="{title}">
{text}
</document>

<question>{question_json}</question>
