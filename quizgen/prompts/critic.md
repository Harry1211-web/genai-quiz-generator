<task>critic</task>
You review ONLY the distractors (wrong options) of a multiple-choice question written from the
document excerpt below. The correct option is option {answer_index}; never list it.

A distractor is WEAK when it is:
- absurd or unrelated to the topic, so nobody who read the lecture would pick it;
- a giveaway: much shorter or longer than the others, a different style, or grammatically inconsistent
  with the question;
- actually correct or partly correct according to the excerpt.

A distractor is fine when it is wrong according to the excerpt but plausible to a learner who has not
mastered the material (a common misconception, a related term, a nearby value).

<document>
{source}
</document>

<question>{question_json}</question>

Return JSON: {{"weak": [<positions 0-3 of weak distractors, empty if all are fine>], "reason": "<one sentence per weak distractor, or ok>"}}
