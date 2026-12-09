# Judge spec for the rollout issues (identical for every judge)

You are judging issues that an automated reviewing system raised about an ICLR 2023 submission, against the paper itself and the real reviewers' points. The issues are in random order. Judge each issue on its own.

## Input
`<JUDGE_DIR>/in/<forum>.json` has (`<JUDGE_DIR>` is given in your task):
- `paper_text`: path to the paper's first submitted version (plain text). Read all of it (in chunks if long) before judging.
- `real_items`: atomic weaknesses the real reviewers raised (`id`, `reviewer`, `axis`, `text`).
- `issues`: the system's issues (`id`, `text`).

## Labels
For every issue:
- `valid`: "yes" if this paper really has this specific problem, judged from the paper text; "partial" if the problem is real but vague, generic, or partly inaccurate; "no" if it is not true of this paper, is boilerplate about some other paper, or misreads the paper.
- `importance`: 3 = could plausibly change a reviewer's accept/reject decision; 2 = a notable weakness; 1 = minor (use 1 when `valid` is "no").
- `matches`: ids of `real_items` that state substantially the same specific concern (the same problem, not just the same topic). Empty list if none.

## Output
Write exactly this JSON to `<JUDGE_DIR>/out/<forum>.json` (valid JSON, no comments). Include every issue id exactly once, in id order.
```
{"forum": "<forum>",
 "issues": [{"id": 0, "valid": "yes", "importance": 3, "matches": [4, 17]}, ...]}
```
Be consistent and conservative: when unsure whether two points are the same concern, decide by whether fixing one would also fix the other.
