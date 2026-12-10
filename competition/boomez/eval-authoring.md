# Authoring fresh BoomEZ evaluation cases

Author the cases independently of training and development, without seeing
model outputs. Use original prompts and verify the facts and navigation
against official Apple Support documentation. Check for exact and near
duplicates against the training, development, and original final sets.

## Case mix

- Tech Translator, 12 cases. Ask for a plain-language explanation of an
  iPhone message or setting. Identify what the setting does and what it affects.
- Settings Coach, 12 cases. In eight, provide enough context for exactly one
  correct next step. In four, leave out the iOS version where it changes the
  instructions and make asking for that version the expected next action.
- Direct-answer control, 12 cases. Ask a question that a concise answer can
  resolve. Mark extra steps or follow-up questions as errors when the user
  would have no use for them.

Vary Plain, Step by step, and Just the answer preferences where appropriate.
Write scoring criteria that accept accurate paraphrases.

## JSONL format

Use one JSON object per line. Set `group` to `tech_translator`,
`settings_coach`, or `direct_answer_control`. Give each object a unique `id`.
Include `topic`, `user_prompt`, `response_preference`, `apple_source_url`,
and `pass_rule` as strings. Use arrays for `required_facts` and
`disqualifying_errors`. Set `applicable_ios_version` to a string when the
version matters and to null otherwise. Set `expected_next_action` to an
object for Settings Coach and to null for the other two groups. The frozen
JSONL shows the format for each type of next-action object.

From the repository root, validate a freshly authored file with:

    python3 competition/boomez/validate_eval.py --fresh fresh-cases.jsonl

Record the fresh file's SHA-256 before running any model. Use the same
cases and scoring criteria for all three evaluation arms.
