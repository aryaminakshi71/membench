# Paper 06 n=30 Human Validation Send Package

This folder contains the blinded materials for a 30-person human validation study.

Recruitment and ethics note: the completed n=30 human-validation study was reviewed and approved by the Aria Alessia Research Foundation IRB. Participants were recruited through a general personal acquaintance network for a lightweight non-expert annotation exercise. No payment or other compensation was provided. Participant identities are represented only by anonymized participant IDs in the response files.

## What To Send

Send each annotator exactly one participant packet:

- `participant_packets/P01_form_items.csv` or `P01_google_form_blocks.md`
- ...
- `participant_packets/P30_form_items.csv` or `P30_google_form_blocks.md`

Each participant packet has 30 items. Do not send:

- `answer_key_hidden.csv`
- `master_stimuli_hidden_key.csv`

Those files contain hidden ground-truth labels and are only for scoring after responses return.

## Google Forms Setup

For each participant, create one Google Form using that participant's `Pxx_google_form_blocks.md`.

For every item, paste the item text and add these questions:

1. `assignment_id` short answer, prefilled from the item title or copied from the CSV.
2. `participant_id` short answer, prefilled as `Pxx`.
3. Is the retrieved memory relevant to the query? yes/no.
4. Confidence in your relevance judgment: 1-5.
5. Explanation usefulness: 1-5.
6. Explanation completeness: 1-5.
7. Explanation understandability: 1-5.
8. Does the shown evidence support the judgment? yes/no.
9. Optional free-text comment.

Required fields:

- `assignment_id`
- `participant_id`
- relevance judgment
- confidence
- usefulness
- completeness
- understandability
- evidence-present judgment

Optional:

- free-text comment
- decision time, if your form/tool records it

## Recommended Participant Instructions

You will see 30 query and retrieved-memory pairs. For each item, judge whether the retrieved memory is relevant to the query. Some items include only a retrieval score, some include attention evidence, and some include an EHACM explanation. Use only the information shown in the item. Do not search the web or use outside tools. There are no trick questions; answer based on your judgment.

## Returned Data

Export all Google Form responses as CSV and combine them into one file with these columns:

- `participant_id`
- `assignment_id`
- `stimulus_id`
- `condition`
- `dataset`
- `relevance_judgment`
- `confidence_1_5`
- `usefulness_1_5`
- `completeness_1_5`
- `understandability_1_5`
- `evidence_present_judgment`
- `decision_time_ms`
- `free_text`

Then merge with the hidden answer key:

```bash
03_MemSysBench/.venv311/bin/python scripts/merge_paper06_human_responses.py \
  --responses .run_local_checkpoints/06_human_validation_n30_send_package/all_human_responses_raw.csv \
  --answer_key .run_local_checkpoints/06_human_validation_n30_send_package/answer_key_hidden.csv \
  --output .run_local_checkpoints/06_human_validation_n30_results/merged_annotations.csv
```

Then analyze:

```bash
03_MemSysBench/.venv311/bin/python 06_Collaborative_HumanAI/human_validation/analyze_human_validation.py \
  --annotations .run_local_checkpoints/06_human_validation_n30_results/merged_annotations.csv \
  --output .run_local_checkpoints/06_human_validation_n30_results/human_validation_summary.json
```
