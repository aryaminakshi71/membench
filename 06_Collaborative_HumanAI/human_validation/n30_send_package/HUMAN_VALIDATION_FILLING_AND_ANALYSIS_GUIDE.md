# Paper 06 Human Validation: Filling and Analysis Guide

This packet is designed for 30 real annotators. Do not complete multiple participant forms yourself or invent responses. Each participant should complete only the file assigned to their participant ID.

## Files to Send

Send one Word form per participant:

- `word_forms/P01_word_form.docx` to participant P01
- `word_forms/P02_word_form.docx` to participant P02
- Continue through `word_forms/P30_word_form.docx`

Each participant should save the completed file as:

`PXX_word_form_completed.docx`

where `PXX` is their assigned participant ID.

## What Annotators Should Do

For each item, the annotator should read:

1. The dataset name.
2. The query.
3. The retrieved memory/context.
4. The shown condition:
   - `score_only`: only the retrieval score is shown.
   - `attention_only`: attention information is shown.
   - `ehacm_explanation`: the EHACM explanation and memory tier are shown.

The annotator should then fill:

- `relevance_judgment`: `Yes` if the retrieved memory is relevant to the query, otherwise `No`.
- `confidence_1_5`: confidence in the relevance judgment, where 1 is very low and 5 is very high.
- `usefulness_1_5`: how useful the shown score/attention/explanation is, where 1 is not useful and 5 is very useful.
- `completeness_1_5`: whether the shown evidence is complete enough to support the judgment.
- `understandability_1_5`: whether the explanation/evidence is easy to understand.
- `evidence_present_judgment`: `Yes` if the displayed evidence supports the judgment, otherwise `No`.
- `free_text`: optional comment for unclear or problematic examples.

Annotators should not search online, discuss answers with other participants, or try to infer the hidden ground-truth labels.

## Message to Send to Annotators

```text
You are invited to complete a research annotation form about AI memory explanations.

Please open only the Word document assigned to your participant ID. For each item, read the query, retrieved memory/context, and displayed score/attention/explanation. Then answer the rating questions based only on what is shown in the form.

There are no right or wrong opinions. Please do not search online or discuss answers with other participants. If an explanation is unclear or not useful, rate it accordingly.

After completing all items, save the file as:
PXX_word_form_completed.docx

where PXX is your participant ID, and return the completed file.
```

## Analysis Workflow After Responses Return

1. Convert completed Word forms into one CSV using the columns in `blank_response_template.csv`.
2. Ensure every row has a valid `assignment_id`.
3. Merge responses with the hidden answer key:

```bash
python scripts/merge_paper06_human_responses.py \
  --responses completed_responses.csv \
  --answer_key 06_Collaborative_HumanAI/human_validation/n30_send_package/answer_key_hidden.csv \
  --output merged_human_validation_responses.csv
```

4. Analyze merged responses:

```bash
python 06_Collaborative_HumanAI/human_validation/analyze_human_validation.py \
  --annotations merged_human_validation_responses.csv \
  --output human_validation_summary.json
```

5. Report only real returned responses. The expected Paper 06 table should compare:

- `score_only`
- `attention_only`
- `ehacm_explanation`

Recommended columns:

- number of ratings
- relevance accuracy
- confidence mean
- usefulness mean
- completeness mean
- understandability mean
- expected calibration error
- Fleiss kappa for relevance judgment

