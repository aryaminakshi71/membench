# Word Form Human Validation Package

Use the files in:

```text
word_forms/
```

There are 30 Word documents:

```text
P01_word_form.docx
...
P30_word_form.docx
```

Send one file to each annotator. For example, send `P01_word_form.docx` to participant `P01`.

Do not send:

```text
answer_key_hidden.csv
master_stimuli_hidden_key.csv
```

Those are only for scoring after the forms come back.

## Annotator Instructions

Ask annotators to fill the blank response lines inside the Word file:

- Relevance judgment: yes/no
- Confidence 1-5
- Usefulness 1-5
- Completeness 1-5
- Understandability 1-5
- Evidence present judgment: yes/no
- Optional free-text comment

They should not use external search or outside tools.

## After Responses Return

Transfer each completed Word form into a CSV with the columns listed in:

```text
blank_response_template.csv
```

Then merge with:

```text
answer_key_hidden.csv
```

using:

```bash
03_MemSysBench/.venv311/bin/python scripts/merge_paper06_human_responses.py \
  --responses 06_Collaborative_HumanAI/human_validation/n30_send_package/all_human_responses_raw.csv \
  --answer_key 06_Collaborative_HumanAI/human_validation/n30_send_package/answer_key_hidden.csv \
  --output 06_Collaborative_HumanAI/human_validation/n30_results/merged_annotations.csv
```

Then analyze:

```bash
03_MemSysBench/.venv311/bin/python 06_Collaborative_HumanAI/human_validation/analyze_human_validation.py \
  --annotations 06_Collaborative_HumanAI/human_validation/n30_results/merged_annotations.csv \
  --output 06_Collaborative_HumanAI/human_validation/n30_results/human_validation_summary.json
```
