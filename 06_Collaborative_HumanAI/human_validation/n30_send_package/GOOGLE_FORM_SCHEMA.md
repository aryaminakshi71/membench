# Google Form Schema

Create one response row per assignment.

Required columns in exported CSV:

| Column | Type | Values |
|---|---|---|
| participant_id | Short answer | P01-P30 |
| assignment_id | Short answer | e.g. P01_hv_001_score_only |
| stimulus_id | Short answer | e.g. hv_001 |
| condition | Multiple choice | score_only, attention_only, ehacm_explanation |
| dataset | Short answer | MS_MARCO |
| relevance_judgment | Multiple choice | yes, no |
| confidence_1_5 | Linear scale | 1-5 |
| usefulness_1_5 | Linear scale | 1-5 |
| completeness_1_5 | Linear scale | 1-5 |
| understandability_1_5 | Linear scale | 1-5 |
| evidence_present_judgment | Multiple choice | yes, no |
| decision_time_ms | Short answer | optional |
| free_text | Paragraph | optional |

Do not include `is_relevant_ground_truth` in any public form.
