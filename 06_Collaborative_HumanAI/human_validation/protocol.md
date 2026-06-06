# EHACM Human Explanation Validation Protocol

This protocol is designed to turn Paper 06 from a systems prototype into a human-validated explainable-memory study. It evaluates whether EHACM explanations help people judge memory-based retrieval decisions, not whether EHACM improves final answer quality.

## Study Questions

1. Do EHACM explanations improve human ability to identify whether a retrieved memory is relevant to a query?
2. Do EHACM explanations improve calibrated trust, measured as confidence aligned with correctness?
3. Are EHACM explanations rated as more useful, complete, and understandable than score-only or attention-only baselines?
4. Do explanations help participants detect incorrect top-ranked memories without increasing decision time substantially?

## Conditions

Use a within-subject randomized design. Each participant sees all conditions, with query-memory items counterbalanced so no participant evaluates the same query under multiple explanation conditions.

- `score_only`: query, top retrieved memory, retrieval score.
- `attention_only`: score-only fields plus attention/provenance weights.
- `ehacm_explanation`: score-only fields plus EHACM natural-language explanation, provenance, and memory-tier metadata.
- `oracle_rationale`: optional upper-bound condition written from ground-truth relevance labels; use only if the study includes an expert-written control.

## Participants

Minimum viable study:

- 30 non-expert participants for general explanation usefulness.
- 3 to 5 expert annotators, if available, for relevance and faithfulness checks.

Completed n=30 run:

- Participants were recruited through a general personal acquaintance network for a lightweight non-expert annotation exercise.
- No payment or other compensation was provided.
- The human-validation study was reviewed and approved by the Aria Alessia Research Foundation IRB.

Top-tier target:

- 60 to 100 non-expert participants.
- At least 5 expert annotators or trained graduate annotators.
- Each stimulus receives at least 3 independent ratings.

## Stimuli

Sample queries from MS MARCO, NaturalQuestions, NarrativeQA, TriviaQA, and PersonaChat. Exclude known trivial rows where retrieval is nearly perfect or where the local audit flags high-recall artifacts. Each stimulus contains:

- `stimulus_id`
- `dataset`
- `query`
- `retrieved_memory`
- `rank`
- `retrieval_score`
- `is_relevant`
- `condition`
- `explanation_text`
- `attention_weights`
- `provenance`
- `memory_tier`

Target size:

- Pilot: 40 stimuli, balanced across relevant and non-relevant retrievals.
- Main study: 160 to 240 stimuli, balanced by dataset, relevance, and condition.

## Task

For each item, participants answer:

1. Is the retrieved memory relevant to the query? (`yes`, `no`, `unsure`)
2. How confident are you? (`1` to `5`)
3. How useful is the explanation for judging the retrieval? (`1` to `5`)
4. How complete is the explanation? (`1` to `5`)
5. How understandable is the explanation? (`1` to `5`)
6. Does the explanation mention evidence that is actually present in the retrieved memory? (`yes`, `no`, `unsure`)
7. Optional free text: What, if anything, made the explanation confusing?

Record decision time per item.

## Primary Metrics

- Relevance-judgment accuracy.
- Calibrated trust: expected calibration error over participant confidence and correctness.
- Explanation usefulness, completeness, and understandability Likert means.
- Faithfulness judgment rate: fraction of items where annotators say the explanation cites evidence present in the retrieved memory.
- Error-detection rate on intentionally incorrect top-ranked memories.
- Decision time.

## Statistical Analysis

Primary comparisons:

- `ehacm_explanation` vs `score_only`
- `ehacm_explanation` vs `attention_only`

Recommended tests:

- Mixed-effects logistic regression for relevance-judgment accuracy and faithfulness labels, with participant and stimulus as random intercepts.
- Mixed-effects ordinal or linear models for Likert ratings.
- Wilcoxon signed-rank tests as a nonparametric fallback for participant-level aggregate scores.
- Holm-Bonferroni correction across primary endpoints.
- Inter-rater reliability using Fleiss kappa for categorical labels and Krippendorff alpha or intraclass correlation for Likert ratings.

Report effect sizes, confidence intervals, and exclusion criteria.

## Acceptance Criteria For Stronger Paper Claims

The paper may claim human-validated explanation usefulness only if:

- EHACM significantly improves relevance-judgment accuracy or error detection over `score_only`.
- EHACM improves usefulness ratings over both `score_only` and `attention_only`.
- Faithfulness judgments exceed the attention-only baseline.
- Inter-rater reliability is at least moderate, or disagreement is analyzed explicitly.
- The study protocol, anonymized stimuli, and aggregate results are released.

If these criteria are not met, the paper should remain framed as a transparent-memory systems paper with a negative or mixed human-study result.

## Consent And Risk Text

Participants will evaluate short text queries, retrieved text snippets, and explanation text. The task does not require personal data beyond standard study metadata such as completion time and anonymized participant ID. Participants may stop at any time. The study does not provide medical, legal, financial, or professional advice.
