# Study Protocol

## 1. Study Title

Explainable Collaborative Memory for Human-AI and Multi-Agent Systems: Human Explanation Validation

## 2. Principal Investigator

Minakshi Arya  
Aria Alessia Research Foundation

## 3. Background and Rationale

Large language model applications increasingly use external memory stores. When a memory system retrieves prior information, users may need to understand why a memory was retrieved and whether it is relevant. The Paper 06 system, Explainable Human-AI Collaborative Memory (EHACM), exposes retrieval scores, attention evidence, provenance, and memory-tier metadata.

This human-validation component evaluates whether explanation displays help non-expert participants judge retrieval relevance and explanation quality. The study is interface/annotation oriented and does not evaluate participant health, personality, employment status, education, finances, or other private characteristics.

## 4. Objectives

Primary objective:

- Evaluate whether explanation displays improve perceived relevance, confidence, usefulness, completeness, understandability, and evidence visibility compared with score-only displays.

Secondary objectives:

- Compare attention-only displays with EHACM natural-language explanation displays.
- Identify whether natural-language explanations appear less visibly grounded than explicit attention evidence.

## 5. Study Design

Design:

- Minimal-risk, survey/annotation-style study.
- Within-subject design.
- Each participant evaluates all three display conditions across different items.
- Items are counterbalanced so a participant does not evaluate the same query under multiple conditions.

Conditions:

- `score_only`: query, retrieved memory, retrieval score.
- `attention_only`: query, retrieved memory, retrieval score, attention/provenance weights.
- `ehacm_explanation`: query, retrieved memory, retrieval score, EHACM explanation, provenance, memory-tier metadata.

Target sample:

- 30 adult non-expert participants.
- 30 items per participant.
- 900 total judgments.
- 300 judgments per display condition.

## 6. Participants

Inclusion criteria:

- Adult participants age 18 or older.
- Able to read English.
- Able to complete a short text judgment task.
- Voluntarily agrees to participate.

Exclusion criteria:

- Under age 18.
- Does not agree to participate.
- Unable to read the task language.

Recruitment population:

- General personal acquaintance/friend network.
- Non-expert participants; no specialized AI/NLP expertise required.

Vulnerable populations:

- The study does not target children, prisoners, pregnant people as a class, economically disadvantaged individuals, cognitively impaired individuals, patients, students in a dependent instructional relationship, employees in a dependent employment relationship, or any other vulnerable population.

## 7. Recruitment

Recruitment will use a short message sent through ordinary personal or professional communication channels. The recruitment message states:

- participation is voluntary,
- there is no payment,
- the task involves judging short text snippets,
- participants may stop at any time,
- the study will use anonymized participant IDs,
- no sensitive personal information is requested.

No pressure, penalty, or benefit is associated with participation or refusal.

## 8. Compensation

No payment, gift card, course credit, reimbursement, or other compensation is provided.

## 9. Consent Process

Participants receive an information sheet before beginning the task. The sheet describes:

- study purpose,
- task procedures,
- expected duration,
- voluntary nature,
- no compensation,
- risks and benefits,
- data collected,
- confidentiality protections,
- contact for questions,
- right to stop at any time.

Consent is documented by the participant proceeding to the task after reading the information sheet and affirming that they are age 18 or older and agree to participate. If the IRB requires signed consent, a signature line can be added.

## 10. Procedures

Each participant:

1. Reads the information/consent sheet.
2. Confirms they are at least 18 years old and voluntarily agree to participate.
3. Receives one participant packet, such as `P01_form_items.csv` or an equivalent Google Form.
4. Reviews 30 query and retrieved-memory pairs.
5. For each item, answers:
   - whether the retrieved memory is relevant to the query,
   - confidence from 1 to 5,
   - explanation usefulness from 1 to 5,
   - explanation completeness from 1 to 5,
   - explanation understandability from 1 to 5,
   - whether the shown evidence supports the judgment,
   - optional free-text comment.
6. Submits responses.

Participants are instructed not to use search engines, outside tools, or other people while answering.

## 11. Data Collected

Required response fields:

- anonymized participant ID,
- assignment/item ID,
- stimulus ID,
- condition,
- dataset label,
- relevance judgment,
- confidence rating,
- usefulness rating,
- completeness rating,
- understandability rating,
- evidence-present judgment.

Optional fields:

- free-text comment,
- decision/completion time if automatically recorded by the form tool.

Not collected for analysis:

- names,
- email addresses,
- phone numbers,
- postal addresses,
- IP addresses intentionally retained,
- demographic data,
- medical or mental-health data,
- financial data,
- government identifiers.

If a form platform temporarily records account or technical metadata, those fields will not be exported into the analysis dataset when avoidable and will not be reported.

## 12. Risks

The study is expected to be minimal risk. Possible risks include:

- mild boredom or fatigue from judging text items,
- mild discomfort if a benchmark snippet contains confusing or low-quality text,
- confidentiality risk if response data were mishandled.

Risk mitigations:

- short task length,
- no sensitive questions,
- no personal data requested,
- anonymized participant IDs,
- secure local storage,
- aggregate reporting only,
- optional free-text field,
- participants may stop at any time.

## 13. Benefits

There is no direct personal benefit to participants. The study may contribute to research on making AI memory systems more transparent and easier to evaluate.

## 14. Confidentiality

Responses are stored under anonymized IDs such as `P01`. Any operational recruitment/contact list, if used, will be kept separate from response data and will not be included in analysis files. Publications will report aggregate statistics only. No names or identifiable quotes will be published.

## 15. Data Storage and Retention

Data will be stored on password-protected researcher-controlled devices or accounts. Access is limited to the research team. De-identified analysis data may be retained for up to five years for reproducibility and audit. Operational contact records, if any, will be deleted after study completion or no later than 12 months after completion.

## 16. Data Sharing

Public sharing, if any, will include only de-identified aggregate summaries or anonymized stimulus/response data after review to remove free-text identifiers. Hidden answer keys and raw operational contact records will not be publicly shared.

## 17. Analysis Plan

Primary descriptive metrics:

- mean confidence,
- mean usefulness,
- mean completeness,
- mean understandability,
- relevance-yes rate,
- evidence-present rate.

Condition comparisons:

- `score_only` vs `attention_only`,
- `score_only` vs `ehacm_explanation`,
- `attention_only` vs `ehacm_explanation`.

The paper reports descriptive statistics. If inferential analysis is added, participant and stimulus should be treated as repeated/random factors where appropriate.

## 18. Publication Plan

Results may be included in a conference submission and related preprint or supplemental materials. Reporting will be aggregate and anonymized. The manuscript will state the IRB determination once received.

## 19. Conflict of Interest

No financial compensation is provided to participants. The PI and authors have an academic/research interest in evaluating the EHACM system.

## 20. Requested IRB Category

Requested category:

- Exempt/minimal-risk adult survey or benign behavioral/interface evaluation, if the committee agrees.

Alternative:

- Not-human-subjects-research determination if the committee determines that the activity does not collect private identifiable information about living individuals and is limited to interface/evaluation data.

