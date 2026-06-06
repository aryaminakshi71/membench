# Paper 06: Explainable Collaborative Memory for Human-AI and Multi-Agent Systems

This is the **active merged paper folder** for the collaborative-memory line.

The current manuscript is:
- `tex/EHACM_Explainable_Memory_EMNLP2026.tex`

This folder now represents the merged scope of:
- former **Paper 06**: explainable human-AI collaborative memory
- former **Paper 07**: multi-agent collaborative memory

## What Is In This Folder

- `tex/`
  - active merged manuscript PDF and TeX source
- `code/`
  - main EHACM codebase
  - `merged_from_paper07/`: archived Paper 07 code snapshot retained inside the parent folder for GitHub sharing
- `results/`
  - run summaries and generated outputs used during development
- `metadata.json`
  - project metadata carried from the parent line

## GitHub Sharing Guidance

If this merged paper is shared publicly, this folder should be treated as the **single public repository root** for the `6+7` paper line.

The former `07_Collaborative_MultiAgent/` folder should be treated as archival only. The active scientific submission is the merged Paper 06 manuscript in this folder.

## Code Layout

- `code/models/explainable_human_ai_memory_model.py`
  - main explainable collaborative memory model
- `code/evaluation/run_full_publication_evaluation.py`
  - parent evaluation entry point
- `code/merged_from_paper07/models/multi_agent_memory.py`
  - retained multi-agent memory model from former Paper 07
- `code/merged_from_paper07/test_multi_agent_memory.py`
  - retained Paper 07 test entry

## Submission Title

`Explainable Collaborative Memory for Human-AI and Multi-Agent Systems`
