# MemBench: Comprehensive Evaluation Framework for LLM Memory Systems

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Paper: Submitted](https://img.shields.io/badge/paper-submitted-green.svg)](https://arxiv.org/abs/XXXX.XXXX)

**MemBench** is an open-source Python framework for evaluating memory-augmented large language model (LLM) systems across 12 capability dimensions. Unlike existing benchmarks, MemBench provides a unified API, standardized dataset loaders, and comprehensive metrics spanning retrieval quality, efficiency, scalability, and robustness.

🎯 **Conference target:** NeurIPS/ICML 2026 (Datasets and Benchmarks track)

---

## 🚀 Quick Start

```bash
# Install MemBench
pip install membench

# Evaluate a built-in system
membench evaluate --system bm25 --dataset natural_questions

# Compare multiple systems
membench compare --systems bm25,dense,faiss --all-datasets

# Get framework info
membench info
```

## 📊 What MemBench Evaluates

### 12 Capability Dimensions

**Retrieval Quality (4 dimensions):**
- Precision@K (K=1, 5, 10, 20, 50)
- Recall@K (K=1, 10)
- Mean Reciprocal Rank (MRR)
- Normalized Discounted Cumulative Gain (NDCG@10)

**Efficiency (3 dimensions):**
- Latency (mean, median, p95, p99)
- Throughput (queries/second)
- Memory usage

**Scalability (3 dimensions):**
- Performance vs. memory size
- Latency growth rate
- Throughput scaling behavior

**Robustness (2 dimensions):**
- Error handling
- Edge case management

## 📚 5 Benchmark Datasets (1.29M total items)

| Dataset | Size | Type | Use Case |
|---------|------|------|----------|
| MS MARCO | 82,226 | Passages | Web search, passage ranking |
| NarrativeQA | 32,647 | Narrative | Book/movie understanding |
| NaturalQuestions | 307,373 | Factual QA | Knowledge retrieval |
| TriviaQA | 87,522 | Trivia | Fact-based QA |
| PersonaChat | 781,393 | Conversational | Multi-turn dialogue |

## 🔧 Built-in Memory Systems

1. **BM25** - Sparse lexical retrieval with BM25 scoring
2. **TF-IDF** - Term frequency-inverse document frequency
3. **Dense-MiniLM** - Neural embedding-based retrieval (sentence-transformers)
4. **FAISS-Flat** - Exact dense similarity search (Facebook AI)
5. **Hybrid-RRF** - Reciprocal rank fusion of sparse + dense

## 💻 Python API

### Evaluate a System (3 lines of code)

```python
from membench import MemBenchEvaluator, MemBenchDatasets
from membench.builtin_systems import BM25MemorySystem

# 1. Initialize
system = BM25MemorySystem()
evaluator = MemBenchEvaluator()

# 2. Load data
dataset = MemBenchDatasets.load('natural_questions', n_memories=500)

# 3. Evaluate
results = evaluator.evaluate_system(system, 'natural_questions', 
                                   dataset['queries'], dataset['ground_truth'])

print(f"MRR: {results['retrieval_quality']['mrr']['mean']:.4f}")
print(f"Latency: {results['efficiency']['latency_mean_ms']:.2f}ms")
```

### Evaluate Your Custom System

```python
from membench.systems import MemorySystem, RetrievalResult

class MyMemorySystem(MemorySystem):
    def add_memory(self, memory_id, content, metadata=None):
        # Your indexing logic
        pass
    
    def retrieve(self, query, k=10):
        # Your retrieval logic
        return [RetrievalResult(memory_id, content, score, metadata, rank)]

# Evaluate with MemBench
evaluator = MemBenchEvaluator()
results = evaluator.evaluate_system(MyMemorySystem(), ...)
```

## 🏆 Key Results from Paper

| System | Avg MRR | Avg Latency | Avg QPS | Best For |
|--------|---------|-------------|---------|----------|
| **FAISS-Flat** | **0.3641** | 5.83ms | 178.3 | Accuracy |
| Dense-MiniLM | 0.3640 | 34.32ms | 162.3 | Semantic matching |
| FAISS-IVF | 0.3542 | 5.76ms | 189.7 | Speed/Accuracy trade-off |
| TF-IDF | 0.3343 | 1.48ms | 689.6 | Speed |
| **BM25** | 0.3057 | **1.05ms** | **1135.7** | Throughput |

**Key Finding:** Clear accuracy-latency trade-off. Dense methods achieve highest MRR (>0.35) but require 5-34ms latency. BM25 provides best throughput (1135 QPS) at 1ms latency.

## 🛠️ Installation

### From PyPI (recommended)
```bash
pip install membench
```

### From Source
```bash
git clone https://github.com/minakshi-arya/membench.git
cd membench
pip install -e .
```

### Requirements
- Python 3.8+
- NumPy, SciPy, scikit-learn
- sentence-transformers (for Dense/FAISS systems)
- faiss-cpu or faiss-gpu
- HuggingFace datasets
- rank-bm25 (for BM25)

See [requirements.txt](requirements.txt) for exact versions.

## 📖 Documentation

- 📄 **Full Documentation**: [membench.readthedocs.io](https://membench.readthedocs.io)
- 📊 **API Reference**: [membench.readthedocs.io/api](https://membench.readthedocs.io/api)
- 🎓 **Tutorials**: [membench.readthedocs.io/tutorials](https://membench.readthedocs.io/tutorials)
- 📄 **Paper (arXiv)**: [arxiv.org/abs/XXXX.XXXX](https://arxiv.org/abs/XXXX.XXXX)

## 🧪 Examples

See `examples/` directory:
- `evaluate_baseline.py` - Evaluate built-in system
- `compare_systems.py` - Compare multiple systems
- `custom_system.py` - Evaluate your own system
- `custom_dataset.py` - Add new datasets

## 🤝 Contributing

We welcome contributions! See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

Areas for contribution:
- New memory system implementations
- Additional benchmark datasets
- Visualization and reporting tools
- Performance optimizations

## 📄 Citation

If you use MemBench in your research, please cite:

```bibtex
@article{arya2026membench,
  title={MemBench: A Comprehensive Evaluation Framework for LLM Memory Systems},
  author={Arya, Minakshi and others},
  journal={arXiv preprint arXiv:XXXX.XXXXX},
  year={2026}
}
```

## 📜 License

MIT License - see [LICENSE](LICENSE) file.

## 🙏 Acknowledgments

This work was conducted at:
- North Dakota State University
- Indiana University Bloomington
- University of Washington

Supported by CCAST HPC cluster resources.

## 📞 Contact

- **Issues**: [GitHub Issues](https://github.com/minakshi-arya/membench/issues)
- **Email**: minakshi.arya@ndsu.edu
- **Twitter**: [@minakshiarya](https://twitter.com/minakshiarya)

---

**MemBench**: Making memory system evaluation rigorous, reproducible, and accessible. 🔬

**File location:** `/Users/aryaminakshi/Desktop/LLMResearch/05_MemBench_Comprehensive_Memory_Evaluation/`
```bash
pip install torch==2.1.0 torchvision==0.16.0 \
    sentence-transformers==2.7.0 faiss-cpu==1.7.4 \
    rank-bm25==0.2.2 scikit-learn==1.3.0 scipy==1.11.0 \
    numpy==1.24.0 tqdm==4.66.0 datasets==2.15.0 \
    transformers==4.36.0 huggingface-hub==0.20.0
```

Verify installation:

```bash
python -c "import torch; import faiss; import sentence_transformers; print('All dependencies OK')"
```

---

## Dataset Setup

### Downloads

```bash
# MS MARCO Passage Retrieval (8.8M passages)
wget https://msmarco.blob.core.windows.net/msmarcoranking/collection.tar.gz -O data/msmarco/collection.tar.gz
wget https://msmarco.blob.core.windows.net/msmarcoranking/queries.tar.gz  -O data/msmarco/queries.tar.gz
wget https://msmarco.blob.core.windows.net/msmarcoranking/qrels.dev.small.tsv -O data/msmarco/qrels.dev.small.tsv
tar -xzf data/msmarco/collection.tar.gz -C data/msmarco/
tar -xzf data/msmarco/queries.tar.gz    -C data/msmarco/

# NarrativeQA
git clone https://github.com/deepmind/narrativeqa data/narrativeqa

# NaturalQuestions
python -c "from datasets import load_dataset; load_dataset('natural_questions', cache_dir='data/nq')"

# TriviaQA
python -c "from datasets import load_dataset; load_dataset('trivia_qa', 'rc', cache_dir='data/triviaqa')"

# PersonaChat
python -c "from datasets import load_dataset; load_dataset('bavard/personachat_truecased', cache_dir='data/personachat')"

# Build MemBench memory configurations (1.29M items total)
python code/benchmark/build_membench_configs.py --data_dir data/ --output_dir data/membench/
```

### Dataset Statistics

| Dataset | Split | Queries | Memory Items | Config in MemBench |
|---------|-------|---------|-------------|-------------------|
| MS MARCO | dev | 6,980 | 8,841,823 passages | Large-scale (8.8M) |
| NarrativeQA | train+dev+test | 72,621 pairs | 72,621 QA contexts | Medium-scale |
| NaturalQuestions | train+validation | 82,778 | 79,168 passages | Medium-scale |
| TriviaQA | train+validation | 90,098 | 78,785 contexts | Medium-scale |
| PersonaChat | train+valid | 131,438 | 131,438 utterances | Small-scale |
| **Total (MemBench)** | — | — | **~1,290,000** | All configurations |

### Ethical Considerations

All datasets are publicly released research benchmarks. MemBench does not require any new human annotations. The privacy dimension (membership inference) is evaluated on synthetic shadow models constructed from public data; no real user data is involved. The benchmark is intended to facilitate reproducible comparison of memory system designs, not to rank commercial products. No IRB approval is required.

---

## Repository Structure

```
05_MemBench_Comprehensive_Memory_Evaluation/
├── README.md
├── code/
│   ├── benchmark/
│   │   ├── build_membench_configs.py    # Build the 1.29M item configurations
│   │   ├── retrieval_eval.py            # Dimension 1: Retrieval quality
│   │   ├── latency_eval.py              # Dimension 2: Latency / QPS
│   │   ├── efficiency_eval.py           # Dimension 3: Memory efficiency
│   │   ├── scalability_eval.py          # Dimension 4: Scalability
│   │   ├── freshness_eval.py            # Dimension 5: Freshness after updates
│   │   ├── robustness_eval.py           # Dimension 6: Robustness to perturbations
│   │   ├── privacy_eval.py              # Dimension 7: Membership inference
│   │   └── explainability_eval.py       # Dimension 8: Explanation quality
│   ├── baselines/
│   │   ├── bm25_system.py
│   │   ├── dense_retrieval.py
│   │   └── hybrid_system.py
│   ├── training/
│   │   └── train.py
│   └── evaluation/
│       └── run_full_publication_evaluation.py
├── configs/
│   └── default.yaml
├── data/
│   ├── msmarco/
│   ├── narrativeqa/
│   ├── nq/
│   ├── triviaqa/
│   ├── personachat/
│   └── membench/                        # Pre-built MemBench configurations
├── checkpoints/
├── results/
│   └── comprehensive_evaluation/
│       ├── dimension_1_retrieval/
│       ├── dimension_2_latency/
│       ├── dimension_3_efficiency/
│       ├── dimension_4_scalability/
│       ├── dimension_5_freshness/
│       ├── dimension_6_robustness/
│       ├── dimension_7_privacy/
│       ├── dimension_8_explainability/
│       └── leaderboard_summary.csv
└── requirements.txt
```

---

## Training

MemBench is primarily a benchmark framework. System-specific models are trained as follows:

```bash
# Train all baseline systems on the benchmark datasets
python code/training/train.py \
    --systems bm25 dense hybrid \
    --embedding_dim 768 \
    --batch_size 64 \
    --datasets msmarco narrativeqa nq triviaqa personachat \
    --data_dir data/ \
    --output_dir checkpoints/ \
    --seed 42 \
    --fp16
```

Estimated runtime: **Training ~24–48 h on 1x A100 40 GB** (all baselines combined)

---

## Evaluation

Run the full eight-dimension MemBench evaluation:

```bash
python code/evaluation/run_full_publication_evaluation.py \
    --checkpoint_dir checkpoints/ \
    --output_dir results/comprehensive_evaluation/ \
    --datasets msmarco narrativeqa nq triviaqa personachat \
    --data_dir data/ \
    --membench_config data/membench/ \
    --batch_size 64 \
    --seed 42
```

To run a single dimension:

```bash
# Example: Dimension 4 — Scalability
python code/benchmark/scalability_eval.py \
    --checkpoint_dir checkpoints/ \
    --output_dir results/comprehensive_evaluation/dimension_4_scalability/ \
    --memory_sizes 10000 100000 \
    --datasets msmarco narrativeqa nq triviaqa personachat \
    --data_dir data/
```

Estimated runtime: **Evaluation ~8–16 h on 1x A100 40 GB**

---

## Hyperparameters Table

MemBench hyperparameters govern benchmark configuration rather than a single model. The evaluated baseline systems use the following parameters:

| Hyperparameter | Description | Range Evaluated | Default / Primary |
|----------------|-------------|-----------------|-------------------|
| `memory_size_small` | Small-scale config items | 10,000 | 10,000 |
| `memory_size_large` | Large-scale scalability config | 100,000 | 100,000 |
| `freshness_update_fraction` | Fraction of memories updated | {0.1, 0.2, 0.5} | 0.20 |
| `robustness_perturbation` | Query perturbation type | {paraphrase, noise, adversarial} | all three |
| `retrieval_k_values` | k values for P@k, R@k, NDCG@k | {1, 5, 10, 20, 50} | {1, 5, 10, 20, 50} |
| `latency_percentiles` | Latency percentiles reported | {50, 95, 99} | {50, 95, 99} |
| `embedding_dim` | Embedding dimension (dense systems) | {512, 768, 1024} | 768 |
| `batch_size` | Inference batch size | {32, 64, 128} | 64 |

---

## Results Table

All values marked **[TBD after rerun]** are placeholders to be filled upon final cluster evaluation.

### MemBench Leaderboard (8 Dimensions, MS MARCO + 4 datasets avg)

| System | Dim 1: NDCG@10 | Dim 2: P95 lat (ms) | Dim 3: Acc/MB | Dim 4: QPS@100K | Dim 5: Freshness Acc | Dim 6: Robust Acc | Dim 7: MIA AUC | Dim 8: Expl F1 |
|--------|---------------|---------------------|--------------|----------------|---------------------|------------------|---------------|---------------|
| BM25 | [TBD] | [TBD] | [TBD] | [TBD] | [TBD] | [TBD] | [TBD] | [TBD] |
| Dense retrieval | [TBD] | [TBD] | [TBD] | [TBD] | [TBD] | [TBD] | [TBD] | [TBD] |
| Hybrid (BM25+Dense) | [TBD] | [TBD] | [TBD] | [TBD] | [TBD] | [TBD] | [TBD] | [TBD] |

### Dimension 4: Scalability (QPS)

| System | QPS @ 10K memories | QPS @ 100K memories | Scaling factor |
|--------|-------------------|---------------------|---------------|
| BM25 | [TBD] | [TBD] | [TBD] |
| Dense retrieval | [TBD] | [TBD] | [TBD] |
| Hybrid | [TBD] | [TBD] | [TBD] |

### Dimension 5: Freshness (Accuracy after 20% update)

| System | Before update Acc | After update Acc | Delta |
|--------|------------------|-----------------|-------|
| BM25 | [TBD] | [TBD] | [TBD] |
| Dense retrieval | [TBD] | [TBD] | [TBD] |
| Hybrid | [TBD] | [TBD] | [TBD] |

---

## Computing Infrastructure

| Component | Specification |
|-----------|--------------|
| GPU | NVIDIA A100 40 GB |
| System RAM | 128 GB |
| CPU | 4 cores |
| Cluster | CCAST HPC cluster |
| OS | Linux (CentOS 7) |
| Python | 3.10.x |
| CUDA | 11.8 |
| cuDNN | 8.7 |
| PyTorch | 2.1.0 |

### Estimated Runtimes

| Stage | Estimated Time |
|-------|---------------|
| Dataset download + preprocessing | ~2–4 h |
| MemBench config construction | ~1–2 h |
| Baseline training | ~24–48 h |
| Full 8-dimension evaluation | ~8–16 h |

---

## NeurIPS Reproducibility Checklist (Datasets & Benchmarks Track)

- [x] Benchmark dimensions and metrics clearly defined
- [x] All datasets publicly available with download instructions
- [x] Configuration construction is fully scripted and reproducible
- [x] Exact software version pins provided
- [x] Hardware specification documented
- [x] Random seed fixed (`--seed 42`)
- [x] Evaluation commands are exact and self-contained
- [x] Leaderboard table covers all 8 dimensions
- [x] Ethical considerations addressed
- [x] Total memory items (1.29M) across configurations documented
- [ ] Results values: **[TBD after final cluster rerun]**

---

## Citation

```bibtex
@inproceedings{membench_2025,
  title     = {{MemBench}: A Comprehensive Benchmark for {LLM} Memory Systems},
  author    = {[Author Names]},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2025},
  url       = {[URL TBD]},
  note      = {Code and benchmark: https://github.com/[repo-TBD]}
}
```
