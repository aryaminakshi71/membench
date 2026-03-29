# MemBench Quick Start Guide

## Installation

### Option 1: From PyPI (Recommended)
```bash
pip install membench
```

### Option 2: From Source
```bash
git clone https://github.com/minakshi-arya/membench.git
cd membench
pip install -e .
```

### Verify Installation
```bash
membench info
```

## Basic Usage

### 1. Evaluate a Built-in System

```bash
# Evaluate BM25 on NaturalQuestions
membench evaluate --system bm25 --dataset natural_questions

# With custom parameters
membench evaluate --system dense --dataset ms_marco --n-memories 1000 --n-queries 500

# Generate all report formats
membench evaluate --system faiss --dataset natural_questions --report-format all
```

### 2. Compare Multiple Systems

```bash
# Compare BM25 vs Dense vs FAISS
membench compare --systems bm25,dense,faiss --datasets ms_marco,natural_questions

# With visualization
membench compare --systems bm25,tfidf,dense,faiss --all-datasets --visualize
```

### 3. Python API

```python
from membench import MemBenchEvaluator, MemBenchDatasets
from membench.builtin_systems import BM25MemorySystem

# Initialize
system = BM25MemorySystem()
evaluator = MemBenchEvaluator()

# Load dataset
dataset = MemBenchDatasets.load('natural_questions', n_memories=500, n_queries=500)

# Add memories
for mem_id, content, metadata in dataset['memories']:
    system.add_memory(mem_id, content, metadata)

# Evaluate
results = evaluator.evaluate_system(
    system, 
    'natural_questions',
    dataset['queries'], 
    dataset['ground_truth']
)

# Print results
print(f"MRR: {results['retrieval_quality']['mrr']['mean']:.4f}")
print(f"Latency: {results['efficiency']['latency_mean_ms']:.2f}ms")
print(f"Throughput: {results['efficiency']['throughput_qps']:.1f} QPS")
```

### 4. Evaluate Your Custom System

```python
from membench.systems import MemorySystem, RetrievalResult
from typing import List, Dict, Any

class MyMemorySystem(MemorySystem):
    def __init__(self):
        super().__init__("MySystem")
        self.memories = {}
        
    def add_memory(self, memory_id: str, content: str, metadata: Dict = None):
        # Your indexing logic here
        self.memories[memory_id] = {
            'content': content,
            'metadata': metadata or {},
            'embedding': self.encode(content)
        }
    
    def retrieve(self, query: str, k: int = 10) -> List[RetrievalResult]:
        # Your retrieval logic here
        query_vec = self.encode(query)
        scores = []
        for mem_id, data in self.memories.items():
            score = self.similarity(query_vec, data['embedding'])
            scores.append((mem_id, data['content'], data['metadata'], score))
        
        # Sort and return top-k
        scores.sort(key=lambda x: x[3], reverse=True)
        return [
            RetrievalResult(
                memory_id=mem_id,
                content=content,
                score=score,
                metadata=metadata,
                rank=rank
            )
            for rank, (mem_id, content, metadata, score) 
            in enumerate(scores[:k], 1)
        ]
    
    def get_stats(self) -> Dict[str, Any]:
        return {
            'n_memories': len(self.memories),
            'index_type': 'Custom'
        }

# Evaluate with MemBench
evaluator = MemBenchEvaluator()
results = evaluator.evaluate_system(
    MyMemorySystem(),
    'natural_questions',
    queries,
    ground_truth
)
```

## Available Commands

### List Datasets
```bash
membench list-datasets
```

### Get Framework Info
```bash
membench info
```

### Generate Reports from Results
```bash
membench report results.json --format latex
membench report results.json --format markdown -o report.md
membench report results.json --format summary
```

## Available Systems

- **bm25**: BM25 sparse lexical retrieval
- **tfidf**: TF-IDF term frequency retrieval  
- **dense**: Dense neural embedding (all-MiniLM-L6-v2)
- **faiss**: FAISS exact dense similarity search
- **hybrid**: Reciprocal rank fusion of BM25 + Dense

## Available Datasets

- **ms_marco**: 82,226 passages (web search)
- **narrativeqa**: 32,647 passages (narrative understanding)
- **natural_questions**: 307,373 passages (factual QA)
- **triviaqa**: 87,522 passages (trivia QA)
- **persona_chat**: 781,393 utterances (conversational)

## Examples

See the `examples/` directory for complete working examples:

- `evaluate_baseline.py`: Evaluate built-in systems
- `compare_systems.py`: Compare multiple systems
- `custom_system.py`: Evaluate your own system

## Troubleshooting

### Import Errors
If you get import errors, ensure you're in the correct directory:
```bash
cd /path/to/membench
pip install -e .
```

### Dataset Loading Issues
If datasets fail to load, check your internet connection or try:
```python
# Use offline mode if datasets are cached
export HF_DATASETS_OFFLINE=1
```

### Memory Issues
For large datasets, reduce n_memories:
```bash
membench evaluate --system bm25 --dataset natural_questions --n-memories 100
```

## Next Steps

1. **Read the paper**: See the full methodology and results
2. **Check examples**: `examples/` directory has working code
3. **Read API docs**: Full API reference at membench.readthedocs.io
4. **Contribute**: Submit issues and PRs on GitHub

## Support

- **Issues**: https://github.com/minakshi-arya/membench/issues
- **Documentation**: https://membench.readthedocs.io
- **Email**: minakshi.arya@ndsu.edu
