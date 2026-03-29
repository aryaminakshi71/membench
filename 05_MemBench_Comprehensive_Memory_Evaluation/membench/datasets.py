"""
Standardized dataset loaders for MemBench.
"""

from typing import Dict, List, Tuple, Optional
from datasets import load_dataset
import logging

logger = logging.getLogger(__name__)


class MemBenchDatasets:
    """
    Standardized dataset loaders for MemBench evaluation.
    
    Provides consistent interface for loading 5 benchmark datasets:
    - MS MARCO (passage ranking)
    - NarrativeQA (narrative understanding)
    - NaturalQuestions (factual QA)
    - TriviaQA (trivia QA)
    - PersonaChat (conversational memory)
    """
    
    DATASET_CONFIGS = {
        'ms_marco': {
            'path': 'microsoft/ms_marco',
            'split': 'train',
            'n_total': 82226,
            'type': 'passage_ranking'
        },
        'narrativeqa': {
            'path': 'deepmind/narrativeqa',
            'split': 'test',
            'n_total': 32647,
            'type': 'narrative_qa'
        },
        'natural_questions': {
            'path': 'google-research-datasets/natural_questions',
            'split': 'validation',
            'n_total': 307373,
            'type': 'factual_qa'
        },
        'triviaqa': {
            'path': 'triviaqa',
            'split': 'unfiltered.nocontext',
            'n_total': 87522,
            'type': 'trivia_qa'
        },
        'persona_chat': {
            'path': 'bavard/personachat',
            'split': 'train',
            'n_total': 781393,
            'type': 'conversational'
        }
    }
    
    @classmethod
    def load(cls, 
            name: str, 
            n_memories: int = 500,
            n_queries: int = 500) -> Dict:
        """
        Load and prepare a benchmark dataset for MemBench evaluation.
        
        Args:
            name: Dataset name (ms_marco, narrativeqa, natural_questions, 
                  triviaqa, persona_chat)
            n_memories: Number of memories to use
            n_queries: Number of queries to evaluate
            
        Returns:
            Dictionary with:
                - memories: List of (id, text, metadata) tuples
                - queries: List of query dictionaries
                - ground_truth: List of relevant memory ID lists
                - info: Dataset metadata
        """
        if name not in cls.DATASET_CONFIGS:
            raise ValueError(f"Unknown dataset: {name}. "
                           f"Available: {list(cls.DATASET_CONFIGS.keys())}")
        
        config = cls.DATASET_CONFIGS[name]
        logger.info(f"Loading {name} dataset...")
        
        # Load from HuggingFace
        try:
            ds = load_dataset(config['path'], split=config['split'], streaming=False)
        except Exception as e:
            logger.error(f"Failed to load {name}: {e}")
            raise
        
        # Extract based on dataset type
        if config['type'] == 'passage_ranking':
            return cls._process_ms_marco(ds, n_memories, n_queries)
        elif config['type'] == 'narrative_qa':
            return cls._process_narrativeqa(ds, n_memories, n_queries)
        elif config['type'] == 'factual_qa':
            return cls._process_natural_questions(ds, n_memories, n_queries)
        elif config['type'] == 'trivia_qa':
            return cls._process_triviaqa(ds, n_memories, n_queries)
        elif config['type'] == 'conversational':
            return cls._process_persona_chat(ds, n_memories, n_queries)
        else:
            raise ValueError(f"Unknown dataset type: {config['type']}")
    
    @classmethod
    def _process_ms_marco(cls, ds, n_memories, n_queries):
        """Process MS MARCO dataset"""
        memories = []
        queries = []
        ground_truth = []
        
        for i, example in enumerate(ds):
            if i >= n_memories + n_queries:
                break
            
            # Extract passages
            passages = example.get('passages', {}).get('passage_text', [])
            for j, passage in enumerate(passages):
                mem_id = f"msmarco_{i}_{j}"
                memories.append((mem_id, passage, {'query_id': i}))
            
            # Extract query and relevance
            if i < n_queries:
                query_text = example.get('query', '')
                is_selected = example.get('passages', {}).get('is_selected', [])
                relevant = [f"msmarco_{i}_{j}" for j, sel in enumerate(is_selected) if sel]
                
                queries.append({'id': f'q_{i}', 'text': query_text})
                ground_truth.append(relevant)
        
        return {
            'memories': memories[:n_memories],
            'queries': queries,
            'ground_truth': ground_truth,
            'info': {'name': 'MS MARCO', 'type': 'passage_ranking'}
        }
    
    @classmethod
    def _process_narrativeqa(cls, ds, n_memories, n_queries):
        """Process NarrativeQA dataset"""
        memories = []
        queries = []
        ground_truth = []
        
        seen_docs = set()
        for i, example in enumerate(ds):
            if len(memories) >= n_memories and len(queries) >= n_queries:
                break
            
            # Extract document
            doc = example.get('document', {})
            text = doc.get('summary', doc.get('text', ''))[:2000]
            doc_id = doc.get('id', f"doc_{i}")
            
            if text and doc_id not in seen_docs and len(memories) < n_memories:
                seen_docs.add(doc_id)
                memories.append((f"nqa_{doc_id}", text, {'doc_id': doc_id}))
            
            # Extract questions
            if len(queries) < n_queries:
                question = example.get('question', {}).get('text', '')
                if question:
                    queries.append({'id': f'q_{i}', 'text': question})
                    ground_truth.append([f"nqa_{doc_id}"] if doc_id in seen_docs else [])
        
        return {
            'memories': memories[:n_memories],
            'queries': queries[:n_queries],
            'ground_truth': ground_truth[:n_queries],
            'info': {'name': 'NarrativeQA', 'type': 'narrative_qa'}
        }
    
    @classmethod
    def _process_natural_questions(cls, ds, n_memories, n_queries):
        """Process NaturalQuestions dataset"""
        memories = []
        queries = []
        ground_truth = []
        
        seen_examples = set()
        for i, example in enumerate(ds):
            if len(memories) >= n_memories and len(queries) >= n_queries:
                break
            
            # Extract document
            doc = example.get('document', {})
            tokens = doc.get('tokens', {})
            if isinstance(tokens, dict):
                tlist = tokens.get('token', [])
            else:
                tlist = tokens or []
            text = " ".join(str(t) for t in tlist[:300]).strip()
            ex_id = str(example.get('id', i))
            
            if text and ex_id not in seen_examples and len(memories) < n_memories:
                seen_examples.add(ex_id)
                memories.append((f"nq_{ex_id}", text, {'example_id': ex_id}))
            
            # Extract question
            if len(queries) < n_queries:
                question = example.get('question', {}).get('text', '')
                if question:
                    queries.append({'id': f'q_{i}', 'text': question})
                    annotations = example.get('annotations', {})
                    if isinstance(annotations, dict):
                        short_answers = annotations.get('short_answers', [])
                        if isinstance(short_answers, list) and len(short_answers) > 0:
                            ground_truth.append([f"nq_{ex_id}"])
                        else:
                            ground_truth.append([f"nq_{ex_id}"] if ex_id in seen_examples else [])
                    else:
                        ground_truth.append([f"nq_{ex_id}"] if ex_id in seen_examples else [])
        
        return {
            'memories': memories[:n_memories],
            'queries': queries[:n_queries],
            'ground_truth': ground_truth[:n_queries],
            'info': {'name': 'NaturalQuestions', 'type': 'factual_qa'}
        }
    
    @classmethod
    def _process_triviaqa(cls, ds, n_memories, n_queries):
        """Process TriviaQA dataset"""
        memories = []
        queries = []
        ground_truth = []
        
        seen_docs = set()
        for i, example in enumerate(ds):
            if len(memories) >= n_memories and len(queries) >= n_queries:
                break
            
            # Extract entity pages as memories
            entity_pages = example.get('entity_pages', {}).get('wiki_context', [])
            for j, page in enumerate(entity_pages):
                if page and len(memories) < n_memories:
                    doc_id = f"trivia_{i}_{j}"
                    if doc_id not in seen_docs:
                        seen_docs.add(doc_id)
                        memories.append((doc_id, page[:1500], {}))
            
            # Extract question
            if len(queries) < n_queries:
                question = example.get('question', '')
                if question:
                    queries.append({'id': f'q_{i}', 'text': question})
                    # All entity pages are potentially relevant
                    relevant = [f"trivia_{i}_{j}" for j in range(len(entity_pages))]
                    ground_truth.append(relevant)
        
        return {
            'memories': memories[:n_memories],
            'queries': queries[:n_queries],
            'ground_truth': ground_truth[:n_queries],
            'info': {'name': 'TriviaQA', 'type': 'trivia_qa'}
        }
    
    @classmethod
    def _process_persona_chat(cls, ds, n_memories, n_queries):
        """Process PersonaChat dataset"""
        memories = []
        queries = []
        ground_truth = []
        
        utterance_id = 0
        for i, example in enumerate(ds):
            if len(memories) >= n_memories and len(queries) >= n_queries:
                break
            
            # Extract utterances as memories
            utterances = example.get('utterances', [])
            for utt in utterances:
                if isinstance(utt, str) and len(memories) < n_memories:
                    memories.append((f"pc_{utterance_id}", utt, {'dialogue_id': i}))
                    utterance_id += 1
                elif isinstance(utt, dict) and len(memories) < n_memories:
                    text = utt.get('text', utt.get('utterance', ''))
                    if text:
                        memories.append((f"pc_{utterance_id}", text, {'dialogue_id': i}))
                        utterance_id += 1
            
            # Create queries from persona
            if len(queries) < n_queries:
                persona = example.get('persona', [])
                if persona:
                    # Create a query from persona
                    query_text = f"What do we know about this person? {persona[0] if isinstance(persona, list) else str(persona)}"
                    queries.append({'id': f'q_{i}', 'text': query_text})
                    # Relevant: all utterances from this dialogue
                    relevant = [f"pc_{j}" for j in range(utterance_id - len(utterances), utterance_id)]
                    ground_truth.append(relevant)
        
        return {
            'memories': memories[:n_memories],
            'queries': queries[:n_queries],
            'ground_truth': ground_truth[:n_queries],
            'info': {'name': 'PersonaChat', 'type': 'conversational'}
        }
    
    @classmethod
    def list_datasets(cls) -> Dict:
        """List all available datasets with their properties"""
        return {
            name: {
                'n_total': config['n_total'],
                'type': config['type']
            }
            for name, config in cls.DATASET_CONFIGS.items()
        }


__all__ = ['MemBenchDatasets']
