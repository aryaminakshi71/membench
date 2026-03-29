"""
Data loading utilities for datasets.
"""

import json
import os
import pandas as pd
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from datasets import load_dataset
import sys
import logging
import signal

# Add shared evaluation framework to path for dataset downloader
_shared_framework_path = Path(__file__).parent.parent.parent.parent / "shared_evaluation_framework"
if _shared_framework_path.exists():
    sys.path.insert(0, str(_shared_framework_path))
    try:
        from dataset_downloader import auto_download_dataset, ensure_datasets_installed
        HAS_DOWNLOADER = True
    except ImportError:
        HAS_DOWNLOADER = False
else:
    HAS_DOWNLOADER = False

logger = logging.getLogger(__name__)

# Timeout for dataset loading operations (in seconds)
DATASET_LOAD_TIMEOUT = 300  # 5 minutes max for dataset loading


def _extract_memories_from_hf_dataset(dataset) -> List[Tuple[str, str]]:
    """Extract memories from HuggingFace dataset."""
    memories = []
    import hashlib
    import re

    def _item_to_memory(item):
        text = None
        mem_id = None

        # MS MARCO v1.1 structure
        if "passages" in item and isinstance(item["passages"], dict):
            passage_texts = item["passages"].get("passage_text", [])
            if isinstance(passage_texts, list) and len(passage_texts) > 0:
                first = passage_texts[0]
                text = first if isinstance(first, str) else str(first)
                mem_id = item.get("query_id") or item.get("id")

        # Common direct text fields
        if not text:
            text = (
                item.get("passage")
                or item.get("text")
                or item.get("passages")
                or item.get("query")
                or ""
            )
            mem_id = item.get("id") or item.get("_id") or item.get("query_id")

        # NarrativeQA-like structure
        if not text and "document" in item:
            doc = item["document"]
            if isinstance(doc, dict):
                summary = doc.get("summary")
                summary_text = summary.get("text") if isinstance(summary, dict) else None
                text = doc.get("text") or summary_text or doc.get("summary") or doc.get("document") or ""
            else:
                text = str(doc) if doc else ""
            mem_id = item.get("id") or mem_id

        # Natural Questions structure
        if not text and "question" in item and "document" in item:
            question_obj = item.get("question") or {}
            q_text = ""
            if isinstance(question_obj, dict):
                q_text = question_obj.get("text") or ""
                if not q_text:
                    q_tokens = question_obj.get("tokens")
                    if isinstance(q_tokens, list):
                        q_text = " ".join(str(t) for t in q_tokens[:128] if str(t).strip())
            elif question_obj:
                q_text = str(question_obj)

            doc_obj = item.get("document") or {}
            doc_title = doc_obj.get("title") if isinstance(doc_obj, dict) else ""
            doc_text = ""
            if isinstance(doc_obj, dict):
                tokens = doc_obj.get("tokens")
                if isinstance(tokens, dict):
                    token_values = tokens.get("token") or tokens.get("text") or []
                    is_html = tokens.get("is_html")
                    if isinstance(token_values, list) and token_values:
                        if isinstance(is_html, list) and len(is_html) == len(token_values):
                            cleaned_tokens = [str(t) for t, h in zip(token_values, is_html) if (not h) and str(t).strip()]
                        else:
                            cleaned_tokens = [str(t) for t in token_values if str(t).strip()]
                        doc_text = " ".join(cleaned_tokens[:1500])

                if not doc_text:
                    html = doc_obj.get("html")
                    if isinstance(html, str) and html.strip():
                        doc_text = re.sub(r"<[^>]+>", " ", html)
                        doc_text = " ".join(doc_text.split())

            if q_text and doc_text:
                prefix = f"{doc_title}. " if doc_title else ""
                text = f"Q: {q_text}\nContext: {prefix}{doc_text[:4000]}"
                mem_id = item.get("id") or mem_id

        # Additional long-context aliases
        if not text:
            text = item.get("context") or item.get("story") or item.get("article") or item.get("document_text") or ""

        # QA-style datasets (TriviaQA, TruthfulQA, etc.)
        if not text:
            q = item.get("question") or item.get("query")
            a = (
                item.get("answer")
                or item.get("answers")
                or item.get("best_answer")
                or item.get("answer_text")
                or item.get("target")
                or item.get("response")
            )
            if q and a:
                if isinstance(a, dict):
                    a = a.get("value") or a.get("text") or str(a)
                if isinstance(a, list):
                    a = a[0] if a else ""
                text = f"Q: {q}\\nA: {a}"
                mem_id = item.get("id") or item.get("question_id") or item.get("qid")

        # Generic fallback text field
        if not text:
            for key in ["text", "content", "body", "passage"]:
                if key in item and isinstance(item[key], str) and len(item[key]) > 10:
                    text = item[key]
                    break

        if text and len(str(text).strip()) > 0:
            text = str(text).strip()
            if not mem_id:
                mem_id = f"mem_{hashlib.md5(text.encode()).hexdigest()[:12]}"
            return str(mem_id), text
        return None

    # Handle DatasetDict
    if isinstance(dataset, dict):
        for _, split_data in dataset.items():
            for item in split_data:
                mem = _item_to_memory(item)
                if mem:
                    memories.append(mem)
    else:
        for item in dataset:
            mem = _item_to_memory(item)
            if mem:
                memories.append(mem)

    return memories

def load_dataset_from_path(
    dataset_path: str,
    split: str = "train"
) -> List[Tuple[str, str]]:
    """
    Load dataset from local path.
    Supports HuggingFace datasets (from disk), JSON, JSONL, CSV.
    Automatically downloads from HuggingFace if dataset not found.
    
    Args:
        dataset_path: Path to dataset directory
        split: Dataset split to load
        
    Returns:
        List of (memory_id, text) tuples
    """
    from datasets import Dataset, concatenate_datasets, load_from_disk
    
    original_path = dataset_path
    dataset_path = Path(dataset_path)

    def _load_split_from_dir(split_dir: Path):
        if not split_dir.exists() or not split_dir.is_dir():
            return None
        try:
            dataset = load_from_disk(str(split_dir))
            return _extract_memories_from_hf_dataset(dataset)
        except Exception as e:
            logger.warning(f"Failed to load as HuggingFace dataset split dir: {e}")

        try:
            arrow_files = sorted(split_dir.glob("*.arrow"))
            if arrow_files:
                parts = [Dataset.from_file(str(p)) for p in arrow_files]
                dataset = parts[0] if len(parts) == 1 else concatenate_datasets(parts)
                logger.info(f"Loaded dataset from raw Arrow shards: {split_dir}")
                return _extract_memories_from_hf_dataset(dataset)
        except Exception as e:
            logger.warning(f"Failed to load Arrow shards from {split_dir}: {e}")
        return None
    
    # Resolve relative paths
    if not dataset_path.is_absolute():
        # Many configs use paths like "../../shared_datasets/..." relative to the *code* dir.
        # Other callers use "dataset/..." relative to the project root.
        # To be robust to CWD differences, try both bases and pick the first that exists.
        code_dir = Path(__file__).resolve().parents[1]  # .../<project>/code
        project_root = Path(__file__).resolve().parents[2]  # .../<project>
        cand_code = (code_dir / original_path).resolve()
        cand_root = (project_root / original_path).resolve()
        dataset_path = cand_code if cand_code.exists() else cand_root

    shared_root = os.environ.get("LLMRESEARCH_SHARED_DATASETS_DIR", "").strip()
    if shared_root and "shared_datasets" in dataset_path.parts and not dataset_path.exists():
        try:
            idx = dataset_path.parts.index("shared_datasets")
            dataset_path = (Path(shared_root) / Path(*dataset_path.parts[idx + 1 :])).resolve()
        except ValueError:
            pass
    # Common alias: ".../ms_marco/v1.1" while the local folder is just ".../ms_marco/".
    if not dataset_path.exists() and dataset_path.name.startswith("v") and dataset_path.parent.exists():
        dataset_path = dataset_path.parent

    loaded_split = _load_split_from_dir(dataset_path / split)
    if loaded_split is not None:
        return loaded_split

    if dataset_path.exists():
        nested_split_infos = sorted(dataset_path.rglob(f"{split}/dataset_info.json"))
        for info_file in nested_split_infos:
            split_dir = info_file.parent
            loaded_split = _load_split_from_dir(split_dir)
            if loaded_split is not None:
                logger.info(f"Using nested split directory for '{split}': {split_dir}")
                return loaded_split
    
    # Try HuggingFace dataset format (from disk)
    if dataset_path.exists() and (dataset_path / "dataset_info.json").exists():
        try:
            dataset = load_from_disk(str(dataset_path))
            # Handle DatasetDict
            if isinstance(dataset, dict):
                if split in dataset:
                    dataset = dataset[split]
                else:
                    # Use first available split
                    dataset = list(dataset.values())[0]
            # Extract memories
            return _extract_memories_from_hf_dataset(dataset)
        except Exception as e:
            import logging
            logging.warning(f"Failed to load as HuggingFace dataset: {e}")
    
    # Try different file formats
    if (dataset_path / f"{split}.json").exists():
        with open(dataset_path / f"{split}.json", 'r') as f:
            data = json.load(f)
            return prepare_retrieval_dataset(data)
    elif (dataset_path / f"{split}.jsonl").exists():
        data = []
        with open(dataset_path / f"{split}.jsonl", 'r') as f:
            for line in f:
                data.append(json.loads(line))
        return prepare_retrieval_dataset(data)
    elif (dataset_path / f"{split}.csv").exists():
        df = pd.read_csv(dataset_path / f"{split}.csv")
        return prepare_retrieval_dataset(df.to_dict('records'))
    
    # Check for alternate splits if default split not found
    if split == "train":
        for alt_split in ["validation", "valid", "test"]:
            if (dataset_path / f"{alt_split}.json").exists():
                logger.info(f"Using alternate split '{alt_split}' instead of '{split}'")
                with open(dataset_path / f"{alt_split}.json", 'r') as f:
                    data = json.load(f)
                    return prepare_retrieval_dataset(data)
            elif (dataset_path / f"{alt_split}.jsonl").exists():
                logger.info(f"Using alternate split '{alt_split}' instead of '{split}'")
                data = []
                with open(dataset_path / f"{alt_split}.jsonl", 'r') as f:
                    for line in f:
                        data.append(json.loads(line))
                return prepare_retrieval_dataset(data)
            elif (dataset_path / f"{alt_split}.csv").exists():
                logger.info(f"Using alternate split '{alt_split}' instead of '{split}'")
                df = pd.read_csv(dataset_path / f"{alt_split}.csv")
                return prepare_retrieval_dataset(df.to_dict('records'))
            # Check for HF disk format for alt split
            elif (dataset_path / alt_split / "dataset_info.json").exists():
                logger.info(f"Using alternate split '{alt_split}' instead of '{split}'")
                try:
                    dataset = load_from_disk(str(dataset_path / alt_split))
                    return _extract_memories_from_hf_dataset(dataset)
                except Exception as e:
                    logger.warning(f"Failed to load as HuggingFace dataset split dir: {e}")

    else:
        # Try to find any data files in the directory
        for ext in ['.json', '.jsonl', '.csv']:
            files = list(dataset_path.glob(f"*{ext}"))
            if files:
                if ext == '.json':
                    with open(files[0], 'r') as f:
                        data = json.load(f)
                        return prepare_retrieval_dataset(data)
                elif ext == '.jsonl':
                    data = []
                    with open(files[0], 'r') as f:
                        for line in f:
                            data.append(json.loads(line))
                    return prepare_retrieval_dataset(data)
                elif ext == '.csv':
                    df = pd.read_csv(files[0])
                    return prepare_retrieval_dataset(df.to_dict('records'))
        
        # Dataset not found - try auto-downloading
        logger.warning(f"Dataset not found at {dataset_path}/{split}")
        
        if HAS_DOWNLOADER:
            logger.info("🔄 Attempting to auto-download dataset...")
            # Extract dataset name from path - handle MS MARCO v1.1 case
            dataset_name = dataset_path.name
            # If name is a version number (like "v1.1"), use parent directory name
            if dataset_name.startswith("v") and dataset_path.parent.name in ["ms_marco", "msmarco"]:
                dataset_name = dataset_path.parent.name
            elif not dataset_name or dataset_name in ["train", "validation", "test"]:
                dataset_name = dataset_path.parent.name
            
            project_root = Path.cwd().parent if Path.cwd().name == "code" else Path.cwd()
            project_datasets_dir = project_root / "dataset" if (project_root / "dataset").exists() else None
            
            downloaded_path = auto_download_dataset(
                dataset_name,
                dataset_path,
                project_datasets_dir
            )
            
            if downloaded_path:
                logger.info(f"✅ Using downloaded dataset at: {downloaded_path}")
                # Try loading from downloaded location
                if (downloaded_path / "dataset_info.json").exists():
                    try:
                        dataset = load_from_disk(str(downloaded_path))
                        if isinstance(dataset, dict):
                            if split in dataset:
                                dataset = dataset[split]
                            else:
                                dataset = list(dataset.values())[0]
                        return _extract_memories_from_hf_dataset(dataset)
                    except Exception as e:
                        logger.warning(f"Failed to load downloaded dataset: {e}")
                elif (downloaded_path / split).exists() and (downloaded_path / split / "dataset_info.json").exists():
                    try:
                        dataset = load_from_disk(str(downloaded_path / split))
                        return _extract_memories_from_hf_dataset(dataset)
                    except Exception as e:
                        logger.warning(f"Failed to load downloaded dataset split: {e}")
        
        raise FileNotFoundError(f"Dataset not found at {dataset_path}/{split} and auto-download failed")


    # Generic fallback for unresolved dataset paths/splits.
    # This covers the common `split == "train"` path where we exhausted
    # alternate split checks but still found no loadable files.
    logger.warning(f"Dataset not found at {dataset_path}/{split}")

    if HAS_DOWNLOADER:
        logger.info("🔄 Attempting to auto-download dataset...")
        dataset_name = dataset_path.name
        if dataset_name.startswith("v") and dataset_path.parent.name in ["ms_marco", "msmarco"]:
            dataset_name = dataset_path.parent.name
        elif not dataset_name or dataset_name in ["train", "validation", "test"]:
            dataset_name = dataset_path.parent.name

        project_root = Path.cwd().parent if Path.cwd().name == "code" else Path.cwd()
        project_datasets_dir = project_root / "dataset" if (project_root / "dataset").exists() else None

        downloaded_path = auto_download_dataset(dataset_name, dataset_path, project_datasets_dir)

        if downloaded_path:
            logger.info(f"✅ Using downloaded dataset at: {downloaded_path}")
            if (downloaded_path / "dataset_info.json").exists():
                try:
                    dataset = load_from_disk(str(downloaded_path))
                    if isinstance(dataset, dict):
                        if split in dataset:
                            dataset = dataset[split]
                        else:
                            dataset = list(dataset.values())[0]
                    return _extract_memories_from_hf_dataset(dataset)
                except Exception as e:
                    logger.warning(f"Failed to load downloaded dataset: {e}")
            elif (downloaded_path / split).exists() and (downloaded_path / split / "dataset_info.json").exists():
                try:
                    dataset = load_from_disk(str(downloaded_path / split))
                    return _extract_memories_from_hf_dataset(dataset)
                except Exception as e:
                    logger.warning(f"Failed to load downloaded dataset split: {e}")

    raise FileNotFoundError(f"Dataset not found at {dataset_path}/{split} and auto-download failed")


class TimeoutError(Exception):
    """Raised when a dataset operation times out."""
    pass


def _timeout_handler(signum, frame):
    """Signal handler for timeout."""
    raise TimeoutError("Dataset loading timed out")


def load_with_timeout(dataset_name: str, split: Optional[str] = None, cache_dir: Optional[str] = None, timeout: int = DATASET_LOAD_TIMEOUT):
    """
    Load dataset with a timeout to prevent indefinite hanging.

    Args:
        dataset_name: Hugging Face dataset name
        split: Dataset split
        cache_dir: Cache directory
        timeout: Timeout in seconds (default: 300 = 5 minutes)

    Returns:
        Loaded dataset

    Raises:
        TimeoutError: If loading takes longer than timeout
    """
    # Set the signal alarm for timeout
    signal.signal(signal.SIGALRM, _timeout_handler)
    signal.alarm(timeout)

    try:
        if split:
            dataset = load_dataset(dataset_name, split=split, cache_dir=cache_dir)
        else:
            dataset = load_dataset(dataset_name, cache_dir=cache_dir)
        return dataset
    finally:
        # Cancel the alarm
        signal.alarm(0)


def load_hf_dataset(
    dataset_name: str,
    split: Optional[str] = None,
    cache_dir: Optional[str] = None
) -> List[Dict]:
    """
    Load dataset from Hugging Face with timeout protection.

    Args:
        dataset_name: Hugging Face dataset name
        split: Dataset split (default: all splits)
        cache_dir: Cache directory

    Returns:
        List of data samples or dict of splits

    Raises:
        TimeoutError: If loading takes longer than DATASET_LOAD_TIMEOUT
    """
    logger.info(f"Loading HuggingFace dataset '{dataset_name}' (split={split}) with {DATASET_LOAD_TIMEOUT}s timeout...")

    try:
        dataset = load_with_timeout(dataset_name, split, cache_dir)
        signal.alarm(0)  # Cancel any pending alarm
    except TimeoutError:
        signal.alarm(0)
        raise TimeoutError(
            f"Dataset '{dataset_name}' loading timed out after {DATASET_LOAD_TIMEOUT} seconds. "
            f"Check network connection or use pre-downloaded datasets."
        )

    if split:
        return list(dataset)
    else:
        return {k: list(v) for k, v in dataset.items()}


def prepare_qa_dataset(
    data: List[Dict],
    question_key: str = "question",
    answer_key: str = "answer",
    context_key: Optional[str] = None
) -> List[Tuple[str, str, Optional[str]]]:
    """
    Prepare QA dataset for memory retrieval.
    
    Args:
        data: Raw dataset
        question_key: Key for questions
        answer_key: Key for answers
        context_key: Optional key for context
        
    Returns:
        List of (question, answer, context) tuples
    """
    prepared = []
    
    for item in data:
        question = item.get(question_key, "")
        answer = item.get(answer_key, "")
        context = item.get(context_key) if context_key else None
        
        if question and answer:
            prepared.append((question, answer, context))
    
    return prepared


def prepare_retrieval_dataset(
    data: List[Dict],
    text_key: str = "text",
    id_key: Optional[str] = None
) -> List[Tuple[str, str]]:
    """
    Prepare dataset for retrieval (passages, documents, etc.).
    
    Args:
        data: Raw dataset
        text_key: Key for text content
        id_key: Key for ID (default: use index)
        
    Returns:
        List of (id, text) tuples
    """
    prepared = []
    
    for i, item in enumerate(data):
        text = item.get(text_key, "")
        mem_id = item.get(id_key, f"mem_{i}") if id_key else f"mem_{i}"
        
        if text:
            prepared.append((mem_id, text))
    
    return prepared


def prepare_memories(dataset_path: str, max_memories=None):
    """Prepare memories from dataset path (compatibility wrapper)."""
    memories = load_dataset_from_path(dataset_path)
    if max_memories:
        memories = memories[:max_memories]
    return memories
