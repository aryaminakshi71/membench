"""
Load and prepare datasets for experiments.
"""

from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent))

from datasets import load_dataset, load_from_disk
from utils.data_loader import prepare_retrieval_dataset
from utils.logger import setup_logger
import json

logger = setup_logger("data_preparation")


def load_ms_marco(dataset_path: str):
    """Load MS MARCO dataset."""
    logger.info("Loading MS MARCO dataset...")
    
    try:
        dataset_path_obj = Path(dataset_path)
        dataset = None
        
        # Try loading from disk first - check exact path
        if dataset_path_obj.exists():
            try:
                dataset = load_from_disk(str(dataset_path_obj))
                logger.info(f"✅ Loaded MS MARCO from disk: {dataset_path}")
            except Exception as e:
                logger.warning(f"Could not load from disk format: {e}")
                # Try loading from Hugging Face instead
                dataset = None
        
        # If exact path doesn't exist, search recursively for v1.1 directory (CCAST: ms_marco/ms_marco/v1.1/0.0.0/)
        if dataset is None and not dataset_path_obj.exists():
            # Search in parent directory (ms_marco) for v1.1 subdirectory
            parent_dir = dataset_path_obj.parent
            if parent_dir.exists() and parent_dir.name == "ms_marco":
                # Search recursively for v1.1 directory
                v1_1_paths = list(parent_dir.rglob("v1.1"))
                if v1_1_paths:
                    v1_1_path = v1_1_paths[0]  # Use first found
                    # Try loading from v1.1 directly
                    try:
                        dataset = load_from_disk(str(v1_1_path))
                        logger.info(f"✅ Loaded MS MARCO from disk (found at nested path): {v1_1_path}")
                    except Exception as e:
                        # If v1.1 doesn't work, try v1.1/0.0.0 (CCAST structure)
                        v1_1_0_0_0 = v1_1_path / "0.0.0"
                        if v1_1_0_0_0.exists():
                            try:
                                dataset = load_from_disk(str(v1_1_0_0_0))
                                logger.info(f"✅ Loaded MS MARCO from disk (found at CCAST path): {v1_1_0_0_0}")
                            except Exception as e2:
                                logger.warning(f"Could not load from nested path {v1_1_0_0_0}: {e2}")
                                dataset = None
                        else:
                            logger.warning(f"Could not load from nested path {v1_1_path}: {e}")
                            dataset = None
        
        # If not loaded from disk, try Hugging Face
        if dataset is None:
            try:
                dataset = load_dataset("ms_marco", "v1.1", cache_dir=str(dataset_path_obj.parent))
                logger.info("✅ Loaded MS MARCO from Hugging Face")
            except Exception as e:
                logger.warning(f"Could not load from Hugging Face: {e}")
                # Try streaming
                try:
                    dataset = load_dataset("ms_marco", "v1.1", streaming=True)
                    logger.info("✅ Loaded MS MARCO from Hugging Face (streaming)")
                except Exception as e2:
                    logger.error(f"Could not load MS MARCO: {e2}")
                    return []
        
        # Prepare for retrieval
        memories = []
        import hashlib
        
        if isinstance(dataset, dict):
            # DatasetDict
            for split_name, split_data in dataset.items():
                logger.info(f"  Processing {split_name} split...")
                split_count = 0
                for item in split_data:
                                        # MS MARCO v1.1 structure: has 'passages' field which is a dict with 'passage_text' list
                    # Also try direct fields
                    passage = None
                    
                    # Try MS MARCO v1.1 structure first - this is the correct structure
                    if "passages" in item and isinstance(item["passages"], dict):
                        # MS MARCO v1.1 format: passages is a dict with passage_text as list
                        passage_texts = item["passages"].get("passage_text", [])
                        if isinstance(passage_texts, list) and len(passage_texts) > 0:
                            # Handle list of strings or list of dicts
                            if isinstance(passage_texts[0], str):
                                # List of strings - take first or join all
                                passage = passage_texts[0]
                                # For better coverage, could join all passages
                                if len(passage_texts) > 1:
                                    all_texts = [p for p in passage_texts if isinstance(p, str) and len(p) > 10]
                                    if all_texts:
                                        passage = " ".join(all_texts[:5])  # Join up to 5 passages
                            elif isinstance(passage_texts[0], dict):
                                # List of dicts - extract text field
                                passage = passage_texts[0].get("text", str(passage_texts[0]))
                            else:
                                passage = str(passage_texts[0])
                    
                    # Fallback to other field names
                    if not passage:
                        passage = (item.get("passage") or 
                                  item.get("text") or 
                                  item.get("query") or
                                  "")
                    
                    # If still empty, try to get any text field
                    if not passage:
                        for key in item.keys():
                            if key != "passages" and isinstance(item[key], str) and len(item[key]) > 10:
                                passage = item[key]
                                break
                    
                    # Process passage if found
                    if passage and len(str(passage).strip()) > 0:
                        passage_text = str(passage).strip()
                        # Use stable ID: prefer item ID, otherwise use hash of text
                        mem_id = item.get("id") or item.get("_id") or item.get("query_id")
                        if not mem_id:
                            # Use hash of text for stable ID
                            mem_id = f"marco_{hashlib.md5(passage_text.encode()).hexdigest()[:12]}"
                        else:
                            mem_id = f"marco_{mem_id}"
                        memories.append((str(mem_id), passage_text))
                        split_count += 1
                
                logger.info(f"  Processed {split_count} memories from {split_name} split")
        else:
            # Single dataset or streaming
            logger.info("  Processing dataset...")
            count = 0
            for item in dataset:
                # MS MARCO v1.1 structure: has 'passages' field which is a dict with 'passage_text' list
                passage = None
                
                # Try MS MARCO v1.1 structure first - this is the correct structure
                if "passages" in item and isinstance(item["passages"], dict):
                    # MS MARCO v1.1 format: passages is a dict with passage_text as list
                    passage_texts = item["passages"].get("passage_text", [])
                    if isinstance(passage_texts, list) and len(passage_texts) > 0:
                        # Extract ALL passages from the list (each is a separate memory)
                        base_id = item.get("query_id") or item.get("id") or item.get("_id")
                        for passage_idx, passage_item in enumerate(passage_texts):
                            if isinstance(passage_item, str) and len(passage_item.strip()) > 0:
                                passage_text = passage_item.strip()
                                if base_id:
                                    mem_id = f"marco_{base_id}_{passage_idx}"
                                else:
                                    mem_id = f"marco_{hashlib.md5(passage_text.encode()).hexdigest()[:12]}_{passage_idx}"
                                memories.append((str(mem_id), passage_text))
                                count += 1
                                if count >= 100000:  # Limit for streaming
                                    break
                        if count >= 100000:
                            break
                        continue  # Skip other extraction logic since we processed all passages
                    elif isinstance(passage_texts, str):
                        # Sometimes passage_text is a single string
                        passage = passage_texts
                
                # Fallback to other field names (only reached if passages extraction didn't happen)
                if not passage:
                    passage = (item.get("passage") or 
                              item.get("text") or 
                              item.get("query") or
                              "")
                
                # If still empty, try to get any text field
                if not passage:
                    for key in item.keys():
                        if key != "passages" and isinstance(item[key], str) and len(item[key]) > 10:
                            passage = item[key]
                            break
                
                # Process passage if found
                if passage and len(str(passage).strip()) > 0:
                    passage_text = str(passage).strip()
                    # Use stable ID: prefer item ID, otherwise use hash of text
                    mem_id = item.get("id") or item.get("_id") or item.get("query_id")
                    if not mem_id:
                        # Use hash of text for stable ID
                        mem_id = f"marco_{hashlib.md5(passage_text.encode()).hexdigest()[:12]}"
                    else:
                        mem_id = f"marco_{mem_id}"
                    memories.append((str(mem_id), passage_text))
                    count += 1
                    if count >= 100000:  # Limit for streaming
                        break
        
        logger.info(f"✅ Prepared {len(memories)} memories from MS MARCO")
        return memories
    except Exception as e:
        logger.error(f"Error loading MS MARCO: {e}")
        return []


def load_narrativeqa(dataset_path: str):
    """Load NarrativeQA dataset."""
    logger.info("Loading NarrativeQA dataset...")
    
    try:
        dataset_path_obj = Path(dataset_path)
        dataset = None
        
        # Try loading from disk first
        if dataset_path_obj.exists():
            try:
                dataset = load_from_disk(str(dataset_path_obj))
                logger.info(f"✅ Loaded NarrativeQA from disk: {dataset_path}")
            except Exception as e:
                logger.warning(f"Could not load from disk format: {e}")
                dataset = None
        
        # If not loaded from disk, try Hugging Face
        if dataset is None:
            try:
                # Use correct dataset name: deepmind/narrativeqa
                dataset = load_dataset("deepmind/narrativeqa", cache_dir=str(dataset_path_obj.parent))
                logger.info("✅ Loaded NarrativeQA from Hugging Face")
            except Exception as e:
                logger.warning(f"Could not load from Hugging Face: {e}")
                # Try streaming
                try:
                    dataset = load_dataset("deepmind/narrativeqa", streaming=True)
                    logger.info("✅ Loaded NarrativeQA from Hugging Face (streaming)")
                except Exception as e2:
                    logger.error(f"Could not load NarrativeQA: {e2}")
                    return []
        
        memories = []
        if isinstance(dataset, dict):
            # DatasetDict
            for split_name, split_data in dataset.items():
                logger.info(f"  Processing {split_name} split...")
                for item in split_data:
                    # NarrativeQA structure
                    doc = item.get("document", {})
                    if isinstance(doc, dict):
                        text = doc.get("text", "")
                    else:
                        text = str(doc) if doc else ""
                    
                    if text:
                        # Use stable ID: prefer item ID, otherwise use hash of text
                        import hashlib
                        text_stripped = text.strip()
                        mem_id = item.get("id")
                        if not mem_id:
                            # Use hash of text for stable ID
                            mem_id = f"narrative_{hashlib.md5(text_stripped.encode()).hexdigest()[:12]}"
                        memories.append((mem_id, text_stripped))
        else:
            # Single dataset or streaming
            logger.info("  Processing dataset...")
            count = 0
            for item in dataset:
                doc = item.get("document", {})
                if isinstance(doc, dict):
                    text = doc.get("text", "")
                else:
                    text = str(doc) if doc else ""
                
                if text:
                    # Use stable ID: prefer item ID, otherwise use hash of text
                    import hashlib
                    text_stripped = text.strip()
                    mem_id = item.get("id")
                    if not mem_id:
                        # Use hash of text for stable ID
                        mem_id = f"narrative_{hashlib.md5(text_stripped.encode()).hexdigest()[:12]}"
                    memories.append((mem_id, text_stripped))
                    count += 1
                    if count >= 50000:  # Limit for streaming
                        break
        
        logger.info(f"✅ Prepared {len(memories)} memories from NarrativeQA")
        return memories
    except Exception as e:
        logger.error(f"Error loading NarrativeQA: {e}")
        return []


def load_synthetic_large_scale(dataset_path: str):
    """Load synthetic large-scale dataset. DEPRECATED - not used in current experiments."""
    logger.info("Synthetic dataset loading disabled - not used in current experiments.")
    return []


def prepare_all_datasets(config: dict, fast_mode: bool = False, max_per_dataset: int = 10000):
    """
    Load and prepare the 5 approved datasets.
    
    Args:
        config: Configuration dict
        fast_mode: If True, limit dataset sizes for quick testing
        max_per_dataset: Maximum memories per dataset in fast mode
    """
    logger.info("=" * 80)
    if fast_mode:
        logger.info("PREPARING DATASETS FOR EXPERIMENTS (FAST MODE)")
    else:
        logger.info("PREPARING ALL DATASETS FOR EXPERIMENTS")
    logger.info("=" * 80)
    
    all_memories = []
    dataset_paths = config.get("datasets", {})
    from utils.data_loader import load_dataset_from_path

    dataset_specs = [
        ("ms_marco", "../../shared_datasets/ms_marco", load_ms_marco),
        ("narrativeqa", "../../shared_datasets/narrativeqa", load_narrativeqa),
        ("triviaqa", "../../shared_datasets/triviaqa", load_dataset_from_path),
        ("natural_questions", "../../shared_datasets/natural_questions", load_dataset_from_path),
        ("persona_chat", "../../shared_datasets/persona_chat", load_dataset_from_path),
    ]

    for dataset_name, default_path, loader in dataset_specs:
        dataset_path = dataset_paths.get(dataset_name, default_path)
        try:
            memories = loader(dataset_path) or []
        except Exception as e:
            logger.warning(f"⚠️  Could not load {dataset_name} from {dataset_path}: {e}")
            memories = []

        if fast_mode and len(memories) > max_per_dataset:
            memories = memories[:max_per_dataset]
            logger.info(f"⚠️  FAST MODE: Limited {dataset_name} to {max_per_dataset} memories")

        if memories:
            all_memories.extend(memories)
            logger.info(f"✅ Loaded {len(memories)} memories from {dataset_name}")
        else:
            logger.warning(f"⚠️  No memories loaded from {dataset_name}")
    
    logger.info("=" * 80)
    logger.info(f"TOTAL MEMORIES PREPARED: {len(all_memories)}")
    logger.info("=" * 80)
    
    return all_memories


if __name__ == "__main__":
    from utils.config_loader import load_config
    
    config = load_config("config.yaml")
    memories = prepare_all_datasets(config)
    
    print(f"\n✅ Prepared {len(memories)} memories for experiments")
    print(f"   Ready to use in experiments!")
