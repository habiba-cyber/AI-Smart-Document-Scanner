import os
import numpy as np

# Suppress HuggingFace cache warnings on Windows
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

_model = None

def get_model():
    """Lazy-load the SentenceTransformer model on first usage."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer("all-MiniLM-L6-v2")
    return _model

def get_embeddings(text_list):
    """
    Generate dense semantic embeddings for a list of text strings.
    """
    if not text_list:
        return np.empty((0, 384), dtype="float32")
        
    model = get_model()
    embeddings = model.encode(text_list, show_progress_bar=False, convert_to_numpy=True)
    if len(embeddings.shape) == 1:
        embeddings = embeddings.reshape(1, -1)
    return embeddings.astype("float32")
