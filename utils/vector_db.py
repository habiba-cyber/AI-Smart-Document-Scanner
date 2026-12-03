import faiss
import numpy as np

def create_index(embeddings):
    """
    Creates a FAISS IndexFlatIP (Cosine Similarity) after L2-normalizing embeddings.
    """
    embeddings = np.array(embeddings).astype("float32")
    if len(embeddings.shape) == 1:
        embeddings = embeddings.reshape(1, -1)
    
    # L2 normalize vectors for cosine similarity
    faiss.normalize_L2(embeddings)
    
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    return index

def search(index, query_vector, k=3):
    """
    Performs cosine similarity search.
    Returns (distances, indices) where distances are cosine similarity values.
    """
    query_vector = np.array(query_vector).astype("float32")
    if len(query_vector.shape) == 1:
        query_vector = query_vector.reshape(1, -1)
        
    faiss.normalize_L2(query_vector)
    
    # Search top k
    actual_k = min(k, index.ntotal)
    if actual_k <= 0:
        return np.array([[]]), np.array([[]])
        
    distances, indices = index.search(query_vector, actual_k)
    return distances, indices
