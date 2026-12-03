def chunk_text(text, size=150, overlap=30):
    """
    Split text into overlapping chunks of words.
    Preserves context across chunk boundaries.
    """
    if not text:
        return []
        
    words = text.split()
    if not words:
        return []
        
    if len(words) <= size:
        return [" ".join(words)]
        
    chunks = []
    step = max(1, size - overlap)
    
    for i in range(0, len(words), step):
        chunk = " ".join(words[i:i + size])
        if chunk.strip():
            chunks.append(chunk)
            
    return chunks
