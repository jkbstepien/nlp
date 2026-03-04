def chunk_text(text, max_tokens=200):
    words = text.split()
    chunks = []
    current_chunk = []
    current_len = 0
    
    for word in words:
        if current_len + 1 > max_tokens:
            chunks.append(" ".join(current_chunk))
            current_chunk = []
            current_len = 0
        current_chunk.append(word)
        current_len += 1
    
    if current_chunk:
        chunks.append(" ".join(current_chunk))
    return chunks