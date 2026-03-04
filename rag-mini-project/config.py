import torch
from sentence_transformers import SentenceTransformer

QDRANT_HOST = "localhost"
QDRANT_PORT = 6333
QDRANT_COLLECTION = 'culturax_semantic'

ES_URL = "http://localhost:9200"
ES_INDEX = 'culturax_vectors_big'

MODEL_LLM = "qwen2.5:14b"
MODEL_EMBEDDING = 'intfloat/multilingual-e5-small'

DEVICE = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")

_embed_model = None

def get_embed_model():
    global _embed_model
    if _embed_model is None:
        print(f"⏳ Ładowanie modelu embeddingów na {DEVICE}...")
        _embed_model = SentenceTransformer(MODEL_EMBEDDING, device=DEVICE)
    return _embed_model