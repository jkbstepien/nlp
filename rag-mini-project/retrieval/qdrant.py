from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue, DatetimeRange
from config import QDRANT_HOST, QDRANT_PORT, QDRANT_COLLECTION, get_embed_model

try:
    client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
except Exception as e:
    print(f"Qdrant Init Error: {e}")
    client = None

def search_qdrant(query: str, filters: dict, top_k: int = 10):
    if not client: return []
    model = get_embed_model()
    
    search_text = query if query and query.strip() else "wydarzenia"
    vector = model.encode(search_text, normalize_embeddings=True).tolist()
    
    conditions = []
    
    if filters.get('author'):
        conditions.append(FieldCondition(key="author", match=MatchValue(value=filters['author'])))
    
    if filters.get('year'):
        try:
            y = int(filters['year'])
            conditions.append(FieldCondition(
                key="date",
                range=DatetimeRange(
                    gte=f"{y}-01-01T00:00:00",
                    lte=f"{y}-12-31T23:59:59"
                )
            ))
        except Exception as e:
            print(f"Qdrant Date Filter Error: {e}")

    q_filter = Filter(must=conditions) if conditions else None
    
    try:
        results = client.query_points(
            collection_name=QDRANT_COLLECTION,
            query=vector,
            query_filter=q_filter,
            limit=top_k,
            with_payload=True
        )
        
        return [{
            "id": str(p.id),
            "text": p.payload.get('text', ''),
            "source": "qdrant",
            "score": p.score,
            "metadata": {
                "date": p.payload.get('date'),
                "author": p.payload.get('author')
            }
        } for p in results.points]
        
    except Exception as e:
        print(f"⚠️ Qdrant Search Error: {e}")
        return []
