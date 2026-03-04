import requests
from config import ES_URL, ES_INDEX

def search_es(keywords: str, filters: dict, top_k: int = 10):
    url = f"{ES_URL}/{ES_INDEX}/_search"
    
    q_text = keywords if keywords and keywords.strip() else "*"
    
    shoulds = [
        {"multi_match": {"query": q_text, "fields": ["text^2", "title"], "fuzziness": "AUTO", "operator": "or"}}
    ]
    if q_text != "*":
        shoulds.append({"match_phrase": {"text": q_text}})

    es_filters = []
    
    if filters.get('author'):
        es_filters.append({"match": {"author": filters['author']}})
        
    if filters.get('year'):
        try:
            val = str(filters['year'])
            if val.startswith('>'):
                y = int(val[1:]) + 1
                rng = {"gte": f"{y}-01-01"}
            elif val.startswith('<'):
                y = int(val[1:]) - 1
                rng = {"lte": f"{y}-12-31"}
            else:
                y = int(val)
                rng = {
                    "gte": f"{y}-01-01",
                    "lte": f"{y}-12-31"
                }
            
            es_filters.append({"range": {"date": rng}})
            
        except Exception as e:
            print(f"⚠️ ES Date Filter Error: {e}")

    body = {
        "query": {
            "bool": {
                "should": shoulds,
                "filter": es_filters,
                "minimum_should_match": 1 if q_text != "*" else 0
            }
        },
        "size": top_k,
        "_source": True
    }
    
    try:
        r = requests.post(url, json=body, headers={"Content-Type": "application/json"})
        if r.status_code != 200:
            print(f"ES Status {r.status_code}: {r.text[:100]}")
            return []
            
        hits = r.json().get('hits', {}).get('hits', [])
        
        return [{
            "id": h['_id'], 
            "text": h['_source'].get('text', '')[:3000],
            "source": "elastic",
            "score": h['_score'],
            "metadata": {
                "date": h['_source'].get('date'),
                "author": h['_source'].get('author')
            }
        } for h in hits]
        
    except Exception as e:
        print(f"⚠️ ES Error: {e}")
        return []