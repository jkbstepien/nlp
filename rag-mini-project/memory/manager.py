import json
import os
from datetime import datetime

MEMORY_FILE = "pending.json"

def load_memory():
    if not os.path.exists(MEMORY_FILE):
        return {"pending_queries": []}
    try:
        with open(MEMORY_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    except:
        return {"pending_queries": []}

def save_to_memory(query, reason="unknown"):
    data = load_memory()
    entry = {
        "id": len(data["pending_queries"]) + 1,
        "query": query,
        "reason": reason,
        "timestamp": datetime.now().isoformat(),
        "status": "pending"
    }
    data["pending_queries"].append(entry)
    
    with open(MEMORY_FILE, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=4, ensure_ascii=False)
    
    print(f"Saved to memory: '{query}' (Reason: {reason})")

def get_pending_queries():
    data = load_memory()
    return data["pending_queries"]