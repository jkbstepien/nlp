from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional, List, Dict, Any
import uvicorn

from rag_query import rag_pipeline

app = FastAPI(
    title="RAG API",
    description="API for Lab 9",
    version="1.0.0"
)

class RAGRequest(BaseModel):
    query: str
    mode: Optional[str] = "safe"

class DocumentModel(BaseModel):
    id: str
    text: str
    score: float
    source: str
    metadata: Dict[str, Any]

class RAGResponse(BaseModel):
    status: str
    answer: str
    documents: List[DocumentModel]
    analysis: Dict[str, Any]
    validated: bool

@app.get("/")
def root():
    return {"message": "RAG System is running!"}

@app.get("/ask")
def ask_simple(query: str):
    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    
    result = rag_pipeline(query, mode="standard")
    
    return {
        "query": query,
        "answer": result['message'],
        "sources": [doc['id'] for doc in result.get('docs', [])]
    }

@app.post("/rag", response_model=RAGResponse)
def ask_advanced(req: RAGRequest):
    if not req.query:
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    
    result = rag_pipeline(req.query, mode=req.mode)
    
    return RAGResponse(
        status=result.get('status', 'unknown'),
        answer=result.get('message', ''),
        documents=[
            DocumentModel(
                id=d['id'],
                text=d['text'][:200] + "...",
                score=d.get('score', 0.0),
                source=d.get('source', 'unknown'),
                metadata=d.get('metadata', {})
            ) for d in result.get('docs', [])
        ],
        analysis=result.get('analysis', {}),
        validated=result.get('validated', False)
    )

if __name__ == "__main__":
    print("Starting API server... (=^･ｪ･^=))ﾉ彡☆*:･ﾟ✧")
    uvicorn.run(app, host="0.0.0.0", port=8000)