def rrf_fusion(docs_es, docs_qd, w_es=0.5, w_qd=0.5, k=60):
    scores = {}
    
    def process(docs, weight):
        for rank, doc in enumerate(docs):
            score = weight * (1.0 / (k + rank + 1))
            doc_id = doc['id']
            if doc_id in scores:
                scores[doc_id]['score'] += score
                scores[doc_id]['source'] = 'hybrid'
            else:
                doc['score'] = score
                scores[doc_id] = doc

    process(docs_es, w_es)
    process(docs_qd, w_qd)
    
    sorted_docs = sorted(scores.values(), key=lambda x: x['score'], reverse=True)
    return sorted_docs

def filter_retrieved(docs, min_tokens=30, max_docs=5):
    valid_docs = []
    rejected_count = 0
    
    for doc in docs:
        word_count = len(doc['text'].split())
        
        if word_count >= min_tokens:
            valid_docs.append(doc)
        else:
            rejected_count += 1
            
    return valid_docs[:max_docs], rejected_count