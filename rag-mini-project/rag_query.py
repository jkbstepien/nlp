import ollama
from config import MODEL_LLM
from reasoning.analysis import analyze_query_advanced
from reasoning.validation import validate_answer
from retrieval.elastic import search_es
from retrieval.qdrant import search_qdrant
from retrieval.fusion import rrf_fusion, filter_retrieved
from memory.manager import save_to_memory

def run_retrieval(sub_q, weights, filters, top_k):
    docs_es = search_es(sub_q, filters, top_k)
    docs_qd = search_qdrant(sub_q, filters, top_k)
    fused = rrf_fusion(docs_es, docs_qd, weights['es'], weights['qdrant'])
    filtered, _ = filter_retrieved(fused)
    return filtered

def rag_pipeline(user_query, mode="standard"):
    print(f"\nProcessing: {user_query}")
    
    # Analyze query
    analysis = analyze_query_advanced(user_query)
    print(f"Analysis: Type={analysis.get('type')} | Filters={analysis.get('filters')}")
    
    # If question is ambiguous, return prepared clarification question.
    if analysis.get('is_ambiguous') and mode == "safe":
        return {"status": "clarification_needed", "message": analysis.get('clarification_question'), "docs": []}

    # Retry strategies: standard, modified more strict prompt, retry retrieval with more resources.
    strategies = [
        {"name": "standard", "top_k_ret": 10, "top_k_fin": 5, "prompt": "default"},
        {"name": "modify_prompt", "top_k_ret": 10, "top_k_fin": 5, "prompt": "strict"},
        {"name": "retry_retrieval", "top_k_ret": 30, "top_k_fin": 10, "prompt": "default"}
    ]
    
    last_answer = ""
    
    for attempt, strategy in enumerate(strategies, 1):
        print(f"\n\tAttempt {attempt}/{len(strategies)} (Strategy: {strategy['name']})...")
        
        # Retrieval
        all_docs = []
        for sub_q in analysis.get('sub_questions', [user_query]):
            all_docs.extend(run_retrieval(sub_q, analysis['weights'], analysis.get('filters', {}), strategy['top_k_ret']))
            
        seen = set()
        final_docs = [d for d in all_docs if not (d['id'] in seen or seen.add(d['id']))][:strategy['top_k_fin']]

        if not final_docs:
            print("CONTEXT EMPTY!")
        else:
            for i, doc in enumerate(final_docs, 1):
                source_tag = f"[{doc.get('source', 'UNK').upper()}]"
                doc_date = doc.get('metadata', {}).get('date', '????') or '????'
                preview = doc['text'].replace('\n', ' ').strip()
                
                print(f"         {i}. {source_tag:<9} {doc_date:<12} | ID: {doc['id']:<15} | \"{preview}\"")
        
        print(f"\tContext has {len(final_docs)} docs.")
        if not final_docs: continue

        # Prompt preparation
        context_str = "\n\n".join([f"[{i+1}] {d['text']}" for i, d in enumerate(final_docs)])
        
        if strategy['prompt'] == "default":
            prompt = f"""/no_think
            Jesteś polskim asystentem AI. Odpowiedz na pytanie na podstawie KONTEKSTU.

            ZASADY:
            1. Używaj tylko polskiego.
            2. Bazuj wyłącznie na faktach z Kontekstu.
            3. KAŻDE stwierdzenie musi być poparte cytatem w formacie [ID], np. [1], [3].

            KONTEKST:
            {context_str}

            PYTANIE: {user_query}
            ODPOWIEDŹ:"""
        else: # strict
            prompt = f"""/no_think
            Jesteś surowym weryfikatorem. Odpowiedz WYŁĄCZNIE na podstawie tekstu.

            ZASADY:
            1. Nie dodawaj wiedzy własnej.
            2. Jeśli nie wiesz, napisz "BRAK DANYCH".
            3. Cytuj źródła przy każdym fakcie, np. "Inflacja wyniosła 17% [2]".

            KONTEKST:
            {context_str}

            PYTANIE: {user_query}
            ODPOWIEDŹ:"""

        res = ollama.chat(model=MODEL_LLM, messages=[{'role':'user', 'content':prompt}], options={'temperature': 0.1})
        answer = res['message']['content']
        last_answer = answer

        # Validate answer
        if validate_answer(user_query, answer, final_docs):
            print("\tValidation OK")
            return {"status": "success", "message": answer, "docs": final_docs, "validated": True}
        else:
            print("\tValidation FAILED")

    # If previous strategies failed -> save to memory with appropriate message.
    print("Saving question to memory...")
    if mode == "safe":
        save_to_memory(user_query, "strategies_exhausted")
        return {"status": "flagged", "message": "Nie znam odpowiedzi.", "docs": final_docs}
    
    return {"status": "warning", "message": last_answer, "docs": final_docs}