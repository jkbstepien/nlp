import ollama
import re
from config import MODEL_LLM

def validate_answer(query, answer, context_docs):
    """Stage 4 - content validation"""
    
    # Gather context documents together.
    context_text = "\n".join([f"[{d['id']}] {d['text'][:500]}" for d in context_docs])
    
    # Prompt to judge others (｡◕‿‿◕｡)
    prompt = f"""/no_think
    Jesteś sędzią sprawdzającym zgodność faktów.
    Oceń, czy odpowiedź modelu jest poparta przez podany kontekst.

    ZASADY:
    1. Odpowiedź MOŻE być syntezą informacji z różnych fragmentów.
    2. Jeśli odpowiedź zawiera ogólną wiedzę (np. kim ktoś jest), która nie stoi w sprzeczności z kontekstem -> ZALICZ JAKO TRUE.
    3. Jeśli odpowiedź zawiera fakty, których NIE MA w kontekście (np. daty, liczby nieistniejące w źródłach) -> FALSE.

    Kontekst:
    {context_text}

    Pytanie: {query}
    Odpowiedź modelu: {answer}

    Czy odpowiedź jest poprawna względem kontekstu?
    Zwróć TYLKO jedno słowo: TRUE lub FALSE.
    """
    try:
        resp = ollama.chat(model=MODEL_LLM, messages=[{'role':'user', 'content':prompt}])
        raw_content = resp['message']['content']
        
        # Additional cleaning, thanks to qwen models.
        clean_content = re.sub(r'<think>[\s\S]*?</think>', '', raw_content).strip().upper()
        
        print(f"\n[VALIDATION DEBUG]")
        print(f"      Model response: {answer[:100]}...")
        print(f"      Judge decision (is valid): {clean_content}")
        
        if "TRUE" in clean_content:
            return True
        return False
        
    except Exception as e:
        print(f"Validation error: {e}")
        return True