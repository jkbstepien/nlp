import json
import re
import ollama
from config import MODEL_LLM

def extract_json(text):
    text = re.sub(r'<think>[\s\S]*?</think>', '', text)
    text = re.sub(r'```json\s*', '', text)
    text = re.sub(r'```\s*', '', text)
    start = text.find('{')
    end = text.rfind('}')
    if start != -1 and end != -1 and end > start:
        return text[start:end+1]
    return None

def get_default_analysis(query):
    return {
        "type": "hybrid",
        "is_ambiguous": False,
        "clarification_question": None,
        "sub_questions": [query],
        "weights": {"es": 0.5, "qdrant": 0.5}
    }

def analyze_query_advanced(query):

    system_prompt = """/no_think
    Jesteś ekspertem IR. Analizuj zapytanie użytkownika.

    ZASADY ANALIZY:

    1. TYP & WAGI:
    - "keyword": ID, kody (LP-78), nazwiska -> ES:0.8, QD:0.2
    - "semantic": definicje, "co to" -> ES:0.2, QD:0.8
    - "hybrid": fakty, daty, wydarzenia -> ES:0.5, QD:0.5

    2. SŁOWA KLUCZOWE (es_keywords):
    - Wyciągnij temat (rzeczowniki), pomiń "co", "jak", daty. Np. "Wiadomości 2022" -> "wiadomość świat".

    3. FILTRY:
    - "year": rok jako int (np. 2022).
    - "author": nazwisko autora.

    4. NIEJEDNOZNACZNOŚĆ (clarification):
    - Czy pytanie ma wiele interpretacji? (np. "PAN" to Akademia czy Pan?).
    - Jeśli TAK -> is_ambiguous: true, wpisz pytanie doprecyzowujące.
    - Jeśli NIE -> null.

    5. DEKOMPOZYCJA (sub_questions):
    - Każde pytanie złożone (np. "Wady i zalety X"), rozbij je na 2-3 proste pytania.
    - Jeżeli pytanie dotyczy jednego konkretnego faktu (np. Co zawiera dokument Y?), nie rozbijaj.

    FORMAT JSON:
    {
        "type": "hybrid",
        "weights": {"es": 0.5, "qdrant": 0.5},
        "filters": {"year": null, "author": null},
        "es_keywords": "słowa kluczowe",
        "is_ambiguous": false,
        "clarification_question": null,
        "sub_questions": ["pytanie 1", "pytanie 2"]
    }
    """

    try:
        response = ollama.chat(
            model=MODEL_LLM,
            messages=[
                {'role': 'system', 'content': system_prompt},
                {'role': 'user', 'content': f'Analizuj zapytanie: "{query}"'}
            ],
            options={'temperature': 0.0}
        )
        
        content = response['message']['content']
        print(f"   [DEBUG ANALYZER]: {content[:300]}...")
        
        json_str = extract_json(content)
        
        if not json_str:
            print("[WARNING] No JSON found in response. Using default analysis config")
            return get_default_analysis(query)
            
        data = json.loads(json_str)
        
        if 'weights' not in data: data['weights'] = {"es": 0.5, "qdrant": 0.5}
        if 'sub_questions' not in data: data['sub_questions'] = [query]
        
        return data
        
    except Exception as e:
        print(f"⚠️ Błąd analizatora: {e}")
        return get_default_analysis(query)