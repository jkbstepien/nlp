from rag_query import rag_pipeline
import pandas as pd
from memory.manager import get_pending_queries

TEST_QUERIES = [
    # "Czym jest praca zespołowa?",
    # "Co wpływa na karierę?",
    # "Na czym polega odpowiedzialność?", # SEMANTYKA
    # "PAN",
    # "KPO", # AKRONIMY
    # "Kim jest Robert Makłowicz?",
    # "Co ludzie mówią o komunikacji miejskiej w Krakowie?",
    # # "Lewandowski piłka nożna",
    # "Charry",
    "Wady i zalety pracy zdalnej", # DEKOMPOZYCJA
    # "Co się wydarzyło na świecie w 2022 roku?",
    # "Co się wydarzyło w Polsce w 2022 roku?",
    # # Spoza korpusu
    # "Kto wygrał wybory w USA w 2024?",
    # # Zapytanie błędne
    # "fadskfdhasfshfka dasffasjf?"
]

def run_tests():
    results = []
    
    print("RAG makes brum brum noises... (*・‿・)ノ⌒*:･ﾟ✧\n")
    
    for q in TEST_QUERIES:
        res = rag_pipeline(q, mode="safe")
        
        row = {
            "Zapytanie": q,
            "Typ": res.get('analysis', {}).get('type', 'N/A'),
            "Status": res['status'],
            "Halucynacja": "Nie" if res.get('validated', False) else "Tak/Niepewne",
            "Odpowiedź (fragment)": res['message'].replace('\n', ' ')
        }
        results.append(row)
        print("-" * 60)

    print("\nBENCHMARK RESULTS: (⌐ ͡■ ͜ʖ ͡■)")
    df = pd.DataFrame(results)
    print(df.to_markdown())
    
    print("\nMEMORY (unresolved questions):")
    pending = get_pending_queries()
    for p in pending:
        print(f"[{p['id']}] {p['query']} -> {p['reason']}")

if __name__ == "__main__":
    run_tests()