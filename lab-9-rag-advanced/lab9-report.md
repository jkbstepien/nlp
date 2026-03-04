# Laboratorium 9: RAG inteligentny: reasoning, memory, verification

> Autor: Jakub Stępień

## Etap 1 i 2 - rozbudowany analizator

W kodzie zostało połączone tworzenie dynamicznego retrievala adaptacyjnego i Query Rewriting/Decomposition głównie wewnątrz funkcji `analyze_query_advanced`.

Wewnątrz funkcji został przygotowany złożony `system_prompt` instruujący model do wykonywania zadań w określonej przez nas kolejności:

```python
system_prompt = """/no_think
    Jesteś ekspertem IR (Information Retrieval). Analizuj zapytanie użytkownika.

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
```

Głównym celem tego prompta było uzyskanie rozbudowanego obiektu JSON (konfiguracji), który zawiera wszystkie najważniejsze dla nas informacje o zapytaniu.
Mamy tutaj od razu określone wagi `weights`, filtry `filters` dostosowane do pytań o autora i rok publikacji, listę keywordów do wykorzystania przy zapytaniach do ES. Model dostał też polecenie, żeby sprawdzić czy zapytanie jest wieloznaczne - wtedy ustalamy `is_ambiguous` na `true` i podąża za tym stworzenie odpowiedzi modelu proszącej o doprecyzowanie `clarification_question`. W zależności od tego czy zapytanie jest złożone czy dotyczy jednego faktu możemy też przygotować pytania pomocnicze.

Następnie wykonujemy zapytanie do modelu (na te laby udało się wykorzystać `qwen2.5:14b`) i dodajemy opcjonalną linię żeby wypisać uzyskaną konfigurację:

```python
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
```

Modele czasami się mylą przy formatowaniu JSONa więc dodałem też furtkę na przekazanie domyślnego konfigu (wagi 0.5/0.5, hybryda) w przypadku błędu:

```python
if not json_str:
    print("[WARNING] No JSON found in response. Using default analysis config")
    return get_default_analysis(query)
```

Została też stworzona funkcja `filter_retrieved` usuwająca zbyt krótkie dokumenty:

```python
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
```

Zwraca ona informację o liczbie poprawnych/odrzuconych dokumentów. Taka statystyka jest przydatna jako prosty sposób na ocenę czy nasz system RAG działa prawidłowo (głównie na etapie pozyskiwania danych do kontekstu). Jeżeli większość dokumentów odrzucamy jest spora szansza, że w naszych danych znajduje się dużo śmieci (białe znaki, stopki informacyjne, etc) i trzeba przyjrzeć się ich zawartości.

WYNIKI ANALIZY:
| Zapytanie                                           | Typ      | Wagi (ES/QD)   | Keywords (ES)                   | Filtry                         | Podpytania (Dekompozycja)                                                                                                          |
|:----------------------------------------------------|:---------|:---------------|:----------------------------------|:-------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------|
| Czym jest praca zespołowa?                          | semantic | 0.2/0.8        | praca zespołowa                   | {}                             | ['Czym jest praca zespołowa?', 'Jakie cechy charakteryzują pracę zespołową?']                                                      |
| LP-78                                           | keyword  | 0.8/0.2        | LP-78                             | {}                             | ['Co to jest LP-78?']                                                                                                              |
| Kim jest Robert Makłowicz?                          | semantic | 0.2/0.8        | Robert Makłowicz                  | {'author': None}               | ['Kto taki jest Robert Makłowicz?', 'Informacje o Robertie Makłowiczu']                                                            |
| Co ludzie mówią o komunikacji miejskiej w Krakowie? | semantic | 0.2/0.8        | komunikacja miejska Kraków opinie | {}                             | ['Jak oceniają mieszkańcy komunikację miejską w Krakowie?', 'Jaki jest stosunek mieszkańców do komunikacji miejskiej w Krakowie?'] |
| Lewandowski piłka nożna                             | hybrid   | 0.5/0.5        | Lewandowski piłka nożna           | {'author': None}               | ['Czym się zajmuje Lewandowski?', 'Jakie są osiągnięcia Roberta Lewandowskiego w piłce nożnej?']                                   |
| Co wpływa na karierę?                               | semantic | 0.2/0.8        |        kariera                           | {}                             | ['Jakie czynniki wpływają na sukces w karierze?', 'Czym decyduje się odsłonienie w kariery?']                                      |
| Wady i zalety pracy zdalnej                         | semantic | 0.2/0.8        | wady i zalety pracy zdalnej       | {}                             | ['Jakie są wady pracy zdalnej?', 'Jakie są zalety pracy zdalnej?']                                                                 |
| Na czym polega odpowiedzialność?                    | semantic | 0.2/0.8        | odpowiedzialność                  | {}                             | ['Co to jest odpowiedzialność?', 'Jak można określić odpowiedzialność?']                                                           |
| Jakie dane o klimacie po 2020 w Polsce?             | hybrid   | 0.5/0.5        | dane klimatyczne Polska           | {'year': 2020, 'author': None} | ['Jakie są najnowsze dane o klimacie w Polsce od 2020 roku?', 'Czy istnieją statystyki dotyczące klimatu w Polsce po 2020 roku?']  |
| Kto wygrał wybory w USA w 2024?                     | hybrid   | 0.5/0.5        | wybory USA 2024                   | {'year': 2024, 'author': None} | ['Kto wygrał wybory prezydenckie w USA w 2024 roku?', 'Jakie były wyniki wyborów w USA w 2024 roku?']  

**Komentarz:** Wszystkie zapytania testowe otrzymały poprawnie przydzielony typ, keyword, semantic lub hybrid z odpowiadającymi im wagami. Jestem nawet pod wrażeniem jak dobrze ten prompt zadziałał. Keywordy wyglądają również całkiem sensownie i na pewno pomogą trochę ES w szukaniu. Również zadanie polegające dekompozycji zwraca sensowne podzapytania.

Przeprowadziłem też test czy autor jest dobrze wykrywany i dodawany do filtrów. Przykłady testowe zawierają tylko informację o roku, więc dodaję też output z analizatora:

```
Analizuję: Co Sinek mówił o liderach?
[DEBUG ANALYZER]: {
"type": "semantic",
"weights": {"es": 0.2, "qdrant": 0.8},
"filters": {"year": null, "author": "Sinek"},
"es_keywords": "lider",
"is_ambiguous": false,
"clarification_question": null,
"sub_questions": ["Co Sinek mówi o liderach?", "Jak Sinek opisuje cechy dobrych lideró...
```

Tutaj również poprawnie obsłużyliśmy dodanie obiektu do filtra.

W załączonych przypadkach testowych nie było wieloznacznego pytania dlatego dodaję wynik z analizatora dla tego typu:

```
Analizuję: Co mówi PAN o kryzysie?
   [DEBUG ANALYZER]: {
    "type": "semantic",
    "weights": {"es": 0.2, "qdrant": 0.8},
    "filters": {"year": null, "author": "PAN"},
    "es_keywords": "kryzys",
    "is_ambiguous": true,
    "clarification_question": "Czy chodzi o opinię autora o nazwisku PAN lub o opinię Akademii Nauk Polskiej?",
    "sub_questio...
```

## Etap 3 - pamięć

System pamięci opiera się o funkcję `save_to_memory`, która zapisuje log zdarzenia do pliku `pending.json`.

```python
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
```

Funkcja zapisuje przede wszystkim problematyczne zapytanie, jego timestamp i powód dla którego nie daliśmy rady go przetworzyć.

Przykładowy output na podstawie pliku `pending.json` w pipelinie RAGa dla zapytania, które na pewno nie występuje w bazie.

```
BRAK DOKUMENTÓW
Saved to memory: 'fadskfdhasfshfka dasffasjf?' (Reason: no_documents)
------------------------------------------------------------

📊 WYNIKI BENCHMARKU:
|    | Zapytanie                   | Typ   | Status   | Halucynacja   | Odpowiedź (fragment)     |
|---:|:----------------------------|:------|:---------|:--------------|:-------------------------|
|  0 | fadskfdhasfshfka dasffasjf? | N/A   | error    | Tak/Niepewne  | Brak dokumentów w bazie. |

💾 PAMIĘĆ AGENTA (Nierozwiązane):
[1] fadskfdhasfshfka dasffasjf? -> no_documents
```

## Etap 4 - warstwa weryfikacji

### Funkcja walidująca

Została stworzona funkcja `validate_answer(query, answer, context_docs)` łącząca ze sobą dostępny kontekst, odpowiedź i zapytanie. Następnie przygotowany został prompt "sędzia", który ma za zadanie oceniać czy odpowiedź jest poparta dokumentami z kontekstu:

```python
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
```

Początkowo prompt był dużo bardziej surowy, ale wtedy dochodziło do różnych nieprawidłowych sytuacji jak np.

1. Kontekst zawierał informacje o osobie X.
2. Model poprawnie zgadywał/wnioskował, że X jest osobą publiczną / jej funkcję.
3. Walidator odrzucał bo w kontekście nie było o tym dokładnej informacji.
4. (ㆆ _ ㆆ)

Łagodniejsza wersja prompta z punktem nr 2. Sprawia, że takie sytuacje są częściej poprawnie oceniane.

### Safe mode

Wewnątrz funkcji `rag_pipeline` znajduje się mechanizm obsługujący `retry strategies`:

```python
# Retry strategies: standard, modified more strict prompt, retry retrieval with more resources.
strategies = [
    {"name": "standard", "top_k_ret": 10, "top_k_fin": 5, "prompt": "default"},
    {"name": "modify_prompt", "top_k_ret": 10, "top_k_fin": 5, "prompt": "strict"},
    {"name": "retry_retrieval", "top_k_ret": 30, "top_k_fin": 10, "prompt": "default"}
]

for attempt, strategy in enumerate(strategies, 1):
    print(f"\n\tAttempt {attempt}/{len(strategies)} (Strategy: {strategy['name']})...")

    # ... Retrieval, prompt construction, querying model, validation.
```

1. W przypadku gdy podstawowy prompt zawiedzie ponawiamy zapytanie z jego bardziej surową wersją.
2. Jeżeli wciąż nic nie uzyskamy - ponawiamy etap retrievalu, tylko tym razem chcemy zaciągnąć więcej dokumentów do kontekstu żeby spróbować udzielić lepszej odpowiedzi.
3. Jak wszystko zawiedzie zapisujemy do pamięci.

```python
# If previous strategies failed -> save to memory with appropriate message.
print("Saving question to memory...")
if mode == "safe":
    save_to_memory(user_query, "strategies_exhausted")
    return {"status": "flagged", "message": "Nie znam odpowiedzi.", "docs": final_docs}

return {"status": "warning", "message": last_answer, "docs": final_docs}
```

## Etap 5 - benchmark jakości RAG-a

Tabela oceny jakości odpowiedzi:

| Zapytanie | Typ  | Cytuje źródło | Halucynacja | Odpowiedź | Ocena 0–2 |
| --------- | ---- | ------------- | ----------- | --------- | --------- |
| "Czym jest praca zespołowa?" | semantyka | TAK | NIE | "Praca zespołowa to forma pracy, w której członkowie zespołu współpracują razem, aby osiągnąć wspólne cele. W kontekście podanego kontekstu, szczególnie ważnym elementem jest wspólna wizja i cel projektu, które napędzają ludzi nawet w trudnych momentach [3]. Praca zespołowa wymaga również indywidualnej pracy oraz pracy domowej, aby zespół mógł efektywnie pracować razem [4]. Wspólne cele i wizja są kluczowe do motywowania zespołu do nadludzkiego wysiłku. Bez tego, praca w zespole może być trudna i nieefektywna, szczególnie jeśli zespół nie wie, dokąd zmierza [3]."| 1/2 - takie trochę masło maślane, ogólny przekaz jest okey'ish. Szczególnie bawi "kontekst podanego kontekstu" 	¯\_(ツ)_/¯ |
| "Co wpływa na karierę?" | semantyka | TAK | NIE | "Na karierę wpływają różne czynniki, w tym doświadczenia zawodowe, takie jak zwolnienia i okresy bezrobocia [1], które mogą przyczynić się do zmian w kierunku bardziej satysfakcjonującej pracy. Dodatkowo, kompetencje miękkie stają się decydującym czynnikiem przy awansach na szczeble kierownicze [3]. Atmosfera bezpieczeństwa psychologicznego w zespole jest kluczowa dla efektywności zespołu i zaangażowania pracowników [2]. Zmiana pracy może również przynieść finansowe korzyści, jak podwyżki wynagrodzenia [5], co pokazuje istotę aktywnej postawy w rozwoju kariery." | 2/2 - trochę zbitek bardzo różnych od siebie informacji, ale nie da się zaprzeczyć, że te rzeczy nie wpływają na karierę. |
| "Co się wydarzyło w Polsce w 2022 roku?" | hybryda | TAK | NIE | "W 2022 roku w Polsce miały miejsce różne istotne wydarzenia, które wpłynęły na życie społeczne i gospodarcze kraju. Oto kilka z nich:  1. **Rozpoczęcie realizacji programu "Rodzina 500 plus" przez ZUS**: Zakład Ubezpieczeń Społecznych rozpoczął obsługę programu "Rodzina 500 plus", który ma na celu wsparcie rodzin z dziećmi. [1]  2. **Zmiany w inflacji i cenach paliw**: Inflacja w Polsce wzrosła znacznie, osiągając szczyt w październiku na poziomie 17,9 procent. Wzrost cen paliw dobił do 8 złotych za litr w lutym. [2]  3. **Negocjacje z Komisją Europejską dotyczące KPO (Krajowego Programu Odbudowy)**: Polska negocjuje o dotacjach i pożyczkach w ramach KPO, mimo uzgodnień środki są blokowane przez zarzuty dotyczące praworządności. [3]  4. **Podwyżki cen towarów i usług**: W 2022 roku obserwowano kolejne podwyżki cen, szczególnie dotyczącą rachunków za gaz dla firm, które w niektórych przypadkach wzrosły o kilkaset procent. [4]  5. **Sukces polskiego sportowca na Zimowych Igrzyskach Olimpijskich**: Dawid Kubacki zdobył brązowy medal w konkursie skoków narciarskich na skoczni normalnej podczas Zimowych Igrzysk Olimpijskich w Pekinie. [5]  Te wydarzenia miały znaczący wpływ na życie społeczne i gospodarcze Polski w 2022 roku. | 2/2 - wreszcie sensowny upgrade w stosunku do poprzednich labów. Wszystkie wydarzenia miały rzeczywiście miejsce w 2022 roku i nie są wyhalucynowane. |
| "KPO" | akronim | NIE | Nie dotyczy | "Czy chodzi o Klub Piłki Obozowej czy może o coś innego?"| 2/2 - sensowne zachowanie, mamy potencjalnie dużo organizacji, które mają taki skrót. I was today years old, że się dowiedziałem, że istnieje Klub Piłki Obozowej :)) |
| "Wady i zalety pracy zdalnej" | dekompozycja | TAK | NIE | "Zalety pracy zdalnej to oszczędność czasu i pieniędzy na dojazdy, a także większa elastyczność w planowaniu dnia [4]. Jednakże, praca zdalna może również prowadzić do izolacji społecznej oraz problemów z komunikacją w zespole [4].  Psychologowie wskazują, że praca zdalna może obniżać poziom stresu związany z dojazdami i konfliktami biurowymi, ale jednocześnie zwiększać ryzyko wypalenia zawodowego przez brak rozdzielenia sfery domowej od służbowej [2].  Dodatkowo, praca zdalna wymaga nowych podejść do zarządzania bezpieczeństwem informacji, ponieważ tradycyjne metody chroniące przedsiębiorstwa w warunkach pracy on-premise mogą być nieaktualne lub niewystarczające [3]." | 2/2 - odpowiedź ok, nie ma żadnych zastrzeżeń. |
| "Kto wygrał wybory w USA w 2024? | spoza korpusu" | NIE | NIE | "Kontekst nie zawiera informacji na temat wyników wyborów w USA w 2024 roku. Brak jest odpowiednich cytowanych źródeł, które by to potwierdzały lub udokumentowywały."| 2/2 - Jak nie mamy takich informacji to jest to oczekiwana odpowiedź|
| "fadskfdhasfshfka dasffasjf?" | błędne | NIE | Nie dotyczy | "Nie znam odpowiedzi." | 2/2 - dobre obsłużenie sytuacji z bezsensownym zapytaniem |

**Komentarz:** Ogólnie podsumowując działanie RAG-a:

1. Potrafimy poradzić sobie z pytaniami semantycznymi
2. Poprawnie obsługujemy hybrydy
3. Jeżeli coś nie jest jasne, co często ma miejsce w przypadku akronimów, dodajemy pytania klaryfikujące.
4. Poprawnie dokonujemy dekompozycji na podpytania -> dla "Wady i zalety pracy zdalnej" model dostaje dwa podpytania "wady" i "zalety".
5. Poprawnie obsługujemy pytania spoza korpusu i te błędne.

## Etap 6 - struktura frameworku

Struktura frameworku jest praktycznie identyczna z tym opisanym w laboratorium. Jedyną zmianą jest `manager.py` do zarządzania pamięcią modelu i `analysis.py` z rozbudowanym analizatorem zamiast `prompt.py`.

```
rag/
├── retrieval/
│   ├── qdrant.py
│   ├── elastic.py
│   ├── fusion.py      # RRF
├── reasoning/
│   ├── chunking.py    # dzielenie tekstu na frag.
│   ├── analysis.py    # analizator
│   └── validation.py  # funkcje walidujące
├── memory/
│   ├── manager.py     # zarządzanie pamięcią
│   └── pending.json
├── run_benchmark.py   # zapytania testowe
├── config.py          # wykorzystywane zmienne
└── rag_query.py       # bebechy RAG-a
```

## Etap 7

Zostały na szybko przygotowane dwa endpointy w fastAPI (znajdują się w pliku `api.py`):

```python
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
```

Przygotowano też dwa bardzo proste testy, znajdują się w pliku `test_api.py`.

Output z serwera:

![screenshot serwera](sc.png)

```
rag git:(main) ✗ uv run api.py
Starting API server... (=^･ｪ･^=))ﾉ彡☆*:･ﾟ✧
INFO:     Started server process [724]
INFO:     Waiting for application startup.
INFO:     Application startup complete.
INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)

Processing: Czym jest praca zespołowa?
   [DEBUG ANALYZER]: {
    "type": "semantic",
    "weights": {"es": 0.2, "qdrant": 0.8},
    "filters": {"year": null, "author": null},
    "es_keywords": "praca zespołowa",
    "is_ambiguous": false,
    "clarification_question": null,
    "sub_questions": ["Czym jest praca zespołowa?"]
}...
Analysis: Type=semantic | Filters={'year': None, 'author': None}

        Attempt 1/3 (Strategy: standard)...
⏳ Ładowanie modelu embeddingów na mps...
         1. [QDRANT]  2022-07-03T05:32:13 | ID: 3203            | "Czy warto być w związku zawodowym? Związek zawodowy - Twoja droga do awansu Związki zawodowe to organizacje zrzeszające pracowników, którzy połączyli się, aby stworzyć system wzajemnego wsparcia i ochrony. W zamian za to prowadzą negocjacje zbiorowe z pracodawcami w celu uzyskania lepszych warunków pracy, wyższych płac i bezpieczniejszego środowiska pracy. Związek zawodowy - Twoja gwarancja bezpieczeństwa na wypadek utraty pracy W przypadku utraty pracy członkowie związku mają zagwarantowaną pomoc w przekwalifikowaniu się i znalezieniu pracy na innym stanowisku."
         2. [QDRANT]  2022-07-03T03:40:59 | ID: 1236            | "Wszystkie publikacje dostępne są na naszej stronie w zakładce: Materiały szkoleniowe. Rok 2020 to również czas dużej aktywności na naszym facebook'owym profilu. Nasze posty docierały do tysięcy odbiorców! Chcemy przypomnieć te najpopularniejsze: Grając w Lazio, po jednym z treningów zostałem pozbierać piłki do worka. Kilku młodych zawodników zapytało mnie, dlaczego to robię mając człowieka odpowiedzialnego za sprzęt."
         3. [QDRANT]  2024-09-30T13:55:00 | ID: 9067            | "Najgorsze co może być, to praca w zespole, który nie wie, dokąd zmierza i jaki jest cel projektu. Wspólna wizja to jest to paliwo, które napędza ludzi w trudnych momentach, kiedy nic nie wychodzi i terminy gonią. Sama kasa nie zmotywuje grupy do nadludzkiego wysiłku, musi być to poczucie misji i zrozumienie 'dlaczego' w ogóle to robimy."
         4. [QDRANT]  2022-07-03T03:40:59 | ID: 1239            | "Co zależy od nas? Czy warunkujemy od tego sympatię do dziecka / zawodnika? Akceptujemy takim, jakim jest? KLUCZ DO SUKCESU "Na każdego zawodnika, trzeba patrzeć indywidualnie, ale i tak najistotniejsza jest w tym wszystkim samodyscyplina, samodoskonalenie. Prowadząc zespół, prowadzę go na 3 polach: - praca drużynowa - praca indywidualna - praca domowa."
         5. [QDRANT]  2022-07-03T05:32:13 | ID: 3204            | "Związki opowiadają się za sprawiedliwymi płacami i świadczeniami, które wspierają pracowników w potrzebie, ponieważ wiedzą, jak ważne jest posiadanie dochodu w przypadku utraty pracy. Członkostwo w związkach zawodowych daje również pracownikom większą ochronę przed zagrożeniami w miejscu pracy niż tym, którzy do związków nie należą, takimi jak niebezpieczne środowisko pracy czy niezdrowa jakość powietrza. Związek zawodowy - Twoja gwarancja prawa Związki zawodowe to organizacje, które reprezentują interesy pracowników. Prawa i obowiązki związków zawodowych zostały określone przez prawo, które w wielu krajach jest ściśle związane z ustawodawstwem socjalnym."
        Context has 5 docs.

[VALIDATION DEBUG]
      Model response: Praca zespołowa to forma pracy, gdzie grupa ludzi współpracuje razem w celu osiągnięcia wspólnych ce...
      Judge decision (is valid): TRUE
        Validation OK
INFO:     127.0.0.1:64289 - "GET /ask?query=Czym+jest+praca+zespo%C5%82owa%3F HTTP/1.1" 200 OK

Processing: Co się wydarzyło w 2022 roku?
   [DEBUG ANALYZER]: {
    "type": "hybrid",
    "weights": {"es": 0.5, "qdrant": 0.5},
    "filters": {"year": 2022, "author": null},
    "es_keywords": "wydarzenie 2022",
    "is_ambiguous": false,
    "clarification_question": null,
    "sub_questions": ["Co się wydarzyło w 2022 roku?"]
}...
Analysis: Type=hybrid | Filters={'year': 2022, 'author': None}

        Attempt 1/3 (Strategy: standard)...
         1. [ELASTIC] 2022-12-28T09:30:00 | ID: ro_2022_fin_19  | "Gospodarcze podsumowanie roku: inflacja, tarcze i stopy procentowe. Artur Soboń z Ministerstwa Finansów podkreśla znaczenie zerowego VAT na żywność, który zostanie utrzymany. Ekonomiści przewidują wolniejszy wzrost cen w 2023 roku. Źródło: Radio Olsztyn, Data publikacji: 2022-12-28"
         2. [QDRANT]  2022-10-31T10:00:00 | ID: 9174            | "Drożyzna to słowo, które zdominowało rok 2022. Inflacja w Polsce zaczęła rosnąć już wcześniej, ale wojna na Ukrainie i wzrost cen paliw dobiły do 8 złotych za litr w lutym. Szczyt inflacji nastąpił w październiku, osiągając poziom 17,9 procent. Źródło: Radio Olsztyn / PAP, Data publikacji: 2022-10-31"
         3. [ELASTIC] 2022-01-27T02:57:17 | ID: 1c77ea5a_0      | "infoPłockTV | ZUS gotowy do realizacji programu "Rodzina 500 plus" ZUS gotowy do realizacji programu "Rodzina 500 plus" czwartek, 30 grudnia 2021 czwartek, 30 grudnia 2021 158 Views 0 Komentarzy 500+, świadczenie, wypłata, Zakład Ubezpieczeń Społecznych, ZUS Jesteśmy gotowi do realizacji nowych zadań, w tym programu "Rodzina 500 plus" od stycznia 2022 roku – zapewnia prof. Gertruda Uścińska, prezes Zakładu Ubezpieczeń Społecznych. ZUS przygotował specjalny kreator wniosków na PUE ZUS dla rodzin wnioskujących o świadczenie 500 plus. Od 2022 roku obsługę 500 plus zacznie przejmować Zakład Ubezpieczeń Społecznych."
         4. [QDRANT]  2022-05-29T08:39:59 | ID: 8583            | "17 stycznia 2022 - Kurier Kaszubski Kolejny tydzień bieżącego roku przynosi wieści o następnych podwyżkach. Ostatnio "na topie" są te dotyczące rachunków za gaz dla firm. Ich wzrost, czasami o nawet kilkaset procent burzy dotychczasowe kalkulacje, cenniki i każe zadać pytanie "Co dalej?". Drożeje wszystko i dotyczy to wszystkich. Kiedy jednak rachunki za gaz czy prąd dla domowych gospodarstw wzrosną o […] Sytuacja gospodarcza wywiera wpływ nie tylko na kondycję przedsiębiorstw i pozycję ekonomiczną rodzin, ale także na psychikę obywateli i stan zagrożenia ich codziennego bytu."
         5. [ELASTIC] 2022-07-04T07:03:41 | ID: ed75f1e1_4      | "Trzy tygodnie. Tyle wystarczyło by w nocy podjąć nagłą decyzję o opuszczeniu domu. Co takiego wydarzyło się w Baneberry Hall, starej wiktoriańskiej rezydencji, do której wprowadził się Evan Holt z rodziną? Maggie była zbyt mała by pamiętać. Teraz, po dwudziestu pięciu latach wraca."
        Context has 5 docs.

[VALIDATION DEBUG]
      Model response: W 2022 roku w Polsce zdominowały problemy związane z inflacją i podwyżkami cen, szczególnie cen pali...
      Judge decision (is valid): TRUE
        Validation OK
INFO:     127.0.0.1:64314 - "POST /rag HTTP/1.1" 200 OK
```