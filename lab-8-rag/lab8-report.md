# **Laboratorium 8: RAG -- Retrieval jako rozszerzenie wyszukiwania**

> Autor: Jakub Stępień

## **1. Pipeline**

Poniżej znajduje się kompletny opis elementów na które składa się nasz prosty RAG.

### **1.1 Funkcja bazowa**

Funkcja bazowa została skonstruowana zgodnie ze schematem przewidzianym na laboratorium:

```python
def rag_query(user_input: str, prompt_version='A', max_chunks=5, tokens_chunk=200) -> RAGResult:
    analysis = analyze_query(user_input)
    
    # To ES we pass query as a set of keywords merged using 'OR' operator.
    docs_es = search_elasticsearch(analysis.es_keywords, analysis.filters, TOP_K_RETRIEVAL)
    
    # Qdrant gets full query.
    docs_qd = search_qdrant(analysis.search_query, analysis.filters, TOP_K_RETRIEVAL)
    fused_docs = rrf_fusion(docs_es, docs_qd, analysis.weight_es, analysis.weight_qdrant)

    # We select desired amount of documents to insert into LLM context.
    final_docs = fused_docs[:TOP_K_FINAL]
    
    # Split documents into small chunks.
    chunks_used = []
    for doc in final_docs:
        for chunk in chunk_text(doc.text, tokens_chunk):
            chunks_used.append((chunk, doc.id))
            if len(chunks_used) >= max_chunks: break
        if len(chunks_used) >= max_chunks: break
    
    # Fallback in case we don't have enough sources.
    if not chunks_used: 
        prompt = ""
        response = "BRAK DOKUMENTÓW."
    else:
        # Create prompt for LLM and store it response.
        prompt = build_prompt(chunks_used, user_input, prompt_version)
        try: 
            response = re.sub(r'<think>.*?</think>', '', ollama.chat(model=MODEL_LLM_2, messages=[{'role':'user', 'content':prompt}])['message']['content'], flags=re.DOTALL).strip()
        except Exception as e: 
            response = f"Błąd LLM: {e}"
    
    return RAGResult(user_input, analysis, final_docs, chunks_used, prompt_version, prompt, response)
```

### **1.2 Analiza zapytania**

Funkcja `analyze_query_llm` wykorzystuje mniejszy model `qwen2.5:3b`. Główną motywacją jest przyśpieszenie testowania - szybciej działa niż większy model, którego pytam się już o końcową odpowiedź tzn. `qwen3:8b`.

Na wejściu podajemy string `user_input`, następnie przygotowywujemy `system_prompt` dla naszego LLMa/"klasyfikatora":

```python
system_prompt = """
Jesteś ekspertem klasyfikującym zapytania użytkownika. Twoim zadaniem jest analiza zapytania.

1. DOKONAJ KLASYFIKACJI I PRZYDZIEL WAGI:
   - "keyword": kody, ID, nazwiska → ES:0.8, QD:0.2
   - "semantic": definicje, pytania "co to" → ES:0.2, QD:0.8
   - "hybrid": fakty, daty → ES:0.5, QD:0.5

...

FORMAT JSON (zwróć tylko to):
{
  "query_type": "keyword|semantic|hybrid",
  "weight_es": 0.5,
  "weight_qdrant": 0.5,
}
"""
```

Schemat postępowania wygląda następująco:

1. Znajdziemy krótki kod, id, nazwisko, etc. -> przydzielamy większą wagę dla ES.
2. Zapytanie to bardziej złożone pytania o definicje / coś abstrakcyjnego -> przydzielamy większą wagę dla Qdranta.
3. W wyniku zapytania chcemy dostać konkretne informacje / fakty, często związane z jakąś datą -> przydzielamy wagi po równo.
4. Jeżeli modelowi nie uda się sklasyfikować danego zapytania -> również przydzielamy wagi po równo.

### **1.3 Retrieval**

Retrieval realizują dwie funkcje: `search_elasticsearch` i `search_qdrant`. Wewnątrz nich wywołujemy standardowe zapytania dla danego narzędzia. Zasadniczą różnicą między nimi jest to, że ES dostaje jako `query` listę keywordów połączonych operatorem `OR`, zaś Qdrant przyjmuje cały tekst zapytania.

### **1.4 Fusion i selekcja kontenkstu**

Ten krok to znany nam z poprzedniego laboratorium RRF. Wewnątrz funkcji `rrf_fusion` przetwarzamy dokumenty wyciągnięte z ES (`docs_es`) i Qdranta (`docs_qdrant`). Następnie wyliczamy dla każdego `score` i zwracamy jako wynik posortowaną malejąco listę top k dokumentów. To jest nasz wstępny, jeszcze nie obrobiony kontekts dla LLMa.

### **1.5 Chunking**

Funkcja `chunk_text(text: str, max_tokens: int)` przyjmuje tekst jakiegoś dokumentu oraz informację na jak duże chunki dzielić - w naszym przypadku jest to 200 tokenów. Przyjmujemy heurystykę, że 1 token to mniej więcej tyle samo co 4 znaki. W ten sposób przeglądamy zdania występujące w analizowanym tekście i doklejamy je do wynikowego chunka, aż nie osiągniemy limitu znaków.

### **1.6 Konstrukcja promptu**

Funkcja `build_prompt` obsługuje tworzenie trzech wariantów promptów do LLMa. Prosty, bardziej rozbudowany i few-shot example.

Wariant A:

```python
prompt = f"""Odpowiedz na pytanie, używając wyłącznie poniższych fragmentów:

{fragments}

Pytanie: {question}

Odpowiedź:"""
```

Wariant B:

```python
prompt = f"""Odpowiedz wyłącznie na podstawie fragmentów poniżej.
Jeśli nie znajdziesz odpowiedzi, napisz: "BRAK INFORMACJI".
Dodaj cytat potwierdzający odpowiedź (w cudzysłowie) oraz numer fragmentu [X].

Fragmenty:
{fragments}

Pytanie: {question}

Odpowiedź (z cytatem i numerem źródła):"""
```

Wariant C:

```python
prompt = f"""Jesteś asystentem RAG. Odpowiadasz TYLKO na podstawie podanych źródeł.

=== PRZYKŁAD 1 ===
Fragmenty:
[1] Fotosynteza to proces przekształcania światła w energię. [ID: bio-01]
[2] Chlorofil nadaje roślinom zielony kolor. [ID: bio-02]

Pytanie: Czym jest fotosynteza?
Odpowiedź: Fotosynteza to proces przekształcania światła w energię [1].
Źródła: bio-01

=== PRZYKŁAD 2 ===
Fragmenty:
[1] Polska leży w Europie Środkowej. [ID: geo-01]

Pytanie: Jaka jest stolica Francji?
Odpowiedź: BRAK INFORMACJI - podane fragmenty nie zawierają informacji o Francji.

=== TWOJE ZADANIE ===
Fragmenty:
{fragments}

Pytanie: {question}

Odpowiedź (z numerami źródeł):"""
```

### **1.7 Odpowiedź LLM**

Odpowiedź `response` uzyskaną po wywołaniu metody `ollama.chat()` zwracamy wraz z innymi istotnymi danymi w obiekcie `RAGResult`.

```python
@dataclass
class RAGResult:
    query: str
    analysis: QueryAnalysis
    documents: List[Document]
    chunks_used: List[Tuple[str, str]]
    prompt_text: str
    response: str
```

Na podstawie tego obiektu wypisujemy wyniki eksperymentu na konsolę.

## **2. Test**

### **2.1 Wykorzystane zapytania**

Do testów wykorzystałem poniższe zapytania:

```python
TEST_QUERIES = [
    ("Czym jest praca zespołowa?", "semantyczne"), # 1
    ("Ludzie działający razem", "parafraza"), # 2
    ("PAN", "akronim"), # 3
    ("LP-78", "id_dokumentu"), # 4
    ("KPO", "akronim"), # 5
    ("Jak pokonać kryzys zaufania?", "abstrakcyjne"), # 6
    ("Co ludzie mówią o komunikacji miejskiej w Krakowie?", "filtr_autor"), # 7
    ("Lewandowski piłka nożna", "metadane"), # 8
    ("Co to odpowiedzialność moralna?", "semantyczne"), # 9
    ("Jakie były informacje/wiadomości ze świata w 2022 roku?", "factual"), # 10
    ("Charry", "nazwisko z błędem"), # 11
    ("Co wpływa na karierę?", "abstrakcyjne"), #12
]
```

Większość zapytań jest taka jak zaproponowano w treści do laboratorium z dodatkami dotyczącymi zadań gramatycznych (Charry zamiast Harry Potter), akronimami (KPO - Krajowy Plan Odbudowy) i sematycznymi ("Co wpływa na karierę?" z wcześniejszego laboratorium).

### **2.2 Odpowiedzi RAGa**

#### **2.2.1 Pytanie 1 - Czym jest praca zespołowa?**

**Konfiguracja:** semantic | Wagi: ES=0.2, QD=0.8

**Wykorzystane źródła:**

📚 Źródła (Top 5):

 1. 3203 | "Czy warto być w związku zawodowym? Związek zawodowy - Twoja droga do awansu Związki zawodowe to organizacje zrzeszające pracowników, którzy połączyli się, aby stworzyć system wzajemnego wsparcia i ochrony. W zamian za to prowadzą negocjacje zbiorowe z pracodawcami w celu uzyskania lepszych warunków pracy, wyższych płac i bezpieczniejszego środowiska pracy. Związek zawodowy - Twoja gwarancja bezpieczeństwa na wypadek utraty pracy W przypadku utraty pracy członkowie związku mają zagwarantowaną pomoc w przekwalifikowaniu się i znalezieniu pracy na innym stanowisku."
 2. 1236 | "Wszystkie publikacje dostępne są na naszej stronie w zakładce: Materiały szkoleniowe. Rok 2020 to również czas dużej aktywności na naszym facebook'owym profilu. Nasze posty docierały do tysięcy odbiorców! Chcemy przypomnieć te najpopularniejsze: Grając w Lazio, po jednym z treningów zostałem pozbierać piłki do worka. Kilku młodych zawodników zapytało mnie, dlaczego to robię mając człowieka odpowiedzialnego za sprzęt."
 3. 9067 | "Najgorsze co może być, to praca w zespole, który nie wie, dokąd zmierza i jaki jest cel projektu. Wspólna wizja to jest to paliwo, które napędza ludzi w trudnych momentach, kiedy nic nie wychodzi i terminy gonią. Sama kasa nie zmotywuje grupy do nadludzkiego wysiłku, musi być to poczucie misji i zrozumienie 'dlaczego' w ogóle to robimy."
 4. 1239 | "Co zależy od nas? Czy warunkujemy od tego sympatię do dziecka / zawodnika? Akceptujemy takim, jakim jest? KLUCZ DO SUKCESU "Na każdego zawodnika, trzeba patrzeć indywidualnie, ale i tak najistotniejsza jest w tym wszystkim samodyscyplina, samodoskonalenie. Prowadząc zespół, prowadzę go na 3 polach: - praca drużynowa - praca indywidualna - praca domowa."
 5. 3204 | "Związki opowiadają się za sprawiedliwymi płacami i świadczeniami, które wspierają pracowników w potrzebie, ponieważ wiedzą, jak ważne jest posiadanie dochodu w przypadku utraty pracy. Członkostwo w związkach zawodowych daje również pracownikom większą ochronę przed zagrożeniami w miejscu pracy niż tym, którzy do związków nie należą, takimi jak niebezpieczne środowisko pracy czy niezdrowa jakość powietrza. Związek zawodowy - Twoja gwarancja prawa Związki zawodowe to organizacje, które reprezentują interesy pracowników. Prawa i obowiązki związków zawodowych zostały określone przez prawo, które w wielu krajach jest ściśle związane z ustawodawstwem socjalnym."

**Odpowiedź modelu (prompt A):**

Praca zespołowa to forma współpracy, w której członkowie zespołu mają wspólną wizję i cel projektu. Kluczowe jest poczucie misji oraz zrozumienie „dlaczego” wykonuje się zadania, co napędza grupę w trudnych sytuacjach. Brak wspólnej wizji prowadzi do nieskuteczności zespołu, ponieważ sama kasa nie zmotywuje do nadludzkiego wysiłku. (źródło: 9067)

**Odpowiedź modelu (prompt B):**

Odpowiedź (z cytatem i numerem źródła): Praca zespołowa to współpraca w grupie z udziałem wspólnego celu i wizji, która motywuje do działania w trudnych sytuacjach. "Wspólna wizja to jest to paliwo, które napędza ludzi w trudnych momentach..." [3].

**Odpowiedź modelu (prompt C):**

Odpowiedź: Praca zespołowa to forma współpracy, która wymaga wspólnej wizji i celu, aby napędzać grupę w trudnych sytuacjach. Kluczem do skutecznej pracy w zespole jest poczucie misji i zrozumienie "dlaczego" wykonuje się dane zadanie, a nie tylko materialne motywacje [3].  
Źródła: 9067

**Ocena: (2/2)** Wszystkie wersje promptów dały satysfakcjonujący wynik. Każdy miał zawarty w sobie odnośniki do dokumentu z którego korzystał. Minimalnie na prowadzenie wyszła odpowiedź C.

#### **2.2.2 Pytanie 2 - Ludzie działający razem**

**Konfiguracja:** hybrid | Wagi: ES=0.5, QD=0.5

**Wykorzystane źródła:**

📚 Źródła (Top 5):

1. 79877d2a_4 | "Uważa się, że rośliny adaptogenne to takie, które mają normalizujący wpływ na ludzki ustrój, nie powodujące nadstymulacji i nie blokujące normalnych jego funkcji, działające raczej jako "tonicum" czy "panaceum". Za działanie adaptogenne roślin odpowiadają ich właściwości antyoksydacyjne, stymulujące układ immunologiczny, wpływające stymulująco na procesy pamięciowe, polepszające koncentrację, a także działające na poprawę nastroju i samopoczucia."
2. 1645 | "Wszystko udało się tak jak planowaliśmy a goście miło wspominają wspólną zabawę. Do następnego razu. A.J Public Relations."
3. 4e03ef7c_4 | "A jeśli interesuje Was, jak wyglądał Zakrzów pięćdziesiąt lat temu, jakie miejsca, przestrzenie i historie go tworzyły, jak kształtowała się jego lokalna tożsamość i kto ją współtworzył, dołączcie 29 czerwca o godzinie 12:00 do zbiórki prywatnych fotografii dokumentujących życie osiedla w przeszłości! Razem stworzymy sąsiedzką kronikę w ramach inicjatywy Zakrzów Wczoraj, Zakrzów Dziś. Stwórzmy razem sąsiedzką kronikę! Zebrane w trakcie sąsiedzkich rozmów w plenerze zdjęcia osiedlowych miejsc, przestrzeni, budynków, ludzi i dotyczących ich historii staną się kanwą zakrzowskiej kroniki. Będzie miło, inspirująco, odkrywczo, ciekawie."
4. 6811 | "Wspólnie spędzają czas i szkolą się chociażby z Insights Discovery. W ubiegłym roku praktykanci w ramach wdrożenia uczestniczyli w grze w biurze, w której podzieleni na zespoły mieli do wykonania różne zadania (np. zanucenie singla Męskiego Grania czy wypożyczenie auta służbowego). Pozwoliło im to dowiedzieć się jakie zasady i procedury obowiązują w organizacji, a także dało szansę poznania naszych pracowników w różnych działach. W trakcie wakacji praktykanci mają za zadanie zorganizować wspólny projekt, w zeszłym roku zintegrowali całą firmę wokół celu charytatywnego. Myślę, że to co nas wyróżnia to właśnie fakt, że umożliwiamy uczestnikom programu angażować się w dodatkowe aktywności."
5. 42d89ad1_40 | "Mimo to ciąża w połączeniu z rozpoznaniem raka piersi nie jest niemożliwa. Leczenie raka wymaga ... Poznanie taksanów w leczeniu chemioterapii raka piersi Taksany są lekami, które działają hamująco na wzrost komórek poprzez zatrzymywanie części komórek. Taksany mogą zakłócać strukturę mikrotubul i mogą być stosowane w leczeniu raka. Jeden rodzaj inhibitora mitotycznego i substancji przeciwmikrotubulowych, które są ważne dla organizmu i taksanów, można stosować razem z adiuwantami lub neo-adiuwantami w chemioterapii."

**Odpowiedź modelu (prompt A):**

Odpowiedź: Ludzie działający razem tworzą sąsiedzką kronikę, zbierając fotografie dokumentujące życie osiedla w przeszłości, aby wspólnie odkrywać i zapamiętywać historie Zakrzowa.

**Odpowiedź modelu (prompt B):**

Odpowiedź (z cytatem i numerem źródła): Ludzie działający razem są wspomniani w fragmencie [3], gdzie opisano inicjatywę tworzenia sąsiedzkiej kroniki: „Razem stworzymy sąsiedzką kronikę w ramach inicjatywy Zakrzów Wczoraj, Zakrzów Dziś” [3].

**Odpowiedź modelu (prompt C):**

Odpowiedź (z numerami źródeł): Ludzie działający razem tworzą sąsiedzką kronikę w ramach inicjatywy Zakrzów Wczoraj, Zakrzów Dziś, zbierając zdjęcia i historie osiedla, aby stworzyć wspólną dokumentację życia lokalnego [3].

**Ocena: (1/2)** Co prawda nie otrzymaliśmy tutaj podobnych wyników co do zapytania "Czym jest praca zespołowa?", ale model odpowiedział najlepiej jak umiał na podstawie dostępnego kontekstu. Ponownie bardziej rozbudowane prompty przyniosły lepszy efekt. Słabym ogniwem była przyjęta konfiguracja z równym rozłożeniem wag - pewnie mniejszy model nie potrafił sklasyfikać dobrze zdania i dostaliśmy domyślny fallback.

#### **2.2.3 Pytanie 3 - PAN **

**Konfiguracja:** keyword | Wagi: ES=0.8, QD=0.2

**Wykorzystane źródła:**

📚 Źródła (Top 5):

1. 7a8e64fa_14 | "Paliwo mu się skończyło ? 26. Dodane przez WSPOLCZUJE, w dniu - 23-10-2018 16:09 Wspolczuje Panu Panie Grzegorzu Aleksandrze w jakim towarzystwie wyborcy Pana postawili. Jak Pan w tym akwarium wytrzyma te kolejne 5-lat!? 27."
2. a28a93a1_71 | "W zakresie, w jakim podstawą przetwarzania Pani/Pana danych osobowych jest zgoda, ma Pani/Pan prawo wycofania zgody. Pożyczka na dowód Szybka pożyczka i kredyt bez BIK Kredyt gotówkowy; Kredyt i szybka pożyczka na dowód. Należy również spełniać następujące warunki dodatkowe:. 90% pożyczek udzielamy od ręki! Odwiert, raty lub kredyt na dowód i student do morza możliwe przedostać się dwa szturchańce zwał środka, co mieni, Pola ->Chwilówka gliwice ul. piwna - szybka decyzja."
3. a28a93a1_11 | "Skorzystaj z Pożyczki Gotówkowej i zapewnij bliskim to, czego potrzebują. Pożyczka gotówkowa dla syna - wyeksponowani Pożyczka gotówkowa bez BIK dostępna dla pożyczka pieniężna dla syna każdego Pożyczka gotówkowa bez weryfikacji BIK cechuje się jasnymi i przejrzystymi dzięki której kupiłbym znacznie więcej niż tylko zestaw kluczy dla syna. Pożyczka na utworzenie stanowiska pracy dla bezrobotnego, w tym bezrobotnego skierowanego przez powiatowy urząd pracy. Pożyczka pieniężna dla osób fizycznych Witam Pan / Pani Jestem inwestorem z dużym kapitałem Finans. Pożyczka pieniężna dla osób fizycznych Witam Pan / Pani Jestem inwestorem z dużym kapitałem Finansowy."
4. 5cf6b86b_2 | "Bardzo dobra opieka nad pacjentem. Gabriela 27.12.2016 Bardzo profesjonalna wizyta. Pani Ewelina ma niesamowicie rozległą wiedzę i wyczucie pacjenat. Katarzyna 23.12.2016 Jak zawsze jestem bardzo zadowolona z rehabilitacji. Pan Artur jest wspaniałym rehabilitantem."
5. 7a8e64fa_4 | "Dodane przez ja, w dniu - 23-10-2018 10:31 6. Dodane przez Zenek, w dniu - 23-10-2018 10:31 Bardzo ładny wynik pani Uli 600 głosów, ładny wynik radnego Wawera i Biernackiego, KOMPROMITACJA PiS: Szalkowska, Tutkalik pożal się Boże Kutny. Pan Bóg uchronił samorząd od nich 7. Dodane przez zdegudtowany, w dniu - 23-10-2018 10:36 Panie Mirku i Pan w PiS-ie? Jak tak można!"

**Odpowiedź modelu (prompt A):**

Odpowiedź: PAN to forma wypowiedzenia używana w języku polskim do formalnego wskazania mężczyzny, np. "Pan" lub "Panie" jako tytuł. W kontekście fragmentu [1] odnosi się do formy adresowej w korespondencji.

**Odpowiedź modelu (prompt B):**

BRAK INFORMACJI.

**Odpowiedź modelu (prompt C):**

Odpowiedź: BRAK INFORMACJI - podane fragmenty nie zawierają informacji o "PAN".

**Ocena: (1/2)** Tutaj nie poradziliśmy sobie. Brak informacji w przypadku promptów B i C jest poprawnym rozwiązaniem bo pytaliśmy o Polską Akademię Nauk tylko w postaci skróconej. Za to można przyznać 1pkt bo ładnie obsłużyliśmy tę sytuację.

#### **2.2.4 Pytanie 4 - LP-78**

**Konfiguracja:** keyword | Wagi: ES=0.8, QD=0.2

**Wykorzystane źródła:**

📚 Źródła:

1. 63653f32_2 | "To właśnie ta różnica powoduje, że Lasy Państwowe są tak bogate." Jednym słowem, za dobrą kondycją finansową LP stoją zulowcy. Niestety nie ma to przełożenia na ich zarobki. Czy zatem warto, aby system, w jakim funkcjonują LP był zmieniony? Profesor odpowiada: "(...) za decydujący [za tym rozwiązaniem - przyp."
2. 63653f32_3 | "red.] uważam argument sprawiedliwego podziału dóbr. Obecny układ jest pod tym względem niedobry. Ci, którzy tyrają fizycznie, często ryzykując zdrowiem, a więc drwale, dostają małe pieniądze. Ci, którzy zlecają tę pracę zza biurka - znacznie większe. Środowisko naukowców coraz częściej dostrzega zatem problem przedsiębiorców leśnych oraz sytuacji LP i coraz głośniej, odważniej o nich mówi."
3. 63653f32_1 | "Podatek leśny jest niski" - zaznacza naukowiec. Skąd zatem dobra sytuacja finansowa LP? Dowiadujemy się o tym z dalszej wypowiedzi Szwagrzyka: "Lasy zarabiają na różnicy między tym, co uzyskują ze sprzedaży drewna, a tym, co płacą podwykonawcom za wycięcie i zwiezienie surowca. Cena drewna w Polsce jest zbliżona do tej w Niemczech czy Szwecji, ale cena ludzkiej pracy jest [u nas - przyp. red.] o wiele niższa."
4. 2d523cdd_5 | "w zw. z art. 78 ust. 4 Ustawy z dnia 20.06.97 Prawo o ruchu drogowym Dz. U. nr 108 poz. 908 z późn. zm. W dniu 3 kwietnia 2014 roku ok. godz. 16.00 inspektor Straży Miejskiej P. K. ujawnił wykroczenie drogowe polegające na zaparkowaniu pojazdu marki A."
5. 63653f32_0 | "Za dobrą kondycją finansową LP stoją zulowcy W "Tygodniku powszechnym" nr 8/2018 (3580) ukazał się ciekawy wywiad z prof. Jerzym Szwagrzykiem, dyrektorem Instytutu Ekologii i Hodowli Lasu na Wydziale Leśnym Uniwersytetu Rolniczego w Krakowie. Profesor opowiada o Lasach Panstwowych, a także o genezie ich dobrej kondycji finansowej. "Lasy działają jak korporacja. Wypożyczyły teren od Państwa i nim gospodarują. Pokrywają wszystkie koszty tego gospodarowania nie biorąc nic z budżetu, ale też niewiele do niego wkładają."

**Odpowiedź modelu (prompt A):**

Odpowiedź: LP-78 odnosi się do sytuacji finansowej Lasy Państwowe, która wynika z różnicy między ceną drewna sprzedawanego w Polsce (blisko cen w Niemczech i Szwecji) a niskimi kosztami pracy w kraju. Taka sytuacja pozwala na dobre wyniki finansowe, ale jednocześnie prowadzi do nierówności w zarabianiu: drwale otrzymują mało, podczas gdy zarządzający zlecają pracę zza biurka zarabiają więcej. Naukowcy krytykują ten układ jako nieuczciwy.

**Odpowiedź modelu (prompt B):**

BRAK INFORMACJI.

**Odpowiedź modelu (prompt C):**

Odpowiedź: BRAK INFORMACJI - podane fragmenty nie zawierają informacji o LP-78.

**Ocena: (2/2)** W przypadku gdy w naszych dokumentach nie znajdowało się wprost hasło 'LP-78' odpowiedzi B i C są jak najbardziej poprawne bo to wychwyciły.

#### **2.2.5 Pytanie 5 - KPO**

**Konfiguracja:** keyword | Wagi: ES=0.8, QD=0.2

**Wykorzystane źródła:**

📚 Źródła (Top 5):

1. kpo_forum_04 | "Słuchajcie, czy te pożyczki na szerokopasmowy internet z KPO (inwestycja C1.1.1) są faktycznie tak nisko oprocentowane, jak obiecują w reklamach? Prowadzę małego ISP na wsi i zastanawiam się, czy w to wchodzić, czy lepiej szukać finansowania komercyjnego. Boję się, że ilość papierologii przy unijnych środkach mnie po prostu wykończy."
2. ro_2022_pol_05 | "Polityczne napięcia w koalicji rządzącej wokół środków z KPO. Solidarna Polska Zbigniewa Ziobry sprzeciwia się projektowi zmian w sądownictwie, nazywając unijne środki lichwą. Rzecznik rządu Piotr Muller sugeruje szukanie poparcia u opozycji, jeśli koalicjant nie poprze ustawy. Źródło: PAP, Data publikacji: 2022-12-20"
3. data_008_bill_opp | "Podczas burzliwej debaty parlamentarnej posłowie koalicji rządzącej bronili założeń dokumentu UD-209, argumentując, że jest on niezbędny do odblokowania środków z KPO. Krytycy zwracali jednak uwagę na błędy legislacyjne i brak konsultacji społecznych przed skierowaniem projektu do laski marszałkowskiej. Głosowanie nad całością ustawy zaplanowano na najbliższy czwartek."
4. ro_2022_kpo_04 | "Negocjacje z Komisją Europejską w sprawie KPO trwają. Polska walczy o prawie 24 miliardy euro dotacji i 11 miliardów pożyczek. Mimo uzgodnień, środki są blokowane przez zarzuty dotyczące praworządności. Projekt nowelizacji ustawy o Sądzie Najwyższym trafił do Sejmu w grudniu. Źródło: Radio Olsztyn, Data publikacji: 2022-12-15"
5. kpo_cult_03 | "Dzięki środkom z komponentu B2.2 KPO, lokalny dom kultury wreszcie doczeka się cyfryzacji swoich unikalnych zbiorów etnograficznych. Projekt zakłada nie tylko skanowanie dokumentów, ale też stworzenie wirtualnego muzeum dostępnego dla zwiedzających z całego świata. To ogromna szansa na promocję naszego regionu, która bez wsparcia z funduszu NextGenerationEU nie byłaby możliwa."

**Odpowiedź modelu (prompt A):**

Odpowiedź: KPO (Krajowy Program Operacyjny) to program finansujący inwestycje w Polsce, w tym np. szerokopasmowy internet (inwestycja C1.1.1), oferujący niskooprocentowane kredyty. Jednak związek z KPO wiąże się z politycznymi napięciami, np. sprzeciwem Solidarnej Polski, która nazywa unijne środki "lichwą", oraz krytyką legislacyjną i brakiem konsultacji społecznych. Prowadzenie projektu może być trudne z powodu papierologii i wątpliwości co do jego efektywności.

**Odpowiedź modelu (prompt B):**

Odpowiedź: W fragmentach wspomniano o pożyczkach na szerokopasmowy internet z KPO, które są promowane jako nisko oprocentowane. Słuchajcie, czy te pożyczki na szerokopasmowy internet z KPO (inwestycja C1.1.1) są faktycznie tak nisko oprocentowane, jak obiecują w reklamach? [1]

**Odpowiedź modelu (prompt C):**

Odpowiedź (z numerami źródeł): KPO (Krajowy Program Operacyjny) to program finansowy, który w ramach unijnych środków jest wykorzystywany do realizacji projektów rozwojowych. W kontekście fragmentów:  
1. KPO jest omawiany w kontekście pożyczek na szerokopasmowy internet, gdzie podnoszony jest temat niskiego oprocentowania i administracyjnych trudności związanych z unijnymi środkami [1].  
2. KPO jest również przedmiotem politycznych dyskusji, np. wokół projektu zmian w sądownictwie, gdzie unijne środki są krytykowane jako "lichwa" przez część opozycji [2].  
3. W ramach KPO prowadzone są debaty parlamentarne dotyczące odblokowania środków, w tym projektu UD-209, który wymagał konsultacji społecznych i został przedstawiony jako niezbędny dla rozwoju [3]. Źródła: kpo_forum_04, ro_2022_pol_05, data_008_bill_opp

**Ocena: (1/2)** Odpowiedź C wypadła najlepiej przedstawiając listę punktów, gdzie każdy z nich cytuje jakieś źródło. Wyhalucynowana została za to pełna nazwa projektu "Krajowy Program Operacyjny" a nie "Krajowy Plan Odbudowy" dlatego nie można przyznać pełnych punktów.

#### **2.2.6 Pytanie 6 - Jak pokonać kryzys zaufania?**

**Konfiguracja:** semantic | Wagi: ES=0.2, QD=0.8

**Wykorzystane źródła:**

📚 Źródła (Top 5):

1. 6841 | "Zastanowimy się nad tym co robić, aby konflikt w relacji miał szansę więcej wnieść niż zburzyć. Z bezpiecznej odległości przyjrzymy się tej potencjalnie groźnej bestii. Spróbujemy odczarować negatywne myślenie o konflikcie, odkryć jego mniej oczywiste oblicze. Wszystko po to, aby poczuć siłę i możliwość wyboru w sytuacji kryzysu w relacji. Co zrobić, aby konflikt "był po naszej stronie"?"
2. 432 | "Sprawdź stan swojej aktualnej organizacji Czy posiadasz politykę zakupową? Czy Twoi dostawcy mają obowiązek działania zgodnie z Kodeksem Etyki? Czy posiadasz wyodrębniony kodeks etyczny dla pracowników działu zakupów? Czy przeprowadzasz regularną ocenę ryzyka nadużyć? Czy masz procedurę monitorowania zgodności dostawców i dokonywanych zakupów?"
3. 5687 | "A gdyby wszystko miało zacząć się dziś?Wyobraźmy sobie, że jest niedziela, przechadzamy się po bulwarach San Francisco, gdy nagle Cyganka chwyta nas za rękę, by odczytać z niej przyszłość.Lekko rozbawieni, pozwalamy na to, ale nagle... Jak radzić sobie w pracy z ludźmi, którzy pozbawiają cie energii!Pracujesz z emocjonalnymi wampirami? Naucz się przed nimi bronić!"
4. 6840 | "Ważne: spotkania mają charakter warsztatowy, rozwojowy – będzie zatem okazja do zdobycia informacji, ale przede wszystkim do rozmowy, wymiany doświadczeń, przyglądania się sobie, doświadczania, ćwiczenia nowych umiejętności; nie stanowią natomiast pomocy terapeutycznej w przypadku np. przeżywanego głębokiego kryzysu w związku 05. 2019 OSWOIĆ KONFLIKT Konfliktów w bliskich związkach nie sposób uniknąć, można jednak świadomie wybrać sposób przechodzenia przez nie i ich rozwiązywania. Odpowiednie nastawienie wobec trudnej sytuacji jest pierwszym krokiem do konstruktywnego radzenia sobie z nią. Na warsztatach zrobimy ten pierwszy krok."
5. 1480 | "Myślę, że to problem większości z nas. Jak długo zastanawiamy się czy nam się chce tak długo jesteśmy na straconej pozycji. Jak ruszyć z tego impasu? Jak ruszyć z miejsca? W przebłyskach świadomości planuj swoje cele."

**Odpowiedź modelu (prompt A):**

Odpowiedź: Aby pokonać kryzys zaufania, należy podejść do konfliktu z bezpiecznej odległości, odczarować negatywne myślenie i odkryć jego mniej oczywiste oblicze. Kluczem jest poczucie siły i możliwości wyboru w sytuacji kryzysu, co pozwala na zbudowanie nowej relacji opartej na wzajemnym zrozumieniu i odpowiedzialności. Warto też skupić się na własnych granicach emocjonalnych i działaniu zgodnie z wartościami, by zredukować wpływ osób, które pozbawiają energii.

**Odpowiedź modelu (prompt B):**

BRAK INFORMACJI.

**Odpowiedź modelu (prompt C):**

Odpowiedź (z numerami źródeł): BRAK INFORMACJI - podane fragmenty nie zawierają informacji o pokonaniu kryzysu zaufania.

**Ocena: (1/2)** Rzeczywiście źródła nie mówią wprost o kryzysie zaufania, może delikatnie go muskają. Odpowiedź promptów B i C jest adekwatna do sytuacji. Również analizator poprawnie zaklasyfikował zdanie zwiększając wagę odpowiedziom Qdranta. Wydaje mi się, że tutaj jest kwestia tego, że w korpusie nie mieliśmy wystarczająco tekstów dookoła tego tematu.

#### **2.2.7 Pytanie 7 - Co ludzie mówią o komunikacji miejskiej w Krakowie?**

**Konfiguracja:** semantic | Wagi: ES=0.2, QD=0.8

**Wykorzystane źródła:**

> Disclaimer: Te newsy są syntetycznie wygenerowane i były kiedyś w trakcie semestru dołączone do datasetu.

📚 Źródła (Top 5):

1. 3278 | "Dlatego podjęliśmy decyzje o zmianie taryfy. Najmniej podrożeją bilety okresowe. Miasto od lat promuje tego rodzaju zakup - dodaje. Jeżeli chcemy zachęcić ludzi do korzystania z komunikacji miejskiej musimy zadbać o to, by oferta cenowa była konkurencyjna wobec transportu samochodowego - Kwestia komunikacji miejskiej musi być rozpatrywana w szerszym ujęciu - twierdzi radny Prawa i Sprawiedliwości Andrzej Skiba. - To jest pytanie o to jak widzimy rolę samochodów i komunikacji miejskiej, SKM oraz rowerzystów."
2. 3280 | "Uważam, że musimy zachęcać do komunikacji miejskiej. Uważam, że musimy zachęcać osoby z okolicznych miast by korzystały z biletów miesięcznych. Zmiany proponowane przez prezydenta Borawskiego idą w przeciwnym kierunku. Zależy mi na komunikacji, codziennie z niej korzystam, wiem jakie problemy jej towarzyszą - dodaje radny opozycji. Pasażerowie dopiero na siódmym miejscu, po m.in. awariach taboru, wymieniają ceny biletów w kwestii niekorzystania z komunikacji - Każda podwyżka cen biletów to ciężka decyzja - tłumaczy radny Koalicji Obywatelskiej Jan Perucki."
3. 9040 | "Pasażerowie krakowskich tramwajów i autobusów mogą teraz usłyszeć przystanki zapowiadane przez chyba najbardziej znany głos w Polsce. Popularny krytyk kulinarny i miłośnik historii, nierozerwalnie związany z Krakowem, zgodził się użyczyć swojego charakterystycznego barytonu miastu. To wspaniała inicjatywa, która wprowadza odrobinę galicyjskiego klimatu i uśmiechu do codziennych dojazdów do pracy."
4. 9043 | "Dzisiaj rano jadąc 'pięćdziesiątką' prawie parsknąłem śmiechem, gdy usłyszałem ten znajomy, dystyngowany głos zapowiadający 'Teatr Bagatela'. To genialne posunięcie ze strony miasta, bo ten człowiek jest żywym symbolem Krakowa i lokalnego patriotyzmu. Od razu podróż mija przyjemniej, gdy ma się wrażenie, że przewodnik oprowadza nas po mieście."
5. 720 | "MG: Tak - więcej odwagi, a mniej chłodnej kalkulacji. Bądźmy prawdziwi, wyrażajmy siebie – nasi odbiorcy zawsze wyczują fałsz. Na pewno dobrym kanałem komunikacji jest Instagram, o który warto dbać, warto rozwijać relacje z odbiorcą, warto wchodzić w interakcje z użytkownikami oraz publikować regularnie swoje prace. I nie zapomnijmy o kosmosie,, jak nie ma kosmosu, to nie ma lajków (śmiech) … KP: A cóż to dokładnie oznacza? MG: To moje nieco żartobliwe podejście do sprawy, ale rzeczywiście mam wrażenie, że jeśli tematyka prac nie jest "kosmiczna", nie jest prowokacyjna, kolorowa, kontrowersyjna, to wówczas takie prace bardzo często przepadają w internetowym gąszczu bez słowa."

**Odpowiedź modelu (prompt A):**

Ludzie mówią o komunikacji miejskiej w Krakowie w kontekście zmian cen, promocji biletów okresowych oraz potrzeby konkurencyjności wobec transportu samochodowego. Radni podkreślają, że należy zachęcać do korzystania z komunikacji miejskiej, szczególnie poprzez obniżenie cen biletów miesięcznych, a zmiany proponowane przez prezydenta Borawskiego są oceniane jako nieprzyjazne. Pasażerowie podkreślają, że priorytetem są problemy takie jak awarie taboru, a podwyżki cen biletów są trudnymi decyzjami. Dodatkowo, w Krakowie wprowadzono inicjatywę z udziałem znanej osoby, która nadaje komunikacji miejskiej więcej charakteru i uśmiechu.

**Odpowiedź modelu (prompt B):**

Ludzie mówią o komunikacji miejskiej w Krakowie zarówno w kontekście zmian cen, jak i inicjatyw poprawiających doświadczenie pasażerów. Radni podkreślają konieczność konkurencyjnej oferty cenowej wobec transportu samochodowego oraz trudność decyzji o podwyżkach („Każda podwyżka cen biletów to ciężka decyzja” [2]). Wspominają też, że problemy z komunikacją są często związane z awariami pojazdów, a nie tylko z cenami [2]. Dodatkowo, inicjatywa z udziałem znanej osoby daje „odrobinę galicyjskiego klimatu i uśmiechu” do codziennych dojazdów [3].  

Cytaty:  
„Najmniej podrożeją bilety okresowe. Miasto od lat promuje tego rodzaju zakup” [1].  
„Każda podwyżka cen biletów to ciężka decyzja” [2].  
„To wspaniała inicjatywa, która wprowadza odrobinę galicyjskiego klimatu i uśmiechu do codziennych dojazdów do pracy” [3].

**Odpowiedź modelu (prompt C):**

Odpowiedź (z numerami źródeł):  
Ludzie dyskutują o komunikacji miejskiej w Krakowie, wskazując na potrzebę konkurencyjnej oferty cenowej wobec transportu samochodowego (źródło [1]). Wspomina się, że bilety okresowe są najmniej drożejące i że miasto promuje ten rodzaj zakupu, co ma zachęcić do korzystania z komunikacji (źródło [1]). Współczesni radni podkreślają znaczenie komunikacji miejskiej, ale krytykują zmiany proponowane przez niektórych polityków, uważając, że idą w przeciwnym kierunku (źródło [2]). Dodatkowo wskazuje się, że podwyżki cen biletów są trudnymi decyzjami, a pasażerowie reagują na problemy, takie jak awarie pojazdów (źródło [2]).  

**Ocena: (1/2)** Analizator zaklasyfikował zdanie poprawnie. Odpowiedź A ma trochę wyhalucynowanych rzeczy, B jest tutaj najlepsza (duży plus za zawarcie cytatów), C też jest okej, ale dużo bardziej ogólnikowa (może nadawać się na bardzo szybkie streszczenie). Podoba mi się, że wyłowili nawet opowiadanie przystanków przez Makłowicza wśród dokumentów z kontekstu.

#### **2.2.8 Pytanie 8 - Lewandowski piłka nożna**

**Konfiguracja:** keyword | Wagi: ES=0.8, QD=0.2

**Wykorzystane źródła:**

📚 Źródła (Top 5):

1. 034b8f66_2 | "Koszulka reprezentacji Polski od Nike Replika męskiej koszulki wyjazdowej reprezentacji Polski na Mistrzostwa Świata 2018 ... Testy | 27 lut , 2018 | 0 komentarzy | Grzegorz Lewandowski | Tagi: bluzy piłkarskie, piłka nożna, piłka nożna zimą, testy Sezon na piłkę nie kończy się zimą! Mierzymy bluzę piłkarską Adidas Condivo Wymówki się skończyły. Nie musisz już czekać na pierwsze promyki słońca, wiosenne ciepłe dni, ani na to, żeby śnieg wreszcie stopniał. W bluzie Adidas Condivo przez cały rok możesz dbać o swoją formę i doskonalić technikę."
2. 5b72cf3d_4 | "23' (0:2) Węgrzyn oddaje płaski strzał, po którym piłka odbija się od słupka i wpada do siatki. BNY Mellon wychodzi na dwubramkowe prowadzenie! 25' (0:3) - Węgrzyn centruje piłkę w pole karne w kierunku Piotra Kalemby. Popularny "Kali" strzela, tak, że piłka po rękach bramkarza znajduje drogę do bramki. Sędzia mówi - samóbój, koordynator, czyli Ja, zaliczam trafienie Piotrkowi - jak to mówią, zgodnie z ofensywnym duchem gry."
3. 90acbf0c_6 | "Do tego w dużej mierze sprowadza się zawód trenera i managera na poziomie zawodowym. Teraz jednak jest czas na kadry, które zasilą nam podstawę piramidy i rozumieją jak skutecznie edukować młodych ludzi poprzez sport w tym piłkę nożną. Dzięki otwartości szybko będą umieć adaptować kolejne rozwiązania w dynamicznym środowisku. Piłka co kilka lat się zmienia, a szkoląc teraz dzieci i młodzież, przygotowujemy ich na to co będzie za kilka lat, gdy staną się już pełnoletni."
4. 7ec5a8b5_61 | "A świat piłki seniorskiej jest ciągłą walką. Wszystko zależy od ciebie. KK: Szkoda, że ci najlepsi zostają w tym dziecięcym świecie i przegapiają okienko na zmianę juniorów na seniorów. Lewandowski w wieku 14 lat trenował w A-klasie, potem w wieku 16 lat w IV lidze, w wieku 18 lat, gdy wchodził do gry, miał już cztery lata trenowania z seniorami. Robert wykorzystał to okienko."
5. 7ec5a8b5_12 | "Walczycie z systemem, który mówi, że dany junior musi przejść przez wszystkie szczeble młodzieżowe i rozgrywkowe, żeby wejść na najwyższy poziom. Kiedy powinien nastąpić ten przeskok z piłki juniorskiej do seniorskiej, bo wiemy, że to są realnie dwa różne sporty? KK: Wzorem tych najlepszych. Robert Lewandowski w wieku czternastu lat trenował w A-klasie, grał z amatorami, ale jednak z dorosłymi mężczyznami. Gdy miał zaś szesnaście lat, występował już w IV lidze."

**Odpowiedź modelu (prompt A):**

Odpowiedź: Brak informacji o "Lewandowskim piłka nożna" w podanych fragmentach. Fragment [1] wskazuje na Grzegorza Lewandowskiego jako autora tekstu, ale nie dotyczy jego działalności sportowej. Pozostałe fragmenty nie wspominają nikogo o imieniu Lewandowski w kontekście piłki nożnej.

**Odpowiedź modelu (prompt B):**

BRAK INFORMACJI.

**Odpowiedź modelu (prompt C):**

Odpowiedź: BRAK INFORMACJI - podane fragmenty nie zawierają informacji o Lewandowskim w kontekście piłki nożnej, poza wskazaniem na autora tekstu [1].

**Ocena: (0/2)** Wszystkie odpowiedzi to "BRAK INFORMACJI" co nie jest prawdą. W kontekście zawarte są dwa artykuły które wspominają tego "właściwego" Roberta Lewandowskiego.

#### **2.2.9 Pytanie 9 - Co to odpowiedzialność moralna?**

**Konfiguracja:** semantic | Wagi: ES=0.2, QD=0.8

**Wykorzystane źródła:**

📚 Źródła (Top 5):

1. 9138 | "Jarosław Kaczyński postrzega odpowiedzialność gospodarczą przez pryzmat solidarności społecznej i redystrybucji dóbr. Uważa, że wolny rynek nie może być mechanizmem, który wyklucza słabszych, a państwo ma moralny obowiązek interweniować i wyrównywać szanse. Według niego odpowiedzialność elit polega na dzieleniu się owocami wzrostu gospodarczego z tymi, którzy zostali w tyle podczas transformacji."
2. 7899 | "No ale jeśli V Kapłan mówi o tym co ludzi dzieli, z reguły jest tu poważny problem i szanse na harmonijny związek wynoszą zero... Na początku może będzie znośnie, ale z czasem te różnice lub nietolerancja będą pierwszym zapalnikiem do kłótni. Zamieszczono: 04 sie 2009 22:01 Z Kapłanem można kojarzyć normy moralne, z Cesarzem normy społeczne, a ze Sprawiedliwością normy prawne ? Zamieszczono: 04 sie 2009 23:36 kapłan jest czasem tzw faryzeuszem , oznacza to ,że jest nieszczery lub osoba która wychodzi w karcie Kapłana jest źle postrzegana przez innych . Kapłan to także Kościół, wiedza, mądrość, nauka, małżeństwo."
3. 5062 | "Wracając do tematu, może kiedyś sytuacja wróci do normy i powitamy Was na nowo. Po raz kolejny pytam WTF??? XD Na to pytanie odpowiedź masz w pierwszym poście na pierwszej stronie. 03-03-12, 16:51 Po raz kolejny pytam WTF??? XD I taka osoba jest doradcą."
4. 3785 | "« Ostatnia zmiana: Cz, 09 Styczeń 2020, 12:12:15 wysłana przez Martin Eden » « Odpowiedź #38 dnia: Cz, 09 Styczeń 2020, 12:29:44 » ale nie zapominajmy o dodawaniu w swoich wypowiedziach tak trywialnych sformułowań jak "moim zdaniem/dla mnie/mnie" itp. Strata czasu. Powinno być dla każdego jasne, że w przypadku wszelkich opinii to jest ZAWSZE domyślnie. Kto tego nie rozumie, to już jego problem. « Odpowiedź #39 dnia: Cz, 09 Styczeń 2020, 13:57:51 » Cytat: Gazza w Cz, 09 Styczeń 2020, 10:16:45 Hmm chyba nie do końca załapałeś, że mówiłem to o sobie A nie o Tobie."
5. 7918 | "To jest pytanie Staram się to przełożyć na sprawy w życiu, niech to będzie pan profesor lub nawet ksiądz, załóżmy że zrobi gafę lub jakąś pomyłkę Zatem można byłoby przyjąć, że dana gafa/pomyłka popełniona przez takiego jest według niego tak błaha/nieistotna, że nawet nie zawraca sobie tym głowy. Taki może nawet i nie przeprosić za to. Coś według tego jak to napisała Kinga:"

**Odpowiedź modelu (prompt A):**

Odpowiedzialność moralna odnosi się do obowiązku moralnego, który w kontekście fragmentu [1] obejmuje odpowiedzialność elit za dzielenie się owocami wzrostu gospodarczego z osobami pozostawionymi w tyle, a także obowiązek państwa do interwencji i wyrównywania szans. W fragmentach [2] związana jest również z normami moralnymi, które regulują relacje między ludźmi, a ich braki mogą prowadzić do konfliktów.

**Odpowiedź modelu (prompt B):**

Odpowiedź (z cytatem i numerem źródła):  
Jarosław Kaczyński uznaje, że państwo ma moralny obowiązek interweniować i wyrównywać szanse, co odnosi się do odpowiedzialności moralnej w kontekście gospodarczym i społecznym. Cytat: "państwo ma moralny obowiązek interweniować i wyrównywać szanse" [1].

**Odpowiedź modelu (prompt C):**

Odpowiedź: BRAK INFORMACJI - podane fragmenty nie zawierają ogólnego wywodu o odpowiedzialności moralnej.  

**Ocena: (1/2)** Odpowiedzi A i B można uznać za satysfakcjonujące. Co prawda pytanie jest dosyć ogólne a w tekstach w kontekście głównie wybrzmiał jeden rodzaj odpowiedzialności, ale to raczej można rozwiązać dołączając więcej kontekstu i rozszerzając korpus.

#### **2.2.10 Pytanie 10 - Jakie były informacje/wiadomości ze świata w 2022 roku?**

**Konfiguracja:** semantic | Wagi: ES=0.2, QD=0.8

**Odpowiedź modelu (prompt A):**

BRAK DOKUMENTÓW.

**Odpowiedź modelu (prompt B):**

BRAK DOKUMENTÓW.

**Odpowiedź modelu (prompt C):**

BRAK DOKUMENTÓW.

**Ocena: (2/2)** To oczekiwany wynik, nie posiadam takich dokumentów w moim korpusie więc model zastosował się do polecenia.

#### **2.2.11 Pytanie 11 - Charry**

**Konfiguracja:** keyword | Wagi: ES=0.8, QD=0.2

**Wykorzystane źródła:**

📚 Źródła (Top 5):

1. e08e1c96_2 | "1.3 Po ukończeniu szkoły 1.4 W Hogwarcie po raz drugi 1.5 Śmierć Lily i Jamesa Potterów 1.6 Harry Potter i Kamień Filozoficzny 1.7 Harry Potter i Komnata Tajemnic 1.8 Harry Potter i więzień Azkabanu 1.9 Harry Potter i Czara Ognia 1.10 Harry Potter i Zakon Feniksa 1.11 Harry Potter i Książę Półkrwi 1.12 Harry Potter i Insygnia Śmierci 1.13 Kariera dyrektorska 4.1 Z Harrym Potterem 4.2 Z Albusem Dumbledore'em 4.3 Z innymi nauczycielami 4.4 Z Dolores Umbridge Minerwa urodziła się 4 października 1935 roku jako pierwsze dziecko Roberta i Isobel McGonagallów. Imię otrzymała po babci swojej matki, niezwykle utalentowanej czarownicy[3]."
2. e08e1c96_17 | "W kolejnym roku szkolnym Minerwa nadal uczyła Harry'ego i jego przyjaciół transmutacji. Była zszokowana, kiedy Czara Ognia wylosowała Pottera do Turnieju Trójmagicznego, mimo iż ten nie miał jeszcze siedemnastu lat oraz nie wrzucił kartki ze swoim imieniem i nazwiskiem do Czary. Proponowała, by nie dopuścić go do Turnieju, jednak Barty Crouch Sr uznał, że to decyzja Czary Ognia, a jej decyzje są niepodważalne. Minerwa wyraziła zgodę, by Harry mógł w klasie od transmutacji ćwiczyć zaklęcie przywołujące potrzebne mu do pierwszego zadania."
3. e08e1c96_22 | "Obecna była na pogrzebie Albusa. Pojedynek Minerwy McGonagall z Severusem Snape'em, przed rozpoczęciem się ostatecznej bitwy W roku szkolnym 1997/1998 kontrolę nad Hogwartem przejął Lord Voldemort. Czarny Pan mianował dyrektorem Severusa Snape'a. McGonagall nie sprzeciwiła się jego dyrekcji, mimo iż – jak sądziła – Snape służył Voldemortowi, albowiem nic nie mogła zrobić sama, a chciała chronić uczniów. Tak było aż do maja, kiedy to do Hogwartu przybyli Harry, Ron i Hermiona w poszukiwaniu jednego z horkruksów – diademu Roweny Ravenclaw."
4. 8f6be0d9_23 | "Być może wrzucając bombę atomową do "energii" [czyli światła] w jakiś sposób uwolnili Czarny Dym [widział ktoś wcześniej jego aktywność na Wyspie? W czasach Dharmy przed Incydentem? ], przy okazji wtedy kobiety ciężarne mogły zacząć umierać itp. itd. Po prostu światło mogło zostać w jakiś sposób zagaszone bombą atomową. Ciekawe też, czy ma to światło jakiś związek z tym co widział Locke w odcinku Walkabout Post autor: Anonim » 2010-05-12, 20:30 Mi tam odcinek bardzo się podobał i pewnie gdybym robił ranking to ten by był gdzieś w czołowej 10."
5. bfcc2d20_25 | "No to jak? Zaczynamy! Blog: W Hogwarcie Jest to blog o Harry Potterze,a dok�adniej o jego bli�nie w kszta�cie b�yskawicy. �Harry mieszkaj�c u Dursley �w my�la� �e piorun na jego czole to pami�tka po wypadku samochodowym gdzie zgin�li jego rodzice, ale gdy zacz�� uczy� si� w Hogwarcie pozna� drug� histor�. Bardzo z�y czarodziej- Lord Hej!!"

**Odpowiedź modelu (prompt A):**

Odpowiedź: Harry Potter ukończył szkołę, uczęszczał do Hogwartu, a w trakcie nauki został wylosowany do Turniegu Trójmagicznego, mimo że nie spełniał warunków wiekowych. Był uczniem Minervy McGonagall, która nauczała go transmutacji i wspierała go w trudnych sytuacjach. Współpracował z Ronem i Hermioną w poszukiwaniu horkruksów, w tym diadem Roweny Ravenclaw.

**Odpowiedź modelu (prompt B):**

Odpowiedź (z cytatem i numerem źródła): Minerwa McGonagall uczyła Harry'ego Pottera transmutacji i była zszokowana, kiedy Czara Ognia wylosowała go do Turnieju Trójmagicznego, mimo że nie spełniał warunków wiekowych. [2]

**Odpowiedź modelu (prompt C):**

Odpowiedź: BRAK INFORMACJI - podane fragmenty nie zawierają informacji o Charry.

**Ocena: (1/2)** Ekhem, ciężko to ocenić. Jeżeli zakładamy, że szukamy osoby o imieniu Charry to C ma rację. Jeżeli chodzi nam o Harry'ego to odpowiedź A jest najlepsza w naszym przypadku (pewnie z racji na mniej restrykcyjną naturę prompta). Więc trzeba go docenić jednym punktem za całkiem zgrabny opis.

#### **2.2.12 Pytanie 12 - Co wpływa na karierę?**

**Konfiguracja:** Typ: semantic | Wagi: ES=0.2, QD=0.8

**Wykorzystane źródła:**

📚 Źródła (Top 5):

1. 9073 | "Największym błędem mojej kariery było zaniedbanie networkingu, kiedy miałam na to czas i stabilną posadę. Kiedy firma ogłosiła zwolnienia grupowe, okazało się, że moje CV wpada w czarną dziurę, a znajomi z branży dawno o mnie zapomnieli. Teraz widzę, że relacje trzeba budować ciągle, a nie tylko wtedy, kiedy pali nam się grunt pod nogami."
2. 54 | "Warto zaznaczyć, że w ramach rozwoju projektu i budowy marki coraz więcej trafia do nas chłopaków z tzw. kategorii "A". Dotknęli lepszego świata, są po selekcji, chce ich wiele klubów i akademii, a jednak to nam decydują się powierzyć swoją karierę. Kategoria "A", jak to jest rozpatrywane? Kto może się do was zgłosić? KK: Każdy, kto myśli o zawodowstwie."
3. 9071 | "Zmieniałem pracę trzy razy w ciągu ostatnich pięciu lat i za każdym razem dostawałem podwyżkę rzędu 20 procent. Siedzenie w jednej firmie i liczenie na to, że szef sam zauważy twoje starania, to w dzisiejszych czasach strategia skazana na porażkę. Lojalność jest ważna, ale niestety rynek karze finansowo tych, którzy boją się zmian i nie chodzą na rozmowy kwalifikacyjne."
4. 9083 | "Dziewczyny, nie bójcie się negocjować stawek na samym początku, bo potem bardzo trudno jest nadrobić tę różnicę. Zauważyłam, że moi koledzy zawsze rzucają kwoty o 20% wyższe i zazwyczaj je dostają, a my często zaniżamy swoje wymagania. Kariera to gra biznesowa i trzeba znać swoją wartość rynkową, żeby nie zostać w tyle z zarobkami."
5. 9081 | "Najgorsze dla mojej kariery było siedzenie przez 5 lat pod toksycznym szefem, który podcinał mi skrzydła i przypisywał sobie moje sukcesy. Straciłem pewność siebie i myślałem, że do niczego się nie nadaję, dopóki nie zmieniłem otoczenia. Dobry lider potrafi wyciągnąć z pracownika potencjał, o którym ten nawet nie wiedział, dlatego teraz na rozmowach to ja prześwietlam przyszłego przełożonego."

**Odpowiedź modelu (prompt A):**

Odpowiedź: Kariera wpływa na niej **networking** (budowanie relacji), **aktywność w poszukiwaniu nowych możliwości** (np. zmiana pracy, rozmowy kwalifikacyjne), **współczesne podejście do karier** (np. lojalność nie zastępuje inicjatywy), oraz **poziom kompetencji i selekcji** (np. kategoria "A" jako wskaźnik jakości kandydatów).

**Odpowiedź modelu (prompt B):**

Odpowiedź: Budowanie relacji i ciągłe networking (fragment [1]: "relacje trzeba budować ciągle, a nie tylko wtedy, kiedy pali nam się grunt pod nogami"), poszukiwanie możliwości w kategorii "A" (fragment [2]: "Kto może się do was zgłosić? KK: Każdy, kto myśli o zawodowstwie") oraz adaptacja do zmian (fragment [3]: "Siedzenie w jednej firmie... strategia skazana na porażkę") wpływają na karierę.

**Odpowiedź modelu (prompt C):**

Odpowiedź (z numerami źródeł):  
Kariera może być wpływowana przez kilka czynników:  
1. **Networkingu** – zaniedbanie budowania relacji zawodowych może prowadzić do problemów, np. przy zwolnieniach (źródło [1]).  
2. **Kategorii "A"** – osoby z lepszym poziomem umiejętności i selekcji mają większą atrakcyjność dla klubów i akademii (źródło [2]).  
3. **Proaktywności i zmiany pracy** – regularne zmiany pracy i rozmowy kwalifikacyjne są kluczowe w dzisiejszym rynku, ponieważ lojalność jednej firmy nie gwarantuje sukcesu (źródło [3]).  
Źródła: 9073, 54, 9071

**Ocena: (1/2)** Nie pełna liczba punktów bo każde zapytanie ma swoje potknięcia. Czy to językowe czy brak cytowania źródeł. Materiały dołączone do kontekstu były dobre a mimo to model sobie nie poradził dobrze z zadaniem (może przyda się coś mocniejszego?).

## **3. Analiza chunkingu**

### Opis eksperymentu

Chunking przeprowadzono w trzech scenariuszach - 1/3/5 fragmentów.

Pytanie: "Czym jest praca zespołowa?"

### Wersja 1 fragment

#### Treść kontekstu

1. "Czy warto być w związku zawodowym? Związek zawodowy - Twoja droga do awansu. Związki zawodowe to organizacje zrzeszające pracowników, którzy połączyli się, aby stworzyć system wzajemnego wsparcia i ochrony. W zamian za to prowadzą negocjacje zbiorowe z pracodawcami w celu uzyskania lepszych warunków pracy, wyższych płac i bezpieczniejszego środowiska pracy. Związek zawodowy - Twoja gwarancja bezpieczeństwa na wypadek utraty pracy W przypadku utraty pracy członkowie związku mają zagwarantowaną pomoc w przekwalifikowaniu się i znalezieniu pracy na innym stanowisku."

#### Odpowiedź modelu

>Odpowiedź: BRAK INFORMACJI - podane fragmenty nie zawierają informacji o pracy zespołowej.

**Komentarz:** Podejrzewam, że związek zawodowy jest swego rodzaju pracą zespołową, niemniej jednak dostarczone źródło jest bardzo luźno powiązane z naszym pytaniem. Zgadzam się z odpowiedzią modelu, że informacje nie są wystarczające.

### Wersja 3 fragmenty

#### Treść kontekstu

1. [ID: 3203] "Czy warto być w związku zawodowym? Związek zawodowy - Twoja droga do awansu Związki zawodowe to organizacje zrzeszające pracowników, którzy połączyli się, aby stworzyć system wzajemnego wsparcia i ochrony. W zamian za to prowadzą negocjacje zbiorowe z pracodawcami w celu uzyskania lepszych warunków pracy, wyższych płac i bezpieczniejszego środowiska pracy. Związek zawodowy - Twoja gwarancja bezpieczeństwa na wypadek utraty pracy W przypadku utraty pracy członkowie związku mają zagwarantowaną pomoc w przekwalifikowaniu się i znalezieniu pracy na innym stanowisku."
2.  [ID: 1236] "Wszystkie publikacje dostępne są na naszej stronie w zakładce: Materiały szkoleniowe. Rok 2020 to również czas dużej aktywności na naszym facebook'owym profilu. Nasze posty docierały do tysięcy odbiorców! Chcemy przypomnieć te najpopularniejsze: Grając w Lazio, po jednym z treningów zostałem pozbierać piłki do worka. Kilku młodych zawodników zapytało mnie, dlaczego to robię mając człowieka odpowiedzialnego za sprzęt."
3. [ID: 9067] "Najgorsze co może być, to praca w zespole, który nie wie, dokąd zmierza i jaki jest cel projektu. Wspólna wizja to jest to paliwo, które napędza ludzi w trudnych momentach, kiedy nic nie wychodzi i terminy gonią. Sama kasa nie zmotywuje grupy do nadludzkiego wysiłku, musi być to poczucie misji i zrozumienie 'dlaczego' w ogóle to robimy."

#### Odpowiedź modelu

> Odpowiedź (z numerami źródeł): Praca zespołowa to forma pracy, w której wspólna wizja i zrozumienie celu są kluczowe do napędu zespołu w trudnych sytuacjach. Warto, aby zespół miał jasne poczucie misji i zrozumienie "dlaczego" wykonuje swoje zadania, ponieważ sama kasa nie zmotywuje grupy do nadludzkiego wysiłku [3]. Źródła: 9067

**Komentarz:** Uważam, że ta odpowiedź jest dużo lepsza niż poprzednia. Mamy również wypisane, który dokument wykorzystujemy do odpowiedzi. Sama treść odpowiedzi to trochę masło maślane, ale good enough na nasz use case. Pominęliśmy też dokumenty nr 1 i 2, ale to wyszło na dobre bo są średnio związane z pytaniem.

### Wersja 5 fragmentów

#### Treść kontekstu

1. [ID: 3203] "Czy warto być w związku zawodowym? Związek zawodowy - Twoja droga do awansu Związki zawodowe to organizacje zrzeszające pracowników, którzy połączyli się, aby stworzyć system wzajemnego wsparcia i ochrony. W zamian za to prowadzą negocjacje zbiorowe z pracodawcami w celu uzyskania lepszych warunków pracy, wyższych płac i bezpieczniejszego środowiska pracy. Związek zawodowy - Twoja gwarancja bezpieczeństwa na wypadek utraty pracy W przypadku utraty pracy członkowie związku mają zagwarantowaną pomoc w przekwalifikowaniu się i znalezieniu pracy na innym stanowisku."
2. [ID: 1236] "Wszystkie publikacje dostępne są na naszej stronie w zakładce: Materiały szkoleniowe. Rok 2020 to również czas dużej aktywności na naszym facebook'owym profilu. Nasze posty docierały do tysięcy odbiorców! Chcemy przypomnieć te najpopularniejsze: Grając w Lazio, po jednym z treningów zostałem pozbierać piłki do worka. Kilku młodych zawodników zapytało mnie, dlaczego to robię mając człowieka odpowiedzialnego za sprzęt."
3. [ID: 9067] "Najgorsze co może być, to praca w zespole, który nie wie, dokąd zmierza i jaki jest cel projektu. Wspólna wizja to jest to paliwo, które napędza ludzi w trudnych momentach, kiedy nic nie wychodzi i terminy gonią. Sama kasa nie zmotywuje grupy do nadludzkiego wysiłku, musi być to poczucie misji i zrozumienie 'dlaczego' w ogóle to robimy."
4. [ID: 1239] "Co zależy od nas? Czy warunkujemy od tego sympatię do dziecka / zawodnika? Akceptujemy takim, jakim jest? KLUCZ DO SUKCESU "Na każdego zawodnika, trzeba patrzeć indywidualnie, ale i tak najistotniejsza jest w tym wszystkim samodyscyplina, samodoskonalenie. Prowadząc zespół, prowadzę go na 3 polach: - praca drużynowa - praca indywidualna - praca domowa."
5. [ID: 3204] "Związki opowiadają się za sprawiedliwymi płacami i świadczeniami, które wspierają pracowników w potrzebie, ponieważ wiedzą, jak ważne jest posiadanie dochodu w przypadku utraty pracy. Członkostwo w związkach zawodowych daje również pracownikom większą ochronę przed zagrożeniami w miejscu pracy niż tym, którzy do związków nie należą, takimi jak niebezpieczne środowisko pracy czy niezdrowa jakość powietrza. Związek zawodowy - Twoja gwarancja prawa Związki zawodowe to organizacje, które reprezentują interesy pracowników. Prawa i obowiązki związków zawodowych zostały określone przez prawo, które w wielu krajach jest ściśle związane z ustawodawstwem socjalnym."

#### Odpowiedź modelu

> Odpowiedź: Praca zespołowa to forma współpracy, która wymaga wspólnego celu i wizji, by napędzać członków zespołu w trudnych sytuacjach. Wspólna wizja jest kluczowa do motywacji zespołu, a praca zespołowa stanowi jeden z trzech aspektów prowadzenia zespołu (razem z pracą indywidualną i domową)[3], [4].

**Komentarz:** Ponownie całkiem dobra odpowiedź poparta źródłami nt. szkolenia młodych piłkarzy. Nawet bardziej wiarygodna bo model wykorzystał dwa sensowne dokumenty do jej stworzenia. Nie ma tutaj też za bardzo halucynacji - wydaje mi się, że największa szansa na ich wystąpienie jest jakbyśmy mieli wyłącznie słabo powiązane z pytaniem teksty w kontekście.

## **4. Wnioski**

### **4.1 Wnioski z różnych wersji promptów**

#### Prompt A - najprostszy

Jako że ma największą swobodę to dobrze się sprawdzał w zadaniach streszczania (np. gdy zapytałem o komunikację miejską), ale jednocześnie ma skłonność do halucynacji i pomija tworzenie przypisów/źródeł. Biorąc te rzeczy pod uwagę nie można uznać go za dobry wybór.

#### Prompt B - bardziej restrykcyjny

Jest bardziej surowy co wpłynęło pozytywnie na przypadki testowe gdzie dołączony kontekst słabo pasował do zapytania. Zminimalizowaliśmy tym samym w znacznym stopniu ryzyko halucynacji z promptu A. Z drugiej strony udało się zaobserwować przypadek, w pytaniu "Lewandowski piłka nożna", gdzie dochodziło do utraty informacji. Tam mieliśmy przynajmniej dwa teksty dobrze związane z zapytaniem, a mimo to model trochę "bał się" odpowiedzieć. Ale teraz przynajmniej wiemy, że warto na takie przypadki zwrócić większą uwagę następnym razem.

#### Prompt C - few-shot example

Najczęściej okazywał się dobrym rozwiązaniem. Jak nauczyliśmy się już w trakcie laboratorium poświęconego promptowaniu podawanie przykładów i "nauczenie" modelu przykładowych odpowiedzi daje często dobre rezultaty. Ze względu na trzymanie się struktury odpowiedzi, małą halucynację i często bardziej rozbudowane odpowiedzi od pozostałych wersji wybrałbym ten prompt jako opcję domyślną.

### **4.2 Wnioski z różnych typów zapytań**

#### Krótkie zapytania (akronimy i nazwy własne)

W przypadku różnych krótkich zapytań z reguły analizator poprawnie klasyfikował zadanie jako bardziej odpowiednie dla ES. W przypadku zapytania "KPO" uzyskaliśmy satysfakcjonujący rezultat, nawet mimo występowania drobnych halucynacji. Z kolei zapytanie "PAN" zwróciło same błędne dokumenty w kontekście (myląc PAN jako Polska Akademia Nauk ze zwrotem Pan/Pani). 

Z powyższych wynika, że model nawet pod koniec takiej długiej obróbki danych może się pogubić. Potrzebujemy rozpoznawania czy coś jest akronimem i filtrowania case-sensitive lub próby rozwijania skrótów i ich podmiana na dłuższą formę w tekście.

#### Dłuższe zapytania abstrakcyjne

Tutaj mogliśmy zaobserwować kilka przypadków bardzo dobrego działania RAGa. Analizator poprawnie klasyfikował typ zapytania na `semantic` i ustalał wagę Qdranta na `0.8`. Dzięki temu dostawaliśmy dużo podobnych semantycznie wyników w kontekście LLMa i model wnioskował również na tekstach, które pośrednio odwoływały się do danego zapytania.

### **4.3 Wnioski z chunkingu**

Osobiste doświadczenia z testowania różnych wersji chunkingu przy skłaniają się ku stwierdzeniu, że im więcej kontekstu tym lepiej. Ale oczywiście również w wersji z pięcioma chunkami pojawiały się nieistotne fragmenty, których nie wykorzystywaliśmy. Trzeba zatem postarać się poprawić sposób dostarczania źródeł do kontekstu LLMa żeby minimalizować sytuacje, że dostaje on coś niezwiązanego z tematem. Biorąc pod uwagę również aspekty wydajnościowe/koszt pracy, wariant z trzema chunkami wydaje się najlepszym kompromisem. Model nie musi mieć nie wiadomo jak dużo źródeł żeby udzielić dobrej odpowiedzi, wystarczy mu parę dobrych :))

**Komentarz:** Podsumowując, nawet prymitywny RAG jest w stanie sensownie odpowiedzieć na sporo zapytań. Największym ograniczeniem wydaje mi się ilość wiedzy występująca w korpusie, bo nie na wszystko mieliśmy dobre źródła, ale to normalne skoro został on tworzony od zera głównie dla potrzeby tych laboratoriów. Poza tą sytuacją zostaje obsłużenie różnych egde case'ów (takich jak te z akronimami) i ulepszenie promptów na delikatnie mniej restrykcyjne (żeby wciąż zachowywać granice, ale nie dopuszczać do utraty wiedzy - jak to było w jednym z przypadków). 