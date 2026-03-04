# Laboratorium 6: Wyszukiwanie semantyczne (Qdrant + ElasticSearch)

> Autor: Jakub Stępień

## Ćwiczenie 1

| #    | Zapytanie | Silnik | Top-3 id | Czy wyniki pasują? (Tak/Nie + komentarz) |
| ---- | --------- | ------ | -------- | ---------------------------------------- |
|    1 | 'Donald Tusk' | ES | ['2db62fbc_1', 'a029327d_13', '6aaf17c4_14'] | TAK |
|    1 | 'Donald Tusk' | Qdrant| ['2db62fbc_1', 'a029327d_13', '6aaf17c4_14'] | TAK |
|    2 | 'premier rządu polskiego i lider Platformy Obywatelskiej' | ES | ['134a29d0_1', '6aaf17c4_8', '134a29d0_2'] | TAK |
|    2 | 'premier rządu polskiego i lider Platformy Obywatelskiej' | Qdrant| ['134a29d0_1', '6aaf17c4_8', '134a29d0_2'] | TAK |
|    3 | 'Donald Trump prezydent' | ES | ['f76ec950_2', 'fb6046dc_6', 'fb6046dc_0'] | TAK / NIE |
|    3 | 'Donald Trump prezydent' | Qdrant | ['f76ec950_2', 'fb6046dc_0', 'fb6046dc_6'] | TAK / NIE |
|    4 | 'amerykański polityk i były prezydent Stanów Zjednoczonych' | ES | ['f76ec950_0', '993fceda_3', 'f76ec950_3'] | TAK |
|    4 | 'amerykański polityk i były prezydent Stanów Zjednoczonych' | Qdrant | ['f76ec950_0', '993fceda_3', 'f76ec950_3'] | TAK |
|    5 | 'Radio Maryja' | ES | ['82053361_4', 'd7d2452f_8', 'af42e4ed_7'] | TAK |
|    5 | 'Radio Maryja' | Qdrant | ['82053361_4', 'd7d2452f_8', 'af42e4ed_7'] | TAK|
|    6 | 'katolicka rozgłośnia radiowa o profilu konserwatywnym' | ES | ['6b9d3c5b_1', '2a60b361_17', '86b81259_81'] | TAK |
|    6 | 'katolicka rozgłośnia radiowa o profilu konserwatywnym' | Qdrant | ['6b9d3c5b_1', '2a60b361_17', '86b81259_81'] | TAK |
|    7 | 'wirusy i infekcje' | ES | ['2113a22b_3', '9bc4012b_40', '9bc4012b_26'] | TAK |
|    7 | 'wirusy i infekcje' | Qdrant | ['2113a22b_3', '9bc4012b_40', '9bc4012b_26'] | TAK |
|    8 | 'choroby zakaźne wywoływane przez patogeny wirusowe' | ES | ['9bc4012b_26', '9bc4012b_37', '2113a22b_3'] | TAK |
|    8 | 'choroby zakaźne wywoływane przez patogeny wirusowe' | Qdrant | ['9bc4012b_26', '9bc4012b_37', '2113a22b_3'] | TAK |
|    9 | 'problemy z prąciem' | ES | ['7699bfe9_1', '9bc4012b_72', '65546bed_0'] | TAK |
|    9 | 'problemy z prąciem' | Qdrant | ['7699bfe9_1', '9bc4012b_72', '65546bed_0'] | TAK |
|   10 | 'zaburzenia męskiego zdrowia intymnego i urologii' | ES | ['7699bfe9_3', '7699bfe9_5', 'd0647a26_15'] | TAK |
|   10 | 'zaburzenia męskiego zdrowia intymnego i urologii' | Qdrant | ['7699bfe9_3', '7699bfe9_5', 'd0647a26_15'] | TAK |

### Pytania do ćwiczenia

Sprawdź:

- czy różne warianty zapytania prowadzą do podobnych dokumentów,
  - **Komentarz:** W praktycznie wszystkich przypadkach tak się dzieje jeżeli porównujemy jedno zapytanie z dwoma silnikami.
- czy zmiana szyku („praca z ludźmi” vs „z ludźmi praca nie jest łatwa”) coś psuje,
  - **Komentarz:** Nie.
- czy krótkie zapytania są gorsze niż dłuższe (bardziej opisowe).
  - **Komentarz:** W opisanych wyżej przypadkach nie widać różnic w jakości uzyskanych odpowiedzi ale nieco dłuższe zapytania powinny lepiej dopasowywać nam dokumenty o oczekiwanej semantyce (dzięki większemu kontekstowi).

### Kwestia dopasowania wyników ES i Qdrant

Jako że odpowiedź do każdego wiersza w tabeli będzie identyczna pozwolę sobie zamieścić ją tutaj.

Średnie podobieństwo zapytań wyniosło 87.86% co oznacza, że model dobrze rozpoznaje parafrazy. Jednocześnie średnie nachodzenie na siebie (avg overlap) odpowiedzi z ES i Qdranta jest na poziomie 30%. Można to wytłumaczyć tym, że potrafimy obsłużyć parafrazy ale korpus zawiera różne teksty pasujące do każdego wariantu o który pytamy.

Dobrym przykładem na to są zapytania:

"Donald Tusk" vs "premier rządu polskiego..." Podobieństwo: 76% Overlap: 0/10 Komentarz: Nazwa własna vs opis funkcji

"Radio Maryja" vs "katolicka rozgłośnia..." Podobieństwo: 86% Overlap: 1/10	Komentarz: Nazwa własna vs opis funkcji

## Ćwiczenie 2

### Przygotuj listę grup fleksyjnych

```python
    "człowiek": [
        "człowiek",
        "człowieka",
        "człowiekowi",
        "człowiekiem",
        "człowieku",
        "ludzie",
        "ludzi",
        "ludziom",
        "ludźmi",
        "ludziach",
    ],
    
    "pies": [
        "pies",
        "psa",
        "psu",
        "psem",
        "psie",
        "psy",
        "psów",
        "psom",
        "psami",
        "psach",
    ],
    
    "Kaczyński": [
        "Kaczyński",
        "Kaczyńskiego",
        "Kaczyńskiemu",
        "Kaczyńskim",
        "Kaczyńscy",
        "Kaczyńskich",
        "Kaczyńskimi"
    ],
    
    "Warszawa": [
        "Warszawa",
        "Warszawy",
        "Warszawie",
        "Warszawę",
        "Warszawą",
        "Warszawo",
        "warszawy",
        "warszaw",
        "warszawom",
        "warszawami",
        "warszawach"
    ]
```

### Test 1 – zapytania jednowyrazowe

| Grupa	| Forma	| Top-3 | Czy te same co dla innych form? |
| ----- | ----- | ----- | ------------------------------- |
| człowiek | człowiek (bazowa)	|cc2ac07a_12, 0b90d6e0_7, 08e6eccd_3|	—
| człowiek | człowieka	|0b90d6e0_7, 0da94a12_2, cc2ac07a_12|	TAK (5/5)
| człowiek| człowiekowi	|62d813bd_26, 6b9d3c5b_1, 0b90d6e0_7|	TAK (4/5)
| człowiek|człowiekiem	|62d813bd_26, 0b90d6e0_7, cc2ac07a_12	|TAK (3/5)
| człowiek|ludzie	|62d813bd_26, 6b9d3c5b_6, 6b9d3c5b_1| TROCHĘ (1/5)
| człowiek|ludzi|0da94a12_2, 62d813bd_26, 6b9d3c5b_1| TROCHĘ (2/5)
| człowiek|ludźmi|f282a866_0, 6b9d3c5b_1, 62d813bd_26| TROCHĘ (1/5)

| Grupa	| Forma	| Top-3 | Czy te same co dla innych form? |
| ----- | ----- | ----- | ------------------------------- |
|pies|pies (bazowa)|	ea86be14_1, 56f5f39a_0, 83d4b534_0|	— 
|pies|	psa|	62d813bd_26, 7eab5ce6_0, 4c052a32_9| TROCHĘ (1/5)
|pies|	psu|	6b9d3c5b_1, 62d813bd_26, 2e27f13c_2| TROCHĘ (2/5)
|pies|	psy|	6b9d3c5b_1, 62d813bd_26, 7eab5ce6_0	| TROCHĘ (1/5)
|pies|	psami|	6b9d3c5b_1, 6b9d3c5b_6, cc3ca060_11	| TROCHĘ (2/5)
|pies|	psach|	6b9d3c5b_1, 62d813bd_26, 4c052a32_9	| TROCHĘ (1/5)

| Grupa	| Forma	| Top-3 | Czy te same co dla innych form? |
| ----- | ----- | ----- | ------------------------------- |
|Kaczyński|Kaczyński (bazowa)|	134a29d0_1, a0c108e0_0, a0c108e0_4|	— 
|Kaczyński|	Kaczyńskiego|	134a29d0_1, a0c108e0_0, a0c108e0_5| TAK (4/5)
|Kaczyński|	Kaczyńskiemu|	a0c108e0_5, 6b9d3c5b_1, cc2ac07a_12	| TROCHĘ (1/5)
|Kaczyński|	Kaczyńskim|	fc6d8536_7, 6b9d3c5b_1, a0c108e0_0| TAK (3/5)
|Kaczyński|	Kaczyńscy	|fc6d8536_7, 134a29d0_1, a0c108e0_5| TAK (4/5)
|Kaczyński|	Kaczyńskich	|fc6d8536_7, 6b9d3c5b_1, 62d813bd_26| TROCHĘ (1/5)

| Grupa	| Forma	| Top-3 | Czy te same co dla innych form? |
| ----- | ----- | ----- | ------------------------------- |
|Warszawa|Warszawa (bazowa)|	62aac4e0_0, 62aac4e0_1, 3d29d350_0|	— 
|Warszawa|	Warszawy	|62aac4e0_1, 62aac4e0_0, 66a88505_4	|TAK (3/5)
|Warszawa|	Warszawie	|62aac4e0_1, 62aac4e0_0, 8673d500_0	|TAK (3/5)
|Warszawa|	Warszawę	|62aac4e0_1, 62aac4e0_0, a28cd8bf_53|TAK (3/5)
|Warszawa|	Warszawo	|62d813bd_26, ea86be14_1, d4aaf756_1|NIE (0/5)

#### Mini komentarz porównawczy

Z plusów:

1. Dobrze zadziałało wyszukiwanie po nazwisku, poradziliśmy sobie z odmianą.
2. Również odmiana Warszawy przyniosła całkiem dobre rezultaty.

Z minusów:

1. Słabo działają formy, które pojawiają się rzadko w tekście (np. pies, miałem chyba tylko dwa teksty z nim).
2. Wołacz w grupie z Warszawą
3. Ogólne przejście z liczby pojedynczej na mnogą działa średnio (tutaj mam na myśli szczególnie człowiek -> ludzie).

### Test 2 – zapytania frazowe

Przykładowe przetestowane frazy:

| Fraza główna |	Alternatywa |	Podobieństwo	|Overlap|
| ------------ | ------------ | -------------- | ----- |
|'poszukiwanie pracy' |	'szukam pracy'|	96.2%	|2/5|
|'oferty prac zdalnych' |	'praca zdalna'|	95.3%	|1/5 |
|'ludzie pracujący w zespole' |	'praca zespołowa z ludźmi'|	94.9%|	4/5 |
|'szkolenie psów służbowych' |	'tresura psa' |	82.2%	|0/5 |

W przypadku zapytań frazowych ponownie widzimy, że mamy rozpoznane bardzo duże podobieństwo ale overlap tego nie odwzwierciedla. Więc sensownie jest przyjąć, że embeddingi rozumieją odmiane jednocześnie gubiąc dokładne dopasowanie.

## Ćwiczenie 3

Wyniki (przykładowych) zapytań:

|Zapytanie                            |Filtr                                 | Wyniki    |Overlap  | Qdrant vs ES|
|-------------------------------------|--------------------------------------|-----------|---------|---------|
|"najnowsze wiadomości polityczne"      |domain=commercial                           |5 |         0   |        4|
|"informacje o gospodarce i finansach"  |domain=commercial                           |5 |         2   |        5|
|"technologia i nowe wynalazki"         |domain=commercial                       |    5  |        3   |        5|
|"inflacja i wzrost cen"                |date>=2018-01-01                         |   5  |        5   |        5|
|"zmiany klimatyczne"                   |date>=2018-01-01                         |   5  |        5   |        4|
|"sztuczna inteligencja"                |date>=2018-01-01                         |   5  |        5   |        4|
|"aktualne wydarzenia w Polsce"         |domain=politics, date>=2021-01-01        | 5    |      0     |      5|
|"polityka zagraniczna"                 |domain=politics, date>=2021-01-01        | 5     |     0     |      5|
|"gospodarka i rynek pracy"             |domain=commercial, date>=2021-01-01      |   5   |       2   |        5|

Dla wszystkich zapytań uzyskaliśmy:

Average overlap (pokrycie wyników bez vs z filtrem): 2.6/5
Average overlap Qdrant vs ES: 4.8/5

Jak widać filtry znacząco poprawiają uzyskiwane wyniki. Ograniczenie zbioru dostępnych dokumentów przekłada się na bardziej jakościowy kontekst na którym bazuje nasz engine.

### Pytania

Co by się stało, gdybyś nie użył/a filtrów, tylko czystego wyszukiwania semantycznego?

**Komentarz:** Bez filtrów zwracamy wyniki semantycznie poprawne/trafne, ale mogą one pochodzić z różnych obszarów tematycznych `domain` oraz przedziałów czasowych. Może się to przekładać nieaktualne/sprzeczne informacje, szczególnie jeżeli nasz kontekst będzie zawierał informacje odległe od siebie w czasie (np. pytanie o aktualną inflację i otrzymamy jako wynik zapytania wskaźniki z 2010 roku).

Jak filtracja po author i date przybliża nas do poprawnego kontekstu RAG?

**Komentarz:** Filtracja po `author/source` zapewnia nam to, że zawsze czerpiemy informacje ze wskazanych przez nas źródeł (hopefully wiarygodnych). Filtr po `date` zapewnia nam aktualność kontekstu i gwarantuje, że odpowiedzi pochodzą z tego samego okresu.

## Ćwiczenie 4

Przygotowane pytania:

1. "Jak dbać o zdrowie i prowadzić zdrowy tryb życia?", **"miękkie"**
2. "Najlepsze sposoby na wypożyczenie auta", **"miękkie"**
3. "Co robić żeby być szczęśliwym i spełnionym w życiu?", **"miękkie"**
4. "Jak wygląda sytuacja polityczna w Polsce obecnie?", **"miękkie"**
5. "Donald Tusk", **"techniczne"**
6. "Jarosław Kaczyński", **"techniczne"**
7. "Król Trans przewóz osób", **"techniczne"**
8. "Łuszczyca choroba", **"techniczne"**
9. "Interesuje mnie kto obecnie występuje w Tańcu z Gwiazdami. Możesz mi powiedzieć co się dzieje w obecnej edycji?", **"wielosegmentowe"**
10. "Szukam informacji o rynku nieruchomości. Chcę kupić mieszkanie i zastanawiam się nad cenami oraz lokalizacją. Gdzie najlepiej kupić mieszkanie?", **"wielosegmentowe"**
11. "Temat szkolenia młodych piłkarzy jest bardzo istotny w kontekście przyszłości polskiej piłki nożnej. Obecnie wydaje mi się, że mamy stosunkowo mało piłkarzy na poziomie światowym. Jak aktualnie podchodzi się do treningu młodych zawodników?", **"wielosegmentowe"**

|Zapytanie	|Typ|	Overlap|	Qdrant (ms)|	ES (ms)|	Komentarz|
|-------------------------|------------|--------------------------------------|-----------|---------|---------|
|Jak dbać o zdrowie...|	miękkie |	9/10|	12.2|	14.9|	Top 3 takie samo|
|Najlepsze sposoby na wypożyczenie...|	miękkie|	10/10|	3.9	|7.1	|Różna pozycje, identyczne wartości|
|Co robić żeby być szczęśliwym...|	miękkie|	10/10|	3.6	|6.0|	Top 3 takie samo|
|Jak wygląda sytuacja polityczna...|	miękkie|	9/10|	3.9|	5.3|	Zamieniona 1 i 2 pozycja|
|Donald Tusk|	techniczne|	10/10|	3.2|	4.8|	Top 3 takie samo|
|Jarosław Kaczyński|	techniczne|	10/10|	4.4|	6.2|	Wszystkie pozycje identyczne|
|Król Trans przewóz|	techniczne|	10/10|	3.8|	5.5|	Top 3 takie samo|
|Łuszczyca choroba|	techniczne|	10/10|	3.4	|5.3|	Top 3 takie samo|
|Taniec z Gwiazdami...|	wielosegmentowe|	9/10|	3.3|	5.5|	Top 3 takie samo|
|Rynek nieruchomości...|	wielosegmentowe|	10/10|	2.8|	5.8|	Top 3 takie samo|
|Szkolenie piłkarzy...|	wielosegmentowe|	9/10|	3.0|	5.5|	Top 3 takie samo, zamienione pozycje 4-5|

**Komentarz:** ES i Qdrant radzą sobie podobnie dobrze. Z testów czasowych wyszło, że Qdrant jest średnio szybszy dla wielosegmentowych zapytań (3.0ms) podczas gdy ES plasuje się w okolicach 5-6ms.

### Przykłady wyników

**Zapytanie:** "Donald Tusk"

**Odpowiedzi (top 3):**

1. "Sympatia i bliskie relacje, nie tylko polityczne, Donalda Tuska z Niemicami sięgają co najmniej lat 90. Jak dowiedzieliśmy się z wydanej w 2014 r. książki Michała Majewskiego pt: \"Między nami liberałami\", założony i kierowany przez Tuska poprzednik PO - Kongres Liberalno-Demokratyczny, miał być finansowany przez chadeków z niemieckiego CDU. Sprawę ujawnił były polityk KLD i PO Paweł Piskorski, który przez kilkanaście lat był najbardziej zaufanym towarzyszem Donalda Tuska. \"Po latach, w 2000 r., w Niemczech wybuchła afera z tajnymi kontami CDU, którymi rządził kanclerz Helmut Kohl. CDU na samym początku lat 90. miało bardzo dobre relacje z KLD."
2. "Wiem. To wina Tuska. Nie potrafisz nic ciekawego napisać, to wklejasz ten wytarty tekst. Nic na to nie poradzę, że od paru lat rządzi \"dobra zmiana\" a wszystkiemu winien Tusk."
3. "(2012-02-28 08:58) Jestem gleboko przekonana, ze jegomosc pokroju Tuscka Dopnalda nie utrzymalby sie przy wladzy w Niemczech nawet przez kwartal. Niemcy nie zniesliby POdobnego POziomu niewiedzy, indolencji, braku wyksztalcenia, cwaniactwa, nierzetelnosci, ordynarnych klamstw, nieudolnosci i upudrowanego PR. Za te same cechy jednak AZ POpiera Donalda Tuscka na stanowisku urzednika panstwowego w Polsce."

**Zapytanie:** "Najlepsze sposoby na wypożyczenie auta"

**Odpowiedzi (top 3):**

1. "Wypożyczanie auta jest jak spacer po polu minowym. Unikalne porady Planujesz w te wakacje wypożyczyć samochód? Podpowiadamy jak korzystać z wypożyczalni aut i nie skończyć wakacji tonąc w długach Wypożyczanie auta to duże ryzyko. Wystarczy jeden zły ruch kierownicą, chwila nieuwagi, przeoczenie zapisu w umowie, a możemy narazić się na sięgające w tysiącach złotych koszty. I konieczność nalania paliwa po 12 zł za litr."
2. "Warto przeklikać się przez różne opcje miejsca skąd można wziąć samochód, może lepiej dojechać do śródmieścia busem i tam brać auto? Z drugiej strony bierzemy samochód właśnie po to, żeby było nam wygodnie, a nie żeby gnać z bagażami do dusznego autobusu. Samochodyubezpieczeniaubezpieczenia turystyczne Niestety nie jest to prawda, że istnieje ograniczenie odpowiedzialności np. do 1500 EUR. Okazuje się, że takiego limitu nie ma, jeśli tylko wypożyczalnia arbitralnie uzna, że uszkodzenie było celowe bądź wynikiem zaniedbania. Co więcej – umowy wynajmu samochodu często skonstruowane są w taki sposób, że wynajmujący odpowiada za każde uszkodzenie samochodu."
3. "Na zachód od niej międzynarodowe dokumenty nie są wymagane. Ale gdy przeprawiamy się na wschód, lepiej mieć je ze sobą. Jak rezerwować wypożyczanie auta? Im wcześniej, tym lepiej. Im wcześniej zarezerwujemy auto, tym dostaniemy lepszą cenę i będziemy mieć większy wybór."

## Pytania kontrolne

1. Czym różni się *full-text search* od wyszukiwania semantycznego?
   1. Full-text search opiera się na dopasowywaniu słów kluczowych i ich częstości (frequency) wykorzystując do tego algorytm BM25, traktujemy tekst jako zbiór tokenów i nie wnikamy w ich znaczenie.
   2. Wyszukiwanie semantyczne korzysta z przekształconego na wektory tekstu. Wektory reprezentują nasze słowa, frazy i dokumenty, zaś engine potrafi wyliczyć podobieństwo bazując na ich znaczeniu, a nie zwykłym dopasowaniu.
2. Jakie elementy składają się na „punkt” w Qdrant?
   1. Punkt w Qdrant składa się z trzech elementów: id, embedding (w naszym przypadku o rozmiarze 384) oraz payload (metadane w formacie JSON). Payload wykorzystywaliśmy do filtrowania wyników wyszukiwania korzystając m.in. z pól `date` i `domain`.
3. Dlaczego wektory zwykle są normalizowane L2 przed zapisaniem?
   1. Normalizacja L2 sprawia, że każdy wektor ma długość równą 1, co upraszcza obliczenia (tzn. obliczenie dot product). Interesuje nas przede wszystkim kierunek a nie długość wektora.
4. Czym różnią się role: - `passage:` vs `query:` w modelach E5?
   1. `passage:` jest używany dla dokumentów przechowywanych w bazie. `query:` jest używany dla zapytań. Model E5 był trenowany na parach passage/query, więc rozróżnienie między tymi dwoma rolami to poprawia uzyskaną jakość dopasowania.
5. Dlaczego zbyt długie dokumenty (np. 5 stron tekstu w jednym wektorze) pogarszają wyniki wyszukiwania semantycznego?
   1. W jednym wektorze musimy skompresować wszystkie informacje z tekstu. Dlatego w przypadku długiego dokumentu możemy stracić część istotnych szczegółów. Ponadto dokument o wielu tematach będzie miał "uśredniony kierunek" i nie będzie pasował dobrze do żadnego specyficznego tematu.
   2. Rozwiązaniem tego problemu jest dzielenie dokumentów na mniejsze fragmenty.
6. Jakie problemy powodują (w kontekście wyszukiwania wektorowego?):
   - akronimy (ChRL, ABW), **Komentarz:** Model może nie połączyć akronimu z jego rozwinięciem, jako że akronim sam w sobie zawiera mało kontekstu.
   - numery seryjne / ISBN / identyfikatory, **Komentarz:** Wydaje mi się, że dla modelu są bardziej szumem (tzn. ciąg cyfr nie niesie za sobą zbytnio znaczenia sematycznego).
   - literówki w nazwiskach **Komentarz:** Nazwisko z literówką może potencjalnie zostać potraktowane jako odrębne słowo. W tym przypadku lepiej sprawdza się fuzzy matching + ES.
7. Kiedy lepiej oprzeć się na architekturze FTS + Morfologik, a kiedy na embeddingach?
   1. FTS + Morfologik: Konkretne frazy, cytaty, odmiana, dokładne dopasowanie (numery, nazwiska)
   2. Embeddingi: gdy pytanie i odpowiedź może mieć różną formę, gdy chcemy używać synonimów/parafraz przy wyszukiwaniu a nie podawać dokładną formę.

## Zadania do raportu

### Definicja podobieństwa

Przyjęta przeze mnie definicja prawdopodobieństwa jest połączeniem punktów 1 i 2 z zaproponowanej listy:

1. czy chodzi o parafrazy (prawie to samo, innymi słowami)?
2. czy teksty są na ten sam temat (np. dwa artykuły o tym samym wydarzeniu)?
3. czy teksty napisano w tym samym stylu lub dotyczą tej samej domeny (np. dwie recenzje filmu)?

Chcę żeby teksty przede wszystkim dotyczyły tego samego tematu. Uważam, że wykonując zapytanie ten aspekt jest dla nas na pierwszym miejscu. Chcemy wyniki jak najbliżej tego co nas interesuje.

Ponadto, myślę że powinniśmy wyeliminować potencjalne duplikaty (tutaj wchodzi punkt 1). Chcę uzyskać odpowiedzi z różnych źródeł, a nie skopiowaną słowo w słowo informację, którą się często powtarza we wpisach.

### Strategia techniczna

W strategii technicznej wybrałem "Qdrant jako wykrywacz podobieństwa". Zachęciło mnie, że metoda jest lepiej skalowalna oraz że mogę śmiało wykorzystać ją dla większych korpusów. Aktualny korpus ma dużo więcej niż 2000 dokumentów więc nie chcę wkładać NxN z nich do pamięci.

```python
def find_similar_pairs_qdrant(self) -> List[Dict]:
    all_points = []
    offset = None
    
    while len(all_points) < self.config.MAX_DOCS_TO_PROCESS:
        batch, offset = self.client.scroll(
            collection_name=self.config.QDRANT_COLLECTION,
            limit=min(100, self.config.MAX_DOCS_TO_PROCESS - len(all_points)),
            offset=offset,
            with_payload=True,
            with_vectors=True
        )
        
        if not batch:
            break
        
        all_points.extend(batch)
        
        if offset is None:
            break

    # Filter docs
    valid_points = [p for p in all_points if self.is_valid_document(p.payload)]
    
    # Find similar pairs (for set k param)
    pairs = []
    seen_pairs = set()
    
    for point in tqdm(valid_points, desc="Searching"):
        results = self.client.query_points(
            collection_name=self.config.QDRANT_COLLECTION,
            query=point.vector,
            limit=self.config.TOP_K_NEIGHBORS + 1
        )
        neighbors = results.points
        
        doc_id = point.payload.get("doc_id", str(point.id))
        
        for neighbor in neighbors:
            neighbor_id = neighbor.payload.get("doc_id", str(neighbor.id))
            
            if neighbor_id == doc_id:
                continue
            
            if neighbor.score < self.config.SIMILARITY_THRESHOLD:
                continue
            
            # Avoid pair duplicates - sort by id
            pair_key = tuple(sorted([doc_id, neighbor_id]))
            if pair_key in seen_pairs:
                continue
            seen_pairs.add(pair_key)
            
            pairs.append({
                "doc1_id": doc_id,
                "doc2_id": neighbor_id,
                "doc1_text": point.payload.get("text", ""),
                "doc2_text": neighbor.payload.get("text", ""),
                "doc1_domain": point.payload.get("domain", "unknown"),
                "doc2_domain": neighbor.payload.get("domain", "unknown"),
                "doc1_date": point.payload.get("date", "unknown"),
                "doc2_date": neighbor.payload.get("date", "unknown"),
                "semantic_score": neighbor.score,
            })
    
    self.all_pairs = pairs
    return pairs
```

### Sprytne kryteria i pułapki

#### Początkowe kryteria

Przyjęty próg podobieństwa - `cosine >= 0.85`

Liczba par dla każdego progu:
1. cosine >= 0.95: 65 par
2. cosine >= 0.9: 4910 par
3. cosine >= 0.875: 15870 par
4. cosine >= 0.85: 27397 par
5. cosine >= 0.8: 33751 par

Dużo par w moim korpusie tekstowym ma wysokie podobieństwo. Po wypisaniu liczby par dla każdego progu wartość `0.85` wydaje się być optymalnym wyborem. Wciąż zostawiamy sobie większość sensownych par i unikamy zbytniego przycięcia zbioru danych. Wchodząc na nieco wyższy próg `0.875` nie zyskujemy tak dużo, a liczba par jest praktycznie 2x mniejsza.

Kolejnym krokiem było usunięcie zbyt krótkich dokumentów:

```python
def is_valid_document(self, payload: dict) -> bool:
    text = payload.get("text", "")
    
    if len(text) < self.config.MIN_DOC_LENGTH:
        return False
    
    return True
```

Dodatkowo odfiltrowane zostały dokumenty z tego samego dnia (wyciągnięcie daty YYYY-MM-DD z pola `date`), dotyczące tej samej domeny (pole `domain` w metadanych). Sprawdziłem też jak sprawnie działa to filtrowanie i po nim puściłem jeszcze n-gram overlap, gdzie usuwamy wszystkie dokumenty, które są duplikatami (threshold ustawiony na 0.70).

```python
# Fragment metody odpowiadającej za filtrowanie po date, domain i oddzielny realizujący n-gram overlap.

for pair in tqdm(self.all_pairs, desc="Filtrowanie"):
    text1 = pair["doc1_text"]
    text2 = pair["doc2_text"]
    dom1 = pair["doc1_domain"]
    dom2 = pair["doc2_domain"]
    date1 = pair["doc1_date"]
    date2 = pair["doc2_date"]
    
    # Filter by date and domain
    same_domain = (dom1 == dom2)
    same_date = (date1 == date2) and (date1 not in ["unknown", None, ""])
    
    is_service_duplicate = same_domain and same_date
    
    if self.config.REMOVE_SERVICE_DUPLICATES and is_service_duplicate:
        rejected_service += 1
        continue
    
    # N-gram filter
    ngram_overlap = self.compute_ngram_overlap(text1, text2, n=3)
    
    if ngram_overlap > self.config.MAX_NGRAM_OVERLAP:
        rejected_ngram += 1
        continue
```

Rezultat odfiltrowania:

```
Pairs after filtering: 17051
Removed (date + domain): 10349
Removed (3-gram): 2
```

Widać zatem, że już po pierwszym filtrowaniu mamy znaczący spadek w liczbie duplikatów w naszym korpusie.

### Ewaluacja jakości

Dla ewaluowanych 29 par:

1. Średni score modelu dla oceny 2:   0.9302 (11 par)
2. Średni score modelu dla ocen 0-1:  0.9044 (18 par)

**Pytanie:** Czy widać sensowny próg, powyżej którego „prawie zawsze” masz prawdziwe podobieństwa?

**Komentarz:** Ogólnie podobieństwo było bardzo wysokie dla większości par. Ale na podstawie tej prostej ewaluacji można intuicyjnie powiedzieć, że potrzebujemy `score >= 90-93%` żeby praktycznie zawsze otrzymywać prawdziwe podobieństwa.

### Ciekawe przypadki

Pojawiła się grupka z jakiegoś forum o grach, gdzie użytkownicy dają sobie różne tipy:

**Podobieństwo: 0.89**

**Tekst 1:**

"Czy wstrzymanie obowiązuje do końca danej rundy? czy jeśli była to np ostatnia akcja w rundzie to przechodzi na następną? nie do końca jest dla mnie jasne wg różnych forum jak to interpretować.. 4. Czy można obniżać życie potężnym potworom za pomocą kart i zaklęć takich jak dynamit itp? wg Almanachu ""potwór"" obejmuje również te potężne więc sądzę, że tak..jednocześnie pokonanie Przedwiecznych z grupką Magów i dynamitem/kwarantanną robi się banalne."

**Tekst 2:**

"W tym samym momencie na bramie były 2 potwory czy wraz z zniknięciem bramy powinienem ściągnąć potwory ? 4) Czy można przejść przez potwory i miejsca na których jest pogłoska bez zatrzymywania się ? Jeżeli są to oczywiste pytania to wybaczcie jutro przestudiuje jeszcze raz instrukcje może znajdę trochę więcej odpowiedzi bo dziwnie łatwo poszło i wygraliśmy poprzez rozwiązanie 3 tajemnic;) Najważniejsze żeby pamiętać, że to nie Horror w Arkham Jeśli instrukcja nie każe czegoś robić, to tego nie robimy, nie ma znaczenia, że robiliśmy to w Horrorze w Akrham."

A także dobrze dopasowane fragmenty książki / opowiadania:

**Podobieństwo: 0.92**

**Tekst 1:**

"- Babs uświadomiła sobie, że nie powinna tego mówić. - Umm... To jak, zaczynamy? - próbowała wybronić się, zmieniając temat. - Apple Bloom, to nudna zabawka. Nie chcę znaczka, za zmienianie zielonego bulgoczącego... czegoś, na dymiące, czerwone... coś - stwierdziła podirytowana Scootaloo."

**Tekst 2:**

"- pozostała trójka ryknęła śmiechem. Scootaloo próbując im dogadać gdakała jakby zniosła jajo. Po chwili po dymie nie było ani śladu. - Umm... Sweetie, jesteś trochę... szara - stwierdziła Apple Bloom. Ku swojemu przerażeniu odkryła, że nie da się tego zetrzeć."

### Spektakularne wpadki

#### Mydło i powidło, przykład 1

**Podobieństwo:** 0.92

**Tekst 1:**

"Tak czy nie?Sprawna klima w samochodzie - rób regularne przeglądyDla biznesu: reklama outdoor Good and bad printers Short a story about connectors and machineryPotencjał internetu dla firm - pozycjonowanieJak wypożyczyć hoker i się nie nudzić?Oni Nie Chcą Abyś Dowiedział Się Jak przewozić maszyny budowlane!O stosowaniu kosmetyków na bazie roślinNie Musisz Być Ekspertem Aby Pozycjonować Strony. Wystarczy, że Zastosujesz Te 6 Zasad.Skuteczne pozycjonowanieEtykiety."

**Tekst 2:**

"Krótko o DJ'ach i oprawie muzycznej imprezPompy do płynówJak kupić panele fotowoltaiczne z przyjemnością?When is best time to hire high pressure cleaning serviceMvmtOgrzewana woda w balii kąpielowejDentysta ZabrzePrzychodnie i szpitale tego potrzebująPlumber - when You have problem with water systemChłodnictwo w przemyśleZęby ważna rzecz, gdzie je leczyć?Poradnik zimowy - ogrzewanieUczyć bhp? Dokładnie!Wycieczka autokarowa, grupy zorganizowaneNaklejki, nalepki - czyli wyroby drukarskieJak działają tłumaczeniaNa temat: renowacja skórCzy wesele to kolejne życiowe wyzwanie?O pozycjonowaniu - krótki poradnik dla początkującychSkuteczne pozycjonowanie Wrocław - poradnikDrukowanie w praktyce",0,

#### Mydło i powidło, przykład 2

**Podobieństwo:** 0.90

**Tekst 1:**

"Po usunięciu migdałków zatrzymał bóle stawów - Od złączy do mielenia Po usunięciu migdałków zatrzymał bóle stawów JEŚLI BĘDZIESZ PIĆ GO REGULARNIE WZMOCNISZ SWOJE STAWY I ODBUDUJESZ TKANKĘ CHRZĘSTNĄ. miesięcy zakończony ciągnie dolnej ból brzucha dolnej części pleców Dlaczego ból w dole pleców podczas jazdy Operacja wymiany stawu kolanowego w Miecznikow, Objawy choroby zwyrodnieniowej stawu kolanowego traktowania narodowego Koszt iniekcji do stawów. Stawu kolanowego ból pleców stożków, podczas rozciągania więzadeł kolana leczenie w domu Jak usunąć przepuklinę w odcinku szyjnym kręgosłupa. Jak zwalczyć starość i choroby!"

**Tekst 2:**

"Nash 2016 Carp Fishing DVD + Eurobanx 2 Alan Blair Full Movie Osteopatia kręgosłupa szyjnego, co to jest Po usunięciu migdałków zatrzymał bóle stawów Rehabilitacja po zdjęciu gipsu z łokcia ból w nerkach i dolnej części pleców rano, stawy i mięśnie powodujące tych stawów w ruchu maść złoty wąsy ból w stawach. Rozciąganie więzadła czasy odzyskiwania ból z prawej strony iz tyłu przyczyny, ból pleców pod żebrami po prawej tylnej podczas ćwiczeń Elastyczność stawów biodrowych. JERZY ZIĘBA - KOLAGEN leczenie ostrego bólu w plecach Leczenie ALMAG choroby zwyrodnieniowej stawu skokowego MRI stawu kolanowego cena, ból stawów receptury z żelatyną jeśli to boli zdjęcie talii.",

#### Nieoczekiwana porada

**Podobieństwo:** 0.90

**Tekst 1:**

20,0.9000,0.0990,social_forum,social_forum,2021-09-25T15:28:45,2022-05-28T20:43:27,"Chcesz, żebym został złapany i resztę życia spędził w więzieniu?"". ""Co dokładnie zrobiłeś złego? Wydaje mi się, że jest w tym coś więcej, niż do tej pory myślałam"". ""Przepisałem akcje na siebie i zniknąłem. Czy to nie wystarczający powód, abym był ścigany?"

**Tekst 2:**

"Musisz szukać łaski Bożej, by zmieniła twoje życie. Muszę się zatrzymać, bo przekroczyłem mój czas. Ale jak Bóg pozwoli? To dokończymy to za tydzień, a potem możemy wrócić do rozmowy na ten temat. Możemy teraz wrócić do tej kwestii?"

### Wnioski

**Pytanie:**

Jakie wnioski można wyciągnąć dla:

- budowy RAGa (np. łączenie parafraz, klastrów tematycznych),
- ewentualnej budowy korpusu, clusteringu / deduplikacji istniejącego korpusu?

**Komentarz:**

Najważniejsza wydaje się kwestia żeby do LLMa trafiały zróżnicowane informacje na zadany temat, a nie powtarzanie tego samego x razy. Można to rozwiązać przez nieuwzględnianie pary dokumentów powyżej określonego poziomu podobieństwa. Tak żeby informacje rzeczywiście trochę się od siebie różniły, a nie znaczyły dokładnie tego samego.

Patrząc przez pryzmat klastrów tematycznych (pola `domain` i `topic` w metadanych) to takim oczywistym zastosowaniem byłaby weryfikacja informacji. Jeżeli o jakimś wydarzeniu wspominają np. dwa niezależne źródła to jest to bardziej wiarygodne niż wpis na jakimś blogu typu krzak.

Odnosząc się do budowy korpusu i processingu zawartych w nim dokumentów:

1. Przeprowadzone eksperymenty pokazały, że deduplikacja po metadanych (`date` i `domain`) przynosi całkiem dobre efekty. Można do takiego pipeline'u dokładać kolejne kryteria żeby jeszcze podnieść jakość danych.
2. Postarać się wyrzucić spam i elementy reklamowe z danych. Sporo z nich jest zwracanych jako odpowiedzi na zapytania, ale niosą ze sobą mało wartości i z reguły nie są tym czego szukamy.
3. Można spróbować lepiej dopracować listę dostępnych `domain` i `topic` żeby móc zagregować dostępne teksty dla LLMa, oczywiście w obrębie danego tematu i aktualnej daty, w formie krótszego opracowania z odnośnikami do źródeł. Wymaga to jednak dużo pracy więc nie wiem jak bardzo skalowalny jest to pomysł.