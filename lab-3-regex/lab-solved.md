# Laboratorium 3: RegExp vs LLM

> Autor: Jakub Stępień

*“A wizard is never late, nor is he early, he arrives precisely when he means to.” ~ autor raportu (probably)*

*"You cannot pass." ~ Ollama o procesowaniu moich promptów podczas ucieczki z Morii*

## 1. Wzorce RegExp

Poniżej znajdują się wyrażenia regularne napisane na potrzeby zadania. Każdy regex został następnie zwalidowany za pomocą funkcji `test_regex` do, której przekazujemy przypadki testowe jako listę stringów:

```py
# Pomocniczy kod do testów regexów
def test_regex(reg, test_strings):
    results = {}

    for text in test_strings:
        found_matches = []
        
        for match in reg.finditer(text):
            found_matches.append(match.group(0))

        results[text] = found_matches

    for res in results.items():
        print(res)
```

### 1.1 Daty i godziny

Wykorzystane regexy:

```py
# Czas w postaci HH:MM, HH:MM:SS, H:MM, H:MM:SS
TIME_REGEX = regex.compile(r'^([0-1]?[0-9]|[2][0-3]):([0-5][0-9])(:[0-5][0-9])?$', regex.IGNORECASE)

MONTHS = (
    r"(styczeń|stycznia|luty|lutego|marzec|marca|kwiecień|kwietnia|"
    r"maj|maja|czerwiec|czerwca|lipiec|lipca|sierpień|sierpnia|"
    r"wrzesień|września|październik|października|listopad|listopada|"
    r"grudzień|grudnia)"
)

# Daty w formatach YYYY.MM.DD, MM.DD.YYYY, DD.MM.YYYY oraz DD [miesiąc] YYYY
DATE_REGEX = regex.compile(
    rf"\b("
    r"\d{4}[-./]\d{1,2}[-./]\d{1,2}"
    r"|\d{1,2}[-./]\d{1,2}[-./]\d{4}"
    r"|\d{4}[-./]\d{1,2}"
    r"|\d{1,2}[-./]\d{4}"
    rf"|\d{{1,2}}\s+{MONTHS}\s*[.,]?\s*\d{{4}}"
    rf"|{MONTHS}\s*[.,]?\s*\d{{4}}"
    r")\b",
    regex.IGNORECASE,
)
```

Przeprowadzone testy (output z konsoli):

```py
('2001/01/01', ['2001/01/01'])
('2001.01.01', ['2001.01.01'])
('2001-01-01', ['2001-01-01'])
('01/01/2021', ['01/01/2021'])
('01.01.2021', ['01.01.2021'])
('01-01-2021', ['01-01-2021'])
('11 marca 2021', ['11 marca 2021'])
('czerwiec 2024', ['czerwiec 2024'])
('12:43', ['12:43'])
('12:43:00', ['12:43:00'])
('12:43:1111', []) # Brak wyniku bo nie jest to poprawny format czasu.
('09:42', ['09:42'])
('9:33', ['9:33'])
```

### 1.2 Daty słowne i miesiące

Wykorzystane regexy:

```py
# Daty postaci 2-gi września 2021 lub piętnasty sierpnia 2012
DATE_WORDS_REGEX = regex.compile(r'(((3[01]|[12]\d|[1-9])(-|\.)?(szy|gi|ci|ty|sty|ego|go|iego|ciego)?)|(((dwudziesty|trzydziesty)\s+[a-ząćęłńóśźż]+)|[a-ząćęłńóśźż]+))\s+(stycz(eń|nia)|lut(y|ego)|mar(zec|ca)|kwie(cień|tnia)|maj(a)?|czerw(iec|ca)|lip(iec|ca)|sierp(ień|nia)|wrze(sień|śnia)|październik(a)?|listopad(a)?|grudz(ień|nia))\s+\d{4}', regex.IGNORECASE)

# Wszystkie mozliwe występowania nazw miesięcy
MONTH_REGEX = regex.compile(r'(stycz(eń|nia)|lut(y|ego)|mar(zec|ca)|kwie(cień|tnia)|maj(a)?|czerw(iec|ca)|lip(iec|ca)|sierp(ień|nia)|wrze(sień|śnia)|październik(a)?|listopad(a)?|grudz(ień|nia))', regex.IGNORECASE)
```

Przeprowadzone testy (output z konsoli):

```py
('2-gi marzec 2024', ['2-gi marzec 2024'])
('piętnasty sierpnia 2010', ['piętnasty sierpnia 2010'])
('styczeń', ['styczeń'])
('luty', ['luty'])
('lutego', ['lutego'])
('marzec', ['marzec'])
('marca', ['marca'])
# ...
```

### 1.3 Email, telefon, URL

Wykorzystane regexy:

```py
# Ogólne dopasowywanie najpopularniejszych formatów adresów email.
EMAIL_REGEX = regex.compile(r'\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b', regex.IGNORECASE)

# Obsługiwanie standardowej długości numery telefonu z numerem kierunkowym w trzech róznych postaciach.
PHONE_NUMBER_REGEX = regex.compile(r'^(?:(?:\+|(?:00))?\d{1,3}[\s\-\.]?\(?\d+\)?|(?:\(\+\d{1,3}\)))[\s\-\.]?\d+[\s\-\.]?\d+[\s\-\.]?\d+$')

# Wyszukiwanie linków poprawnej formie
URL_REGEX = regex.compile(r'https?:\/\/(www\.)?[-a-zA-Z0-9@:%._\+~#=]{1,256}\.[a-zA-Z0-9()]{1,6}\b([-a-zA-Z0-9()!@:%_\+.~#?&\/\/=]*)')
```

Przeprowadzone testy (output z konsoli):

```py
# URL
('abcdef', [])
('www.whatever.com', [])
('https://github.com/geongeorge/i-hate-regex', ['https://github.com/geongeorge/i-hate-regex'])
('https://www.google.com/', ['https://www.google.com/'])
('https://xkcd.com/2293/', ['https://xkcd.com/2293/'])
("https://this-shouldn't.match@example.com", [])
('http://www.example.com/', ['http://www.example.com/'])

# Phone number
('+33 140633900', ['+33 140633900'])
('(+33) 140633900', ['(+33) 140633900'])
('033 140633900', ['033 140633900'])
('+32 222020-43657', ['+32 222020-43657'])
('+33 140 633 900', ['+33 140 633 900'])
('140633900', ['140633900'])

# Email
('email@email.com', ['email@email.com'])
('e@interia.pl', ['e@interia.pl'])
('a@o2.pl', ['a@o2.pl'])
('b@wp.pl', ['b@wp.pl'])
('student@student.agh.edu.pl', ['student@student.agh.edu.pl'])
('@!@#.com', [])
```

### 1.4 Kwoty PLN

Wykorzystane regexy:

```py
PLN_REGEX = regex.compile(
    r'\b(?:PLN\s+)\d{1,3}(?:[.\s]\d{3})*(?:,\d{2})?\b' # Kwota przed walutą PLN
    r'|'
    r'\b\d{4,}(?:,\d{2})?\s?(?:zł|PLN|złote|złotych|PL)\b' # Kwota bez separatorów
    r'|'
    r'\b\d{1,3}(?:[.\s]\d{3})*(?:,\d{2})?\s?(?:zł|PLN|złote|złotych|PL)\b' # Kwota z separatorami
    , regex.IGNORECASE
)
```

Przeprowadzone testy (output z konsoli):

```py
('xx 120,50 zł afdasf', ['120,50 zł'])
('xx 1500.99 PLN adfafa', ['99 PLN'])
('xx 3 450 złote. adfaf', ['3 450 złote'])
('xx 3.450 złotych sfadasf', ['3.450 złotych'])
('adfaf 3450 zł afdafa', ['3450 zł'])
('aaaa 1 234 567,89 PLN aaa', ['1 234 567,89 PLN'])
('aaa 1.234.567,89 PLN aaa', ['1.234.567,89 PLN'])
('aaa 50 USD', []) # Brak bo nie obsługujemy dolarów
('aaa 12345 aaa', []) # Brak bo nie ma informacji, ze to kwota
('aaa 12345,69 zł aaa ', ['12345,69 zł'])
('aa 10.000,50 PLN a', ['10.000,50 PLN'])
('a PLN 10.000,50 a', ['PLN 10.000,50'])
```

### 1.5 Konto bankowe (IBAN/NRB)

Wykorzystane regexy:

```py
# IBAN rozpoczyna się kodem kraju, potem mamy dwie cyfry i kończymy segmentem alfanumerycznym.
IBAN_REGEX = regex.compile(r'[A-Z]{2}\d{2}[A-Z0-9]{11,30}', regex.IGNORECASE)

# NRB to ciąg 26 cyfr identyfikujących nr rachunku bankowego.
NRB_REGEX = regex.compile(r'\d{26}|\d{2} (\d{4} ){5}\d{4}', regex.IGNORECASE)
```

Przeprowadzone testy (output z konsoli):

```py
# IBAN (przetestowane dla wszystkich państw)
('AL35202111090000000001234567', ['AL35202111090000000001234567'])
('AD1400080001001234567890', ['AD1400080001001234567890'])
('AT483200000012345864', ['AT483200000012345864'])
('AZ77VTBA00000000001234567890', ['AZ77VTBA00000000001234567890'])
# ...
('VG07ABVI0000000123456789', ['VG07ABVI0000000123456789'])
('YE20ALMF0000000000001234560101', ['YE20ALMF0000000000001234560101'])

# NRB
('nr konta: 12 7265 7662 0000 0054 5467 7609', ['12 7265 7662 0000 0054 5467 7609'])
('12726576620000005454677609', ['12726576620000005454677609'])
```

### 1.6 Fleksja "człowiek/ludzie"

Wykorzystane regexy:

```py
# Chcemy obsłuzyć wszystkie mozliwe przypadki w liczbie pojedynczej i mnogiej.
# Łapiemy za wspólny człon i staramy się dopasować odpowiednią końcówkę.
HUMAN_REGEX = regex.compile(r'\b(człow(iek|ieka|iekowi|iekiem|ieku|iecze)|ludzi(e|om|ach)?|ludźmi)\b', regex.IGNORECASE)
```

Przeprowadzone testy (output z konsoli):

```py
('człowiek', ['człowiek'])
('człowieka', ['człowieka'])
('człowiekowi', ['człowiekowi'])
('człowiekiem', ['człowiekiem'])
('człowieku', ['człowieku'])
('człowiecze', ['człowiecze'])
('ludzie', ['ludzie'])
('ludzi', ['ludzi'])
('ludziom', ['ludziom'])
('ludźmi', ['ludźmi'])
('ludziach', ['ludziach'])
```

## 2. Użyte prompty

### 2.1 Prompt dla dat

```py
SYSTEM_PROMPT = "Jesteś ekspertem analizującym tekst. Zawsze zwracaj tylko surowy obiekt JSON i nic więcej. Nie dodawaj żadnego otaczającego tekstu ani komentarzy."

def get_prompt_date(text):
    return f"""
    Wypisz wszystkie daty W FORMATACH (YYYY-MM-DD, D.M.YYYY, D miesiąc [YYYY]) jakie znajdziesz w tekście.
    Zwracasz TYLKO JSON {{"matches":[...]}}.
    Zwróć TYLKO gotowy, surowy obiekt JSON i NIC WIĘCEJ. Nie dodawaj żadnego otaczającego tekstu ani komentarzy.

    Tekst:
    {text}

    Jeśli brak, zwróć {{"matches":[]}}.
    """
```

### 2.2 Prompt dla czasu

```py
def get_prompt_time(text):
    return f"""
    Wypisz wszystkie wystąpienia czasu (HH:MM, HH:MM:SS, H:MM, H:MM:SS) jakie znajdziesz w tekście.
    Zwracasz TYLKO JSON {{"matches":[...]}}.
    Zwróć TYLKO gotowy, surowy obiekt JSON i NIC WIĘCEJ. Nie dodawaj żadnego otaczającego tekstu ani komentarzy.

    Tekst:
    {text}

    Jeśli brak, zwróć {{"matches":[]}}.
    """
```

### 2.3 Prompt dla kwoty w PLN

```py
def get_prompt_currency(text):
    return f"""
    Wypisz wszystkie wystąpienia polskiej waluty jakie znajdziesz w tekście.
    Szukaj tych formatów:
    1. Kwota z groszami oddzielona przecinkiem zakończona 'zł' np. 120,50 zł
    2. Kwota zakończona na PLN np. 99 PLN
    3. Kwota w złotych ze spacjami np. 3 450 złote
    4. Kwota w złotych oddzielona kropką np. 3.450 złotych
    5. Kwota bez wewnętrznych odstępów 3450 zł
    6. Kwota oddzielona spacjami z groszami wypisanymi po przecinku np. 1 234 567,89 PLN
    7. Kwota oddzielona kropkami z groszami wypisanymi po przecinku np. 1.234.567,89 PLN
    8. Kwota bez wewnętrznych odstępów z groszami wypisanymi po przecinku np. 12345,69 zł
    9. Kwota z symbolem waluty na początku np. PLN 10.000,50
    W stringu musi pojawić się jedno z tych [zł, złote, złotych, PLN].
    Grosze wypisujemy po przecinku.
    Odstępami między częściami reszty kwoty mogą być spacje, kropki lub brak odstępu.
    Zwracasz TYLKO JSON {{"matches":[...]}}.
    Zwróć TYLKO gotowy, surowy obiekt JSON i NIC WIĘCEJ. Nie dodawaj żadnego otaczającego tekstu ani komentarzy.
    Jeśli brak, zwróć {{"matches":[]}}.

    Tekst:
    {text}
    """
```

### 2.4 Przykładowe odpowiedzi

```
id,hasDate,hasTime,hasCurrency,date_response_json,time_response_json,currency_response_json
0,1,1,0,"{""matches"": [
  ""2016-10-03"", 
  ""D.M.YYYY"",
  ""D miesiąc [YYYY]""
]}","{""matches"": [
""19:00"",
""18:30"",
""22:30"" 
]}","{""matches"": []}"
```

```
id,hasDate,hasTime,hasCurrency,date_response_json,time_response_json,currency_response_json
3,0,1,0,"{""error"": ""JSON_DECODE_FAILED""}","{""matches"": [
  ""10:00"",
  ""12:00"",
  ""14:00"",
  ""14.10"",
  ""57 cm"",
  ""14 cm"",
  ""5WS1439"",
```

```
6,1,1,1,"{""matches"": [
""2023-12-31"",
""D.M.YYYY""
]}","{""matches"": [
  ""08:00"",
  ""17:00"" 
]}","{""matches"": [
  ""120,50 zł"",
  ""99 PLN"",
  ""3 450 złote"",
  ""3.450 złotych"",
  ""3450 zł"",
  ""1 234 567,89 PLN"",
  ""1.234.567,89 PLN"",
  ""12345,69 zł"",
  ""PLN 10.000,50"",
  ""zł""
]}"
```

```
10,1,1,0,"{""matches"": [
""20 października"",
""9.10"",
""18 września"",
""2014/2015""
]}","{""matches"": [
""20 października"",
""18 września"",
""9.10""
]}","{""matches"": []}"
```

Jak widać LLM często zwraca głupoty takie jak `D miesiąc [YYYY]`, `14 cm` jako godzina czy wypisując kwoty podane jako przykład w promptcie.

#### Uwaga odnośnie temperatury

Testując prompt o `id: 10` (ostatni z przykładowych odpowiedzi) dla `temperature: 0.0` otrzymujemy wynik:

```json
# Stary wynik dla daty
{"matches": [
"20 października",
"9.10",
"18 września",
"2014/2015"
]}

# Wynik dla temperature 0
{"matches": [
  "2015-10-20",
  "2014/2015"
]}
```

Dostajemy duzo gorsze dopasowanie poniewaz tracimy wartości "9.10", "18 września" zaś "20 października" zostaje przekształcony na "2015-10-20". Coś takiego raczej nie spełnia naszych kryteriów bo tracimy wazne informacje.

## 3. Tabela wyników

Wykorzystane modele:

1. gemma - gemma2:2b
2. bielik-11b - SpeakLeash/bielik-11b-v2.3-instruct:Q8_0

| Kategoria   | Metoda | Precision | Recall | F1   | Czas [s] |
| ----------- | ------ | --------- | ------ | ---- | -------- |
| Daty        | RegExp           |  **0.9070** | **0.8864** | **0.8966** | 0.0 |
| Daty        | LLM (gemma2:2b)  |  0.5672 | 0.8636 | 0.6847 | 352.79 |
| Daty        | LLM (bielik-11b) |  0.6491 | 0.8409 | 0.7327 | 1409.84  |
| Czas        | RegExp           |  **1.0000** | **0.9000** | **0.9474** | 0.0 |
| Czas        | LLM (gemma2:2b)  |  0.2105 | 0.8000 | 0.3333 | 411.74 |
| Czas        | LLM (bielik-11b) |  0.4722 | 0.8500 | 0.6071 | 1367.71 |
| Waluta (PLN)| RegExp           |  **0.8571** | 0.6667 | **0.7500** | 0.0 |
| Waluta (PLN)| LLM (gemma2:2b)  |  0.1463 | 0.6667 | 0.2400 | 353.21 |

### 3.1 Wnioski

Interpretując wyniki z tabeli można wysnuć następujące wnioski:

1. Regexy są całkiem dobre do wyszukiwania dat i czasu w tekście (nawet aż za dobre, mam nadzieję, że się nie pomyliłem przy wyliczaniu).
2. Regexy radzą sobie również w przypadku waluty, ale tam jest dużo więcej możliwych sposobów zapisu stąd też nieco gorsze metryki w tym przypadku.
3. Regex oczywiście nie poradzi sobie z sytuacją gdy nie obsłużymy jakiegoś formatu, np. potrafimy znaleźć `12 Sierpnia 2022`, ale już nie `12 Sierpnia, 2022`, co przekłada się na ogólnie gorszy recall w porównaniu do precyzji.
4. LLM dobrze radzą sobie w wyszukiwaniu interesujących nas przypadków (wysoki recall) ale jednocześnie generują bardzo dużo przypadków FP, co czasami bardzo drastycznie obniża precyzję. Bardzo częstym przypadkiem przy wyszukiwaniu waluty było wklejanie przez LLM przykładów z prompta.
5. Ogólnie można powiedzieć, że potrafi zidentyfikować czy w danym zdaniu występuje jakiś wzorzec. Jednak już samo dopasowanie do konkretnego formatu lepiej zostawić regexowi.

## 4. Wizualizacje

### 4.1 Histogram godzin (HH:MM → HH)

![](./imgs/hour_hist.png)

W mojej części danych pojawiało się bardzo dużo wpisów z różnych blogów/forów internetowych i ten fakt może wyjaśniać wzrost godz. 17:00 w danych ponieważ większość osób kończy wtedy pracę i siada podyskutować z randomami w internecie.

### 4.2 Histogram miesięcy (marzec/marca → marzec)

![](./imgs/month_hist.png)

Tutaj nie wiem z czego wynika mała występowalność sierpnia. Możliwe, że to kwestia dosyć małej próbki danych (100 rekordów z korpusu, czyli koło 1000 zdań).

### 4.3 Porównanie liczby trafień poprawnych: RegExp vs LLM

![](./imgs/tp_hist.png)

Tutaj widać dobrze, że regex minimalnie lepiej radził sobie w wykrywaniu patternów w większości przypadków. Jednak LLM nie odstają bardzo.

### 4.4 Opcjonalnie wykres błędów (false positive/false negative)

![](./imgs/errors_hist.png)

Jeżeli natomiast spojrzymy na wykres błędów to przyczyna słabego precision w LLM'ach została znaleziona :))

## 5. Pytania o umiejętności modeli

Odpowiedz zwięźle (1–4 zdania na punkt) na poniższe pytania. Wnioski sformułuj na podstawie swoich testów:

1. Polskie znaki i fleksja: czy modele poprawnie rozpoznają słowa z diakrytykami? czy mylą formy?
   1. Generalnie modele radzą sobie z tymi zadaniami. Często rozpoznawały słowa z diakrytykami poprawnie, czasami robią błędy w formie ale w moich przypadkach testowych to praktycznie nie występowało.
2. Deterministyczność: jak `temperature` wpływa na stabilność listy dopasowań? czy `temperature=0` eliminuje różnice?
   1. Na pewno dostawałem trochę stabilniejsze wyniki, ale zdażało się, że model bardzo ograniczał odpowiedź względem tego ile rzeczywiście jest przypadków tekście. Niestety nie mogłem sprawdzić tego na większym zbiorze ponieważ ollama wieszała mi się po zaledwie paru query dla zmienionej temperatury :((
3. Precyzja vs. uogólnienie: kiedy LLM uogólnia zbyt mocno (FP), a kiedy RegExp gubi rzadkie przypadki (FN)?
   1. LLM uogólnia zbyt mocno gdy np. weźmie jakąś liczbę i pomyli ją z kwotą (na siłę chce nas uszczęśliwić, że coś znalazł), zaś RegExp daje FN gdy natrafi na niestandardowy format np. dodatkowy przecinek po nazwie miesiąca.
4. Odporność na szum: literówki w e-mailach/linkach — kto radzi sobie lepiej i dlaczego?
   1. LLM radzi sobie lepiej ponieważ może również wnioskować na podstawie pozostałego tekstu otaczającego nasz email/link. Regex wyszukuje konkretny pattern więc literówka będąca poza jego scopem spowoduje pominięcie tego emaila/linku w wyszukiwaniu.
5. Skalowanie z długością: jak długość kontekstu wpływa na trafność narzędzi? Czy dzielenie na akapity pomaga?
   1. Niestety nie testowałem narzędzi na różnych długościach kontekstu. Na logikę - skuteczność RegExp nie zależy od długości tekstu. W przypadku LLM jak mamy dłuższy fragment tekstu to może się tam pojawić dużo różnych przypadków dla tego samego patternu - co może przełożyć się na gorszy wynik. Tutaj podejrzewam, że rozbicie tekstu na akapity może pomóc.
6. Formatowanie wyjścia: jak często model zwraca niepoprawny JSON? co pomaga (instrukcje, kilka przykładów)?
   1. W moim przypadku było to tylko kilka wystąpień (3-5) na test. Pomogło krzyczenie caps lockiem na model oraz ustawienie rygorystycznych formatów w promptcie systemowym i powtórzenie ich w zwykłym
7. Transfer między kategoriami: czy prompt do dat łatwo przerobić na inny IBAN → telefony/kwoty? czy model myli się między kategoriami?
   1. Z mojego doświadczenia ciężko napisać dobry regex i ja przynajmniej trochę się z nimi męczyłem. Zakładam, że przy przeróbce też bym się namęczył :))
   2. Ale tak serio to raczej powinno być łatwo przerobić te regexy. To w końcu głównie cyfry i odpowiednie separatory między nimi.
8. Bielik vs Llama/Gemma/inny model: różnice jakościowe (i prędkościowe) w Twoim środowisku.
   1. Cóż, wykorzystany przeze mnie Bielik był dużo większym modelem niż Gemma więc działał tak 3-4x dłużej.
   2. Na pewno dużo lepiej rozpoznawał czas, Gemma miała skłonność do wrzucania wielu śmieci do wynikowego obiektu. Nie można jednak powiedzieć, że w Bieliku nie było podobnie (po prostu na dużo mniejszą skalę).

#### **Podsumowanie:**

**Kiedy wybrał(a)byś RegExp, a kiedy LLM?**

Regex - do szybkiej walidacji znanych formatów (konta bankowe, maile, nr. telefonów, etc.). Wszędzie tam gdzie jest skończona liczba sposobów na zapis danego obiektu i zależy nam na czasie.

LLM - dla trudnego w interpretacji inputu z dużą ilością szumu (dużo literówek, niedokładne opisy słowne, etc.).

**Jak można połączyć oba podejścia (np. RegExp do walidacji wyników modelu)? Zaproponuj rozwiązanie.**

1. Użycie LLM do ekstrakcji potencjalnych tekstów zawierających szukane formaty (daty, emaile, etc.)
2. Każdy taki potencjalny tekst analizujemy regexem.
3. Jak wiemy RegExp potrafią generować FN, więc na odrzuconych tekstach możemy jeszcze wykonać fuzzy matching
4. Jeżeli miara podobieństwa dwóch ciągów znaków (analizowany string i nasz wzorcowy format) będzie na akceptowalnym przez nas poziomie to uznajemy ten wykryty pattern za poprawny.

PS. Najmocniej przepraszam za spóźnienie z oddaniem. Nie spodziewałem się, że Ollama będzie na tyle oporna w procesowaniu promptów, że zejdzie mi prawie tydzień pracy codziennie nad tym zestawem.