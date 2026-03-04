# Laboratorium 5: Wektoryzacja w Elastic Search

> Author: Jakub Stępień

## 0. Przygotowanie danych

Na przygotowanie danych zeszło zdecydowanie najwięcej czasu. Testy przeprowadzano na podstawie opracowanych 2000 pasaży z korpusu CulturaX. Spóźniłem się z zestawem ponieważ chciałem w moich danych uwzględnić również takie pola jak `topic` czy `source`, które pojawiają się w kolejnych laboratoriach przy polu `domain`.

Obecna struktura obiektów `json` importowanych do indeksu ES wygląda tak:

```json
{
    "id": "doc_id",
    "text": "example_text...",
    "date": "2021-09-27T16:10:05",
    "source": "newsweek.pl",
    "domain": "news_media",
    "topic": "politics"
}
```

Kategorie występujące w `domain` to:

1. "News and Reporting": "news_media",
2. "Blog, Opinion and Personal Stories": "blog_opinion",
3. "Social Media, Forums, Blogs and Discussions": "social_forum",
4. "Science, Education and Encyclopedia": "science_education",
5. "E-commerce, Sales and Marketing": "commercial",

Z kolei pole `topic`:

1. "Politics and Government": "politics",
2. "Economy, Business and Finance": "economy_business",
3. "Technology, IT and Computing": "technology_it",
4. "Health, Medicine and Wellness": "health_wellness",
5. "Sports": "sport",
6. "Culture, Arts and Entertainment": "culture_entertainment",
7. "Lifestyle, Travel and Leisure": "lifestyle_leisure",
8. "Society, Crime and Religion": "society_crime"

Dla takich danych utworzyłem embeddingi i wrzuciłem wszystko do indeksu `culturax_vectors`.

### 0.1 Kiedy pracowałem, sprawdziłem kilka rzeczy:

#### 0.1.1 Sanity-check embeddingów

Sanity-check przyniósł oczekiwane rezultaty. Dla poniższych pasaży:

```py
passages = [
    {"id": "P1", "text": "Sympatia i bliskie relacje, nie tylko polityczne, Donalda Tuska z Niemicami sięgają co najmniej lat 90. Jak dowiedzieliśmy się z wydanej w 2014 r. książki Michała Majewskiego pt: \"Między nami liberałami\", założony i kierowany przez Tuska poprzednik PO - Kongres Liberalno-Demokratyczny, miał być finansowany przez chadeków z niemieckiego CDU. Sprawę ujawnił były polityk KLD i PO Paweł Piskorski, który przez kilkanaście lat był najbardziej zaufanym towarzyszem Donalda Tuska. \"Po latach, w 2000 r., w Niemczech wybuchła afera z tajnymi kontami CDU, którymi rządził kanclerz Helmut Kohl. CDU na samym początku lat 90. miało bardzo dobre relacje z KLD.", "topic": "politics"},
    {"id": "P2", "text": "Kulisy operacji Donalda Tuska \"für Deutschland\". Michał Rachoń - Jedziemy - tvp.info fa, rt, mnie 28.10.2021, 10:34 | aktualizacja: 18:39 Operacja \"für Deutschland\" ma dużo głębsze korzenie niż tylko epokowe przemówienie Donalda Tuska na zjeździe partii CDU. Wcześniej tę taktykę realizowali m.in. Radosław Sikorski i Rafał Trzaskowski; ten drugi zastanawiał się, po co nam Centralny Port Komunikacyjny, skoro \"mamy lotnisko w Berlinie\". – Jednak nie chodzi tylko o słowa, ale też o czyny – komentował gospodarz programu \"#Jedziemy\" w TVP Info Michał Rachoń, odsłaniając kulisy wspomnianej operacji. Wszystko sprowadza się do pieniędzy?", "topic": "politics"},
    {"id": "P3", "text": "Wypożyczanie auta jest jak spacer po polu minowym. Unikalne porady Planujesz w te wakacje wypożyczyć samochód? Podpowiadamy jak korzystać z wypożyczalni aut i nie skończyć wakacji tonąc w długach Wypożyczanie auta to duże ryzyko. Wystarczy jeden zły ruch kierownicą, chwila nieuwagi, przeoczenie zapisu w umowie, a możemy narazić się na sięgające w tysiącach złotych koszty. I konieczność nalania paliwa po 12 zł za litr.", "topic": "economy_business"},
    {"id": "P4", "text": "Jak bezpieczenie wypożyczyć samochód i na zwrócić uwagę wynajmując auto za granicą? Sprawdzamy! Zwiedzanie obczyzny wypożyczonym samochodem to jedna z największych frajd, jaka może spotkać podróżnika, a w takich regionach jak zachodnie wybrzeże USA, Australia czy Kanada – wręcz konieczność. Na co uważać rezerwując auto za granicą? Wypożyczanie auta i prawo jazdy."},
    {"id": "P5", "text": "Na zachód od niej międzynarodowe dokumenty nie są wymagane. Ale gdy przeprawiamy się na wschód, lepiej mieć je ze sobą. Jak rezerwować wypożyczanie auta? Im wcześniej, tym lepiej. Im wcześniej zarezerwujemy auto, tym dostaniemy lepszą cenę i będziemy mieć większy wybór.", "topic": "economy_business"},
    {"id": "P6", "text": "Popularność lewackiego polityka wynika z radykalizacji nastrojów francuskiej ulicy. Na razie wrze na obrzeżach kraju i społeczeństwa. Ogień pojawił się najpierw w departamentach zamorskich Francji – tak daleko, że rząd potrzebował blisko dwóch miesięcy, aby zareagować. Komitet przeciwko Nadmiernemu Wyzyskowi z Gwadelupy po 44-dniowym strajku powszechnym wywalczył m.in. podwyżkę płac o 200 euro miesięcznie. To jednak nie finansowe skutki strajku na Gwadelupie są najbardziej istotne dla Francji.", "topic": "politics"},
    {"id": "P7", "text": "Najlepszy przepis na ciasto drożdżowe wymaga świeżych jajek i długiego wyrabiania ciasta ręcznie.", "topic": "Kulinaria"},
    {"id": "P8", "text": "Z niewolnika nie ma pracownika. Angielski i matura to absolutne minimum. Bez tego w ogóle nie rozmawiamy. O jakim zawodniku można powiedzieć, że jest młody? KK: Jeżeli ktoś myśli o zawodowstwie, w wieku 15, 16 lat powinien mieć już styczność z piłką seniorską.", "topic": "sport"},
    {"id": "P9", "text": "Robimy to, czego najbardziej brakuje w Polsce. Trening kreatywności. Praktykujemy coś, co kilkanaście lat temu odbywało się na podwórkach. Teraz w Warszawie ciężko znaleźć miejsce, w którym znajdzie się jakościowych ludzi do gry. Dajemy szansę rozwoju w grach na naturalnym boisku.", "topic": "sport"},
    {"id": "P10", "text": "Chcemy rozwijać naszych zawodników, w zależności od pozycji czy formacji, na jakiej występują na boisku. Dlatego często mamy różne cele do zrealizowania, jednak jedna rzecz jest niezmienna – brak ograniczeń kontaktowych. To główny fundament, na którym nasze treningi są oparte. Bardzo często poruszany temat. Nie tylko u nas, ale i na świecie.", "topic": "sport"},
]
```

Oraz zapytań:

```py
queries = [
    "Przyjaźnie Donalda Tuska",
    "Edukacja młodych piłkarzy",
    "Zasady wypożyczenia auta"
]
```

Otrzymaliśmy poprawne wyniki:

1. Do pytania o Donalda Tuska dopasowaliśmy wszystkie sensowne polityczne komunikaty oraz taki ogólny pasaż sportowy (premier haratał w gałę swego czasu).
2. Pytanie o edukację młodych piłkarzy poprawnie dopasowało wszystkie wypowiedzi trenerów.
3. Również pytanie o wypożyczenie auta zwróciło poprawne dopasowanie.

```
ID Zapytania    | Zapytanie (Query)                   | Wyniki Top-3 kNN
-------------------------------------------------------------------------------------
Q1              | Przyjaźnie Donalda Tuska            | P1 (0.856) | P2 (0.830) | P9 (0.786)
Q2              | Edukacja młodych piłkarzy           | P8 (0.852) | P10 (0.828) | P9 (0.810)
Q3              | Zasady wypożyczenia auta            | P3 (0.892) | P5 (0.883) | P4 (0.872)
-------------------------------------------------------------------------------------
```

#### 0.1.2 Wpływ prefixów

```
ID Zapytania    | Wariant z prefixem      | Wariant bez prefixu       
---------------------------------------------------------------------------------------
Q1 (Polityka)   | P1 (0.856) | P2 (0.830) | P9 (0.786) | P1 (0.855) | P2 (0.833) | P9 (0.790)
Q2 (Sport)      | P8 (0.852) | P10 (0.828) | P9 (0.810) | P8 (0.850) | P10 (0.827) | P9 (0.810)
Q3 (Biznes)     | P3 (0.892) | P5 (0.883) | P4 (0.872) | P3 (0.893) | P5 (0.875) | P4 (0.869)
---------------------------------------------------------------------------------------
```

**Komentarz:** Wariant bez prefixu rzeczywiście dał spadek podobieństwa. Nie są to jednak zmiany duże, największa z nich to 0.883 -> 0.875. Pewnie to kwestia cherry pickowanych danych już na starcie :))

#### 0.1.3 Parametry kNN

Dla poniższych zapytań: 

```
QUERIES = [
    "Przyjaźnie Donalda Tuska",
    "Edukacja młodych piłkarzy",
    "Zasady wypożyczenia auta",
    "Donald Trump kontrowersje",
    "Co się działo w Tańcu z Gwiazdami?"
]
```

Czasy dla 100, 400 i 1000 `num_candidates` to odpowiednio:

1. Query 1 - 13ms, 7ms, 9.23ms
2. Query 2 - 5ms, 4ms, 6ms
3. Query 3 - 5ms, 4ms, 6ms
4. Query 4 - 4ms, 4ms, 5ms
5. Query 5 - 5ms, 4ms, 5ms

Nie ma dużej różnicy między czasem wykonywania w zależności od `num_candidates`. Jedyne różnice w odpowiedziach pojawiały się przy przejściu z poziomu 100 na 400. Tutaj rzeczywiście w dwóch przypadkach uzyskaliśmy delikatnie lepiej dopasowany pasaż do pytania. Ogólnie powiedziałbym, że lepiej trzymać się z wartością tego parametru na środku rozważanego przez nas zakresu bo później nie widać zbytnio zysków z jego zwiększania.

#### 0.1.4 Segmentacja - połącz dwa sąsiednie pasaże w jeden długi i porównaj ranking

```
ID Zapytania    | Zapytanie (Query)                   | Wyniki Top-3 kNN
-------------------------------------------------------------------------------------
Q1              | Przyjaźnie Donalda Tuska            | P1 (0.849) | P2 (0.830) | P9 (0.786)
Q2              | Edukacja młodych piłkarzy           | P8 (0.852) | P9 (0.810) | P1 (0.805)
Q3              | Zasady wypożyczenia auta            | P1 (0.891) | P5 (0.883) | P9 (0.804)
-------------------------------------------------------------------------------------
```

**Komentarz:** Wydaje mi się, że efekt zależy od tego jakie pasaże połączymy ze sobą. W moim przypadku złączenie dwóch bardzo bliskich tematycznie tekstów podwyższyło delikatnie wyniki zapytania (0.856 -> 0.857). Z kolei połączenie dwóch totalnie różniących się od siebie tekstów je obniżyło (0.856 -> 0.849).

Zatem:

1. Łącząc podobne tematycznie teksty -> otrzymamy potencjalnie lepszy wynik na precyzyjnych zapytaniach.
2. Łącząc różne tematycznie teksty -> obniżamy trochę score, ale jesteśmy w stanie lepiej odpowiadać na bardziej ogólne pytania.
   
## 1. Zadanie domowe

### 1.1 Przygotuj 10 zapytań (PL) w trzech kategoriach

#### 1.1.1 Parafrazy

Przygotowane zapytania:

1. Jak wygląda wynajem samochodu?
2. W jaki sposób można skorzystać z usługi wynajmu auta?
3. Gdzie ogarnąć samochód na kilka dni?

#### 1.1.2 Nazwy własne / terminy

Przygotowane zapytania:

1. Jak wygląda trening zawodników w Ekstraklasie?
2. Kto korzysta najczęściej z ChatGPT?
3. Kto jest prezesem SpaceX?

#### 1.1.3 Zapytania szumne

Przygotowane zapytania:

1. Co słychać?
2. Gdzie pojechać na wakacje?
3. Sztuczna inteligencja
4. Sport dziś

### 2. Wyniki testu działania `knn` dla różnych wartości `k` i `num_candidates`

Układając pytania testowe kierowałem się moją znajomością zawartości stworzonego przeze mnie korpusu. Okazało się to niezwykle przydatne przy wyjaśnianiu wyników :)

W korpusie występowały między innymi pasaże dotyczące wynajmowania samochodów, szkolenia zawodników w Ekstraklasie i najlepszej firmy transportowej "Król Trans".

> "Licencjonowany przewóz osób Polska Niemcy Belgia Król Trans Król – Trans Paweł Król / Zajmujemy się licencjonowanym przewozem osób. Jesteśmy młodą i dynamicznie rozwijająca się firmą transportową. \" Król-Trans \" której głównym celem jest dostarczanie wysokiej jakości usług klientom. Obecnie oferujemy przewóz osób i paczek na trasie. Polska → Niemcy → Belgia."

Niestety jak się później okazało w korpusie nie było nic o firmie Elona Muska ani o ChatGPT więc zapytania o nazwy własne wypadły szczególnie słabo. Jedynie Ekstraklasa, której było sporo w pasażach dawała sensowne/trafne wyniki wyszukiwania. Więc ES radzi sobie z tym zadaniem, ale warto mieć jak najobszerniejszy zbiór danych.

Mieszane uczucia mam również do wyników wyszukiwania dla zapytań ogólnych / szumnych.

Pytanie "Co słychać?" zwracało bardzo szeroki zbiór tekstów i naprawdę ciężko ocenić czy coś odpowiada na to pytanie (plot twist - na 99% nie odpowiada).

Pytanie o "Sztuczną inteligencję" to kolejna klapa bo większość wpisów jest stosunkowo stara i nie występuje w nich ani razu ta fraza. Wyjaśnia to tragiczny P@10.

Pytanie "Sport dziś" było trudne również do oceny, ale zakładając, że odpowiedź ma być przynajmniej z 2020 roku i być w kategorii "sport" podnieśliśmy nieco wynik naszej metryki.

Pytanie "Gdzie pojechać na wakacje?" przyjęło się zaskakująco dobrze. Po przyjrzeniu się dokładniej pasażom odkryłem, że wynajem auta występował bardzo często wraz z frazami oznaczającymi wypoczynek. Tutaj wysoki wynik ma sens.

Na sam koniec - jeżeli chodzi o parafrazy to tutaj ES pozamiatał. Dla wszystkich pytań zwracał praktycznie identyczne odpowiedzi i zachowywał P@10 na poziomie 0.9-1.0. Idealnie nadaje się do tego typu zadań.

Poniżej znajdują się wykresy z wynikami pogrupowanymi po kategorii pytania:

![](./knn_scatter_k_colored_categorical.png)

Oraz wyniki każdego zapytania oddzielnie:

![](./knn_scatter_grid_4x3.png)

### 3. Wnioski

#### 3.1 Jaki `num_candidates` daje najlepszy kompromis?

Parametr `num_candidates` dawał najlepszy kompromis (jakość do czasu wykonania) dla wartości z przedziału 100-400. Później nie zauważyłem znaczących zmian / lepszych wyników zapytania.

### 3.2 Gdzie kNN radzi sobie gorzej?

kNN radził sobie gorzej dla bardzo ogólnych, krótkich haseł (np. sport dziś).
Także dla krótkich ale wieloznacznych wyniki zapytań wypadały słabo (np. zamek (budowla / do drzwi / błyskawiczny))

### 3.3 Jak długość pasaży wpływa na wyniki?

Wspomniałem o tym w sekcji 0.1.4

### 4. Dlaczego po normalizacji L2 iloczyn skalarny ≡ cosinus?

Iloczyn skalarny wektorów $u$ i $v$ to

$$u \cdot v = \Vert u \Vert \Vert v \Vert \cos \theta$$

po normalizacji L2 każdy wektor ma długość 1, więc

$$u \cdot v = 1 \cdot 1 \cdot \cos \theta = \cos \theta$$

### 5. Co oznacza wymiar **dims** i czemu jego zmiana wpływa na szybkość i pamięć?

**dims** to liczba współrzędnych w reprezentacji wektorowej (w naszym przypadku 384 lub 768). Zwiększenie **dims** zwiększa potrzebną pamięć bo dodajemy nowe współrzędne do naszej listy, a więc trzeba to gdzieś również przechować. Z kolei zwiększenie **dims** zmniejsza szybkość wykonania zadania bo musimy porównywać między sobą coraz to dłuższe wektory (a to zadanie rośnie liniowo ~ O(n)).

### 6. Po co w E5 prefiksy query: i passage:?

Ich występowanie wynika z tego w jaki sposób model `intfloat/multilingual-e5-small` był trenowany. `query` i `passage` używamy do zadań takich jak passage retrieval, ad-hoc information retrieval. `query` jest również wykorzystywany w zadaniach takich jak podobieństwo semantyczne czy wyszukiwanie parafraz.

### 7. Co reguluje num_candidates i jak wpływa na czas/jakość?

`num_candidates` reguluje ilu potencjalnych kandydatów zostanie sprawdzonych w ramach naszych poszukiwań. Czyli ile elementów odwiedzimy i sprawdzimy ich wartości. Zwiększenie liczby kandydatów z reguły powinno przenosić się na zwiększenie czasu wykonywania zadania, a także zwiększenie jakości. Jakość zwiększa się do jakiegoś thresholdu po osiągnięciu którego nie ma sensu zwiększać tego parametru. W przypadku wyników z tego laboratorium dobrą granicą dla tego parametru było 400.

### 8. Dlaczego segmentacja na krótsze pasaże często poprawia wyniki?

Krótszy pasaż jest z reguły skoncentrowany na konkretnym temacie - jest bardziej specyficzny. A jako że jest w miarę krótki to jest wyższe prawdopodobieństwo, że zostanie dokładnie dopasowany do jakiegoś dokumentu. Ponadto operując na krótszych pasażach redukujemy nieistotne części tekstu, często występujące w długich dokumentach, więc jesteśmy w stanie uzyskać lepszy ogólny poziom dopasowania.

### 9. Jakie są ograniczenia wyszukiwania wektorowego w ES vs silniki dedykowane (wyszczególnij 2)?

ES jest zoptymalizowany pod kątem indeksowania i przeszukiwania danych tekstowych, więc gdy nasz indeks wektorowy osiągnie znaczne rozmiary to dedykowany silnik może być lepszą opcją. Wyszukiwanie wektorowe w ES jest tylko jedną z wielu metod wyszukiwania więc to normalne, że może mu brakować niektórych opcji.

Dorzuciłbym do tego lepszą reprezentację wektorów w pamięci w silnikach dedykowanych, które są zoptymalizowane pod zarządzanie i operowanie dużą liczbą wektorów na raz. Nie jestem ekspertem od silników, ale podejrzewam, że mamy tam też dostęp do większej liczby specjalistycznych metryk do wyliczania odległości.