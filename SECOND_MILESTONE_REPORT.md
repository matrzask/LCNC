# Raport z drugiego etapu: kryteria i ocena odpowiedzi

## Cel i zakres

Drugi etap rozdziela generowanie odpowiedzi dla koalicji fragmentów promptu od ich oceny. Eksperyment obejmuje cztery domeny: architekturę, wymagania, testy i prompt-to-feature. Dla każdej domeny wykorzystano trzy fragmenty, czyli osiem koalicji, oraz model `qwen3.5:4b` jako generator odpowiedzi, autor propozycji kryteriów i sędzia. Są to pojedyncze przebiegi lokalne, nie benchmark ani porównanie modeli.

Oceny w polach `human_review` i `human` uzupełnił **asystent AI na prośbę użytkownika**. Nie są to niezależne oceny człowieka. Asystent miał dostęp do werdyktów i uzasadnień sędziego, więc wyniki mogą być nimi zasugerowane. Wnioski należy traktować jako wstępny przegląd, który warto zweryfikować niezależnie i w ciemno.

## Co zmieniono

- Scenariusze w [scenarios/](./scenarios/) łączą domenę, fragmenty promptu i kryteria; pusta lista kryteriów pozwala użyć tylko propozycji LLM.
- Pipeline w [workflow/](./workflow/) zapisuje odpowiedzi dla koalicji, generuje propozycje kryteriów i ocenia odpowiedzi. Wyniki sędziego i miejsce na ocenę człowieka znajdują się w jednym pliku `evaluation.json`.
- Kryteria ze scenariusza oznaczono prefiksem `human:`, a propozycje modelu `llm:`; obie grupy mają pole oceny samego kryterium `human_review`. Propozycje eksploracyjne nie są utożsamiane z wymaganiami promptu.
- Zapisano surowe odpowiedzi, sparsowane wyniki i błędy. W architekturze dwa wyniki nie spełniały oczekiwanego schematu, lecz zostały ocenione na podstawie dostępnej surowej treści i odpowiednio oznaczone.
- Dodano porównanie werdyktów oraz obliczanie dokładnych wartości Shapleya z kompletnych ocen binarnych. Braków i ocen niejednoznacznych nie zamienia się na zero. Opis poleceń znajduje się w [README.md](./README.md).

## Jakość proponowanych kryteriów

Asystent przypisał każdemu kryterium ocenę `accept`, `revise` lub `reject`. Ocena dotyczy przydatności kryterium w danym scenariuszu, a nie prawdziwości odpowiedzi na nie. Zatwierdzono 13 z 13 kryteriów zapisanych w scenariuszach; 24 kryteria zaproponowane przez LLM oceniono następująco:

| Domena | Akceptacja | Do poprawy | Odrzucenie |
| --- | ---: | ---: | ---: |
| Architektura | 0 | 4 | 0 |
| Wymagania | 2 | 2 | 1 |
| Testy | 0 | 4 | 1 |
| Prompt-to-feature | 2 | 7 | 1 |
| **Razem** | **4** | **17** | **3** |

W domenie wymagań model prawidłowo rozpoznał osobne zagadnienia rezerwacji i e-maila. Kryterium dotyczące odwołania wymaga jednak poprawy: warunek pozytywny dopuszcza ogólną granicę czasu, a negatywny wymaga konkretnie 24 godzin. Inne kryterium mówi o nadawcy e-maila, ale warunek pozytywny dotyczy jego odbiorcy.

W architekturze model nadmiernie doprecyzował część wymagań, np. oczekując szczegółów technicznych mechanizmu e-maila. Ocena projektu obsługi 500 użytkowników wymaga rozróżnienia między *propozycją mechanizmu* a *dowodem osiągniętej wydajności*. W testach propozycje często sprawdzają deklarację reguły zamiast scenariusza i oczekiwanego rezultatu testu.

W prompt-to-feature kilka kryteriów oczekuje kodu, formularza lub obsługi błędów, chociaż generator produkuje deklaratywny model JSON. Kryterium priorytetu lub kategoryzacji nie wynika z promptu, a jego warunek pozytywny dopuszcza dowolny dodatkowy atrybut. W tym eksperymencie włączono także kryteria eksploracyjne: niektóre nadają się do obserwacji nieoczekiwanych funkcji, ale nie powinny być traktowane jako żądania użytkownika. Liczby powyżej nie są miarą kompletności: ocena tego, czy model pominął istotne kryterium, wymaga osobnego badania.

## Ocena sędziego LLM

Asystent przejrzał 296 par koalicja–kryterium, oceniając odpowiedzi względem *zapisanych warunków*, również tam, gdzie samo kryterium uznano za wymagające zmiany. Odpowiedzi i przegląd znajdują się w czterech plikach `evaluation.json`; pole `human.evidence` wskazuje odpowiednie miejsce w `run.json`, a nie dokładny cytat. W przypadkach niejasnych asystent użył `uncertain`.

| Domena | Zgodne | LLM pozytywnie, asystent negatywnie | LLM negatywnie, asystent pozytywnie | Nierozstrzygnięte |
| --- | ---: | ---: | ---: | ---: |
| Architektura | 44 | 7 | 3 | 2 |
| Wymagania | 51 | 0 | 3 | 10 |
| Testy | 41 | 1 | 15 | 15 |
| Prompt-to-feature | 71 | 2 | 2 | 29 |
| **Razem** | **207** | **10** | **23** | **56** |

W 240 parach z dwoma jednoznacznymi werdyktami zgodność wyniosła 207/240 (86,3%). Nierozstrzygnięte przypadki obejmują odpowiedzi `uncertain`, błędy i brak werdyktu; nie są traktowane jako zgodności. W tej grupie było 12 błędnych odpowiedzi sędziego i dwie odpowiedzi sędziego `uncertain`, a pozostała niejednoznaczność pochodzi z przeglądu asystenta. Ten odsetek jest tylko opisem tego zestawu i nie dowodzi rzetelności sędziego: obejmuje kryteria o różnej jakości i przegląd nie był niezależny.

Ograniczając zestaw do 13 kryteriów ze scenariuszy, otrzymano 94 zgodności, jedną ocenę pozytywną LLM przy negatywnej ocenie asystenta, trzy odwrotne różnice i sześć par nierozstrzygniętych. Jest to 94/98 zgodności dla par jednoznacznych; także ten wynik wymaga niezależnej weryfikacji.

Przykłady rozbieżności pokazują ograniczenia sędziego:

1. W testach dla P1+P2 sędzia rozpoznał w uzasadnieniu przypadek `cancellation_at_24h` i stwierdził, że spełnia kryterium, ale zwrócił werdykt negatywny.
2. W testach dla P2+P3 sędzia uznał test **rezerwacji** 24 godziny przed wizytą za test **odwołania**, choć kryterium dotyczyło odwołania.
3. W wymaganiach dla P3 odpowiedź mówi o wysłaniu e-maila po rezerwacji, ale sędzia odrzucił kryterium, wymagając dodatkowego opisu procesu.

Oceny należy czytać razem z artefaktami: generowane odpowiedzi same zawierały błędy, np. test P1+P2 dopuszcza odwołanie 10 godzin przed wizytą, a test P2 dotyczy powiadomienia i myli kierunek granicy czasowej. W prompt-to-feature model deklarował tworzenie zadań i obsługę offline nawet dla pustej koalicji, co wpływa na interpretację atrybucji.

## Wyniki i dalsze kroki

| Domena | Scenariusz | Oceny i przegląd | Porównanie |
| --- | --- | --- | --- |
| Architektura | [JSON](./scenarios/architecture.json) | [JSON](./results/scenario-experiments/architecture/evaluation.json) | [JSON](./results/scenario-experiments/architecture/assistant-comparison.json) |
| Wymagania | [JSON](./scenarios/requirements.json) | [JSON](./results/scenario-experiments/requirements/evaluation.json) | [JSON](./results/scenario-experiments/requirements/assistant-comparison.json) |
| Testy | [JSON](./scenarios/testing.json) | [JSON](./results/scenario-experiments/testing/evaluation.json) | [JSON](./results/scenario-experiments/testing/assistant-comparison.json) |
| Prompt-to-feature | [JSON](./scenarios/prompt-to-feature.json) | [JSON](./results/scenario-experiments/prompt-to-feature/evaluation.json) | [JSON](./results/scenario-experiments/prompt-to-feature/assistant-comparison.json) |

Każdy katalog eksperymentu zawiera również `run.json`, zamrożony `rubric.json` i propozycje kryteriów. Skrypt [review_second_milestone.py](./review_second_milestone.py) zapisuje decyzje przeglądu w kolejności koalicji, zachowuje identyfikację asystenta i nie nadpisuje istniejących ocen.

Najpierw warto przeprowadzić zaślepiony przegląd części odpowiedzi przez człowieka, a następnie poprawić i zatwierdzić kryteria przed kolejnym eksperymentem. Dalsze prace to ponawianie błędnych odpowiedzi sędziego, walidacja zgodności werdyktu z uzasadnieniem, ocena dowodów i pomiar stabilności na powtórzeniach. Ponieważ w obecnych danych pozostały błędy i oceny niejednoznaczne, nie przedstawiono kompletnych wartości Shapleya dla całego zestawu.
