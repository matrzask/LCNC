# Atrybucja Shapleya na podstawie ocen LLM

Obliczenia korzystają z zapisanych ocen `qwen3.5:4b` w czterech eksperymentach drugiego etapu. Dla każdej koalicji wynik kryterium wynosi 1 dla `satisfied` i 0 dla `not_satisfied`. Obliczono dokładne wartości Shapleya osobno dla każdego kryterium z kompletem ośmiu ocen. Błędy i `uncertain` pozostawiono jako brak danych — nie są zerami.

Kompletne wyniki uzyskano dla **29 z 37 kryteriów**: 6/7 dla architektury, 7/8 dla wymagań, 6/9 dla testów i 10/13 dla prompt-to-feature. Pozostałe osiem kryteriów nie ma wyniku; brakujące koalicje wymieniono w odpowiednich plikach JSON. Kryteria `human:` pochodzą ze scenariuszy, a `llm:` zostały zaproponowane przez model.

## Wybrane wyniki dla kryteriów ze scenariuszy

| Domena i wynik | P1 | P2 | P3 |
| --- | ---: | ---: | ---: |
| Architektura: mechanizm obsługi obciążenia | — | — | — |
| Architektura: szyfrowanie danych pacjentów | 0 | **1** | 0 |
| Architektura: potwierdzenie wizyty e-mailem | 0 | 0 | **1** |
| Wymagania: umawianie wizyty | **1** | 0 | 0 |
| Wymagania: odwołanie 24 h | — | — | — |
| Wymagania: e-mail po rezerwacji | 0,17 | 0,17 | **0,67** |
| Testy: zapis wizyty | **0,67** | 0,17 | 0,17 |
| Testy: akceptacja odwołania przy 24 h | — | — | — |
| Testy: odrzucenie odwołania przy 23 h | 0 | 0 | 0 |
| Testy: e-mail po rezerwacji | — | — | — |
| Prompt-to-feature: tworzenie zadań | 0,17 | 0,17 | −0,33 |
| Prompt-to-feature: wyszukiwanie | 0 | **1** | 0 |
| Prompt-to-feature: offline | 0 | −0,50 | **0,50** |

Wartości w tabeli zaokrąglono do dwóch miejsc. Brak wyniku oznacza co najmniej jedną nierozstrzygniętą ocenę. Zero oznacza zerowy wkład do mierzonego wyniku, a niekoniecznie brak danej cechy. Wpływ może być ujemny, jeśli dodanie fragmentu zmniejsza wynik ocenianej koalicji.

Na przykład w prompt-to-feature model umieścił operację tworzenia i deklarację offline także w odpowiedzi dla **pustego promptu**. Atrybucja porównuje wynik pełnej koalicji z tym punktem odniesienia; nie jest ogólną oceną jakości ani dowodem, że dany fragment rzeczywiście powoduje poprawną implementację funkcji.

## Ograniczenia

Są to wartości dla pojedynczych generacji i ocen jednego modelu. LLM oceniał także własne propozycje kryteriów; część uznano w przeglądzie za wymagającą poprawy lub odrzucenia. Dodatkowo sędzia popełniał błędy: np. w testach pomylił rezerwację z odwołaniem, a innemu testowi przyznał werdykt sprzeczny z uzasadnieniem. Dlatego liczby mierzą wpływ na **wynik sędziego**, nie potwierdzają realizacji wymagania. W architekturze dwie odpowiedzi oceniono na podstawie surowego JSON-u niespełniającego oczekiwanego schematu. Przegląd i jego ograniczenia opisuje [raport drugiego etapu](SECOND_MILESTONE_REPORT.md).

Pełne wyniki, w tym kryteria zaproponowane przez LLM i listy brakujących ocen: [architektura](results/scenario-experiments/architecture/llm-shapley.json), [wymagania](results/scenario-experiments/requirements/llm-shapley.json), [testy](results/scenario-experiments/testing/llm-shapley.json), [prompt-to-feature](results/scenario-experiments/prompt-to-feature/llm-shapley.json).

Przykład ponownego obliczenia bez generowania odpowiedzi:

```powershell
python -m workflow scenario-attribution results\scenario-experiments\architecture\evaluation.json --run results\scenario-experiments\architecture\run.json --rubric results\scenario-experiments\architecture\rubric.json --per-criterion --output results\local\architecture-shapley.json
```
