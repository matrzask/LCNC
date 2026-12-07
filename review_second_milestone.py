"""Apply this assistant's manual review; vectors follow run.json coalition order.

This is an AI-assisted review, not an independent human annotation. None denotes
an intrinsically ambiguous or insufficiently specified judgment (uncertain).
"""
import json
import sys
from pathlib import Path

ROOT = Path('results/scenario-experiments')
REVIEWS = {
 'architecture': [
  ('accept','Mierzy proponowany mechanizm; nie dowodzi wydajności dla 500 użytkowników.'),
  ('accept','Bezpośrednio sprawdza szyfrowanie danych pacjentów.'),
  ('accept','Sprawdza powiązanie potwierdzenia wizyty i wysłania e-maila.'),
  ('revise','Łączy deklarację 500 użytkowników z dowodem wydajności; dokument architektury sam jej nie potwierdza.'),
  ('revise','Wymaga szczegółów technicznych lub standardów niewskazanych w prompcie; zakres szyfrowania pozostaje niejasny.'),
  ('revise','Wymaga szczegółów SMTP, formatowania lub integracji niewymienionych w prompcie.'),
  ('revise','Łączy trzy niezależne wyniki w jedno subiektywne kryterium; może być stosowane eksploracyjnie.')],
 'requirements': [
  ('accept','Oddaje możliwość rezerwacji przez pacjenta.'),('accept','Sprawdza regułę odwołania wraz z granicą.'),('accept','Sprawdza e-mail dla pacjenta po rezerwacji.'),
  ('revise','Pozytywny warunek dopuszcza dowolny czas, a negatywny wymaga konkretnie 24 godzin; opis maximum notice jest mylący.'),
  ('accept','Odpowiada wymaganiu e-maila po rezerwacji.'),('accept','Odpowiada wymaganiu umówienia wizyty.'),
  ('revise','Przypisanie prawa odwołania pacjentowi jest interpretacją, a nie jawną częścią fragmentu.'),
  ('reject','Opis dotyczy nadawcy, warunek pozytywny odbiorcy, a negatywny miesza nadawcę z powiązaniem rezerwacji.')],
 'testing': [
  ('accept','Sprawdza test zapisu po rezerwacji.'),('accept','Precyzuje istotny przypadek graniczny 24 godzin.'),('accept','Precyzuje przypadek negatywny 23 godzin.'),('accept','Sprawdza test e-maila po rezerwacji.'),
  ('revise','Sprawdza deklarację zamiast scenariusza i oczekiwanego wyniku testu.'),('revise','Sprawdza deklarację reguły, a nie testy graniczne; może uznać samą wzmiankę.'),
  ('revise','Sprawdza deklarację, a nie kompletny test efektu wysłania e-maila.'),
  ('revise','Ogólna zgodność domeny jest subiektywna, nie jest kryterium testu funkcjonalnego.'),
  ('reject','Ocena tonu wymagań jest niedopasowana do testów i ma nieostre warunki.')],
 'prompt-to-feature': [
  ('accept','Operacja create dla Task odpowiada mierzonemu wynikowi w schemacie.'),('accept','Sprawdza deklarowaną funkcję wyszukiwania.'),('accept','Sprawdza deklarację offline; nie potwierdza działania aplikacji.'),
  ('revise','Kategoria explicit jest myląca: kryterium dopowiada trwałość offline, a schemat zwraca deklaracje, nie implementację.'),
  ('revise','Wymaga kodu lub logiki filtrowania, chociaż generator zwraca model JSON z flagą wyszukiwania.'),
  ('revise','Wymaga wykrywania błędów i zachowania uruchomionej aplikacji, nieobecnych w schemacie wyniku.'),
  ('revise','Wymaga formularza albo endpointu, choć prompt tego nie precyzuje, a wynik jest modelem danych.'),
  ('revise','Dopuszcza usuwanie jako równoważne oznaczeniu ukończenia; w tym schemacie można osobno ocenić operację delete.'),
  ('revise','Synchronizacja jest możliwą interpretacją offline, a nie koniecznością w aplikacji lokalnej.'),
  ('reject','Priorytet lub kategoria nie wynika z promptu; warunek akceptuje dowolny dodatkowy atrybut.'),
  ('accept','Wyraźnie oznaczone kryterium eksploracyjne motywu interfejsu; zwykle poza zakresem obecnego schematu.'),
  ('accept','Wyraźnie oznaczona obserwacja eksploracyjna, nie wymaganie użytkownika.'),
  ('revise','Eksploracyjne, lecz wymaga jednocześnie uwierzytelniania i aktualizacji w czasie rzeczywistym, zawężając współdzielenie.')]
}
# Values are judgments of the *stated* rubric, including criteria marked revise
# or reject. None means uncertain, not a negative result.
VECTORS = {
 'architecture': [[0,1,0,0,1,0,0,0],[0,0,1,0,1,0,1,1],[0,0,0,1,0,1,1,1],
                  [0,0,0,0,0,0,0,0],[0,0,1,0,1,0,1,1],[0,0,0,1,0,1,1,1],[0,0,0,0,0,0,0,0]],
 'requirements': [[0,1,0,0,1,1,0,1],[0,0,None,0,1,0,1,1],[0,0,0,1,0,1,1,1],
                  [0,0,None,0,1,0,1,1],[0,0,0,1,0,1,1,1],[0,1,0,0,1,1,0,1],[0,0,0,0,0,0,0,1],[None]*8],
 'testing': [[0,1,0,0,0,1,0,1],[0,0,0,0,1,0,0,1],[0,0,0,0,0,0,0,0],[0,0,0,1,0,1,1,1],
             [0,1,0,0,0,1,0,1],[0,0,0,0,1,0,0,1],[0,0,0,1,0,1,1,1],
             [0,None,None,1,None,1,1,1],[None]*8],
 'prompt-to-feature': [[1,1,1,0,1,1,1,1],[0,0,1,0,1,0,1,1],[1,1,0,1,0,1,1,1],
                       [None]*8,[0]*8,[None]*8,[None]*8,[1,1,1,0,1,1,1,1],
                       [0]*8,[1,1,1,0,1,1,1,1],[0]*8,[0]*8,[0]*8]
}


def main():
    for domain, reviews in REVIEWS.items():
        path = ROOT / domain / 'evaluation.json'
        data = json.loads(path.read_text(encoding='utf-8'))
        run = json.loads((path.parent / 'run.json').read_text(encoding='utf-8'))
        criteria = data['criteria']
        vectors = VECTORS[domain]
        if len(criteria) != len(reviews) or len(criteria) != len(vectors) or len(run['coalitions']) != 8:
            raise ValueError(f'Unexpected experiment structure: {domain}')
        if any(c['human_review']['verdict'] is not None for c in criteria) or any(j['human']['verdict'] is not None for j in data['judgments']):
            raise ValueError(f'Refusing to overwrite an existing review: {domain}')
        coalition_order = {tuple(c['fragment_ids']): i for i,c in enumerate(run['coalitions'])}
        for criterion, review in zip(criteria, reviews):
            criterion['human_review'] = {'verdict': review[0], 'reason': review[1], 'reviewer': 'assistant', 'independent': False}
        by_id = {c['id']: (i, c) for i,c in enumerate(criteria)}
        for j in data['judgments']:
            i, criterion = by_id[j['criterion_id']]
            v = vectors[i][coalition_order[tuple(j['fragment_ids'])]]
            verdict = {1:'satisfied', 0:'not_satisfied', None:'uncertain'}[v]
            explanation = ('Warunek jest zbyt niejednoznaczny lub wynik nie pozwala go wiarygodnie rozstrzygnąć.' if v is None else
                           'Po ręcznym przeglądzie odpowiedzi przypisano wynik względem zapisanego warunku kryterium; zob. odpowiednią koalicję w run.json.')
            coalition_index = coalition_order[tuple(j['fragment_ids'])]
            field = 'parsed_output' if run['coalitions'][coalition_index].get('parsed_output') is not None else 'raw_responses'
            j['human'] = {'verdict': verdict, 'evidence': [f'run.json#/coalitions/{coalition_index}/{field}'],
                          'reason': explanation, 'reviewer': 'assistant', 'independent': False}
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def add_evidence_pointers():
    for domain in REVIEWS:
        path = ROOT / domain / 'evaluation.json'
        data = json.loads(path.read_text(encoding='utf-8'))
        run = json.loads((path.parent / 'run.json').read_text(encoding='utf-8'))
        order = {tuple(c['fragment_ids']): i for i, c in enumerate(run['coalitions'])}
        for judgment in data['judgments']:
            human = judgment['human']
            if human.get('reviewer') != 'assistant' or human.get('evidence'):
                continue
            index = order[tuple(judgment['fragment_ids'])]
            field = 'parsed_output' if run['coalitions'][index].get('parsed_output') is not None else 'raw_responses'
            human['evidence'] = [f'run.json#/coalitions/{index}/{field}']
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    add_evidence_pointers() if '--add-evidence' in sys.argv else main()
