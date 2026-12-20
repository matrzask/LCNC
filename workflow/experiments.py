"""Run or replay the four-domain Luna pilot (experiments 1, 3, and 4)."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import permutations
from math import isclose
from pathlib import Path
from random import Random
from statistics import mean
from time import perf_counter

from core import lcnc, openai_api
from workflow import cli, scenario

ROOT = Path(__file__).resolve().parents[1]
EXTRAS = {
    'architecture': ['Include a staff dashboard for upcoming appointments.', 'Record appointment changes in an audit log.'],
    'requirements': ['Staff can view upcoming appointments.', 'Appointment changes are recorded in an audit log.'],
    'testing': ['Staff can view upcoming appointments.', 'Appointment changes are recorded in an audit log.'],
    'prompt-to-feature': ['Users can set deadlines for tasks.', 'Users can share tasks with collaborators.'],
}
MAX_TOKENS = 768


def collect(domain, root, key, case):
    path = root / domain
    directory = ROOT / 'scenarios'
    if case == 'interactions':
        directory /= 'interactions'
    draft = cli.read(directory / (domain + '.json'))
    scenario.validate_scenario(draft)
    fragments = draft['fragments']
    extras = draft.get('sampling_extras', EXTRAS[domain])
    extended = fragments + [{'id': f'P{i}', 'text': text} for i, text in enumerate(extras, len(fragments) + 1)]
    cli.write(path / 'scenario.json', {**draft, 'sampling_extras': extras})
    rubric = {'criteria': draft['criteria'], 'status': 'frozen'}
    cli.write(path / 'rubric.json', rubric)
    calls = []
    token = lcnc._openai_session.set((key, calls))
    start = perf_counter()
    stages = {}
    try:
        for name, members in [('baseline', fragments), ('holdout', fragments), ('sampling', extended)]:
            stage_time, offset = perf_counter(), len(calls)
            run_path = path / f'{name}-run.json'
            cli.generate(domain, run_path, openai_api.MODEL, MAX_TOKENS, members)
            run = cli.read(run_path)
            if not any(c['parsed_output'] is not None for c in run['coalitions']):
                raise RuntimeError(f'{domain}/{name}: no valid generated artifacts')
            cli.evaluate(run, rubric, path / f'{name}-evaluation.json', openai_api.MODEL)
            stages[name] = summarize_stage(calls[offset:], stage_time)
            if name == 'baseline':
                stage_time, offset = perf_counter(), len(calls)
                cli.evaluate(run, rubric, path / 'rejudge-evaluation.json', openai_api.MODEL)
                stages['rejudge'] = summarize_stage(calls[offset:], stage_time)
            print(f'{domain}: {name} saved', flush=True)
    finally:
        lcnc._openai_session.reset(token)
        metrics = openai_api.summarize(calls, perf_counter() - start)
        cli.write(path / 'metrics.json', {**metrics, 'stages': stages})


def summarize_stage(calls, start):
    return {k: v for k, v in openai_api.summarize(calls, perf_counter() - start).items() if k != 'calls'}


def verdicts(evaluation):
    return {(frozenset(j['fragment_ids']), j['criterion_id']): cli.BINARY_VERDICTS.get(j.get('verdict'))
            for j in evaluation['judgments']}


def exact_scores(run, rubric, evaluation):
    return {row['criterion']['id']: {f: scores[row['criterion']['id']] for f, scores in row['attribution'].items()}
            for row in scenario.per_criterion_attribution(run, rubric, evaluation)['results'] if row['complete']}


def top(scores):
    largest = max(map(abs, scores.values()))
    return {f for f, score in scores.items() if isclose(abs(score), largest, abs_tol=1e-12)}


def drop_trial(rank, fragments, criteria, values):
    shared = [c for c in criteria if values.get((fragments, c)) == 1 and
              all(values.get((fragments - {f}, c)) is not None for f in fragments)]
    informative = {f: sum(abs(scores[f]) for scores in rank.values()) for f in sorted(fragments)}
    winners = sorted(top(informative))
    rates = {f: mean(values[(fragments - {f}, c)] == 0 for c in shared) for f in sorted(fragments)} if shared else {}
    if len(winners) != 1 or not rates:
        return {'ranking': informative, 'top_fragments': winners, 'eligible_criteria': shared, 'drop_rates': rates,
                'gap': None}
    winner = winners[0]
    baseline = mean(rate for f, rate in rates.items() if f != winner)
    return {'ranking': informative, 'top_fragments': winners, 'eligible_criteria': shared, 'drop_rates': rates,
            'top_drop_rate': rates[winner], 'other_drop_rate': baseline, 'gap': rates[winner] - baseline}


def replay(exact, fragments, values):
    orders = list(permutations(fragments))
    results = []
    for budget in (2, 4, 6, 8, 10):
        samples = []
        for seed in range(20):
            selected = Random(seed).sample(orders, min(budget, len(orders)))
            visited = {frozenset()}
            scores = {c: dict.fromkeys(fragments, 0.0) for c in exact}
            for ordering in selected:
                before = frozenset()
                for f in ordering:
                    after = before | {f}
                    visited.add(after)
                    for c in exact:
                        scores[c][f] += (values[(after, c)] - values[(before, c)]) / len(selected)
                    before = after
            samples.append({'seed': seed, 'unique_coalitions': len(visited),
                            'mean_absolute_error': mean(abs(scores[c][f] - exact[c][f]) for c in exact for f in fragments) if exact else None,
                            'top_set_agreement': mean(top(scores[c]) == top(exact[c]) for c in exact) if exact else None})
        results.append({'permutations': budget, 'samples': samples, **{
            f'mean_{field}': mean(s[field] for s in samples) if samples[0][field] is not None else None
            for field in ('unique_coalitions', 'mean_absolute_error', 'top_set_agreement')}})
    return results


def stability(first, second, first_scores, second_scores):
    a, b = verdicts(first), verdicts(second)
    comparable = [pair for pair in a.keys() & b.keys() if a[pair] is not None and b[pair] is not None]
    common = sorted(first_scores.keys() & second_scores.keys())
    pairs = [(first_scores[c][f], second_scores[c][f]) for c in common for f in first_scores[c]]
    return {'comparable_verdicts': len(comparable), 'total_verdict_slots': len(a.keys() | b.keys()),
            'verdict_agreement': mean(a[k] == b[k] for k in comparable) if comparable else None,
            'exact_criteria_in_both': common, 'mean_absolute_score_change': mean(abs(x-y) for x, y in pairs) if pairs else None,
            'sign_flips': sum(x*y < 0 for x, y in pairs),
            'top_set_agreement': mean(top(first_scores[c]) == top(second_scores[c]) for c in common) if common else None}


def analyze(root):
    report = {}
    for domain in EXTRAS:
        path = root / domain
        rubric = cli.read(path / 'rubric.json')
        runs = {name: cli.read(path / f'{name}-run.json') for name in ('baseline', 'holdout', 'sampling')}
        evals = {name: cli.read(path / f'{name}-evaluation.json') for name in (*runs, 'rejudge')}
        exact = {name: exact_scores(runs['baseline' if name == 'rejudge' else name], rubric, ev) for name, ev in evals.items()}
        fragments = frozenset(f['id'] for f in runs['baseline']['fragments'])
        metrics = cli.read(path / 'metrics.json')
        report[domain] = {
            'experiment_1': drop_trial(exact['baseline'], fragments, [c['id'] for c in rubric['criteria']], verdicts(evals['holdout'])),
            'experiment_3': {'exact_criteria': sorted(exact['sampling']), 'exact_coalitions': len(runs['sampling']['coalitions']),
                             'replay': replay(exact['sampling'], [f['id'] for f in runs['sampling']['fragments']], verdicts(evals['sampling']))},
            'experiment_4': {name: stability(evals['baseline'], evals[name], exact['baseline'], exact[name])
                             for name in ('rejudge', 'holdout')},
            'estimated_usd': metrics['estimated_usd'], 'requests': metrics['request_count'],
            'requests_without_usage': metrics['requests_without_usage'],
            'stages': metrics['stages'],
        }
    return {'domains': report, 'total_estimated_usd': sum(r['estimated_usd'] for r in report.values()),
            'total_requests': sum(r['requests'] for r in report.values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--analyze-only', action='store_true')
    parser.add_argument('--case', choices=('baseline', 'interactions'), default='baseline')
    args = parser.parse_args()
    start = perf_counter()
    if not args.analyze_only:
        key = openai_api.read_api_key()
        if not key:
            parser.error('Configure OPENAI_API_KEY before collecting results.')
        args.directory.mkdir(parents=True, exist_ok=False)
        with ThreadPoolExecutor(max_workers=4) as worker:
            list(worker.map(lambda domain: collect(domain, args.directory, key, args.case), EXTRAS))
    report = analyze(args.directory)
    if not args.analyze_only:
        report['collection_wall_seconds'] = round(perf_counter() - start, 3)
    output = args.directory / ('summary-replay.json' if args.analyze_only else 'summary.json')
    cli.write(output, report)
    print(f"{report['total_requests']} requests; estimated ${report['total_estimated_usd']:.5f}; {output}")


if __name__ == '__main__':
    main()
