"""Scenario-driven pipeline with side-by-side human and model judgments."""
from pathlib import Path
from core import lcnc
from workflow import cli


def validate_scenario(scenario):
    if scenario.get('domain') not in cli.DOMAINS:
        raise ValueError('Unknown scenario domain')
    fragments = scenario.get('fragments')
    if not isinstance(fragments, list) or not fragments:
        raise ValueError('Scenario must have prompt fragments')
    if any(not isinstance(f.get('id'), str) or not f['id'] or not isinstance(f.get('text'), str) or not f['text'].strip() for f in fragments):
        raise ValueError('Each fragment needs an ID and text')
    if len({f['id'] for f in fragments}) != len(fragments):
        raise ValueError('Duplicate fragment IDs')
    if scenario.get('criteria'):
        cli.validate_criteria(scenario)
    elif scenario.get('criteria') != []:
        raise ValueError('Criteria must be a list (possibly empty)')


def run_flow(args):
    scenario = cli.read(args.scenario)
    validate_scenario(scenario)
    directory = Path(args.directory)
    resume = getattr(args, 'resume', False)
    if resume:
        if cli.read(directory / 'scenario.json') != scenario:
            raise ValueError('Saved scenario differs from the requested scenario')
    else:
        directory.mkdir(parents=True, exist_ok=False)
        cli.write(directory / 'scenario.json', scenario)
    run_path = directory / 'run.json'
    if not resume:
        cli.generate(scenario['domain'], run_path, args.generator_model, args.max_tokens, scenario['fragments'])
    run = cli.read(run_path)
    if not run.get('completed') or run['domain'] != scenario['domain'] or run['fragments'] != scenario['fragments']:
        raise ValueError('Saved run is incomplete or does not match the scenario')
    proposal_path = directory / 'proposed-criteria.json'
    lcnc.MAX_PREDICT_TOKENS = args.max_tokens
    cli.generate_criteria(run, args.judge_model, proposal_path, args.include_exploratory)
    proposal = cli.read(proposal_path)
    criteria = []
    for source, items in [('human', scenario['criteria']), ('llm', proposal['criteria'])]:
        for item in items:
            criteria.append({**item, 'id': source + ':' + item['id'], 'origin': source,
                             'original_id': item['id'], 'human_review': {'verdict': None, 'reason': ''}})
    # Freeze the rubric before assessment; human_review lives outside this snapshot.
    frozen = {'criteria': [{k: v for k, v in c.items() if k != 'human_review'} for c in criteria],
              'fragment_hash': cli.digest(run['fragments']), 'status': 'includes_llm_proposals'}
    cli.write(directory / 'rubric.json', frozen)
    temp = directory / 'llm-judgments.json'
    cli.evaluate(run, frozen, temp, 'llm', args.judge_model, args.allow_raw)
    llm = cli.read(temp)
    combined = {'format_version': 1, 'run_hash': cli.digest(run), 'rubric_hash': cli.digest(frozen),
                'judge_model': args.judge_model, 'criteria': criteria, 'judgments': []}
    for entry in llm['judgments']:
        combined['judgments'].append({'fragment_ids': entry['fragment_ids'], 'criterion_id': entry['criterion_id'],
                                      'artifact_mode': entry['artifact_mode'], 'llm': entry,
                                      'human': {'verdict': None, 'evidence': [], 'reason': ''}})
    cli.write(directory / 'evaluation.json', combined)
    print(f'Completed {directory}; review criteria and fill human judgments in evaluation.json.')


def compare_combined(evaluation):
    rows = []
    for entry in evaluation['judgments']:
        h, l = entry['human'].get('verdict'), entry['llm'].get('verdict')
        if h not in cli.VERDICTS | {None} or l not in cli.VERDICTS | {None}:
            raise ValueError('Invalid verdict')
        if h not in ('satisfied', 'not_satisfied') or l not in ('satisfied', 'not_satisfied'):
            status = 'unresolved'
        elif h == l:
            status = 'agreement'
        else:
            status = 'false_positive' if l == 'satisfied' else 'false_negative'
        rows.append({'fragment_ids': entry['fragment_ids'], 'criterion_id': entry['criterion_id'],
                     'status': status, 'human': entry['human'], 'llm': entry['llm']})
    return {'run_hash': evaluation['run_hash'], 'rubric_hash': evaluation['rubric_hash'], 'rows': rows,
            'counts': {s: sum(x['status'] == s for x in rows) for s in ('agreement', 'false_positive', 'false_negative', 'unresolved')}}


def combined_attribution(run, rubric, evaluation, source):
    if evaluation['run_hash'] != cli.digest(run) or evaluation['rubric_hash'] != cli.digest(rubric):
        raise ValueError('Evaluation refers to a different run or rubric')
    flat = cli.evaluation_base(run, rubric, source)
    flat['judgments'] = [{**entry[source], 'fragment_ids': entry['fragment_ids'],
                          'criterion_id': entry['criterion_id']} for entry in evaluation['judgments']]
    return cli.attribution(run, rubric, flat)
