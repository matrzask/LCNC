"""Scenario-driven pipeline with LLM judgments."""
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
    for origin, items in [('human', scenario['criteria']), ('llm', proposal['criteria'])]:
        for item in items:
            criteria.append({**item, 'id': origin + ':' + item['id'], 'origin': origin,
                             'original_id': item['id']})
    frozen = {'criteria': criteria, 'fragment_hash': cli.digest(run['fragments']),
              'status': 'includes_llm_proposals'}
    cli.write(directory / 'rubric.json', frozen)
    cli.evaluate(run, frozen, directory / 'evaluation.json', args.judge_model, args.allow_raw)
    print(f'Completed {directory}')


def llm_evaluation(run, rubric, evaluation):
    """Read the LLM portion of archived combined evaluations without changing them."""
    if 'rubric_hash' not in evaluation:
        return evaluation
    if evaluation['run_hash'] != cli.digest(run) or evaluation['rubric_hash'] != cli.digest(rubric):
        raise ValueError('Evaluation refers to a different run or rubric')
    flat = cli.evaluation_base(run, rubric, evaluation.get('judge_model'))
    flat['judgments'] = [{**entry['llm'], 'fragment_ids': entry['fragment_ids'],
                          'criterion_id': entry['criterion_id']} for entry in evaluation['judgments']]
    return flat


def per_criterion_attribution(run, rubric, evaluation):
    """Compute exact or observed-pair attribution independently for each criterion."""
    cli.index_evaluation(evaluation, run, rubric)
    results = []
    for criterion in rubric['criteria']:
        single = {**rubric, 'criteria': [criterion]}
        flat = cli.evaluation_base(run, single, evaluation.get('model'))
        flat['judgments'] = [j for j in evaluation['judgments'] if j['criterion_id'] == criterion['id']]
        result = cli.attribution(run, single, flat, allow_partial=True)
        results.append({'criterion': criterion, **result})
    return {'run_hash': evaluation['run_hash'], 'rubric_hash': evaluation['criteria_hash'],
            'source': 'llm', 'judge_model': evaluation.get('model'), 'results': results}
