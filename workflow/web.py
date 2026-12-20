"""Local prompt attribution workbench: python -m workflow.web."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
import re
from time import perf_counter
from uuid import uuid4

from flask import Flask, abort, jsonify, render_template, request

from core import lcnc, openai_api
from workflow import cli, scenario

ROOT = Path(__file__).resolve().parents[1]
DOMAIN_LABELS = {'architecture': 'Architecture design', 'requirements': 'Requirements engineering',
                 'testing': 'Test generation', 'prompt-to-feature': 'Prompt to feature'}
MAX_FRAGMENTS, MAX_CRITERIA = 5, 12


@contextmanager
def provider_session(key, calls):
    previous_model, previous_limit = lcnc.MODEL, lcnc.MAX_PREDICT_TOKENS
    token = lcnc._openai_session.set((key, calls) if key else None)
    lcnc.MAX_PREDICT_TOKENS = 2048
    try:
        yield
    finally:
        lcnc._openai_session.reset(token)
        lcnc.MODEL, lcnc.MAX_PREDICT_TOKENS = previous_model, previous_limit


def bundle(path):
    run, rubric, evaluation = [cli.read(path / name) for name in ('run.json', 'rubric.json', 'evaluation.json')]
    evaluation = scenario.llm_evaluation(run, rubric, evaluation)
    return {'run': run, 'rubric': rubric, 'evaluation': evaluation,
            'attribution': scenario.per_criterion_attribution(run, rubric, evaluation)}


def execute(path, draft, model, key, kind):
    calls = []
    start = perf_counter()
    status = {'phase': 'failed', 'error': 'The model request or workflow failed. Check the provider and try again.'}
    try:
        with provider_session(key, calls):
            if kind == 'criteria':
                cli.write(path / 'status.json', {'phase': 'proposing'}, replace=True)
                cli.generate_criteria({**draft, 'coalitions': []}, model, path / 'proposal.json')
            else:
                cli.write(path / 'status.json', {'phase': 'generating'}, replace=True)
                cli.generate(draft['domain'], path / 'run.json', model, 2048, draft['fragments'])
                run = cli.read(path / 'run.json')
                if not any(row['parsed_output'] is not None for row in run['coalitions']):
                    raise ValueError('No valid artifacts')
                rubric = {'criteria': draft['criteria'], 'fragment_hash': cli.digest(run['fragments']), 'status': 'frozen'}
                cli.write(path / 'rubric.json', rubric)
                cli.write(path / 'status.json', {'phase': 'judging'}, replace=True)
                cli.evaluate(run, rubric, path / 'evaluation.json', model)
                evaluation = cli.read(path / 'evaluation.json')
                cli.write(path / 'attribution.json', scenario.per_criterion_attribution(run, rubric, evaluation))
        status = {'phase': 'complete'}
    except (ValueError, KeyError, TypeError, OSError, RuntimeError):
        pass
    finally:
        status['elapsed_seconds'] = round(perf_counter() - start, 3)
        if key:
            metrics = openai_api.summarize(calls, status['elapsed_seconds'])
            cli.write(path / 'metrics.json', metrics)
            status['metrics'] = {k: v for k, v in metrics.items() if k != 'calls'}
        cli.write(path / 'status.json', status, replace=True)


def create_app(job_root=None):
    app = Flask(__name__)
    app.config.update(MAX_CONTENT_LENGTH=64 * 1024, TRUSTED_HOSTS=['127.0.0.1', 'localhost'])
    jobs = Path(job_root) if job_root is not None else ROOT / 'results' / 'local' / 'web'
    worker = ThreadPoolExecutor(max_workers=1)
    app.extensions['workflow_worker'] = worker

    @app.get('/')
    def index():
        return render_template('workbench.html', domains=DOMAIN_LABELS, model=lcnc.MODEL,
                               max_fragments=MAX_FRAGMENTS, max_criteria=MAX_CRITERIA)

    @app.get('/api/example')
    def example():
        path = ROOT / 'results' / 'local' / 'luna-architecture'
        if not (path / 'evaluation.json').is_file():
            path = ROOT / 'results' / 'scenario-experiments' / 'architecture'
        return jsonify(bundle(path))

    @app.post('/api/jobs')
    def submit():
        if request.headers.get('Origin') not in (None, request.host_url.rstrip('/')):
            abort(403)
        if not request.is_json:
            return jsonify(error='Expected a JSON request.'), 415
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return jsonify(error='Expected a JSON object.'), 400
        kind, provider = body.get('kind'), body.get('provider')
        fragments, criteria = body.get('fragments'), body.get('criteria', [])
        if kind not in ('criteria', 'run') or provider not in ('ollama', 'openai'):
            return jsonify(error='Choose a supported action and provider.'), 400
        if not isinstance(fragments, list) or not 1 <= len(fragments) <= MAX_FRAGMENTS or any(
                not isinstance(text, str) or not text.strip() or len(text) > 4000 for text in fragments):
            return jsonify(error=f'Provide 1–{MAX_FRAGMENTS} fragments (up to 4,000 characters each).'), 400
        if kind == 'criteria':
            criteria = []
        elif not isinstance(criteria, list) or not 1 <= len(criteria) <= MAX_CRITERIA:
            return jsonify(error=f'Provide 1–{MAX_CRITERIA} criteria.'), 400
        draft = {'domain': body.get('domain'), 'criteria': criteria, 'fragments': [
            {'id': f'P{i}', 'text': text.strip()} for i, text in enumerate(fragments, 1)]}
        try:
            if not isinstance(draft['domain'], str) or any(not isinstance(c, dict) for c in criteria):
                raise ValueError
            scenario.validate_scenario(draft)
        except (ValueError, KeyError, TypeError):
            return jsonify(error='Choose a domain and provide complete criteria with unique IDs.'), 400
        model, key = body.get('model'), None
        if provider == 'openai':
            try:
                key = openai_api.read_api_key()
            except (OSError, UnicodeError):
                return jsonify(error='Could not read the repository .env file.'), 400
            if not key:
                return jsonify(error='Set OPENAI_API_KEY in the server environment or repository .env.'), 400
            model = openai_api.MODEL
        elif not isinstance(model, str) or not model.strip() or len(model) > 200:
            return jsonify(error='Enter an Ollama model name.'), 400
        job = uuid4().hex
        path = jobs / job
        cli.write(path / 'status.json', {'phase': 'queued'})
        cli.write(path / 'scenario.json', draft)
        worker.submit(execute, path, draft, model.strip(), key, kind)
        return jsonify(id=job), 202

    @app.get('/api/jobs/<job>')
    def progress(job):
        if not re.fullmatch(r'[a-f0-9]{32}', job):
            abort(404)
        path = jobs / job
        if not (path / 'status.json').is_file():
            abort(404)
        status = cli.read(path / 'status.json')
        if status['phase'] == 'complete':
            if (path / 'proposal.json').is_file():
                status['criteria'] = cli.read(path / 'proposal.json')['criteria']
            else:
                status['result'] = bundle(path)
        if status['phase'] in ('generating', 'judging'):
            run_path = path / 'run.json'
            if run_path.is_file():
                run = cli.read(run_path)
                status['done'] = len(run['coalitions'])
                status['total'] = 2 ** len(run['fragments'])
                if status['phase'] == 'judging':
                    status['total'] *= len(cli.read(path / 'rubric.json')['criteria'])
                    evaluation = path / 'evaluation.json'
                    status['done'] = len(cli.read(evaluation)['judgments']) if evaluation.is_file() else 0
        return jsonify(status)

    return app


if __name__ == '__main__':
    create_app().run(host='127.0.0.1', port=5000)
