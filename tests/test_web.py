import json
from tempfile import TemporaryDirectory
from time import monotonic, sleep
import unittest
from unittest.mock import patch

from core import lcnc, openai_api
from workflow.web import create_app


class WorkbenchTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        app = create_app(tmp.name)
        self.addCleanup(app.extensions['workflow_worker'].shutdown)
        self.client = app.test_client()
        self.criterion = {'id': 'C1', 'description': 'A component', 'satisfied_when': 'Present',
                          'not_satisfied_when': 'Absent', 'category': 'explicit'}
        self.request = {'kind': 'run', 'provider': 'ollama', 'model': 'local-test',
                        'domain': 'architecture', 'fragments': ['Add a component.'], 'criteria': [self.criterion]}

    def submit(self, body):
        response = self.client.post('/api/jobs', json=body)
        self.assertEqual(response.status_code, 202, response.get_json())
        url = '/api/jobs/' + response.get_json()['id']
        deadline = monotonic() + 5
        while monotonic() < deadline:
            state = self.client.get(url).get_json()
            if state['phase'] in ('complete', 'failed'):
                self.assertEqual(state['phase'], 'complete', state)
                return state
            sleep(.02)
        self.fail('Background job did not finish')

    def test_ollama_run_preserves_edited_rubric_and_computes_attribution(self):
        artifact = json.dumps({'components': [], 'connections': []})
        judgments = [json.dumps({'verdict': verdict, 'evidence': [], 'reason': 'fixture'})
                     for verdict in ('not_satisfied', 'satisfied')]
        with patch.object(lcnc, 'call_ollama', side_effect=[artifact, artifact, *judgments]) as model:
            state = self.submit(self.request)
        self.assertEqual(model.call_count, 4)
        result = state['result']
        self.assertEqual(result['run']['model'], 'local-test')
        self.assertEqual(result['rubric']['criteria'], [self.criterion])
        self.assertEqual(result['attribution']['results'][0]['attribution'], {'P1': {'C1': 1.0}})

    def test_luna_proposal_uses_server_credentials_without_checkbox(self):
        body = {**self.request, 'kind': 'criteria', 'provider': 'openai'}
        with patch.object(openai_api, 'read_api_key', return_value='fixture-secret') as key, \
                patch.object(openai_api, 'respond', return_value=json.dumps({'criteria': [self.criterion]})) as model:
            state = self.submit(body)
            key.assert_called_once_with()
        self.assertEqual(state['criteria'], [self.criterion])
        self.assertEqual(model.call_args.args[4], 'fixture-secret')
        self.assertNotIn('fixture-secret', json.dumps(state))

    def test_example_and_cross_origin_rejection(self):
        self.assertIn(b'Attribution Lab', self.client.get('/').data)
        self.assertEqual(len(self.client.get('/api/example').get_json()['run']['coalitions']), 8)
        self.assertEqual(self.client.post('/api/jobs', json=self.request, headers={'Origin': 'http://example.test'}).status_code, 403)
