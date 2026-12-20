import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from workflow import cli
from workflow.scenario import llm_evaluation, per_criterion_attribution


class PerCriterionAttributionTest(unittest.TestCase):
    def test_incomplete_criterion_does_not_block_complete_criterion(self):
        run = {'fragments': [{'id': 'P1', 'text': 'one'}, {'id': 'P2', 'text': 'two'}],
               'coalitions': [{'fragment_ids': ids} for ids in ([], ['P1'], ['P2'], ['P1', 'P2'])]}
        rubric = {'criteria': [
            {'id': key, 'description': key, 'satisfied_when': 'yes',
             'not_satisfied_when': 'no', 'category': 'explicit'} for key in ('C1', 'C2')]}
        judgments = []
        for coalition in run['coalitions']:
            for key in ('C1', 'C2'):
                verdict = 'satisfied' if 'P1' in coalition['fragment_ids'] else 'not_satisfied'
                if key == 'C2' and coalition['fragment_ids'] == ['P2']:
                    verdict = 'uncertain'
                judgments.append({'fragment_ids': coalition['fragment_ids'], 'criterion_id': key,
                                  'llm': {'verdict': verdict}, 'human': {'verdict': 'not_satisfied'}})
        evaluation = {'run_hash': cli.digest(run), 'rubric_hash': cli.digest(rubric), 'judgments': judgments}
        result = per_criterion_attribution(run, rubric, llm_evaluation(run, rubric, evaluation))['results']
        self.assertTrue(result[0]['complete'])
        self.assertEqual(result[0]['attribution']['P1']['C1'], 1.0)
        self.assertEqual(result[0]['attribution']['P2']['C1'], 0.0)
        self.assertFalse(result[1]['complete'])
        self.assertEqual(result[1]['missing_or_uncertain'][0]['fragment_ids'], ['P2'])
        self.assertEqual(result[1]['attribution'], {'P1': {'C2': 1.0}, 'P2': {'C2': 0.0}})
        self.assertEqual(result[1]['coverage']['P1']['C2'],
                         {'observed_pairs': 1, 'total_pairs': 2, 'observed_weight': 0.5})

        for row in judgments:
            if row['criterion_id'] == 'C2' and row['fragment_ids'] != ['P1']:
                row['llm']['verdict'] = 'uncertain'
        partial = per_criterion_attribution(run, rubric, llm_evaluation(run, rubric, evaluation))['results'][1]
        self.assertIsNone(partial['attribution']['P1']['C2'])
        self.assertIsNone(partial['attribution']['P2']['C2'])

    def test_test_generation_proposal_and_judge_receive_artifact_guidance(self):
        criterion = {'id': 'C1', 'description': 'Tests cancellation', 'satisfied_when': 'Expects rejection',
                     'not_satisfied_when': 'No matching test', 'category': 'explicit'}
        run = {'domain': 'testing', 'fragments': [{'id': 'P1', 'text': 'Reject late cancellation.'}],
               'coalitions': [{'fragment_ids': ['P1'], 'parsed_output': {'tests': []}}]}
        verdict = {'verdict': 'not_satisfied', 'evidence': [], 'reason': 'No tests'}
        with TemporaryDirectory() as tmp, patch.object(cli.lcnc, 'call_model', side_effect=[
                json.dumps({'criteria': [criterion]}), json.dumps(verdict)]) as model, \
                patch.object(cli.lcnc, 'MODEL', cli.lcnc.MODEL):
            cli.generate_criteria(run, 'fixture', Path(tmp) / 'criteria.json')
            cli.evaluate(run, {'criteria': [criterion]}, Path(tmp) / 'evaluation.json', 'fixture')
        for call in model.call_args_list:
            self.assertIn('Domain: testing', call.args[0])
            self.assertIn('test scenario exercises the target behavior', call.args[0])
            self.assertIn('tests to have run or passed', call.args[0])

    def test_scenario_flow_writes_one_llm_evaluation_for_both_criterion_origins(self):
        criterion = {'id': 'C1', 'description': 'One', 'satisfied_when': 'yes',
                     'not_satisfied_when': 'no', 'category': 'explicit'}
        scenario = {'domain': 'architecture', 'fragments': [{'id': 'P1', 'text': 'one'}],
                    'criteria': [criterion]}
        verdicts = [{'verdict': verdict, 'evidence': [], 'reason': 'fixture'}
                    for verdict in ('not_satisfied', 'not_satisfied', 'satisfied', 'satisfied')]
        responses = map(json.dumps, [{'criteria': [criterion]}, *verdicts])
        with TemporaryDirectory() as tmp:
            scenario_path, directory = Path(tmp) / 'scenario.json', Path(tmp) / 'flow'
            cli.write(scenario_path, scenario)
            with patch('sys.argv', ['workflow', 'scenario-flow', str(scenario_path), '--directory', str(directory)]), \
                    patch.object(cli.DOMAINS['architecture'], 'generate', return_value={'artifact': 'example'}), \
                    patch.object(cli.lcnc, 'call_ollama', side_effect=responses), \
                    patch.object(cli.lcnc, 'MODEL', cli.lcnc.MODEL), \
                    patch.object(cli.lcnc, 'MAX_PREDICT_TOKENS', cli.lcnc.MAX_PREDICT_TOKENS):
                cli.main()
            self.assertFalse((directory / 'llm-judgments.json').exists())
            run, rubric, evaluation = [cli.read(directory / name) for name in ('run.json', 'rubric.json', 'evaluation.json')]
            self.assertTrue(all('human_review' not in criterion for criterion in rubric['criteria']))
            self.assertTrue(all('human' not in row for row in evaluation['judgments']))
            result = cli.attribution(run, rubric, llm_evaluation(run, rubric, evaluation))
            self.assertEqual(result['attribution'], {'P1': {'human:C1': 1.0, 'llm:C1': 1.0}})
            with self.assertRaisesRegex(ValueError, 'requires an LLM evaluation'):
                cli.attribution(run, rubric, {**evaluation, 'source': 'human'})

    def test_luna_scenario_reports_usage_for_generation_proposal_and_judgment(self):
        from core import openai_api

        criterion = {'id': 'C1', 'description': 'One', 'satisfied_when': 'yes',
                     'not_satisfied_when': 'no', 'category': 'explicit'}
        scenario = {'domain': 'architecture', 'fragments': [{'id': 'P1', 'text': 'one'}], 'criteria': []}
        artifact = {'components': [], 'connections': []}
        verdict = {'verdict': 'not_satisfied', 'evidence': [], 'reason': 'fixture'}

        def reply(data):
            from unittest.mock import Mock
            return Mock(status_code=200, **{'json.return_value': {
                'status': 'completed', 'output': [{'type': 'message', 'content': [
                    {'type': 'output_text', 'text': json.dumps(data)}]}],
                'usage': {'input_tokens': 100, 'input_tokens_details': {'cached_tokens': 20}, 'output_tokens': 30},
            }})

        with TemporaryDirectory() as tmp:
            scenario_path, directory, metrics = (Path(tmp) / name for name in ('scenario.json', 'flow', 'metrics.json'))
            env_file = Path(tmp) / '.env'
            env_file.write_text('# Local settings\nOPENAI_API_KEY="test-only"\n', encoding='utf-8-sig')
            read_api_key = openai_api.read_api_key
            cli.write(scenario_path, scenario)
            argv = ['workflow', '--provider', 'openai', '--metrics', str(metrics), 'scenario-flow',
                    str(scenario_path), '--directory', str(directory)]
            with patch.dict('os.environ', {'OPENAI_API_KEY': 'override'}):
                self.assertEqual(read_api_key(env_file), 'override')
            with patch('sys.argv', argv), patch.dict('os.environ', {'OPENAI_API_KEY': ''}), \
                    patch.object(openai_api, 'read_api_key', side_effect=lambda: read_api_key(env_file)), \
                    patch.object(openai_api.requests, 'post', side_effect=map(reply, [
                        artifact, artifact, {'criteria': [criterion]}, verdict, verdict])) as post:
                cli.main()
            self.assertEqual(post.call_count, 5)
            for call in post.call_args_list:
                self.assertEqual(call.args[0], openai_api.URL)
                self.assertEqual(call.kwargs['headers']['Authorization'], 'Bearer test-only')
                self.assertEqual(call.kwargs['json']['model'], 'gpt-6-luna')
                self.assertFalse(call.kwargs['json']['store'])
            summary = cli.read(metrics)
            self.assertEqual((summary['input_tokens'], summary['cached_input_tokens'], summary['output_tokens']), (500, 100, 150))
            self.assertAlmostEqual(summary['estimated_usd'], 0.000116)
            self.assertEqual(cli.read(directory / 'evaluation.json')['model'], 'gpt-6-luna')


if __name__ == '__main__':
    unittest.main()
