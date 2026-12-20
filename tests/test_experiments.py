import unittest

from workflow.experiments import drop_trial, replay, stability


class ExperimentAnalysisTest(unittest.TestCase):
    def test_drop_trial_uses_common_conclusive_holdout_criteria(self):
        fragments = frozenset('AB')
        values = {(fragments, 'C'): 1, (frozenset('A'), 'C'): 1, (frozenset('B'), 'C'): 0,
                  (fragments, 'D'): 1, (frozenset('A'), 'D'): 0, (frozenset('B'), 'D'): None}
        result = drop_trial({'C': {'A': 1, 'B': 0}}, fragments, ['C', 'D'], values)
        self.assertEqual(result['eligible_criteria'], ['C'])
        self.assertEqual(result['gap'], 1.0)
        self.assertIsNone(drop_trial({}, fragments, ['C', 'D'], values)['gap'])

    def test_permutation_replay_matches_exact_for_additive_fixture(self):
        values = {(frozenset(s), 'C'): int('A' in s) for s in ('', 'A', 'B', 'AB')}
        result = replay({'C': {'A': 1, 'B': 0}}, ['A', 'B'], values)[0]
        self.assertEqual(result['mean_unique_coalitions'], 4)
        self.assertEqual(result['mean_mean_absolute_error'], 0)
        self.assertEqual(result['mean_top_set_agreement'], 1)

    def test_stability_excludes_unresolved_verdicts_from_agreement(self):
        def evaluation(verdict):
            return {'judgments': [{'fragment_ids': [], 'criterion_id': 'C', 'verdict': verdict}]}
        compared = stability(evaluation('uncertain'), evaluation('satisfied'), {}, {})
        self.assertEqual(compared['total_verdict_slots'], 1)
        self.assertEqual(compared['comparable_verdicts'], 0)
        self.assertIsNone(compared['verdict_agreement'])
