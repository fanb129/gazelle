"""Tests for consequential identity, causality and evaluation boundaries."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np

from run import (THRESHOLD, actions, labels, match_boxes, reentry_events,
                 select_thresholds, smooth_boxes, state_stats, temporal_scores, delays,
                 write_risk_coverage)


class VR02Tests(unittest.TestCase):
    def test_intervals_after_defer_all(self):
        truth = np.array([True, False])
        deferred = state_stats(truth, np.array([-1, -1]))
        given = state_stats(truth, np.array([1, 0]))
        deferred.update(coverage_ci95=[0., 0.], risk_ci95=None)
        given.update(coverage_ci95=[1., 1.], risk_ci95=[0., 0.])
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'coverage.csv'
            write_risk_coverage(path, {'defer_all': deferred, 'binary': given})
            with path.open() as stream:
                first, second = csv.DictReader(stream)
        self.assertEqual(first['risk_ci95'], '')
        self.assertEqual(json.loads(second['risk_ci95']), given['risk_ci95'])
        self.assertEqual(json.loads(second['coverage_ci95']), given['coverage_ci95'])

    def test_same_frame_reordering_and_ambiguity(self):
        boxes = np.array([[0, 0, 10, 10], [20, 0, 30, 10]])
        chosen, _ = match_boxes(boxes[::-1], boxes)
        self.assertEqual(chosen.tolist(), [1, 0])
        with self.assertRaisesRegex(ValueError, 'ambiguous'):
            match_boxes(np.repeat(boxes[:1], 2, axis=0), np.repeat(boxes[:1], 2, axis=0))
        with self.assertRaises(ValueError):
            match_boxes(boxes + 1, boxes)

    def test_smoothing_before_clipping(self):
        raw = np.tile([-5., 0., 10., 10.], (3, 1))
        raw[1, 0] = 5
        smoothed = smooth_boxes(raw)
        self.assertTrue((smoothed[:, 0] < 0).all())
        self.assertGreater(smooth_boxes(np.maximum(raw, 0))[1, 0], 0)

    def test_causal_prefix_and_gap_reset(self):
        scores = np.array([.9, .9, .2, .8, .9])
        frames = np.array([1, 2, 3, 5, 6])
        seq = {'person': list(range(5))}
        confirm, ema = temporal_scores(scores, seq, frames)
        changed = scores.copy()
        changed[3:] = .01
        _, changed_ema = temporal_scores(changed, seq, frames)
        np.testing.assert_array_equal(ema[:3], changed_ema[:3])
        self.assertEqual(confirm.tolist(), [False, True, False, False, True])
        self.assertEqual(ema[3], scores[3])

    def test_people_do_not_share_history(self):
        scores = np.array([.95, .1, .1, .95])
        _, ema = temporal_scores(scores, {'a':[0,2], 'b':[1,3]}, np.array([1,1,2,2]))
        np.testing.assert_allclose(ema, [.95, .1, .525, .525])

    def test_state_correct_does_not_mean_point_hit(self):
        rows = [dict(in_frame=1,l2=.4), dict(in_frame=0)]
        inside, hit = labels(rows)
        self.assertEqual(hit.tolist(), [False, False])
        result = state_stats(inside, np.array([1, 0]))
        self.assertEqual(result['correct'], 2)
        self.assertEqual(result['risk'], 0)

    def test_ties_and_train_only_threshold_input(self):
        score = np.repeat([.01, .4, .6, .99], 100)
        inside = np.repeat([False, True, False, True], 100)
        selection = select_thresholds(score, inside)
        setting = next(s for s in selection['dual'] if s['target_risk'] == .1)
        act = actions(score, setting)
        self.assertEqual(setting['low'], .01)
        self.assertEqual(setting['high'], .99)
        self.assertEqual((act >= 0).sum(), 200)
        self.assertEqual(state_stats(inside, act)['wrong'], 0)

    def test_reentry_gap_end_and_failed_recovery(self):
        rows = [dict(path=f'images/p/clip/{i:08d}.jpg') for i in [1,2,3,4,6,7,8]]
        inside = np.array([False,True,True,False,True,False,True])
        events, normal, frames = reentry_events(rows, {'a':list(range(7))}, inside)
        self.assertEqual([e['start_frame'] for e in events], [2,8])
        self.assertEqual([e['duration'] for e in events], [2,1])
        self.assertEqual(normal.tolist(), [False,False,False,False,True,False,False])
        detail = delays(np.array([0,0,1,0,1,0,0],dtype=bool), inside, events, frames)
        self.assertEqual(detail[0]['delay'], 1)
        self.assertFalse(detail[1]['recovered'])
        self.assertEqual(detail[1]['restricted_wait'], 1)


if __name__ == '__main__':
    unittest.main()
