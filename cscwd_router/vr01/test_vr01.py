"""Meaningful checks for query alignment, decision counts and feature isolation."""
import copy
import unittest

import numpy as np
from analyze import audit_rows, group_stats, selected_mask, matrix, paired_bootstrap, fit, calibration
from features import summaries, predict_fit


class ReliabilityTests(unittest.TestCase):
    def rows(self):
        return [dict(path=f'images/show/{i//2}/frame.jpg',head_index=i%2,sample_index=i,
                     in_frame=int(i!=0),inout_score=.9,heatmap_entropy_normalized=.5,
                     prediction_xy=[0.,0.],gazex=[.05 if i else -1],gazey=[0. if i else -1],
                     actual_kept_patches=512,**(dict(l2=.05,auc=.9) if i else {})) for i in range(4)]

    def test_equal_counts_and_stable_ties(self):
        self.assertEqual(selected_mask([.8,.8,.2],1).tolist(),[True,False,False])
        self.assertEqual(int(selected_mask([.8,.1,.2],2).sum()),2)

    def test_outside_joint_error_without_l2(self):
        stats=group_stats(self.rows(),[True]*4)
        self.assertEqual((stats['actual_outside'],stats['inside_hit'],stats['risk']),(1,3,.25))

    def test_alignment_rejects_reorder_and_label(self):
        rows=self.rows()
        labels=[dict(path=r['path'],head_index=r['head_index'],inout=r['in_frame'],
                     gazex_norm=r['gazex'],gazey_norm=r['gazey']) for r in rows]
        self.assertEqual(audit_rows(rows,labels)['persons'],4)
        swapped=copy.deepcopy(rows);swapped[1]['head_index']=0
        with self.assertRaises(ValueError):audit_rows(swapped,labels)
        bad=copy.deepcopy(rows);bad[1]['l2']=.2
        with self.assertRaises(ValueError):audit_rows(bad,labels)

    def test_no_truth_feature_leakage(self):
        for name in ['l2','auc','in_frame','gt_point_hits','routing_hard_coverage']:
            with self.assertRaises(ValueError):matrix(self.rows(),[name])

    def test_person_support_not_shared_mask(self):
        heat=np.zeros((64,64));heat[30,30]=1;heat[50,50]=.5
        first=np.zeros((32,32));first[15,15]=1
        second=np.zeros((32,32));second[25,25]=1
        kept=np.ones((32,32),dtype=bool)
        a,b=summaries(heat,first,kept),summaries(heat,second,kept)
        self.assertEqual(a['router_peak_support'],1)
        self.assertEqual(b['router_peak_support'],0)
        self.assertGreater(a['router_candidate_margin'],b['router_candidate_margin'])
        self.assertGreater(a['heatmap_peak_distance'],.1)
        self.assertEqual(a['heatmap_peak_margin'],.5)

    def test_identical_decisions_have_zero_paired_difference(self):
        rows=self.rows();mask=np.array([True,True,True,False])
        result=paired_bootstrap(rows,mask,mask,draws=100)
        self.assertEqual(result['groups'],2)
        self.assertEqual(result['risk_delta_ci95'],[0.,0.])

    def test_conditional_fit_uses_only_inside_supervision(self):
        rows=[dict(inout_score=i/20) for i in range(20)]
        inside=np.array([i%2==0 for i in range(20)])
        labels=np.array([i>=10 for i in range(20)])
        tr,te,detail=fit(rows,rows,['inout_score'],labels,inside)
        changed=labels.copy();changed[~inside]=~changed[~inside]
        tr2,te2,detail2=fit(rows,rows,['inout_score'],changed,inside)
        np.testing.assert_allclose(te,te2)
        self.assertEqual(detail['supervised_rows'],10)
        self.assertTrue(np.all((tr>0)&(tr<1)))
        np.testing.assert_allclose(predict_fit(rows,detail),te,atol=1e-12)
        self.assertEqual(sum(b['count'] for b in calibration(labels,te)['bins']),20)


if __name__=='__main__':unittest.main()
