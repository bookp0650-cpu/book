import unittest
from unittest.mock import patch
import cv2
import numpy as np
import offline_100test_storage_space_sam3 as recognition
from detection.pro_handbook.thesis import storage_roi_bookend_spine_constraint as target


def polygon(points):
    mask=np.zeros((360,400),np.uint8)
    cv2.fillPoly(mask,[np.asarray(points,np.int32)],1)
    return mask.astype(bool)


class BookendSpineConstraintTest(unittest.TestCase):
    def spine(self):
        return np.asarray([polygon([(170,40),(200,40),(200,300),(170,300)])])

    def test_quadrilateral_exact_rank_both_sides_and_tilts(self):
        for side,points in [
            ('left',[(30,40),(100,40),(140,300),(30,300)]),
            ('left',[(30,40),(140,40),(100,300),(30,300)]),
            ('right',[(260,40),(350,40),(350,300),(220,300)]),
            ('right',[(220,40),(350,40),(350,300),(260,300)])]:
            with self.subTest(side=side,points=points):
                mask=polygon(points)
                x,d=target.select_bookend_vertex(mask,self.spine(),side=side)
                xs=sorted(p[0] for p in d['extraction']['points_xy'])
                self.assertEqual(len(xs),4)
                self.assertEqual(x,xs[-2 if side=='left' else 1])
                self.assertTrue(d['quadrilateral_rule_matches'])
                self.assertIn(d['selected_point'],d['extraction']['points_xy'])

    def test_fifth_intermediate_corner_is_excluded(self):
        mask=polygon([(30,40),(100,40),(150,180),(140,300),(30,300)])
        x,d=target.select_bookend_vertex(mask,self.spine(),side='left')
        self.assertEqual(d['extraction']['vertex_count'],5)
        # Rasterization/approxPolyDP can retain an adjacent contour pixel.
        self.assertLessEqual(abs(x-100),1)
        self.assertEqual(d['selected_endpoint'],'top')
        self.assertIn(d['selected_point'],d['extraction']['points_xy'])
        middle=min(d['vertices'],key=lambda r:abs(r['point'][1]-180))
        self.assertIn('outside_spine_endpoint_y_band',middle['rejection_reasons'])

    def test_large_x_gap_does_not_apply_contact_threshold(self):
        mask=polygon([(10,40),(40,40),(50,300),(10,300)])
        x,d=target.select_bookend_vertex(mask,self.spine(),side='left')
        self.assertEqual(x,40)
        self.assertEqual(d['status'],'DETERMINED')
        self.assertFalse(d['contact_distance_gate_used'])

    def test_no_endpoint_support_is_undetermined(self):
        mask=polygon([(10,130),(80,130),(100,220),(10,220)])
        # Isolate vertex gating from the adjacency height gate.
        spine={'index':0,'bbox_xyxy':[170,40,200,301]}
        with patch.object(target,'adjacent_spine',return_value=(spine,{'reason':'test'})):
            x,d=target.select_bookend_vertex(mask,self.spine(),side='left')
        self.assertIsNone(x)
        self.assertEqual(d['status'],'UNDETERMINED')
        self.assertIn('fails_spine_endpoint_constraint',d['reason'])

    def test_ambiguous_front_spines_are_undetermined(self):
        mask=polygon([(30,40),(100,40),(140,300),(30,300)])
        spines=np.concatenate([self.spine(),self.spine()],axis=0)
        x,d=target.select_bookend_vertex(mask,spines,side='left')
        self.assertIsNone(x)
        self.assertEqual(d['reason'],'multiple_adjacent_spines_UNDETERMINED')

    def test_context_restored_after_exception(self):
        original=recognition.create_roi
        with self.assertRaises(RuntimeError):
            with target.validation_roi_mode():raise RuntimeError('test')
        self.assertIs(recognition.create_roi,original)


if __name__=='__main__':unittest.main()
