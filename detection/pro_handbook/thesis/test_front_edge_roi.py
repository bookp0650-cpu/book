import unittest
from unittest.mock import patch

import cv2
import numpy as np

from storage.front_edge_roi import (
    SlantedROI, build_slanted_roi, estimate_front_edge, estimate_front_edge_v2,
    roi_mask, row_interval,
)
from detection.pro_handbook.sam_py_demo.Storage_SAM3 import calculate_depth_ref_from_roi


class FrontEdgeROITests(unittest.TestCase):
    def test_zero_slope_is_pixel_identical_to_vertical(self):
        shape=(120,160)
        details={f'{side}_book_end_boundary':{'selected_point':point}
                 for side,point in (('left',[20,40]),('right',[100,80]))}
        evidence={'status':'selected','reason':None,'candidates':[
            {'status':'selected_front_edge','slope_dx_dy':0.0}]}
        with patch('storage.front_edge_roi.estimate_front_edge',return_value=(
                {'slope_dx_dy':0.0},evidence)):
            result,_=build_slanted_roi([20,20,100,100],details,
                ({'index':0},{'index':1},np.zeros((2,*shape),bool)),
                np.zeros((0,*shape),bool),np.zeros(shape,np.uint16),.001)
        self.assertIsInstance(result,SlantedROI)
        self.assertEqual(result,[20,20,100,100])
        self.assertTrue(np.array_equal(result.mask(),roi_mask([20,20,100,100],shape)))

    def test_selected_edge_uses_nearer_depth(self):
        shape=(180,160)
        mask=np.zeros(shape,np.uint8)
        cv2.fillConvexPoly(mask,np.array([[35,15],[75,15],[75,165],[45,165]]),1)
        depth=np.zeros(shape,np.uint16)
        for y in range(shape[0]):
            xs=np.flatnonzero(mask[y])
            if xs.size:
                depth[y,xs]=400
                depth[y,xs[:12]]=350
        edge,log=estimate_front_edge(mask,depth,.001,np.zeros((0,*shape),bool))
        self.assertIsNotNone(edge)
        self.assertEqual(log['selected_contour_side'],'left')
        self.assertGreater(edge['slope_dx_dy'],0)
        self.assertGreater(edge['depth_valid_fraction'],.5)

    def test_missing_depth_falls_back(self):
        shape=(180,160)
        mask=np.zeros(shape,np.uint8)
        mask[10:170,30:75]=1
        edge,log=estimate_front_edge(mask,np.zeros(shape,np.uint16),.001,
                                     np.zeros((0,*shape),bool))
        self.assertIsNone(edge)
        self.assertIn('depth',log['reason'])

    def test_image_edge_reference_preserves_vertical_side(self):
        shape=(120,160)
        details={'left_book_end_boundary':{'fallback_used':True},
                 'right_book_end_boundary':{'selected_point':[100,60]}}
        evidence={'status':'selected','reason':None,'candidates':[]}
        with patch('storage.front_edge_roi.estimate_front_edge',return_value=(
                {'slope_dx_dy':.1},evidence)):
            roi,log=build_slanted_roi([20,20,100,100],details,
                ({'index':0},{'index':1},np.zeros((2,*shape),bool)),
                np.zeros((0,*shape),bool),np.zeros(shape,np.uint16),.001)
        self.assertEqual(row_interval(roi,20)[0],20)
        self.assertEqual(row_interval(roi,99)[0],20)
        self.assertEqual(log['front_edge_estimation']['left']['reason'],
                         'reference_point_image_edge_fallback')

    def test_crossing_reverts_only_responsible_side(self):
        shape=(120,160)
        details={'left_book_end_boundary':{'selected_point':[20,20]},
                 'right_book_end_boundary':{'selected_point':[100,20]}}
        def estimate(*args):
            slope=1.2 if estimate.calls==0 else 0.0
            estimate.calls+=1
            return {'slope_dx_dy':slope},{'status':'selected','reason':None,
                'candidates':[{'status':'selected_front_edge','slope_dx_dy':slope}]}
        estimate.calls=0
        with patch('storage.front_edge_roi.estimate_front_edge',side_effect=estimate):
            roi,log=build_slanted_roi([20,20,100,100],details,
                ({'index':0},{'index':1},np.zeros((2,*shape),bool)),
                np.zeros((0,*shape),bool),np.zeros(shape,np.uint16),.001)
        self.assertEqual(row_interval(roi,99), (20,100))
        self.assertEqual(log['front_edge_estimation']['left']['reason'],
                         'roi_boundaries_cross_or_empty')
        self.assertEqual(log['front_edge_estimation']['right']['status'],'selected')

    def test_depth_reference_excludes_enclosing_bbox_extra_pixels(self):
        shape=(20,20)
        roi=SlantedROI([2,2,10,10],np.full(20,2),np.full(20,4),shape)
        depth=np.full(shape,450,np.uint16)
        depth[roi.mask()]=300
        median,count,_=calculate_depth_ref_from_roi(depth,.001,roi)
        self.assertAlmostEqual(median,.3,places=5)
        self.assertEqual(count,16)

    def test_v2_uses_two_independent_contours_with_spine_overlap(self):
        shape=(200,240)
        left=np.zeros(shape,np.uint8)
        right=np.zeros(shape,np.uint8)
        cv2.fillConvexPoly(left,np.array([[25,10],[75,10],[75,190],[40,190]]),1)
        cv2.fillConvexPoly(right,np.array([[160,10],[210,10],[195,190],[160,190]]),1)
        depth=np.zeros(shape,np.uint16)
        depth[left.astype(bool)]=420
        depth[right.astype(bool)]=420
        for y in range(shape[0]):
            for mask,side in ((left,'left'),(right,'right')):
                xs=np.flatnonzero(mask[y])
                if len(xs):
                    depth[y,xs[:10] if side=='left' else xs[-10:]]=350
        spines=np.zeros((1,*shape),bool)
        spines[0,10:190,70:80]=True
        spines[0,10:190,155:165]=True
        a,alog=estimate_front_edge_v2(left,depth,.001,spines,'left')
        b,blog=estimate_front_edge_v2(right,depth,.001,spines,'right')
        self.assertEqual(alog['selection_method'],'nearer_valid_depth')
        self.assertEqual(blog['selection_method'],'nearer_valid_depth')
        self.assertGreater(a['slope_dx_dy'],0)
        self.assertLess(b['slope_dx_dy'],0)

    def test_v2_shape_only_needs_full_straight_visible_edge(self):
        shape=(200,240)
        mask=np.zeros(shape,np.uint8)
        cv2.fillConvexPoly(mask,np.array([[30,10],[100,10],[125,190],[40,190]]),1)
        edge,log=estimate_front_edge_v2(mask,np.zeros(shape,np.uint16),.001,
                                         np.zeros((0,*shape),bool),'left')
        self.assertEqual(log['selection_method'],
                         'outer_contour_geometry_depth_unavailable_or_ambiguous')
        self.assertEqual(edge['contour_side'],'left')
        mask[:,:]=0
        mask[15:180,0:100]=1
        edge,log=estimate_front_edge_v2(mask,np.zeros(shape,np.uint16),.001,
                                         np.zeros((0,*shape),bool),'left')
        self.assertIsNone(edge)
        self.assertEqual(log['reason'],'front_edge_not_distinguishable')

    def test_v2_roi_uses_independent_slopes_and_original_anchors(self):
        shape=(120,160)
        details={'left_book_end_boundary':{'selected_point':[20,40]},
                 'right_book_end_boundary':{'selected_point':[100,40]}}
        def estimate(mask, depth, scale, spines, side):
            slope=.1 if side=='left' else -.1
            candidate={'status':'selected_front_edge','slope_dx_dy':slope}
            return candidate,{'status':'selected','reason':None,
                              'candidates':[candidate]}
        with patch('storage.front_edge_roi.estimate_front_edge_v2',side_effect=estimate):
            roi,log=build_slanted_roi([20,20,100,100],details,
                ({'index':0},{'index':1},np.zeros((2,*shape),bool)),
                np.zeros((0,*shape),bool),np.zeros(shape,np.uint16),.001,
                mode='front_edge_parallel_v2')
        self.assertEqual(row_interval(roi,20),(18,102))
        self.assertEqual(row_interval(roi,99),(26,95))
        self.assertEqual(log['roi_boundary_mode'],'front_edge_parallel_v2')


if __name__=='__main__':
    unittest.main()
