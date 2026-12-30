import unittest
from unittest.mock import patch
import numpy as np
import offline_100test_storage_space_sam3 as recognition
from detection.pro_handbook.thesis import storage_roi_boundary_fallback as f


class BoundaryFallbackTest(unittest.TestCase):
    def exercise(self, lx, rx, left=True, right=True, width=641):
        details={}
        for side,x,present in (('left',lx,left),('right',rx,right)):
            if present:
                details[side+'_book_end_boundary']={
                    'status':'DETERMINED' if x is not None else 'UNDETERMINED',
                    'selected_x':x,'reason':'test_failure' if x is None else 'test_success'}
            else:
                details[side+'_image_boundary']={'selected_x':0 if side=='left' else width}
        def vertical(sp, x1, x2, shape, d):
            return [x1,17,x2,311],None,d
        with patch.object(f.original,'create_roi',return_value=(None,'UNDETERMINED:bookend_vertex',details)),patch.object(f.original,'_vertical_roi',side_effect=vertical) as v:
            result=f.create_roi(np.zeros((1,400,width),bool),None,{'index':0} if left else None,
                                {'index':1} if right else None,(400,width))
        return result,v

    def test_left_failed_right_retained(self):
        (roi,error,d),_=self.exercise(None,500)
        self.assertEqual(roi,[0,17,500,311]);self.assertIsNone(error)
        self.assertEqual(d['fallback_failed_vertex_sides'],['left'])
        self.assertEqual(d['right_book_end_boundary']['selected_x'],500)

    def test_right_failed_left_retained_actual_width_half_open(self):
        (roi,_,_),_=self.exercise(130,None,width=853)
        self.assertEqual(roi,[130,17,853,311])

    def test_both_failed_review_flag(self):
        (roi,_,d),_=self.exercise(None,None)
        self.assertEqual(roi,[0,17,641,311])
        self.assertEqual(d['fallback_status'],'BOTH_SIDES_FALLBACK')
        self.assertTrue(d['requires_manual_review'])

    def test_one_missing_other_failed_both_edges(self):
        (roi,_,d),_=self.exercise(None,None,left=False)
        self.assertEqual(roi,[0,17,641,311])
        self.assertEqual(d['fallback_failed_vertex_sides'],['right'])
        self.assertEqual(d['fallback_status'],'BOTH_SIDES_FALLBACK')

    def test_normal_success_and_other_failures_are_unchanged(self):
        for value in (([110,17,500,311],None,{'normal':'unchanged'}),
                      (None,'UNDETERMINED:no_bookend',{}),
                      (None,'UNDETERMINED:reversed_roi',{}),
                      (None,'no_book_spine_masks_sufficiently_overlap_horizontal_roi',{})):
            with patch.object(f.original,'create_roi',return_value=value),patch.object(f.original,'_vertical_roi') as v:
                result=f.create_roi(None,None,None,None,(400,641))
                self.assertEqual(result,value);v.assert_not_called()

    def test_exception_is_not_hidden_and_context_is_restored(self):
        before=recognition.create_roi
        with self.assertRaises(RuntimeError):
            with f.validation_roi_mode():
                raise RuntimeError('test')
        self.assertIs(recognition.create_roi,before)


if __name__=='__main__':
    unittest.main()
