import unittest
from unittest.mock import patch
import numpy as np
from detection.pro_handbook.thesis.storage_space_top_completion import complete_component,validation_occlusion_width
from detection.pro_handbook.thesis import storage_space_top_completion as t
import offline_100test_storage_space_sam3 as r


class CompletionTest(unittest.TestCase):
    def example(self):
        h,w=200,180
        left=np.zeros((h,w),bool);right=left.copy();seed=left.copy()
        for y in range(20,180):left[y,20:31]=True
        for y in range(70,180):
            x=110-int(.2*y);right[y,x:x+10]=True;seed[y,31:x]=True
        fit={'slope_dx_dy':-.2,'intercept_x':110}
        return seed,[10,20,160,180],left,right,[None,fit],left|right
    def test_sloped_connected_extension(self):
        args=self.example();out,info=complete_component(*args)
        self.assertEqual(np.flatnonzero(out.any(1))[0],20)
        self.assertEqual(info['removed_px'],0)
        self.assertFalse(np.any((out&~args[0])&args[-1]))
        self.assertGreater(np.flatnonzero(out[20])[-1],np.flatnonzero(out[60])[-1])
    def test_blocking_row_cannot_be_crossed(self):
        args=list(self.example());args[-1][50,:]=True
        out,info=complete_component(*args)
        self.assertGreater(np.flatnonzero(out.any(1))[0],50)
    def test_two_missing_boundaries_not_new_space(self):
        args=list(self.example());args[2][:70]=False
        out,info=complete_component(*args)
        self.assertTrue(np.array_equal(out,args[0]))
    def test_no_fit_no_guess(self):
        args=list(self.example());args[4]=[None,None]
        out,_=complete_component(*args)
        self.assertTrue(np.array_equal(out,args[0]))
    def test_no_removal_or_roi_escape(self):
        args=self.example();out,_=complete_component(*args)
        self.assertFalse(np.any(args[0]&~out))
        self.assertFalse(out[:20].any())
    def test_width_restores_on_exception(self):
        old=r.HELD_BOOK_LEFT_OCCLUSION_WIDTH_PX
        with self.assertRaises(RuntimeError):
            with validation_occlusion_width(5):raise RuntimeError('test')
        self.assertEqual(r.HELD_BOOK_LEFT_OCCLUSION_WIDTH_PX,old)
    def test_post_guard_only_removes_new_collision_and_island(self):
        seed=np.zeros((50,50),bool);seed[20:35,10:20]=True
        blocked=np.zeros_like(seed);blocked[19,10:20]=True
        original=seed.copy();original[19,10:20]=True;original[2:5,2:5]=True
        original_function=r.extract_space_candidates_by_obstacle_pairs
        with patch.object(t.geometry,'build_corrected_triangular_space_mask',return_value=(original,{'mask_correction_applied':True,'added_area_px':19})):
            with t.validation_completion({},np.asarray([blocked]),np.zeros((0,50,50),bool),set()):
                result,info=t.geometry.build_corrected_triangular_space_mask(seed)
        self.assertTrue(np.array_equal(result,seed))
        self.assertEqual(info['post_added_obstacle_pixels_removed'],10)
        self.assertEqual(info['post_disconnected_added_pixels_removed'],9)
        self.assertIs(r.extract_space_candidates_by_obstacle_pairs,original_function)


if __name__=='__main__':unittest.main()
