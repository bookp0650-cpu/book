import unittest
import numpy as np
from storage import analysis
from detection.pro_handbook.thesis.evaluate_upper_reach_threshold_sweep import threshold_only


class ThresholdSweepTest(unittest.TestCase):
    def metadata(self):
        mask=np.zeros((600,20),bool)
        mask[20:441,5:15]=True
        return {'selected_space_mask':mask,'held_book_detection':[
            {'bbox_xyxy':[0,40,3,501],'is_held_book':False},
            {'bbox_xyxy':[3,40,5,501],'is_held_book':False}]}

    def test_zero_exactly_reproduces_original(self):
        m=self.metadata()
        old=analysis.evaluate_storage_space_upper_reach(m)
        with threshold_only(0):
            new=analysis.evaluate_storage_space_upper_reach(m)
        self.assertEqual(old,{k:new[k] for k in old})

    def test_only_required_threshold_changes_not_measurement(self):
        m=self.metadata()
        old=analysis.evaluate_storage_space_upper_reach(m)
        self.assertFalse(old['storage_space_upper_reach_valid'])
        with threshold_only(20):
            new=analysis.evaluate_storage_space_upper_reach(m)
        self.assertTrue(new['storage_space_upper_reach_valid'])
        self.assertAlmostEqual(new['storage_space_upper_reach_required_y_px'],old['storage_space_upper_reach_required_y_px']-20)
        for key in ('reference_height_px','reference_top_y_px','selected_y_max_px','non_hold_count'):
            self.assertEqual(old['storage_space_upper_reach_'+key],new['storage_space_upper_reach_'+key])

    def test_no_reference_never_becomes_valid(self):
        m=self.metadata();m['held_book_detection']=[]
        with threshold_only(40):
            self.assertFalse(analysis.evaluate_storage_space_upper_reach(m)['storage_space_upper_reach_valid'])

    def test_restore_on_exception(self):
        original=analysis.evaluate_storage_space_upper_reach
        nominal=analysis.STORAGE_SPACE_UPPER_REACH_RATIO
        with self.assertRaises(ValueError):
            with threshold_only(10):
                analysis.evaluate_storage_space_upper_reach(self.metadata())
                raise ValueError('intentional')
        self.assertIs(analysis.evaluate_storage_space_upper_reach,original)
        self.assertEqual(analysis.STORAGE_SPACE_UPPER_REACH_RATIO,nominal)


if __name__=='__main__':
    unittest.main()
