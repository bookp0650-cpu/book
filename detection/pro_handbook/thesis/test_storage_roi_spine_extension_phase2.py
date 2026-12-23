import unittest
from types import SimpleNamespace
from detection.pro_handbook.thesis.evaluate_storage_roi_spine_extension_phase2 import choose_views, regression_roi


def candidate(view, usable, width):
    return SimpleNamespace(label=view, usable=usable, capture_index=int(view[-1]),
        physical_bottleneck_mm=width, selected_space_height_px=400,
        valid_physical_row_count=400, failure_reason='test unusable')


class Phase2SelectionTest(unittest.TestCase):
    def test_unnecessary_saved_view3_never_competes(self):
        cs={'view1':candidate('view1',True,20),'view2':candidate('view2',True,30),
            'view3':candidate('view3',True,100)}
        selected,required,_=choose_views(cs)
        self.assertFalse(required)
        self.assertEqual(selected.label,'view2')

    def test_only_usable_required_view3_can_be_selected(self):
        cs={'view1':candidate('view1',False,0),'view2':candidate('view2',False,0),
            'view3':candidate('view3',True,20)}
        selected,required,_=choose_views(cs)
        self.assertTrue(required)
        self.assertEqual(selected.label,'view3')
        cs['view3'].usable=False
        selected,required,_=choose_views(cs)
        self.assertTrue(required)
        self.assertIsNone(selected)

    def test_missing_required_view3_does_not_infer_success(self):
        selected,required,_=choose_views({'view1':candidate('view1',False,0),
                                         'view2':candidate('view2',False,0)})
        self.assertTrue(required)
        self.assertIsNone(selected)


if __name__=='__main__':
    unittest.main()
