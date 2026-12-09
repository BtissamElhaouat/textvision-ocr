import unittest
import tempfile
from pathlib import Path
from textocr.evaluate import edit_distance, evaluate_pair, iou, load_gt, load_gt_details


class EvaluationTests(unittest.TestCase):
    def test_iou_identical(self):
        self.assertEqual(iou((0,0,10,10),(0,0,10,10)), 1.0)

    def test_edit_distance(self):
        self.assertEqual(edit_distance("kitten", "sitting"), 3)

    def test_missed_detection_is_counted_in_cer(self):
        result=evaluate_pair([((0,0,10,10),"abc")], [], .5)
        self.assertEqual(result["fn"], 1)
        self.assertEqual(result["cer"], 1.0)
        self.assertIsNone(result["cer_matched"])

    def test_one_to_one_matching(self):
        result=evaluate_pair([((0,0,10,10),"a")], [{"bbox":[0,0,10,10],"text":"a"},{"bbox":[0,0,10,10],"text":"a"}], .5)
        self.assertEqual((result["tp"], result["fp"]), (1,1))

    def test_false_positive_text_is_excluded_from_matched_cer(self):
        result=evaluate_pair([((0,0,10,10),"abc")],
            [{"bbox":[0,0,10,10],"text":"abc"},{"bbox":[30,30,10,10],"text":"hallucination"}],.5)
        self.assertEqual(result["fp"],1)
        self.assertEqual(result["cer"],0.0)
        self.assertEqual(result["cer_matched"],0.0)
        self.assertGreater(result["cer_with_fp"], 0.0)
        self.assertEqual(result["wer_with_fp"], 1.0)

    def test_unmatched_prediction_in_dont_care_region_is_ignored(self):
        result=evaluate_pair([((0,0,10,10),"abc")],
            [{"bbox":[0,0,10,10],"text":"abc"},{"bbox":[22,22,5,5],"text":"noise"}],.5,
            ignored_regions=[(20,20,10,10)])
        self.assertEqual((result["tp"],result["fp"],result["ignored_predictions"]),(1,0,1))

    def test_icdar_dont_care_region_is_skipped(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"gt_img_1.txt"
            path.write_text("0,0,10,0,10,10,0,10,HELLO\n20,20,30,20,30,30,20,30,###\n", encoding="utf-8")
            annotations, ignored=load_gt_details(path)
            compatibility_annotations=load_gt(path)
        self.assertEqual(len(annotations), 1)
        self.assertEqual(annotations[0][1], "HELLO")
        self.assertEqual(len(ignored), 1)
        self.assertEqual(len(compatibility_annotations), 1)


if __name__ == "__main__": unittest.main()
