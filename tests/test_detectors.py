import unittest
import cv2
import numpy as np

from textocr.detector import (detect_text_connected_components,
                              detect_text_mser_grouped,
                              group_character_boxes)


class GroupingTests(unittest.TestCase):
    def test_fixed_line_grouping_does_not_chain_distant_rows(self):
        boxes=[(10,10,8,18),(23,10,8,18),(36,10,8,18),
               (10,80,8,18),(23,80,8,18),(36,80,8,18)]
        result=group_character_boxes(boxes,(120,100))
        self.assertEqual(len(result),2)
        self.assertTrue(all(d.bbox[3]<30 for d in result))

    def test_lightweight_detectors_return_valid_boxes_on_synthetic_text(self):
        image=np.full((500,1600,3),(35,52,68),np.uint8)
        cv2.putText(image,"OPEN 24 HOURS",(60,300),cv2.FONT_HERSHEY_SIMPLEX,1.0,(255,255,255),3,cv2.LINE_AA)
        for detector in (detect_text_mser_grouped,detect_text_connected_components):
            with self.subTest(detector=detector.__name__):
                boxes=detector(image)
                self.assertTrue(boxes)
                for detection in boxes:
                    x,y,w,h=detection.bbox
                    self.assertGreater(w,0); self.assertGreater(h,0)
                    self.assertGreaterEqual(x,0); self.assertGreaterEqual(y,0)
                    self.assertLessEqual(x+w,image.shape[1]); self.assertLessEqual(y+h,image.shape[0])
                    self.assertLess(h,image.shape[0]*.25)


if __name__ == "__main__": unittest.main()
