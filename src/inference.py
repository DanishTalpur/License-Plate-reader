import cv2
from ultralytics import YOLO
import easyocr
import numpy as np
from typing import List, Tuple, Optional


class PlateDetector:
	def __init__(self, weights_path: str, use_gpu_for_ocr: bool = False):
		self.model = YOLO(weights_path)
		self.reader = easyocr.Reader(['en'], gpu=use_gpu_for_ocr)

	def detect_plates(self, image_bgr: np.ndarray, conf: float = 0.35) -> List[Tuple[int, int, int, int]]:
		results = self.model.predict(source=image_bgr, imgsz=640, conf=conf, verbose=False)
		boxes: List[Tuple[int, int, int, int]] = []
		if len(results):
			r = results[0]
			if hasattr(r, 'boxes') and r.boxes is not None:
				for i in range(len(r.boxes)):
					xyxy = r.boxes[i].xyxy.tolist()[0]
					boxes.append((int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3])))
		return boxes

	def read_plate_text(self, crop_bgr: np.ndarray) -> Optional[Tuple[str, float]]:
		try:
			ocr_res = self.reader.readtext(crop_bgr, detail=1)
		except Exception:
			ocr_res = []
		best_text: Optional[str] = None
		best_conf: float = 0.0
		for _, text, conf in ocr_res:
			if conf > best_conf:
				best_conf = float(conf)
				best_text = text.strip()
		if best_text:
			return best_text, best_conf
		return None


def annotate(image_bgr: np.ndarray, boxes: List[Tuple[int, int, int, int]], labels: List[str]) -> np.ndarray:
	annotated = image_bgr.copy()
	for (x1, y1, x2, y2), label in zip(boxes, labels):
		color = (0, 255, 0)
		cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
		(tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
		cv2.rectangle(annotated, (x1, y1 - th - 8), (x1 + tw + 6, y1), color, -1)
		cv2.putText(annotated, label, (x1 + 3, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)
	return annotated
