
import cv2
from ultralytics import YOLO
import numpy as np

class PPEDetector:
	def __init__(self, model_path="../models/yolov8_weights.pt", camera_index=0, conf_threshold=0.5):
		self.model = YOLO(model_path)
		self.camera_index = camera_index
		self.conf_threshold = conf_threshold
		self.class_map = {0: "person", 1: "head_cap", 2: "safety_shoes"}  # Update if your model uses different IDs

	def detect_from_webcam(self):
		cap = cv2.VideoCapture(self.camera_index)
		while True:
			ret, frame = cap.read()
			if not ret:
				break

			results = self.model(frame)[0]
			boxes = results.boxes
			annotated = frame.copy()

			for box in boxes:
				cls_id = int(box.cls[0])
				conf = float(box.conf[0])
				if conf < self.conf_threshold:
					continue
				label = self.class_map.get(cls_id, str(cls_id))
				x1, y1, x2, y2 = map(int, box.xyxy[0])
				color = (0, 255, 0) if label in ["person", "head_cap", "safety_shoes"] else (0, 0, 255)
				cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
				cv2.putText(annotated, f"{label} {conf:.2f}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

			cv2.imshow("PPE Detection", annotated)
			if cv2.waitKey(1) & 0xFF == ord('q'):
				break

		cap.release()
		cv2.destroyAllWindows()

# Example usage:
# if __name__ == "__main__":
#     detector = PPEDetector(model_path="../models/yolov8_weights.pt")
#     detector.detect_from_webcam()
