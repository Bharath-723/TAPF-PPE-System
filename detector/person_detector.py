import cv2
import time
from ultralytics import YOLO

class PersonDetector:
    def __init__(self, model_path="yolov8n.pt", camera_index=0, confidence_threshold=0.5):
        """
        Initialize the PersonDetector class.
        :param model_path: Path to the YOLOv8 model.
        :param camera_index: Index of the webcam.
        :param confidence_threshold: Minimum confidence for detections.
        """
        self.model_path = model_path
        self.camera_index = camera_index
        self.confidence_threshold = confidence_threshold
        self.model = self.load_model()

    def load_model(self):
        """
        Load the YOLOv8 model.
        :return: YOLO model instance.
        """
        print("Loading YOLOv8 model...")
        return YOLO(self.model_path)

    def process_frame(self, frame):
        """
        Process a single frame for person detection.
        :param frame: Input frame from the webcam.
        :return: Processed frame, person count.
        """
        results = self.model(frame)[0]
        boxes = results.boxes
        person_count = 0

        for box in boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])

            # Only detect "person" class (class ID 0 in COCO dataset)
            if cls_id == 0 and conf > self.confidence_threshold:
                person_count += 1
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, f"Person {conf:.2f}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        return frame, person_count

    def run(self):
        """
        Run the person detection system.
        """
        cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            print("Error: Camera not accessible.")
            return

        print("Camera initialized. Starting person detection...")
        start_time = time.time()
        frame_count = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Failed to grab frame.")
                break

            frame = cv2.resize(frame, (640, 480))  # Resize for faster processing
            processed_frame, person_count = self.process_frame(frame)

            # Calculate FPS
            frame_count += 1
            elapsed_time = time.time() - start_time
            fps = frame_count / elapsed_time

            # Display person count and FPS
            cv2.putText(processed_frame, f"Person Count: {person_count}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(processed_frame, f"FPS: {fps:.2f}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            cv2.imshow("Person Detection", processed_frame)

            # Exit on 'q' key press
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()

# Example usage:
if __name__ == "__main__":
    detector = PersonDetector()
    detector.run()