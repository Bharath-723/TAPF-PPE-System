# detector/multi_person_monitor.py

import cv2
import time
from ultralytics import YOLO


class MultiPersonMonitor:

    def __init__(
        self,
        camera_index=0,
        confidence_threshold=0.5,
        frame_width=640,
        frame_height=480
    ):

        self.camera_index = camera_index
        self.confidence_threshold = confidence_threshold
        self.frame_width = frame_width
        self.frame_height = frame_height

        print("Loading YOLOv8 model...")
        self.model = YOLO("yolov8n.pt")

        self.cap = cv2.VideoCapture(self.camera_index)

        if not self.cap.isOpened():
            raise Exception("Error: Could not open camera.")

        print("Camera initialized successfully.")

    def detect_persons(self, frame):

        results = self.model(frame, verbose=False)

        person_boxes = []

        for result in results:

            boxes = result.boxes

            for box in boxes:

                cls_id = int(box.cls[0])
                confidence = float(box.conf[0])

                class_name = self.model.names[cls_id]

                if class_name == "person" and confidence > self.confidence_threshold:

                    x1, y1, x2, y2 = map(int, box.xyxy[0])

                    person_boxes.append({
                        "box": (x1, y1, x2, y2),
                        "confidence": confidence
                    })

        return person_boxes

    def draw_boxes(self, frame, person_boxes):

        for person in person_boxes:

            x1, y1, x2, y2 = person["box"]
            confidence = person["confidence"]

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            label = f"Person {confidence:.2f}"

            cv2.putText(
                frame,
                label,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

    def draw_status(self, frame, person_count):

        if person_count == 1:

            status = "SINGLE PERSON DETECTED"
            sub_status = "READY FOR PPE SCAN"

            color = (0, 255, 0)

        elif person_count > 1:

            status = "MULTIPLE PERSONS DETECTED"
            sub_status = "ACCESS DENIED"

            color = (0, 0, 255)

        else:

            status = "NO PERSON DETECTED"
            sub_status = "WAITING..."

            color = (0, 255, 255)

        cv2.putText(
            frame,
            status,
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            color,
            3
        )

        cv2.putText(
            frame,
            sub_status,
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2
        )

        cv2.putText(
            frame,
            f"Person Count: {person_count}",
            (20, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )

    def calculate_fps(self, start_time):

        end_time = time.time()

        fps = 1 / (end_time - start_time)

        return int(fps)

    def run(self):

        while True:

            start_time = time.time()

            ret, frame = self.cap.read()

            if not ret:
                print("Failed to capture frame.")
                break

            frame = cv2.resize(
                frame,
                (self.frame_width, self.frame_height)
            )

            person_boxes = self.detect_persons(frame)

            person_count = len(person_boxes)

            self.draw_boxes(frame, person_boxes)

            self.draw_status(frame, person_count)

            fps = self.calculate_fps(start_time)

            cv2.putText(
                frame,
                f"FPS: {fps}",
                (20, 160),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 0),
                2
            )

            cv2.imshow(
                "Multi-Person Prevention System",
                frame
            )

            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'):
                break

        self.cap.release()

        cv2.destroyAllWindows()


if __name__ == "__main__":

    monitor = MultiPersonMonitor()

    monitor.run()