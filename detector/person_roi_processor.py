# detector/person_roi_processor.py

import cv2
import pyttsx3
from ultralytics import YOLO
from door.door_controller import DoorController


class PersonROIProcessor:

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
            raise Exception("Error: Could not access camera.")

        print("Camera initialized successfully.")

        # -----------------------------------
        # AUDIO SYSTEM
        # -----------------------------------

        self.engine = pyttsx3.init()

        # Current spoken state
        self.current_decision_message = ""

        # -----------------------------------
        # DOOR CONTROLLER
        # -----------------------------------

        self.door_controller = DoorController()

    # -----------------------------------
    # PERSON DETECTION
    # -----------------------------------
    def detect_persons(self, frame):

        results = self.model(frame, verbose=False)

        person_boxes = []

        for result in results:

            for box in result.boxes:

                cls_id = int(box.cls[0])

                confidence = float(box.conf[0])

                class_name = self.model.names[cls_id]

                if (
                    class_name == "person"
                    and confidence > self.confidence_threshold
                ):

                    x1, y1, x2, y2 = map(
                        int,
                        box.xyxy[0]
                    )

                    person_boxes.append({
                        "box": (x1, y1, x2, y2),
                        "confidence": confidence
                    })

        return person_boxes

    # -----------------------------------
    # ROI EXTRACTION
    # -----------------------------------
    def extract_person_roi(
        self,
        frame,
        x1,
        y1,
        x2,
        y2
    ):

        return frame[y1:y2, x1:x2]

    # -----------------------------------
    # BODY REGION SPLITTING
    # -----------------------------------
    def split_regions(self, person_roi):

        height = person_roi.shape[0]

        # Head region
        upper_region = person_roi[
          0:int(height * 0.22),
          int(person_roi.shape[1] * 0.20):
          int(person_roi.shape[1] * 0.80)
        ]

        # Shoe region
        lower_region = person_roi[
            int(height * 0.78):height,
            :
        ]

        return upper_region, lower_region

    # -----------------------------------
    # HEAD CAP DETECTION
    # -----------------------------------
    def detect_head_cap(self, upper_region):

        hsv = cv2.cvtColor(
            upper_region,
            cv2.COLOR_BGR2HSV
        )

        lower_white = (0, 0, 160)
        upper_white = (180, 80, 255)

        mask = cv2.inRange(
            hsv,
            lower_white,
            upper_white
        )

        white_pixels = cv2.countNonZero(mask)

        total_pixels = (
            upper_region.shape[0]
            * upper_region.shape[1]
        )

        if total_pixels == 0:
            return False

        white_ratio = white_pixels / total_pixels

        if white_ratio > 0.30:
            return True

        return False

    # -----------------------------------
    # SHOE DETECTION
    # -----------------------------------
    def detect_shoes(self, lower_region):

        hsv = cv2.cvtColor(
            lower_region,
            cv2.COLOR_BGR2HSV
        )

        lower_dark = (0, 0, 0)
        upper_dark = (180, 255, 80)

        mask = cv2.inRange(
            hsv,
            lower_dark,
            upper_dark
        )

        dark_pixels = cv2.countNonZero(mask)

        total_pixels = (
            lower_region.shape[0]
            * lower_region.shape[1]
        )

        if total_pixels == 0:
            return False

        dark_ratio = dark_pixels / total_pixels

        if dark_ratio > 0.35:
            return True

        return False

    # -----------------------------------
    # CENTRAL ACCESS DECISION ENGINE
    # -----------------------------------
    def evaluate_access(
        self,
        person_count,
        head_cap_detected,
        shoes_detected
    ):

        if person_count == 0:

            return {
                "status": "WAITING",
                "message": "NO PERSON DETECTED",
                "color": (0, 255, 255),
                "access": False
            }

        if person_count > 1:

            return {
                "status": "ACCESS DENIED",
                "message": "MULTIPLE PERSONS DETECTED",
                "color": (0, 0, 255),
                "access": False
            }

        if not head_cap_detected:

            return {
                "status": "ACCESS DENIED",
                "message": "HEAD CAP REQUIRED",
                "color": (0, 0, 255),
                "access": False
            }

        if not shoes_detected:

            return {
                "status": "ACCESS DENIED",
                "message": "SAFETY SHOES REQUIRED",
                "color": (0, 0, 255),
                "access": False
            }

        return {
            "status": "ACCESS GRANTED",
            "message": "PPE COMPLIANT",
            "color": (0, 255, 0),
            "access": True
        }

    # -----------------------------------
    # SMART AUDIO ALERT SYSTEM
    # -----------------------------------
    def speak_alert(self, message):

        voice_map = {

            "NO PERSON DETECTED":
                "Waiting for employee",

            "MULTIPLE PERSONS DETECTED":
                "Please stand one by one",

            "HEAD CAP REQUIRED":
                "Please wear head cap",

            "SAFETY SHOES REQUIRED":
                "Please wear safety shoes",

            "PPE COMPLIANT":
                "Access granted",

            "ACCESS GRANTED":
                "Access granted"
        }

        voice_message = voice_map.get(
            message,
            message
        )

        # Speak ONLY on state change
        if message != self.current_decision_message:

            self.current_decision_message = message

            print(f"VOICE ALERT: {voice_message}")

            # Speak exactly 2 times
            for _ in range(2):

                self.engine.say(voice_message)

            self.engine.runAndWait()

    # -----------------------------------
    # DRAW PERSON BOX
    # -----------------------------------
    def draw_person_box(
        self,
        frame,
        x1,
        y1,
        x2,
        y2,
        confidence
    ):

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
            (x1, y1 - 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

    # -----------------------------------
    # DRAW STATUS
    # -----------------------------------
    def draw_status(
        self,
        frame,
        x1,
        y1,
        head_cap_detected,
        shoes_detected,
        decision
    ):

        color = decision["color"]

        head_status = (
            "HEAD CAP: YES"
            if head_cap_detected
            else "HEAD CAP: NO"
        )

        shoe_status = (
            "SAFETY SHOES: YES"
            if shoes_detected
            else "SAFETY SHOES: NO"
        )

        cv2.putText(
            frame,
            head_status,
            (x1, y1 - 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2
        )

        cv2.putText(
            frame,
            shoe_status,
            (x1, y1 - 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2
        )

        cv2.putText(
            frame,
            decision["status"],
            (x1, y1 - 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2
        )

        cv2.putText(
            frame,
            decision["message"],
            (x1, y1 - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2
        )

    # -----------------------------------
    # MAIN LOOP
    # -----------------------------------
    def run(self):

        while True:

            ret, frame = self.cap.read()

            if not ret:
                print("Failed to capture frame.")
                break

            frame = cv2.resize(
                frame,
                (
                    self.frame_width,
                    self.frame_height
                )
            )

            # Detect persons
            person_boxes = self.detect_persons(frame)

            person_count = len(person_boxes)

            # Display person count
            cv2.putText(
                frame,
                f"Persons Detected: {person_count}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 255),
                2
            )

            # Waiting state
            if person_count == 0:

                cv2.putText(
                    frame,
                    "WAITING FOR PERSON...",
                    (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 255),
                    2
                )

            # Process each person
            for person in person_boxes:

                x1, y1, x2, y2 = person["box"]

                confidence = person["confidence"]

                # Draw box
                self.draw_person_box(
                    frame,
                    x1,
                    y1,
                    x2,
                    y2,
                    confidence
                )

                # Extract ROI
                person_roi = self.extract_person_roi(
                    frame,
                    x1,
                    y1,
                    x2,
                    y2
                )

                if person_roi.size == 0:
                    continue

                # Split regions
                upper_region, lower_region = self.split_regions(
                    person_roi
                )

                # PPE detection
                head_cap_detected = self.detect_head_cap(
                    upper_region
                )

                shoes_detected = self.detect_shoes(
                    lower_region
                )

                # Decision engine
                decision = self.evaluate_access(
                    person_count,
                    head_cap_detected,
                    shoes_detected
                )

                # Voice alerts
                self.speak_alert(
                    decision["message"]
                )

                # Door control
                self.door_controller.process_access(
                    decision["access"]
                )

                # Draw status
                self.draw_status(
                    frame,
                    x1,
                    y1,
                    head_cap_detected,
                    shoes_detected,
                    decision
                )

            # Auto close door
            self.door_controller.auto_close_check()

            # Door status
            door_status = self.door_controller.get_status()

            cv2.putText(
                frame,
                f"DOOR: {door_status}",
                (20, 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 255, 0),
                2
            )

            cv2.imshow(
                "AI PPE Compliance System",
                frame
            )

            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'):
                break

        self.cap.release()

        cv2.destroyAllWindows()


if __name__ == "__main__":

    processor = PersonROIProcessor()

    processor.run()