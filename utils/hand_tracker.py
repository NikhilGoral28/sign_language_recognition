import cv2
import mediapipe as mp

class HandTracker:
    def __init__(self, max_num_hands=1, detection_confidence=0.7):
        self.max_num_hands = max_num_hands
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(max_num_hands=self.max_num_hands,
                                         min_detection_confidence=detection_confidence)
        self.mp_draw = mp.solutions.drawing_utils

    def get_hand_roi(self, frame):
        """
        Detects hand and returns cropped region of interest (ROI) for prediction.
        Returns (cropped_image, (x1, y1, x2, y2)) or (None, None)
        """
        h, w, _ = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb_frame)

        if results.multi_hand_landmarks:
            for handLms in results.multi_hand_landmarks:
                x_coords = [lm.x for lm in handLms.landmark]
                y_coords = [lm.y for lm in handLms.landmark]
                x1, x2 = int(min(x_coords) * w), int(max(x_coords) * w)
                y1, y2 = int(min(y_coords) * h), int(max(y_coords) * h)

                # Add margin to ROI
                margin = 20
                x1 = max(x1 - margin, 0)
                y1 = max(y1 - margin, 0)
                x2 = min(x2 + margin, w)
                y2 = min(y2 + margin, h)

                roi = frame[y1:y2, x1:x2]
                return roi, (x1, y1, x2, y2)
        return None, None
