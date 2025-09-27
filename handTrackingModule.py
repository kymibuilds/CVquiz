import cv2
import mediapipe as mp

class HandDetector:
    def __init__(self, static_image_mode=False, max_num_hands=1, detection_confidence=0.4, tracking_confidence=0.4):
        self.mpHands = mp.solutions.hands
        self.hands = self.mpHands.Hands(
            static_image_mode=static_image_mode,
            max_num_hands=max_num_hands,
            min_detection_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence
        )
        self.results = None
        self.finger_connections = self.mpHands.HAND_CONNECTIONS

    def findHands(self, img, draw=True):    
        imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self.results = self.hands.process(imgRGB)

        if self.results.multi_hand_landmarks and draw:
            for handLms in self.results.multi_hand_landmarks:
                self.draw_minimal_hand(img, handLms)
        return img

    def draw_minimal_hand(self, img, handLms):
        h, w, c = img.shape
        # Only highlight Thumb tip (id=4) and Index tip (id=8)
        highlight_ids = [4, 8]

        for id, lm in enumerate(handLms.landmark):
            if id in highlight_ids:
                cx, cy = int(lm.x * w), int(lm.y * h)
                # Small inner circle
                cv2.circle(img, (cx, cy), 6, (0, 255, 200), -1)
                # Thin glowing ring
                cv2.circle(img, (cx, cy), 10, (255, 255, 255), 2)

        # Draw just the connection line between thumb & index
        x1, y1 = int(handLms.landmark[4].x * w), int(handLms.landmark[4].y * h)
        x2, y2 = int(handLms.landmark[8].x * w), int(handLms.landmark[8].y * h)
        cv2.line(img, (x1, y1), (x2, y2), (255, 200, 100), 2)

    def findPosition(self, img, handNo=0, draw=True):
        lmList = []
        if self.results and self.results.multi_hand_landmarks:
            myHand = self.results.multi_hand_landmarks[handNo]
            h, w, c = img.shape
            for id, lm in enumerate(myHand.landmark):
                cx, cy = int(lm.x * w), int(lm.y * h)
                lmList.append((id, cx, cy))
        return lmList
