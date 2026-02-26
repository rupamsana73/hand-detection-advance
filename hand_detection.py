import cv2
import time
import numpy as np
from collections import deque
from math import dist
import os

# Load face and eye detection cascades
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')

# Try to import mediapipe with compatibility handling
try:
    import mediapipe as mp
    mpHands = mp.solutions.hands
    mpDraw = mp.solutions.drawing_utils
except AttributeError:
    # Fallback for newer mediapipe versions
    print("Warning: Using fallback mediapipe import")
    from mediapipe.python.solutions import hands as mpHands
    from mediapipe.python.solutions import drawing_utils as mpDraw


class FaceDetector:
    """Detect faces and eyes"""
    def __init__(self):
        self.face_cascade = face_cascade
        self.eye_cascade = eye_cascade
        self.eye_closed_frames = 0
        self.eye_closed_threshold = 10  # Frames before alerting
        
    def detect_faces(self, frame):
        """Detect faces in frame"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, 1.3, 5)
        return faces, gray
    
    def detect_eyes(self, frame, faces, gray):
        """Detect eyes within faces"""
        eyes_info = {}
        for idx, (x, y, w, h) in enumerate(faces):
            roi_gray = gray[y:y+h, x:x+w]
            roi_color = frame[y:y+h, x:x+w]
            eyes = self.eye_cascade.detectMultiScale(roi_gray)
            
            eyes_info[idx] = {
                'face_coords': (x, y, w, h),
                'eyes': eyes,
                'roi_color': roi_color,
                'roi_gray': roi_gray
            }
        
        return eyes_info
    
    def check_eyes_open(self, eyes_info):
        """Check if eyes are open based on eye detection"""
        if not eyes_info:
            return False, 0
        
        total_eyes = 0
        for face_idx, info in eyes_info.items():
            total_eyes += len(info['eyes'])
        
        eyes_open = total_eyes >= 2  # At least 2 eyes detected (left and right)
        
        if not eyes_open:
            self.eye_closed_frames += 1
        else:
            self.eye_closed_frames = 0
        
        return eyes_open, self.eye_closed_frames
    
    def draw_face_detections(self, frame, faces, eyes_info, eyes_open, closed_frames):
        """Draw face and eye detections on frame"""
        for idx, (x, y, w, h) in enumerate(faces):
            color = (0, 255, 0) if eyes_open else (0, 0, 255)
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            
            if idx in eyes_info:
                eyes = eyes_info[idx]['eyes']
                x_face, y_face = x, y
                
                for (ex, ey, ew, eh) in eyes:
                    cv2.rectangle(frame, (x_face+ex, y_face+ey), 
                                (x_face+ex+ew, y_face+ey+eh), (255, 0, 0), 2)
        
        return frame


class HandDetector:
    def __init__(self, mode=False, maxHands=2, detectionCon=0.7, trackCon=0.7):
        self.mode = mode
        self.maxHands = maxHands
        self.detectionCon = detectionCon
        self.trackCon = trackCon

        self.hands = mpHands.Hands(
            static_image_mode=self.mode,
            max_num_hands=self.maxHands,
            min_detection_confidence=self.detectionCon,
            min_tracking_confidence=self.trackCon
        )

        self.mpDraw = mpDraw
        self.mpHands = mpHands
        self.hand_history = deque(maxlen=30)  # Track hand positions over time
        self.prev_positions = {}  # For speed calculation
        
        # Finger landmarks indices
        self.FINGER_TIPS = [4, 8, 12, 16, 20]
        self.FINGER_PIPS = [3, 6, 10, 14, 18]
        self.FINGER_NAMES = ["Thumb", "Index", "Middle", "Ring", "Pinky"]

    def findHands(self, frame, draw=True):
        imgRGB = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        self.results = self.hands.process(imgRGB)

        if self.results.multi_hand_landmarks:
            for handLms in self.results.multi_hand_landmarks:
                if draw:
                    self.mpDraw.draw_landmarks(
                        frame,
                        handLms,
                        self.mpHands.HAND_CONNECTIONS
                    )

        return frame

    def findPosition(self, frame, handNo=0):
        lmList = []
        if self.results.multi_hand_landmarks:
            if handNo < len(self.results.multi_hand_landmarks):
                myHand = self.results.multi_hand_landmarks[handNo]
                h, w, c = frame.shape

                for id, lm in enumerate(myHand.landmark):
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    lmList.append([id, cx, cy])

        return lmList

    def fingersUp(self, lmList):
        """Detect which fingers are up"""
        fingers = []
        
        if len(lmList) < 21:
            return fingers
        
        # Thumb
        if lmList[4][1] < lmList[3][1]:
            fingers.append(1)
        else:
            fingers.append(0)
        
        # Other four fingers
        for tip, pip in zip(self.FINGER_TIPS[1:], self.FINGER_PIPS[1:]):
            if lmList[tip][2] < lmList[pip][2]:
                fingers.append(1)
            else:
                fingers.append(0)
        
        return fingers

    def detectGesture(self, lmList, handedness="Right"):
        """Recognize hand gestures"""
        if len(lmList) < 21:
            return "Unknown"
        
        fingers = self.fingersUp(lmList)
        
        # Gesture detection logic
        if sum(fingers) == 5:
            return "Open Hand"
        elif sum(fingers) == 0:
            return "Fist"
        elif fingers == [0, 1, 1, 0, 0]:
            return "Peace Sign"
        elif fingers == [1, 1, 1, 1, 1]:
            return "All Fingers Up"
        elif fingers == [0, 1, 0, 0, 0]:
            return "Index Pointing"
        elif fingers == [0, 1, 1, 0, 0]:
            return "Peace/Victory"
        elif fingers == [1, 0, 0, 0, 0]:
            return "Thumbs Up" if lmList[4][2] < lmList[3][2] else "Thumbs Down"
        elif fingers == [0, 0, 0, 0, 1]:
            return "Pinky Up"
        else:
            finger_count = sum(fingers)
            return f"Showing {finger_count} Fingers"

    def calculateDistance(self, point1, point2):
        """Calculate distance between two points"""
        return dist((point1[0], point1[1]), (point2[0], point2[1]))

    def calculateHandSize(self, lmList):
        """Calculate approximate hand size"""
        if len(lmList) < 21:
            return 0
        
        # Distance from wrist to middle finger tip
        wrist = lmList[0]
        middle_tip = lmList[12]
        return self.calculateDistance(wrist, middle_tip)

    def calculateHandSpeed(self, lmList, handNo=0):
        """Calculate hand movement speed"""
        if len(lmList) < 21:
            return 0
        
        wrist = tuple(lmList[0][1:3])
        
        if handNo in self.prev_positions:
            speed = self.calculateDistance(wrist, self.prev_positions[handNo])
            self.prev_positions[handNo] = wrist
            return speed
        else:
            self.prev_positions[handNo] = wrist
            return 0


def main():
    cap = cv2.VideoCapture(0)
    detector = HandDetector(maxHands=2)

    prevTime = 0
    mode = 0  # 0: Normal, 1: Analytics, 2: Gesture

    print("\n" + "="*50)
    print("AI Hand Tracking PRO - Press Q to Exit")
    print("="*50)
    print("Press 'M' to switch modes (Normal/Analytics/Gesture)")
    print("="*50 + "\n")

    while True:
        success, img = cap.read()
        if not success:
            break

        h, w, c = img.shape
        img = cv2.flip(img, 1)

        # Detect hands
        img = detector.findHands(img)
        
        # Process all detected hands
        hand_count = 0
        if detector.results.multi_hand_landmarks:
            hand_count = len(detector.results.multi_hand_landmarks)
            
            for handNo in range(hand_count):
                lmList = detector.findPosition(img, handNo)
                
                if len(lmList) != 0:
                    # Get handedness
                    handedness = detector.results.multi_handedness[handNo].classification[0].label
                    
                    if mode == 0:  # Normal mode
                        # Highlight all fingertips
                        for tip_id in detector.FINGER_TIPS:
                            x, y = lmList[tip_id][1], lmList[tip_id][2]
                            cv2.circle(img, (x, y), 8, (255, 0, 255), cv2.FILLED)
                        
                        # Display hand info
                        wrist_x, wrist_y = lmList[0][1], lmList[0][2]
                        cv2.putText(img, f"{handedness} Hand", (wrist_x - 30, wrist_y - 20),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    
                    elif mode == 1:  # Analytics mode
                        hand_size = detector.calculateHandSize(lmList)
                        hand_speed = detector.calculateHandSpeed(lmList, handNo)
                        fingers_up = detector.fingersUp(lmList)
                        
                        # Display analytics
                        y_offset = 30 + (handNo * 100)
                        cv2.putText(img, f"{handedness} Hand Analytics:", (10, y_offset),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 100, 255), 2)
                        cv2.putText(img, f"Size: {hand_size:.0f}px", (10, y_offset + 30),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 100, 100), 1)
                        cv2.putText(img, f"Speed: {hand_speed:.1f}px/frame", (10, y_offset + 60),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 255, 100), 1)
                        cv2.putText(img, f"Fingers Up: {sum(fingers_up)}", (10, y_offset + 90),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 100, 255), 1)
                        
                        # Draw hand bounding box
                        xs = [lm[1] for lm in lmList]
                        ys = [lm[2] for lm in lmList]
                        x_min, x_max = min(xs), max(xs)
                        y_min, y_max = min(ys), max(ys)
                        cv2.rectangle(img, (x_min - 10, y_min - 10), (x_max + 10, y_max + 10),
                                    (0, 255, 0), 2)
                    
                    elif mode == 2:  # Gesture mode
                        gesture = detector.detectGesture(lmList, handedness)
                        
                        # Large gesture display
                        text_size = cv2.getTextSize(gesture, cv2.FONT_HERSHEY_SIMPLEX, 1.5, 3)
                        text_width = text_size[0][0]
                        text_height = text_size[0][1]
                        
                        box_x = (w - text_width) // 2
                        box_y = 60 + (handNo * 80)
                        
                        cv2.rectangle(img, (box_x - 10, box_y - 10),
                                    (box_x + text_width + 10, box_y + text_height + 10),
                                    (50, 200, 255), -1)
                        cv2.putText(img, f"{handedness}: {gesture}", (box_x, box_y + text_height),
                                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
                        
                        # Highlight index finger for pointing
                        if "Pointing" in gesture:
                            index_x, index_y = lmList[8][1], lmList[8][2]
                            cv2.circle(img, (index_x, index_y), 15, (0, 0, 255), 3)
                            cv2.circle(img, (index_x, index_y), 5, (0, 0, 255), cv2.FILLED)

        # FPS calculation
        currTime = time.time()
        fps = 1 / (currTime - prevTime) if (currTime - prevTime) > 0 else 0
        prevTime = currTime

        # Display mode and FPS
        mode_text = ["NORMAL", "ANALYTICS", "GESTURE"][mode]
        cv2.putText(img, f"Mode: {mode_text} | FPS: {int(fps)} | Hands: {hand_count}",
                    (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        
        # Instructions
        cv2.putText(img, "Press 'M' for mode | 'Q' to quit", (10, h - 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 100, 100), 1)

        cv2.imshow("AI Hand Tracking PRO", img)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('m'):
            mode = (mode + 1) % 3
            print(f"Switched to {['NORMAL', 'ANALYTICS', 'GESTURE'][mode]} mode")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()