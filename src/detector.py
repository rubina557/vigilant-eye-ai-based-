import os
import cv2
import mediapipe as mp
import numpy as np
import time
import pandas as pd
from collections import deque
from datetime import datetime

from utils import eye_aspect_ratio, mouth_aspect_ratio
from metrics import fatigue_score

class DrowsinessDetector:
    def __init__(self, smoothing_window=20):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        # Mediapipe indexes for eyes and mouth
        self.left_eye_idx = [33, 160, 158, 133, 153, 144]
        self.right_eye_idx = [362, 385, 387, 263, 373, 380]
        self.mouth_idx = [78, 308, 14, 13, 82, 312]

        self.log_file = "logs/fatigue_log.csv"
        os.makedirs(os.path.dirname(self.log_file), exist_ok=True)

        self.smoothing_window = smoothing_window
        self._fatigue_buffer = deque(maxlen=self.smoothing_window)

    def reset(self):
        self._fatigue_buffer.clear()

    def get_landmarks(self, frame):
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self.mesh.process(rgb)
        if not result.multi_face_landmarks:
            return None
        lm = result.multi_face_landmarks[0].landmark
        pts = np.array([[p.x * w, p.y * h] for p in lm], dtype=np.float32)
        return pts

    def head_pose_estimation(self, pts):
        """
        Simple and robust head pose estimation using facial landmarks
        Returns: tuple (head_down, looking_away, head_tilted)
        """
        if pts is None or len(pts) < 300:
            return False, False, False

        try:
            # Use key facial landmarks for head pose estimation
            nose_tip = pts[1]        # Nose tip
            chin = pts[152]          # Chin
            left_eye = pts[33]       # Left eye corner
            right_eye = pts[263]     # Right eye corner
            forehead = pts[10]       # Forehead
            left_mouth = pts[61]     # Left mouth corner
            right_mouth = pts[291]   # Right mouth corner

            # Calculate vertical ratio (head down/up)
            vertical_ratio = (chin[1] - nose_tip[1]) / (nose_tip[1] - forehead[1])
            
            # Calculate horizontal ratio (looking left/right)
            left_dist = np.linalg.norm(nose_tip - left_eye)
            right_dist = np.linalg.norm(nose_tip - right_eye)
            horizontal_ratio = left_dist / right_dist if right_dist > 0 else 1.0
            
            # Calculate tilt using mouth corners
            mouth_tilt = abs(left_mouth[1] - right_mouth[1])
            mouth_width = np.linalg.norm(left_mouth - right_mouth)
            tilt_ratio = mouth_tilt / mouth_width if mouth_width > 0 else 0.0

            # Medical thresholds for drowsiness detection
            HEAD_DOWN_THRESHOLD = 1.8    # Vertical ratio threshold
            LOOK_AWAY_THRESHOLD = 1.5    # Horizontal ratio threshold  
            HEAD_TILT_THRESHOLD = 0.15   # Tilt ratio threshold
            
            head_down = vertical_ratio > HEAD_DOWN_THRESHOLD
            looking_away = horizontal_ratio > LOOK_AWAY_THRESHOLD or horizontal_ratio < (1/LOOK_AWAY_THRESHOLD)
            head_tilted = tilt_ratio > HEAD_TILT_THRESHOLD

            return head_down, looking_away, head_tilted

        except Exception as e:
            print(f"Head pose estimation error: {e}")
            return False, False, False

    def log_data(self, ear, mar, fatigue):
        df = pd.DataFrame([[datetime.now().timestamp(), ear, mar, fatigue]], 
                         columns=["timestamp", "ear", "mar", "fatigue"])
        df.to_csv(self.log_file, mode="a", header=not os.path.exists(self.log_file), index=False)

    def compute_ear(self, left_eye, right_eye):
        try:
            ear_left = eye_aspect_ratio(left_eye)
            ear_right = eye_aspect_ratio(right_eye)
            ear = (ear_left + ear_right) / 2.0
            ear = float(np.clip(ear, 0.05, 0.40))
            return ear
        except Exception:
            return 0.3

    def compute_mar(self, mouth):
        try:
            mar = mouth_aspect_ratio(mouth)
            mar = float(np.clip(mar, 0.0, 2.0))
            return mar
        except Exception:
            return 0.3

    def compute_fatigue(self, ear, mar, head_down, looking_away, head_tilted):
        base = fatigue_score(ear, mar, head_down, looking_away, head_tilted)
        self._fatigue_buffer.append(base)
        smoothed = float(np.mean(self._fatigue_buffer)) if len(self._fatigue_buffer) > 0 else base
        smoothed = float(np.clip(smoothed, 0.0, 100.0))
        try:
            if len(self._fatigue_buffer) % max(1, int(self.smoothing_window / 2)) == 0:
                self.log_data(ear, mar, smoothed)
        except Exception:
            pass
        return smoothed