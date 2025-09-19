import cv2
import numpy as np
import time

# Landmark indices
LM = {
    "mouth_left": 61, "mouth_right": 291,
    "left_brow": 70, "left_eye_top": 159,
    "eye_L_top": 159, "eye_R_top": 386,
    "eye_L_center": 468, "eye_R_center": 473,
    "eye_L_out": 33, "eye_R_out": 263,
    "forehead": 10, "chin": 152,
    "left_face": 234, "right_face": 454,
    "nose_tip": 1
}

class PixelToHDFilter:
    def __init__(self, face_mesh, reveal_progress=0.0, reveal_speed_up=0.8, reveal_speed_down=0.4):
        self.face_mesh = face_mesh
        self.reveal_progress = 0.0 
        self.reveal_speed_up = reveal_speed_up
        self.reveal_speed_down = reveal_speed_down
        self.smile_active = False
        self.last_time = time.time()
        self.now = None

    def apply_filter(self, frame):
        h, w = frame.shape[:2]

        self.now = time.time()
        dt = max(min(self.now - self.last_time, 0.1), 1/240.0)
        self.last_time = self.now

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb)

        if results.multi_face_landmarks:
            lms = results.multi_face_landmarks[0].landmark
            face_w, face_h = face_dims(lms[LM["left_face"]], lms[LM["right_face"]], w, h)

            eyeL_top = to_px(lms[LM["eye_L_top"]], w, h)
            eyeL_center = to_px(lms[LM["eye_L_center"]], w, h)
            eyeR_top = to_px(lms[LM["eye_R_top"]], w, h)
            eyeR_center = to_px(lms[LM["eye_R_center"]], w, h)
            eyeL_open = np.linalg.norm(eyeL_top - eyeL_center)
            eyeR_open = np.linalg.norm(eyeR_top - eyeR_center)
            eye_thresh = 0.025 * face_h
            eyes_closed = (eyeL_open < eye_thresh) and (eyeR_open < eye_thresh)

        if eyes_closed:
            self.reveal_progress = min(self.reveal_progress + self.reveal_speed_up * dt, 1.0)
        else:
            self.reveal_progress = max(self.reveal_progress - self.reveal_speed_down * dt, 0.0)

        pixelated = pixelate(frame, scale=0.05)

        blended = alpha_blend(pixelated, frame, self.reveal_progress)

        return blended

def pixelate(img, scale=0.05):
    h, w = img.shape[:2]
    small = cv2.resize(img, (int(w*scale), int(h*scale)), interpolation=cv2.INTER_LINEAR)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)

def alpha_blend(img1, img2, alpha):
    return cv2.convertScaleAbs(img1 * (1-alpha) + img2 * alpha)

def to_px(landmark, w, h):
    return np.array([landmark.x * w, landmark.y * h], dtype=np.float32)

def face_dims(lm_left, lm_right, w, h):
    pL = to_px(lm_left, w, h)
    pR = to_px(lm_right, w, h)
    face_width = np.linalg.norm(pL - pR)
    face_height = face_width * 1.2
    return face_width, face_height