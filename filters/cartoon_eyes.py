import cv2
import numpy as np
import time
import math
import mediapipe as mp


class EMA:
    def __init__(self, alpha: float, init=None):
        self.alpha = float(alpha)
        self.value = init
    def update(self, x):
        x = float(x)
        if self.value is None:
            self.value = x
        else:
            self.value = self.alpha * x + (1.0 - self.alpha) * self.value
        return self.value

def to_px(lm, w, h):
    return np.array([lm.x * w, lm.y * h], dtype=np.float32)

def aspect_ratio(top, bottom, w, h, norm):
    t = to_px(top, w, h); b = to_px(bottom, w, h)
    return np.linalg.norm(t - b) / max(norm, 1e-5)

def clamp(x, a, b):
    return max(a, min(b, x))

LM = {
    "L_OUT": 33, "L_IN": 133, "L_TOP": 159, "L_BOTTOM": 145,
    "R_OUT": 362, "R_IN": 263, "R_TOP": 386, "R_BOTTOM": 374,
    "L_FACE": 234, "R_FACE": 454,
    "L_PUPIL": 468, "R_PUPIL": 473,
}

def eye_rect(lms, side: str, w, h, pad=1.35):
    if side == 'L':
        p_out = to_px(lms[LM["L_OUT"]], w, h)
        p_in  = to_px(lms[LM["L_IN"]],  w, h)
        p_top = to_px(lms[LM["L_TOP"]], w, h)
        p_bot = to_px(lms[LM["L_BOTTOM"]], w, h)
    else:
        p_out = to_px(lms[LM["R_OUT"]], w, h)
        p_in  = to_px(lms[LM["R_IN"]],  w, h)
        p_top = to_px(lms[LM["R_TOP"]], w, h)
        p_bot = to_px(lms[LM["R_BOTTOM"]], w, h)
    cx = (p_out[0] + p_in[0]) * 0.5
    cy = (p_top[0]*0 + p_top[1] + p_bot[1]) * 0.5 
    width = np.linalg.norm(p_out - p_in)
    height = np.linalg.norm(p_top - p_bot)
    rx = width * 0.5 * pad
    ry = height * 0.5 * pad
    return cx, cy, rx, ry


def draw_cartoon_eye(img, cx, cy, rx, ry, pupil_x, pupil_y, scale, alpha=1.0):
    """Draw a white oval (sclera), black pupil constrained within oval, and highlight."""
    h, w = img.shape[:2]
    rx = int(max(2, rx * scale))
    ry = int(max(2, ry * scale))
    cx = int(cx); cy = int(cy)

    spr_w, spr_h = rx*2+4, ry*2+4
    sprite = np.zeros((spr_h, spr_w, 4), dtype=np.uint8)
    scx, scy = spr_w//2, spr_h//2

    mask = np.zeros((spr_h, spr_w), dtype=np.uint8)
    cv2.ellipse(mask, (scx, scy), (rx, ry), 0, 0, 360, 255, -1, lineType=cv2.LINE_AA)

    feather = cv2.GaussianBlur(mask, (0,0), sigmaX=max(1, min(rx, ry) * 0.25))
    sprite[..., :3] = 255
    sprite[..., 3] = (feather * alpha).astype(np.uint8)

    pupil_r = int(max(2, min(rx, ry) * 0.45))
    px = scx + int(clamp(pupil_x, -0.9, 0.9) * (rx - pupil_r*0.9))
    py = scy + int(clamp(pupil_y, -0.9, 0.9) * (ry - pupil_r*0.9))

    cv2.circle(sprite, (px, py), pupil_r, (0,0,0,255), -1, lineType=cv2.LINE_AA)

    hl_px = px - pupil_r//2
    hl_py = py - pupil_r//2
    cv2.circle(sprite, (hl_px, hl_py), max(2, pupil_r//4), (255,255,255,200), -1, lineType=cv2.LINE_AA)

    x0, y0 = cx - scx, cy - scy
    if x0 >= w or y0 >= h or x0 + spr_w <= 0 or y0 + spr_h <= 0:
        return
    sx0 = max(0, -x0); sy0 = max(0, -y0)
    dx0 = max(0, x0);  dy0 = max(0, y0)
    sx1 = min(spr_w, w - x0); sy1 = min(spr_h, h - y0)
    roi = img[dy0:dy0+(sy1-sy0), dx0:dx0+(sx1-sx0)]
    spr = sprite[sy0:sy1, sx0:sx1]
    a = (spr[...,3:4].astype(np.float32)/255.0)
    roi[:] = (a*spr[...,:3] + (1-a)*roi).astype(np.uint8)


class CartoonEyesFilter:
    def __init__(self, face_mesh):
        self.face_mesh = face_mesh

    def apply_filter(self, frame):
        base_scale = 1.1
        max_scale = 1.6
        scale_vel = 0.0
        scale = base_scale

        blink_thresh = 0.018  
        open_thresh  = 0.030  
        stiffness = 10.0      
        damping   = 6.0       

        left_scale_smooth  = EMA(0.4, base_scale)
        right_scale_smooth = EMA(0.4, base_scale)

        last_t = time.time()

        h, w = frame.shape[:2]

        now = time.time()
        dt = max(min(now - last_t, 0.1), 1/240.0)
        last_t = now

        image = frame.copy()
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        res = self.face_mesh.process(rgb)

        if res.multi_face_landmarks:
            lms = res.multi_face_landmarks[0].landmark
            fw = np.linalg.norm(to_px(lms[LM["L_FACE"]], w, h) - to_px(lms[LM["R_FACE"]], w, h))

            ear_L = aspect_ratio(lms[LM["L_TOP"]], lms[LM["L_BOTTOM"]], w, h, fw)
            ear_R = aspect_ratio(lms[LM["R_TOP"]], lms[LM["R_BOTTOM"]], w, h, fw)

            target_scale_L = base_scale
            target_scale_R = base_scale
            if ear_L < blink_thresh:
                target_scale_L = base_scale * 0.85
            elif ear_L > open_thresh:
                target_scale_L = max_scale
            if ear_R < blink_thresh:
                target_scale_R = base_scale * 0.85
            elif ear_R > open_thresh:
                target_scale_R = max_scale

            def spring(curr, target, vel):
                omega = stiffness
                zeta  = damping / (2.0*math.sqrt(stiffness*1.0))
                a = omega*omega*(target - curr) - 2.0*zeta*omega*vel
                vel += a * dt
                curr += vel * dt
                return curr, vel

            scale_L = left_scale_smooth.value if left_scale_smooth.value else base_scale
            scale_R = right_scale_smooth.value if right_scale_smooth.value else base_scale
            scale_L, scale_vel = spring(scale_L, target_scale_L, scale_vel)
            scale_R, scale_vel = spring(scale_R, target_scale_R, scale_vel)

            left_scale_smooth.update(clamp(scale_L, 0.6, 2.2))
            right_scale_smooth.update(clamp(scale_R, 0.6, 2.2))

            cxL, cyL, rxL, ryL = eye_rect(lms, 'L', w, h, pad=1.8)
            cxR, cyR, rxR, ryR = eye_rect(lms, 'R', w, h, pad=1.8)

            if "L_PUPIL" in LM and "R_PUPIL" in LM:
                pL = to_px(lms[LM["L_PUPIL"]], w, h)
                pR = to_px(lms[LM["R_PUPIL"]], w, h)
                pup_x_L = clamp((pL[0] - cxL) / max(rxL,1e-5), -1.5, 1.5)
                pup_y_L = clamp((pL[1] - cyL) / max(ryL,1e-5), -1.5, 1.5)
                pup_x_R = clamp((pR[0] - cxR) / max(rxR,1e-5), -1.5, 1.5)
                pup_y_R = clamp((pR[1] - cyR) / max(ryR,1e-5), -1.5, 1.5)
            else:
                pup_x_L = pup_y_L = pup_x_R = pup_y_R = 0.0

            draw_cartoon_eye(image, cxL, cyL, rxL, ryL, pup_x_L, pup_y_L, left_scale_smooth.value, alpha=0.95)
            draw_cartoon_eye(image, cxR, cyR, rxR, ryR, pup_x_R, pup_y_R, right_scale_smooth.value, alpha=0.95)
        
        return image

            

        