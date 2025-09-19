import cv2
import numpy as np
import imageio

LM = {
    "mouth_left": 61, "mouth_right": 291,
    "mouth_up": 13, "mouth_lo": 14,
    "brow_L": 70, "brow_R": 300,
    "eye_L_top": 159, "eye_R_top": 386,
    "eye_L_center": 468, "eye_R_center": 473,
    "eye_L_out": 33, "eye_R_out": 263,
    "left_face": 234, "right_face": 454,
    "forehead": 10, "chin": 152,
    "nose_bridge": 6,
}

def to_px(lm, w, h):
    return np.array([lm.x * w, lm.y * h], dtype=np.float32)

def face_dims(lms, w, h):
    pL = to_px(lms[LM["left_face"]], w, h)
    pR = to_px(lms[LM["right_face"]], w, h)
    fw = np.linalg.norm(pL - pR)
    fh = fw * 1.2
    return fw, fh

class ExpressionSparkleFilter:
    def __init__(self, face_mesh):
        self.face_mesh = face_mesh
        rainbow_frames = imageio.mimread("assets/effects/rainbow-animated-unscreen.gif")
        self.rainbow_frames = []
        for frame in rainbow_frames:
            arr = np.array(frame)
            if arr.shape[2] == 4:
                bgr = cv2.cvtColor(arr[:, :, :3], cv2.COLOR_RGB2BGR)
                arr = np.concatenate([bgr, arr[:, :, 3:4]], axis=2)
            else:
                arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
            self.rainbow_frames.append(arr)

        crying_frames = imageio.mimread("assets/effects/crying-animated-unscreen.gif")
        self.crying_frames = []
        for frame in crying_frames:
            arr = np.array(frame)
            if arr.shape[2] == 4:
                bgr = cv2.cvtColor(arr[:, :, :3], cv2.COLOR_RGB2BGR)
                arr = np.concatenate([bgr, arr[:, :, 3:4]], axis=2)
            else:
                arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
            self.crying_frames.append(arr)
        
        gif_frames = imageio.mimread("assets/effects/thunderstorm-animated-unscreen.gif")
        self.thunder_frames = []
        for frame in gif_frames:
            arr = np.array(frame)
            if arr.shape[2] == 4:
                bgr = cv2.cvtColor(arr[:, :, :3], cv2.COLOR_RGB2BGR)
                arr = np.concatenate([bgr, arr[:, :, 3:4]], axis=2)
            else:
                arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
            self.thunder_frames.append(arr)
       
        self.rainbow_frame_idx = 0
        self.crying_frame_idx = 0
        self.thunder_frame_idx = 0

    def get_next_thunder_frame(self):
        frame = self.thunder_frames[self.thunder_frame_idx]
        self.thunder_frame_idx = (self.thunder_frame_idx + 1) % len(self.thunder_frames)
        return frame
    
    def get_next_rainbow_frame(self):
        frame = self.rainbow_frames[self.rainbow_frame_idx]
        self.rainbow_frame_idx = (self.rainbow_frame_idx + 1) % len(self.rainbow_frames)
        return frame

    def get_next_crying_frame(self):
        frame = self.crying_frames[self.crying_frame_idx]
        self.crying_frame_idx = (self.crying_frame_idx + 1) % len(self.crying_frames)
        return frame

    def get_next_frame(self, cap, idx):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frame = cap.read()
            idx = 1
        else:
            idx += 1
        return frame, idx

    def apply_filter(self, frame):
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = self.face_mesh.process(rgb)

        have_face = res.multi_face_landmarks is not None
        smile, sad = False, False

        overlay_frame = None

        if have_face:
            lms = res.multi_face_landmarks[0].landmark
            fw, fh = face_dims(lms, w, h)
            mouthL = to_px(lms[LM["mouth_left"]], w, h)
            mouthR = to_px(lms[LM["mouth_right"]], w, h)
            mouth_up = to_px(lms[LM["mouth_up"]], w, h)
            mouth_lo = to_px(lms[LM["mouth_lo"]], w, h)

            mouth_width = np.linalg.norm(mouthL - mouthR)
            smile_thresh = 0.45 * fw
            smile = (mouth_width > smile_thresh)

            # mouth_corner_slope = (mouthR[1] - mouthL[1]) / max((mouthR[0] - mouthL[0]), 1e-5)
            # mouth_height = mouth_lo[1] - mouth_up[1]
            # # Eye closure detection
            # eyeL_top = to_px(lms[LM["eye_L_top"]], w, h)
            # eyeL_center = to_px(lms[LM["eye_L_center"]], w, h)
            # eyeR_top = to_px(lms[LM["eye_R_top"]], w, h)
            # eyeR_center = to_px(lms[LM["eye_R_center"]], w, h)
            # eyeL_open = np.linalg.norm(eyeL_top - eyeL_center)
            # eyeR_open = np.linalg.norm(eyeR_top - eyeR_center)
            # eye_thresh = 0.025 * fh
            # eyes_closed = (eyeL_open < eye_thresh) and (eyeR_open < eye_thresh)
            # sad = ((mouth_corner_slope < -0.06) and (mouth_height < 0.4)) and eyes_closed
            # print(f"sad: {sad}, slope: {mouth_corner_slope:.3f}, mouth_h: {mouth_height:.1f}, eyeL: {eyeL_open:.1f}, eyeR: {eyeR_open:.1f}, eyes_thresh: {eye_thresh:.1f}")

            if smile:
                overlay_frame = self.get_next_rainbow_frame()
            # elif sad:
            #     overlay_frame = self.get_next_crying_frame()
            else:
                overlay_frame = self.get_next_thunder_frame()

            if overlay_frame is not None:
                if smile:
                    overlay_h = int(fh * 1.6)
                    overlay_w = int(fw * 2.6)
                    center_x = int((mouthL[0] + mouthR[0]) / 2)
                    center_y = int(to_px(lms[LM["forehead"]], w, h)[1] - overlay_h // 2)
                # For sad (crying): place overlay just below the bottom eyelids
                # elif sad:
                #     eyeL_out = to_px(lms[LM["eye_L_out"]], w, h)
                #     eyeR_out = to_px(lms[LM["eye_R_out"]], w, h)
                #     overlay_w = int(eyeR_out[0] + eyeL_out[0] * 0.5)
                #     overlay_h = int(fh * 0.8)
                #     center_x = int((eyeL_out[0] + eyeR_out[0]) / 2)
                #     center_y = int((eyeL_out[1] + eyeR_out[1]) / 2 + overlay_h // 4)
                else:
                    overlay_h = int(fh * 1.6)
                    overlay_w = int(fw * 5.2)
                    # center_x = int((mouthL[0] + mouthR[0]) / 2)
                    center_x = int(to_px(lms[LM["forehead"]], w, h)[0])
                    center_y = int(to_px(lms[LM["forehead"]], w, h)[1] - overlay_h // 2)

                overlay_resized = cv2.resize(overlay_frame, (overlay_w, overlay_h), interpolation=cv2.INTER_AREA)
                x1 = max(center_x - overlay_w // 2, 0)
                y1 = max(center_y - overlay_h // 2, 0)
                x2 = min(x1 + overlay_w, w)
                y2 = min(y1 + overlay_h, h)
                overlay_resized = overlay_resized[:y2-y1, :x2-x1]

                if overlay_resized.shape[2] == 4:
                    alpha = overlay_resized[:, :, 3] / 255.0
                    alpha = np.expand_dims(alpha, axis=-1)
                    frame[y1:y2, x1:x2] = (1 - alpha) * frame[y1:y2, x1:x2] + alpha * overlay_resized[:, :, :3]
                else:
                    frame[y1:y2, x1:x2] = overlay_resized
        
        return frame.astype(np.uint8)