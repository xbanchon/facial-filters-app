import cv2
import numpy as np

LEFT_EYEBROW_INDICES = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46]
RIGHT_EYEBROW_INDICES = [300, 293, 334, 296, 336, 285, 295, 282, 283, 276]
FACE_CONTOUR_INDICES = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
                        397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
                        172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
LEFT_EYE_INDICES = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
RIGHT_EYE_INDICES = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
LIPS_OUTER = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95, 78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308]
LIPS_INNER = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191]

class StarkidFilter:
    def __init__(self, face_mesh):
        self.face_mesh = face_mesh
    
    def draw_filter(self, frame, face_landmarks):
        h, w, _ = frame.shape
        lms = face_landmarks.landmark
        original_image = frame.copy()

        # Función auxiliar para obtener puntos de índices
        def pts_from_indices(indices):
            pts = []
            for idx in indices:
                lm = lms[idx]
                x, y = int(lm.x * w), int(lm.y * h)
                pts.append([x, y])
            return np.array(pts, dtype=np.int32)

        # ====== CARA BLANCA ======
        face_array = pts_from_indices(FACE_CONTOUR_INDICES)
        face_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(face_mask, [face_array], 255)
        frame[face_mask == 255] = (255, 255, 255)

        # ====== LABIOS ======
        outer_pts = pts_from_indices(LIPS_OUTER)
        inner_pts = pts_from_indices(LIPS_INNER)

        outer_hull = cv2.convexHull(outer_pts)
        inner_hull = cv2.convexHull(inner_pts)

        mouth_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(mouth_mask, [inner_hull], 255)
        frame[mouth_mask == 255] = original_image[mouth_mask == 255]

        lip_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(lip_mask, [outer_hull], 255)
        cv2.fillPoly(lip_mask, [inner_hull], 0)
        frame[lip_mask == 255] = (0, 0, 255)

        # ====== CEJAS ======
        left_brow = pts_from_indices(LEFT_EYEBROW_INDICES)
        right_brow = pts_from_indices(RIGHT_EYEBROW_INDICES)
        cv2.fillPoly(frame, [left_brow], (0, 0, 0))
        cv2.fillPoly(frame, [right_brow], (0, 0, 0))

        # ====== OJOS (restaurar del original + delineado) ======
        # Izquierdo
        left_eye = pts_from_indices(LEFT_EYE_INDICES)
        eye_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(eye_mask, [left_eye], 255)
        frame[eye_mask == 255] = original_image[eye_mask == 255]
        # delineado
        cv2.polylines(frame, [left_eye], True, (0, 0, 0), 2)

        # Derecho
        right_eye = pts_from_indices(RIGHT_EYE_INDICES)
        eye_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(eye_mask, [right_eye], 255)
        frame[eye_mask == 255] = original_image[eye_mask == 255]
        # delineado
        cv2.polylines(frame, [right_eye], True, (0, 0, 0), 2)

        # ====== ESTRELLA EN OJO DERECHO ======
        cx = int(np.mean(right_eye[:,0]))
        cy = int(np.mean(right_eye[:,1]))
        star_size = 50
        star_points = []
        for i in range(5):
            angle_outer = 2 * np.pi * i / 5 - np.pi/2
            x_outer = cx + star_size * np.cos(angle_outer)
            y_outer = cy + star_size * np.sin(angle_outer)
            star_points.append([x_outer, y_outer])
            angle_inner = 2 * np.pi * i / 5 + np.pi/5 - np.pi/2
            x_inner = cx + (star_size/2) * np.cos(angle_inner)
            y_inner = cy + (star_size/2) * np.sin(angle_inner)
            star_points.append([x_inner, y_inner])
        star_array = np.array(star_points, dtype=np.int32)

        star_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(star_mask, [star_array], 255)

        right_eye_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(right_eye_mask, [right_eye], 255)

        star_final = cv2.subtract(star_mask, right_eye_mask)
        frame[star_final == 255] = (0, 0, 0)

        return frame


    def apply_filter(self, frame):
        # Convertir a RGB
        rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Procesar la imagen
        results = self.face_mesh.process(rgb_image)

        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                frame = self.draw_filter(frame, face_landmarks)
        
        return frame